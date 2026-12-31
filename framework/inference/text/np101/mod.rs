//! NP101 Qwen execution contracts shared by host preparation and the device runner.
use super::{qwen_delta_layer, Qwen35, QWEN35_08B, QWEN35_ROTARY_WIDTH};
use crate::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const MODEL_ID: &str = "Qwen/Qwen3.5-0.8B";
pub const REVISION: &str = "2fc06364715b967f1860aea9cf38778875588b17";
pub const LAYERS: usize = QWEN35_08B.layers;
pub const VOCABULARY: u32 = QWEN35_08B.vocabulary;
pub const HIDDEN: usize = QWEN35_08B.hidden;
pub const INTERMEDIATE: usize = Qwen35::SMALL.intermediate;
pub const DELTA_LAYERS: usize = LAYERS - LAYERS / 4;
pub const ATTENTION_ROWS: usize = 16;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mixer {
  Delta,
  Attention,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StateCommit {
  PerLayer,
  Combined,
  Ffn,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Projections {
  Matmul,
  SharedFcl,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Head {
  Matmul,
  SharedFcl,
  SharedFclSplit,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Lookup {
  Gather,
  GatherNd,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Readback {
  Sdk,
  Mapped,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum KvWrite {
  CopyGraph,
  Mapped,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Layout {
  Separate,
  FusedAttentionNorm,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
  pub state_commit: StateCommit,
  pub projections: Projections,
  pub kv_write_mode: KvWrite,
  pub ffn_batch_tokens: usize,
  pub decoder_layout: Layout,
  pub delta_batch_tokens: usize,
  pub embedding_lookup: Lookup,
  pub token_readback: Readback,
  pub head_backend: Head,
  pub handwritten_ffn_layer: i32,
}

impl Default for Options {
  fn default() -> Self {
    Self {
      state_commit: StateCommit::PerLayer,
      projections: Projections::Matmul,
      kv_write_mode: KvWrite::CopyGraph,
      ffn_batch_tokens: 1,
      decoder_layout: Layout::Separate,
      delta_batch_tokens: 1,
      embedding_lookup: Lookup::GatherNd,
      token_readback: Readback::Mapped,
      head_backend: Head::Matmul,
      handwritten_ffn_layer: 9,
    }
  }
}

impl Options {
  /// Preparation accepts only these controls. The selected SoC deployment fixes the rest.
  pub fn preparation(raw: &Value) -> Result<Self> {
    let mut defaults = json!({
      "state_commit":"combined","projections":"shared-fcl","kv_write_mode":"copy-graph",
      "ffn_batch_tokens":1,"decoder_layout":"separate","delta_batch_tokens":1
    });
    for (key, value) in raw.as_object().ok_or("Expected request_options object")? {
      *defaults
        .get_mut(key)
        .ok_or_else(|| format!("unknown Qwen preparation option: {key}"))? = value.clone();
    }
    defaults["head_backend"] = json!("shared-fcl-split");
    let options = Self::parse(defaults)?;
    if options.state_commit == StateCommit::PerLayer {
      return Err("unsupported Qwen state commit policy".into());
    }
    // The request supplies the actual capacity when assembling a package.
    options.validate("soc", None)?;
    Ok(options)
  }

  pub fn request(raw: Value, target: &str, capacity: usize) -> Result<Self> {
    let options = Self::parse(raw)?;
    options.validate(target, Some(capacity))?;
    Ok(options)
  }

  fn parse(raw: Value) -> Result<Self> {
    if !raw.is_object() {
      return Err("Expected Qwen options object".into());
    }
    let fallback = raw.get("handwritten_ffn_layer").is_none();
    let mut plan: Self = serde_json::from_value(raw)?;
    if fallback && plan.ffn_batch_tokens > 1 {
      plan.handwritten_ffn_layer = -1;
    }
    Ok(plan)
  }

  pub fn validate(self, target: &str, capacity: Option<usize>) -> Result<()> {
    let delta = self.delta_batch_tokens;
    let ffn = self.ffn_batch_tokens;
    let shared = self.projections == Projections::SharedFcl;
    let mapped = self.kv_write_mode == KvWrite::Mapped;
    let fused = self.decoder_layout == Layout::FusedAttentionNorm;
    let commit = self.state_commit == StateCommit::Ffn;
    if !matches!(target, "soc" | "ep") {
      return Err("unknown Qwen target".into());
    }
    if !matches!(delta, 1 | 8 | 16 | 32) || !matches!(ffn, 1 | 8 | 16 | 32) {
      return Err("unsupported Qwen batch width".into());
    }
    if (delta == 32) != (ffn == 32) {
      return Err("Qwen M32 requires both DeltaNet and its FFN at width 32".into());
    }
    if delta > 1 && !((ffn == 8 || ffn == delta) && commit && fused && shared && mapped) {
      return Err(
        "blocked Qwen prefill requires fused FFN commits at width 8 or the mixer width".into(),
      );
    }
    if commit && ffn == 1 {
      return Err("FFN state commit requires batched FFN".into());
    }
    if fused && ffn == 1 {
      return Err("optimized Qwen decoder layout requires batched FFN".into());
    }
    if mapped && !shared {
      return Err("mapped Qwen KV requires shared FCL projections".into());
    }
    if ffn > 1 && !(shared && mapped) {
      return Err("batched Qwen FFN requires mapped shared FCL projections".into());
    }
    if (ffn == 1 && !(0..LAYERS as i32).contains(&self.handwritten_ffn_layer))
      || (ffn > 1 && self.handwritten_ffn_layer != -1)
    {
      return Err("Qwen FFN layer and batch width disagree".into());
    }
    if shared
      && (target != "soc"
        || self.embedding_lookup != Lookup::GatherNd
        || self.token_readback != Readback::Mapped
        || self.head_backend != Head::SharedFclSplit
        || self.state_commit == StateCommit::PerLayer
        || (ffn == 1 && self.handwritten_ffn_layer != 9))
    {
      return Err("Qwen shared FCL requires the validated SoC composition".into());
    }
    if let Some(capacity) = capacity {
      if !matches!(capacity, 64 | 128 | 512)
        || (ffn > 1 && capacity == 64)
        || (self.attention_prefill() && capacity != 128)
      {
        return Err("Qwen batch widths do not support this capacity".into());
      }
    }
    Ok(())
  }

  pub fn attention_prefill(self) -> bool {
    matches!(self.delta_batch_tokens, 16 | 32)
  }

  pub fn constant_limit(self) -> usize {
    (match self.delta_batch_tokens {
      1 => 1024,
      8 => 1408,
      _ => 1472,
    }) * 1024
      * 1024
  }

  pub fn mixer_width(self, mixer: Mixer) -> usize {
    physical_width(self.delta_batch_tokens, mixer)
  }

  pub fn ffn_width(self, mixer: Mixer) -> usize {
    physical_width(self.ffn_batch_tokens, mixer)
  }

  /// A full M16 mixer may span two M8 FFNs. An initial partial M32 block
  /// uses zero padding only when the recurrent and convolution states are empty.
  pub fn next_rows(self, position: usize, remaining: usize) -> usize {
    let width = self.delta_batch_tokens;
    if width == 32 && position == 0 && remaining % 32 >= 16 {
      ATTENTION_ROWS
    } else if self.attention_prefill() && remaining >= width {
      width
    } else {
      self.ffn_batch_tokens.min(remaining)
    }
  }
}

fn physical_width(width: usize, mixer: Mixer) -> usize {
  if width == 32 && mixer == Mixer::Attention {
    ATTENTION_ROWS
  } else {
    width
  }
}

mod contracts;
pub mod packed;
pub use contracts::*;

#[derive(Clone, Debug)]
pub struct Components {
  pub hidden: usize,
  pub intermediate: usize,
  pub query_heads: usize,
  pub kv_heads: usize,
  pub head_dim: usize,
  pub capacity: usize,
  pub rotary_dim: usize,
  pub rope_theta: f32,
  pub epsilon: f32,
  pub delta_heads: usize,
  pub key_dim: usize,
  pub value_dim: usize,
  pub convolution_width: usize,
  pub layer_types: Vec<Mixer>,
}

impl Components {
  /// The board consumes the same positional component list used by local fixtures.
  pub fn to_text(&self) -> String {
    let layers = self
      .layer_types
      .iter()
      .map(|m| match m {
        Mixer::Delta => "delta",
        Mixer::Attention => "attention",
      })
      .collect::<Vec<_>>()
      .join(" ");
    format!(
      "specferry-qwen-components 1\n{} {} {} {} {} {} {} {} {} {} {} {} {}\n{layers}\n",
      self.hidden,
      self.intermediate,
      self.query_heads,
      self.kv_heads,
      self.head_dim,
      self.capacity,
      self.rotary_dim,
      self.rope_theta,
      self.epsilon,
      self.delta_heads,
      self.key_dim,
      self.value_dim,
      self.convolution_width
    )
  }

  pub fn parse(text: &str) -> Result<Self> {
    let mut lines = text.lines();
    if lines.next() != Some("specferry-qwen-components 1") {
      return Err("Expected specferry-qwen-components 1 in components.txt".into());
    }
    let fields: Vec<_> = lines
      .next()
      .unwrap_or_default()
      .split_whitespace()
      .collect();
    if fields.len() != 13 {
      return Err("Expected 13 Qwen component parameters".into());
    }
    let dimension = |index: usize| -> Result<usize> {
      let value = fields[index].parse::<std::num::NonZeroU32>()?;
      Ok(value.get() as usize)
    };
    let spec = Self {
      hidden: dimension(0)?,
      intermediate: dimension(1)?,
      query_heads: dimension(2)?,
      kv_heads: dimension(3)?,
      head_dim: dimension(4)?,
      capacity: dimension(5)?,
      rotary_dim: dimension(6)?,
      rope_theta: fields[7].parse()?,
      epsilon: fields[8].parse()?,
      delta_heads: dimension(9)?,
      key_dim: dimension(10)?,
      value_dim: dimension(11)?,
      convolution_width: dimension(12)?,
      layer_types: lines
        .flat_map(str::split_whitespace)
        .map(|name| match name {
          "delta" => Ok(Mixer::Delta),
          "attention" => Ok(Mixer::Attention),
          _ => Err("unknown Qwen mixer"),
        })
        .collect::<std::result::Result<_, _>>()?,
    };
    let max = u32::MAX as usize;
    if spec.capacity > 512
      || spec.query_heads % spec.kv_heads != 0
      || spec.query_heads > max / spec.head_dim / 2
      || spec.rotary_dim % 2 != 0
      || spec.rotary_dim > spec.head_dim
      || !spec.rope_theta.is_finite()
      || spec.rope_theta <= 0.0
      || !spec.epsilon.is_finite()
      || spec.epsilon <= 0.0
      || spec.convolution_width < 2
      || spec
        .key_dim
        .checked_mul(2)
        .and_then(|n| n.checked_add(spec.value_dim))
        .is_none_or(|channels| spec.delta_heads > max / channels)
      || spec.layer_types.is_empty()
    {
      return Err("unsupported Qwen component configuration".into());
    }
    Ok(spec)
  }

  pub fn mixer(&self, layer: usize) -> Result<Mixer> {
    self
      .layer_types
      .get(layer)
      .copied()
      .ok_or_else(|| format!("Qwen layer {layer} exceeds the configured architecture").into())
  }

  /// The complete deployment includes fixed DeltaNet graphs and layer-specific snapshots.
  pub fn validate_model(&self) -> Result<()> {
    if self.hidden != HIDDEN
      || self.intermediate != INTERMEDIATE
      || self.epsilon != 1e-6
      || self.delta_heads != Qwen35::SMALL.value_heads
      || self.key_dim != Qwen35::HEAD_WIDTH
      || self.value_dim != Qwen35::HEAD_WIDTH
      || self.convolution_width != Qwen35::TAPS
      || self.kv_heads != Qwen35::SMALL.kv_heads
      || self.head_dim != Qwen35::ATTENTION_WIDTH
      || self.query_heads != Qwen35::SMALL.queries
      || self.rotary_dim != QWEN35_ROTARY_WIDTH
      || self.rope_theta != 1e7
      || self.layer_types.len() != LAYERS
      || !(1..=512).contains(&self.capacity)
      || self
        .layer_types
        .iter()
        .enumerate()
        .any(|(index, kind)| (*kind == Mixer::Delta) != qwen_delta_layer(index))
    {
      return Err("complete Qwen model requires the fixed text deployment geometry".into());
    }
    Ok(())
  }
}

pub struct Request {
  pub pack_id: String,
  pub config: Components,
  pub options: Options,
  pub prompt: Vec<u32>,
  pub bos: u32,
  pub eos: u32,
  pub maximum: usize,
  pub repeats: usize,
}

impl Request {
  /// Check the inputs consumed by the runner against the published request.
  pub fn check_inputs(&self, report: &Value) -> Result<()> {
    let effective = &report["selection"]["effective"];
    let bos = effective
      .get("bos_token_id")
      .ok_or("Missing Qwen BOS setting")?;
    if report["options"] != json!(self.options)
      || report["tokens"] != json!(self.prompt)
      || report["capacity"] != self.config.capacity
      || report["maximum"] != self.maximum
      || report["repeats"] != self.repeats
      || report["selection"]["mode"] != "greedy"
      || effective["do_sample"] != false
      || effective["max_new_tokens"] != self.maximum
      || effective["eos_token_id"] != self.eos
      || (*bos != self.bos && !(bos.is_null() && self.bos == 0))
    {
      return Err("Qwen request metadata disagrees with the execution files".into());
    }
    Ok(())
  }

  pub fn read(directory: &std::path::Path, target: &str) -> Result<Self> {
    use crate::session::{read_requests, read_run_options};
    let read = |name| std::fs::read_to_string(directory.join(name));
    let config = Components::parse(&read("components.txt")?)?;
    config.validate_model()?;
    let policy = read("policy.txt")?
      .split_whitespace()
      .map(str::parse::<u32>)
      .collect::<std::result::Result<Vec<_>, _>>()?;
    let &[vocabulary, capacity, bos, eos, maximum, repeats] = policy.as_slice() else {
      return Err("Expected six Qwen policy fields".into());
    };
    if vocabulary != VOCABULARY
      || capacity as usize != config.capacity
      || bos >= vocabulary
      || eos >= vocabulary
      || !(1..=64).contains(&maximum)
      || !(1..=3).contains(&repeats)
    {
      return Err("invalid Qwen generation policy".into());
    }
    let [prompt]: [Vec<u32>; 1] =
      read_requests(&directory.join("tokens.txt"), vocabulary, config.capacity)?
        .try_into()
        .map_err(|_| "Expected one Qwen prompt")?;
    let mut raw = read_run_options(directory)?;
    let pack_id = raw
      .as_object_mut()
      .and_then(|record| record.remove("pack_id"))
      .and_then(|id| id.as_str().map(str::to_owned))
      .filter(|id| crate::artifacts::valid_id(id))
      .ok_or("missing or invalid Qwen request pack_id")?;
    let options = Options::request(raw, target, config.capacity)?;
    Ok(Self {
      pack_id,
      config,
      options,
      prompt,
      bos,
      eos,
      maximum: maximum as usize,
      repeats: repeats as usize,
    })
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn validates_rendered_prompt_and_policy_before_opening_the_sdk() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let write = |name: &str, text: &str| std::fs::write(root.join(name), text);
    let layers = "delta delta delta attention\n".repeat(6);
    write(
      "components.txt",
      &format!(
      "specferry-qwen-components 1\n1024 3584 8 2 256 128 64 10000000 1e-6 16 128 128 4\n{layers}"
    ),
    )?;
    write("policy.txt", "248320 128 0 248044 16 1")?;
    write("tokens.txt", "1 7 9")?;
    write("run-options.json", r#"{"schema_version":2}"#)?;
    assert!(Request::read(root, "ep").is_err());
    write(
      "run-options.json",
      r#"{"schema_version":2,"pack_id":"70c352c11a8d44c9afab4f017a369b18"}"#,
    )?;
    let request = Request::read(root, "ep")?;
    assert_eq!(request.prompt, [1, 7, 9]);
    assert_eq!(request.maximum, 16);
    write("policy.txt", "248320 128 0 248044 16")?;
    assert!(Request::read(root, "ep").is_err());
    write("policy.txt", "248320 512 0 248044 16 1")?;
    assert!(Request::read(root, "ep").is_err());
    write("policy.txt", "248320 128 0 248044 16 1")?;
    write("tokens.txt", "1 248320")?;
    assert!(Request::read(root, "ep").is_err());
    Ok(())
  }

  #[test]
  fn components_validate_before_graph_creation() {
    let dimensions = "64 96 4 2 16 8 8 10000 1e-6 2 8 8 3";
    let parse = |params: &str, kinds: &str| {
      Components::parse(&format!("specferry-qwen-components 1\n{params}\n{kinds}\n"))
    };
    let config = parse(dimensions, "delta attention").unwrap();
    assert_eq!(config.hidden * 2, 128);
    assert_eq!(
      config.delta_heads * (config.key_dim * 2 + config.value_dim),
      48
    );
    assert_eq!(config.mixer(1).unwrap(), Mixer::Attention);
    assert!(config.mixer(2).is_err());
    assert!(config.validate_model().is_err());
    for invalid in [
      dimensions.replacen("64", "-1", 1),
      dimensions.replacen("16 8", "16 513", 1),
      dimensions.replacen("4 2", "3 2", 1),
      dimensions.replace("2 8 8 3", "2 2147483647 2 3"),
      format!("{dimensions} extra"),
    ] {
      assert!(parse(&invalid, "delta attention").is_err());
    }
    assert!(parse(dimensions, "unknown").is_err());
  }

  fn blocked(delta: usize, ffn: usize) -> Value {
    json!({
      "projections":"shared-fcl","state_commit":"ffn","decoder_layout":"fused-attention-norm",
      "kv_write_mode":"mapped","ffn_batch_tokens":ffn,"delta_batch_tokens":delta
    })
  }

  #[test]
  fn source_and_runtime_use_the_same_width_and_commit_rules() {
    let default = Options::request(json!({}), "ep", 128).unwrap();
    assert_eq!(default.head_backend, Head::Matmul);
    assert_eq!(default.embedding_lookup, Lookup::GatherNd);
    assert_eq!(default.token_readback, Readback::Mapped);
    assert_eq!(default.handwritten_ffn_layer, 9);
    assert_eq!(default.ffn_batch_tokens, 1);
    let custom = json!({"handwritten_ffn_layer":8});
    assert_eq!(
      Options::request(custom, "ep", 128)
        .unwrap()
        .handwritten_ffn_layer,
      8
    );
    assert!(Options::request(json!([]), "ep", 64).is_err());
    assert!(Options::request(json!({"unknown":8}), "ep", 128).is_err());
    for invalid in [Value::Null, json!(-1), json!(24), json!(true), json!("9")] {
      assert!(Options::request(json!({"handwritten_ffn_layer":invalid}), "ep", 128).is_err());
    }
    for invalid in [json!(""), json!("automatic"), json!(true)] {
      assert!(Options::request(json!({"token_readback":invalid}), "ep", 128).is_err());
    }
    for (delta, ffn, valid) in [
      (1, 8, true),
      (1, 16, true),
      (1, 4, false),
      (8, 8, true),
      (16, 8, true),
      (16, 16, true),
      (16, 32, false),
      (1, 32, false),
      (32, 32, true),
      (32, 8, false),
      (32, 16, false),
    ] {
      let raw = blocked(delta, ffn);
      assert_eq!(Options::preparation(&raw).is_ok(), valid);
      let mut runtime = raw;
      runtime["head_backend"] = json!("shared-fcl-split");
      assert_eq!(Options::request(runtime.clone(), "soc", 128).is_ok(), valid);
      assert!(Options::request(runtime.clone(), "ep", 128).is_err());
      assert_eq!(
        Options::request(runtime, "soc", 512).is_ok(),
        valid && delta < 16
      );
    }
  }

  #[test]
  fn mixed_width_uses_m16_attention_and_pads_only_initial_delta_state() {
    let options = Options::preparation(&blocked(32, 32)).unwrap();
    for mixer in [Mixer::Attention, Mixer::Delta] {
      let width = if mixer == Mixer::Attention { 16 } else { 32 };
      assert_eq!(options.mixer_width(mixer), width);
      assert_eq!(options.ffn_width(mixer), width);
    }
    for (start, total, expected) in [
      (0, 96, vec![32, 32, 32]),
      (0, 83, vec![16, 32, 32, 3]),
      (4, 83, vec![32, 32, 19]),
    ] {
      let mut offset = 0;
      let mut blocks = Vec::new();
      while offset < total {
        let rows = options.next_rows(start + offset, total - offset);
        blocks.push(rows);
        offset += rows;
      }
      assert_eq!(blocks, expected);
    }
  }
}
