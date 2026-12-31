//! NBG port and source contracts; this module is also used by offline packing.
use super::{packed, Components, Mixer, Options, ATTENTION_ROWS, DELTA_LAYERS, HIDDEN, LAYERS};
use crate::artifacts::{check_ports, Dtype, Entry, Manifest, Port};
use crate::text::{Qwen35, QWEN35_ROTARY_WIDTH};
use crate::Result;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
  #[serde(default, skip_serializing_if = "Implementation::is_default")]
  pub implementation: Implementation,
  pub includes_input_norm: bool,
  pub outer_product: Option<String>,
  pub joint_state_reads: Option<bool>,
  pub batch_tokens: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Implementation {
  #[default]
  Compiled,
  Uint8,
  Packed {
    output_bytes: usize,
  },
}

impl Implementation {
  fn is_default(&self) -> bool {
    *self == Self::Compiled
  }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Package {
  Mixers,
  FeedForward,
  Prefill,
}

impl Package {
  pub fn kind(self) -> &'static str {
    match self {
      Self::Mixers => "qwen-mixers",
      Self::FeedForward => "qwen-feed-forward",
      Self::Prefill => "qwen-prefill",
    }
  }

  pub fn file(self) -> &'static str {
    match self {
      Self::Mixers | Self::Prefill => "mixers.json",
      Self::FeedForward => "feed-forward.json",
    }
  }

  fn block(self, options: Options, mixer: Mixer) -> Option<(&'static str, usize)> {
    match (self, mixer) {
      (Self::Mixers, Mixer::Delta) => Some(("delta", 1)),
      (Self::FeedForward, _) => Some(("ffn", options.ffn_width(mixer))),
      (Self::Prefill, Mixer::Delta) if options.delta_batch_tokens > 1 => {
        Some(("delta", options.mixer_width(mixer)))
      }
      (Self::Prefill, Mixer::Attention) if options.attention_prefill() => {
        Some(("attention", ATTENTION_ROWS))
      }
      _ => None,
    }
  }
}

/// Public names are semantic. Order vectors map each logical port to its SDK slot.
pub fn ports(role: &str, width: usize) -> Result<(Vec<Port>, Vec<Port>)> {
  use Dtype::{F16, F32};
  let port = |name: &str, dtype, shape: &[usize]| Port {
    name: name.into(),
    dtype,
    shape: shape.to_vec(),
  };
  let hidden = |name| port(name, F16, &[HIDDEN, width]);
  if !(matches!(width, 1 | 8 | 16 | 32) || role == "ffn" && width == 4) {
    return Err("unsupported Qwen NBG width".into());
  }
  match role {
    "delta" => {
      let heads = Qwen35::SMALL.value_heads;
      let dim = Qwen35::HEAD_WIDTH;
      let channels = Qwen35::SMALL.delta_channels();
      let recurrent = |name| port(name, F32, &[dim, dim, heads]);
      let convolution = |name| port(name, F16, &[Qwen35::TAPS, channels]);
      Ok((
        vec![
          hidden("hidden"),
          recurrent("past_recurrent"),
          convolution("past_convolution"),
        ],
        vec![
          hidden("output"),
          recurrent("present_recurrent"),
          convolution("present_convolution"),
        ],
      ))
    }
    "attention" if width == ATTENTION_ROWS => {
      let rotation = |name| port(name, F16, &[QWEN35_ROTARY_WIDTH, 1, ATTENTION_ROWS]);
      let kv = |name, rows| {
        port(
          name,
          F16,
          &[Qwen35::ATTENTION_WIDTH, rows, Qwen35::SMALL.kv_heads],
        )
      };
      Ok((
        vec![
          hidden("hidden"),
          rotation("cos"),
          rotation("sin"),
          kv("past_key", 128),
          kv("past_value", 128),
          port("mask", F32, &[144, ATTENTION_ROWS, 1]),
        ],
        vec![
          kv("fresh_key", ATTENTION_ROWS),
          kv("fresh_value", ATTENTION_ROWS),
          hidden("output"),
        ],
      ))
    }
    "ffn" => Ok((
      vec![hidden("residual"), hidden("mixer")],
      vec![hidden("output")],
    )),
    _ => Err("unknown Qwen NBG role or attention width".into()),
  }
}

/// Require the selected layer's complete source list, including fused input normalization.
pub fn sources(
  weights: &BTreeMap<String, usize>,
  role: &str,
  layer: usize,
  normalized: bool,
) -> Result<BTreeMap<String, usize>> {
  let (module, norm, count) = match role {
    "delta" => (
      "linear_attn.",
      normalized.then_some("input_layernorm.weight"),
      9,
    ),
    "attention" if normalized => ("self_attn.", Some("input_layernorm.weight"), 6),
    "ffn" if !normalized => ("mlp.", Some("post_attention_layernorm.weight"), 3),
    _ => return Err("invalid Qwen normalization/role".into()),
  };
  let prefix = format!("model.layers.{layer}.");
  let mut expected = BTreeMap::new();
  for (name, &bytes) in weights.range(prefix.clone()..) {
    let Some(suffix) = name.strip_prefix(&prefix) else {
      break;
    };
    if suffix.starts_with(module) || Some(suffix) == norm {
      expected.insert(name.clone(), bytes);
    }
  }
  if expected.len() != count + usize::from(norm.is_some()) {
    return Err(format!("unexpected Qwen source count for {role} at layer {layer}").into());
  }
  Ok(expected)
}

pub fn validate_entry(
  graph: &Entry<Metadata>,
  layer: usize,
  role: &str,
  width: usize,
  weights: &BTreeMap<String, usize>,
  soc: bool,
) -> Result<()> {
  let metadata = &graph.metadata;
  if graph.layer != Some(layer)
    || graph.role != role
    || metadata.batch_tokens != width
    || !matches!(graph.graph_version, [1, 1, 34 | 35])
  {
    return Err(format!("compiled Qwen {role} geometry/version differs at layer {layer}").into());
  }
  let normalized = metadata.includes_input_norm;
  if metadata.implementation != Implementation::Compiled {
    if !soc
      || !matches!(width, 16 | 32)
      || graph.input_order.iter().copied().ne(0..graph.inputs.len())
      || graph
        .output_order
        .iter()
        .copied()
        .ne(0..graph.outputs.len())
    {
      return Err("quantized Qwen graphs require blocked SoC execution".into());
    }
    if let Implementation::Packed { output_bytes } = metadata.implementation {
      if role != "delta"
        || width != 32
        || graph.graph_version != [1, 1, 35]
        || graph.bytes > packed::PROJECTION_BYTES
        || !(1..=packed::OUTPUT_BYTES).contains(&output_bytes)
        || graph.constant_bytes != packed::CONSTANT_BYTES
      {
        return Err("invalid packed DeltaNet graph contract".into());
      }
    }
  }
  if role == "delta" {
    let multiply = metadata.outer_product.as_deref() == Some("multiply");
    if metadata.joint_state_reads.is_none()
      || ((soc || width > 1) && (!normalized || !multiply))
      || (!multiply && metadata.outer_product.as_deref() != Some("matmul"))
      || (width > 1 && metadata.joint_state_reads != Some(true))
    {
      return Err("compiled Qwen DeltaNet normalization/state update differs".into());
    }
  } else if metadata.outer_product.is_some() || metadata.joint_state_reads.is_some() {
    return Err("unexpected DeltaNet options on another Qwen graph".into());
  }
  let (inputs, outputs) = ports(role, width)?;
  check_ports(&graph.inputs, &graph.input_order, &inputs, true)?;
  check_ports(&graph.outputs, &graph.output_order, &outputs, true)?;
  let required = sources(weights, role, layer, normalized)?;
  let bytes = required
    .values()
    .try_fold(0usize, |sum, &bytes| sum.checked_add(bytes));
  if graph.sources != required
    || graph.bytes == 0
    || graph.bytes > graph.constant_bytes
    || bytes.is_none_or(|n| n > graph.constant_bytes)
  {
    return Err(format!("Qwen {role} source or constant budget differs at layer {layer}").into());
  }
  Ok(())
}

pub fn validate_manifest(
  manifest: &Manifest<Metadata>,
  package: Package,
  config: &Components,
  options: Options,
  pack_id: &str,
  weights: &BTreeMap<String, usize>,
  target: &str,
) -> Result<usize> {
  options.validate(target, Some(config.capacity))?;
  config.validate_model()?;
  if manifest.kind != package.kind()
    || manifest.capacity != config.capacity
    || manifest.pack_id != pack_id
    || manifest.graphs.is_empty()
  {
    return Err(format!("{} deployment/geometry differs", package.kind()).into());
  }
  let mut graphs = manifest.graphs.iter();
  let mut total = 0usize;
  for layer in 0..LAYERS {
    let Some((role, width)) = package.block(options, config.mixer(layer)?) else {
      continue;
    };
    let graph = graphs.next().ok_or("missing Qwen NBG")?;
    validate_entry(graph, layer, role, width, weights, target == "soc")?;
    total = total
      .checked_add(graph.constant_bytes)
      .ok_or("Qwen constant budget overflow")?;
  }
  if graphs.next().is_some() || total > 1 << 30 {
    return Err("Qwen graph count or package constant budget differs".into());
  }
  Ok(total)
}

/// Validate all files and resident payloads before the host publishes, and before the board
/// creates any SDK context. The SDK allocation tracker accounts for the remaining temporaries.
pub struct PackageSet {
  pub mixers: Manifest<Metadata>,
  pub feed_forward: Manifest<Metadata>,
  pub prefill: Option<Manifest<Metadata>>,
  pub constant_bytes: usize,
  pub tensor_bytes: usize,
  pub packed_layers: usize,
  pub prefill_files: Vec<String>,
}

impl PackageSet {
  pub fn read(
    directory: &Path,
    config: &Components,
    options: Options,
    pack_id: &str,
    weights: &BTreeMap<String, usize>,
    target: &str,
  ) -> Result<Self> {
    let mut paths = BTreeSet::from([
      directory.join("model-id.txt"),
      directory.join(Package::Mixers.file()),
      directory.join(Package::FeedForward.file()),
      directory.join("prefill").join(Package::Prefill.file()),
    ]);
    let mut packed_layers = 0;
    let mut prefill_files = Vec::new();
    let mut load = |package: Package| -> Result<(Manifest<Metadata>, usize)> {
      let root = if package == Package::Prefill {
        directory.join("prefill")
      } else {
        directory.to_owned()
      };
      let path = root.join(package.file());
      if !root.symlink_metadata()?.is_dir() || !path.symlink_metadata()?.is_file() {
        return Err(format!("Invalid Qwen package path {}", path.display()).into());
      }
      let manifest = Manifest::read(&path)?;
      let bytes = validate_manifest(
        &manifest, package, config, options, pack_id, weights, target,
      )?;
      for graph in &manifest.graphs {
        let binary = graph.validate(&root)?;
        if graph.metadata.implementation != Implementation::Compiled {
          packed::check_binary(graph, &binary)?;
        }
        if !paths.insert(binary) {
          return Err("Qwen graph file reused across contracts".into());
        }
        if matches!(graph.metadata.implementation, Implementation::Packed { .. }) {
          packed_layers += 1;
        }
      }
      for (name, _) in packed::attachments(&manifest, &root)? {
        if !paths.insert(root.join(&name)) {
          return Err("duplicate Qwen packed attachment".into());
        }
        prefill_files.push(name);
      }
      Ok((manifest, bytes))
    };
    let (mixers, mut constant_bytes) = load(Package::Mixers)?;
    let (feed_forward, ffn_bytes) = load(Package::FeedForward)?;
    constant_bytes += ffn_bytes;
    if constant_bytes > 1 << 30 || mixers.sdk != feed_forward.sdk {
      return Err("Qwen base graph budget exceeded or SDKs differ".into());
    }
    let prefill = if options.delta_batch_tokens > 1 {
      let (manifest, bytes) = load(Package::Prefill)?;
      constant_bytes += bytes;
      if mixers.sdk != manifest.sdk || constant_bytes > options.constant_limit() {
        return Err("Qwen prefill exceeds the selected budget or uses a different SDK".into());
      }
      Some(manifest)
    } else {
      if directory.join("prefill").try_exists()? {
        return Err("Unrequested Qwen prefill package".into());
      }
      None
    };
    if packed_layers > 0
      && (packed_layers != DELTA_LAYERS
        || feed_forward
          .graphs
          .iter()
          .any(|g| g.metadata.implementation != Implementation::Uint8)
        || prefill
          .iter()
          .flat_map(|m| &m.graphs)
          .any(|g| g.role == "attention" && g.metadata.implementation != Implementation::Uint8))
    {
      return Err("packed DeltaNet requires all 18 layers and UINT8 attention and FFN".into());
    }
    let mut ordinary = weights.clone();
    for graph in mixers.graphs.iter().chain(&feed_forward.graphs) {
      if graph.role == "ffn" && graph.layer == usize::try_from(options.handwritten_ffn_layer).ok() {
        constant_bytes -= graph.constant_bytes;
        continue;
      }
      for name in graph.sources.keys() {
        ordinary.remove(name);
      }
    }
    let channels = config.delta_heads * (2 * config.key_dim + config.value_dim);
    let recurrent = config.delta_heads * config.key_dim * config.value_dim * 4;
    let convolution = channels * config.convolution_width * 2;
    let state = 2 * DELTA_LAYERS * (recurrent + convolution);
    let kv = (LAYERS - DELTA_LAYERS) * config.capacity * config.kv_heads * config.head_dim * 2 * 2;
    let tensor_bytes = ordinary
      .values()
      .try_fold(
        state + kv + packed_layers * packed::temporary_bytes(),
        |n, &b| n.checked_add(b),
      )
      .ok_or("Qwen weight budget overflow")?;
    if tensor_bytes > 1 << 30 {
      return Err("Qwen resident weights and state exceed the ordinary payload budget".into());
    }
    Ok(Self {
      mixers,
      feed_forward,
      prefill,
      constant_bytes,
      tensor_bytes,
      packed_layers,
      prefill_files,
    })
  }
}

/// Checkpoint tensors use the SDK's contiguous dimension first.
pub fn weight_specs(config: &Components) -> Result<Vec<Port>> {
  use super::{INTERMEDIATE, VOCABULARY};
  use Dtype::{F16, F32};
  config.validate_model()?;
  let mut specs = Vec::new();
  let mut add = |name: String, dtype, shape: &[usize]| {
    specs.push(Port {
      name,
      dtype,
      shape: shape.to_vec(),
    });
  };
  add(
    "model.embed_tokens.weight".into(),
    F16,
    &[HIDDEN, VOCABULARY as usize],
  );
  add("model.norm.weight".into(), F16, &[HIDDEN]);
  for (layer, kind) in config.layer_types.iter().enumerate() {
    let mut require = |name: &str, dtype, shape: &[usize]| {
      add(format!("model.layers.{layer}.{name}"), dtype, shape);
    };
    require("input_layernorm.weight", F16, &[HIDDEN]);
    require("post_attention_layernorm.weight", F16, &[HIDDEN]);
    require("mlp.gate_proj.weight", F16, &[HIDDEN, INTERMEDIATE]);
    require("mlp.up_proj.weight", F16, &[HIDDEN, INTERMEDIATE]);
    require("mlp.down_proj.weight", F16, &[INTERMEDIATE, HIDDEN]);
    match kind {
      Mixer::Attention => {
        let query = config.head_dim * config.query_heads;
        let kv = config.head_dim * config.kv_heads;
        require("self_attn.q_proj.weight", F16, &[HIDDEN, 2 * query]);
        require("self_attn.k_proj.weight", F16, &[HIDDEN, kv]);
        require("self_attn.v_proj.weight", F16, &[HIDDEN, kv]);
        require("self_attn.o_proj.weight", F16, &[query, HIDDEN]);
        require("self_attn.q_norm.weight", F16, &[config.head_dim]);
        require("self_attn.k_norm.weight", F16, &[config.head_dim]);
      }
      Mixer::Delta => {
        let heads = config.delta_heads;
        let value = heads * config.value_dim;
        let channels = heads * 2 * config.key_dim + value;
        require("linear_attn.in_proj_qkv.weight", F16, &[HIDDEN, channels]);
        require("linear_attn.in_proj_z.weight", F16, &[HIDDEN, value]);
        require("linear_attn.in_proj_a.weight", F16, &[HIDDEN, heads]);
        require("linear_attn.in_proj_b.weight", F16, &[HIDDEN, heads]);
        require("linear_attn.out_proj.weight", F16, &[value, HIDDEN]);
        require(
          "linear_attn.conv1d.weight",
          F16,
          &[config.convolution_width, 1, channels],
        );
        require("linear_attn.dt_bias", F16, &[heads]);
        require("linear_attn.A_log", F32, &[heads]);
        require("linear_attn.norm.weight", F32, &[config.value_dim]);
      }
    }
  }
  Ok(specs)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn attention_ports_require_the_right_semantic_channel() {
    let (mut actual, _) = ports("attention", 16).unwrap();
    let expected = actual.clone();
    actual.swap(3, 4);
    assert!(check_ports(&actual, &[0, 1, 2, 3, 4, 5], &expected, true).is_err());
    check_ports(&actual, &[0, 1, 2, 4, 3, 5], &expected, true).unwrap();
    actual[5].dtype = Dtype::F16;
    assert!(check_ports(&actual, &[0, 1, 2, 4, 3, 5], &expected, true).is_err());
    assert!(ports("attention", 32).is_err());
  }
}
