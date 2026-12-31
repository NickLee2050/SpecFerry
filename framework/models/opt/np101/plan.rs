//! OPT contracts shared by the packager and the runtime. No SDK dependency.
use crate::artifacts::{self, Dtype, Port};
use crate::session::{read_requests, RunSettings};
use crate::Result;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

const MAX_FP16_ELEMENTS: usize = 4 * 1024 * 1024;
pub const OPT_CONSTANT_LIMIT: usize = 1024 * 1024 * 1024;
pub const MODEL_SCHEMA: u32 = 2;

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
  pub hidden: usize,
  pub intermediate: usize,
  pub heads: usize,
  pub layers: usize,
  pub capacity: usize,
  pub epsilon: f32,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
  pub schema_version: u32,
  pub decoder: Config,
  pub embedding: usize,
  pub vocabulary: usize,
  pub positions: usize,
  pub position_offset: usize,
  pub block_rows: usize,
  pub bos: u32,
  pub eos: u32,
  pub pad: u32,
}

fn read_config<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
  let raw = artifacts::read_json(path)?;
  // Serde also accepts structs as positional arrays. The model format requires named fields.
  if !raw.get("decoder").is_some_and(serde_json::Value::is_object) {
    return Err(format!("{} requires a named decoder object", path.display()).into());
  }
  serde_json::from_value(raw)
    .map_err(|e| format!("{} requires OPT schema {MODEL_SCHEMA}: {e}", path.display()).into())
}

impl Config {
  pub fn open(dir: &Path) -> Result<Self> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Components {
      schema_version: u32,
      decoder: Config,
    }
    let config: Components = read_config(&dir.join("components.json"))?;
    if config.schema_version != MODEL_SCHEMA {
      return Err(format!("components.json requires OPT schema {MODEL_SCHEMA}").into());
    }
    config.decoder.validate()?;
    Ok(config.decoder)
  }

  pub fn validate(&self) -> Result<()> {
    if self.hidden == 0
      || self.intermediate == 0
      || self.heads == 0
      || self.hidden % self.heads != 0
      || !(1..=u32::MAX as usize).contains(&self.layers)
      || !(1..=2048).contains(&self.capacity)
      || !self.epsilon.is_finite()
      || self.epsilon <= 0.0
      || self.hidden > MAX_FP16_ELEMENTS / self.hidden.max(self.intermediate)
    {
      return Err("Unsupported OPT decoder dimensions or epsilon".into());
    }
    Ok(())
  }

  pub fn head_dim(self) -> usize {
    self.hidden / self.heads
  }

  pub fn prefix(self, layer: usize) -> Result<String> {
    if layer >= self.layers {
      return Err(format!("OPT layer {layer} outside configuration").into());
    }
    Ok(format!("decoder.layers.{layer}."))
  }

  pub fn check_selection(&self, selected: &[usize]) -> Result<()> {
    self.validate()?;
    let mut seen = BTreeSet::new();
    if selected.is_empty()
      || selected
        .iter()
        .any(|&i| i >= self.layers || !seen.insert(i))
    {
      return Err("Expected unique, in-range OPT layers".into());
    }
    Ok(())
  }

  pub fn layer_shapes(self, layer: usize) -> Result<BTreeMap<String, Vec<usize>>> {
    let prefix = self.prefix(layer)?;
    let mut shapes = BTreeMap::new();
    let mut add = |part: &str, input: Option<usize>, output: usize| {
      let weight = match input {
        Some(input) => vec![input, output],
        None => vec![output],
      };
      shapes.insert(format!("{prefix}{part}.weight"), weight);
      shapes.insert(format!("{prefix}{part}.bias"), vec![output]);
    };
    for projection in ["q_proj", "k_proj", "v_proj", "out_proj"] {
      add(
        &format!("self_attn.{projection}"),
        Some(self.hidden),
        self.hidden,
      );
    }
    add("self_attn_layer_norm", None, self.hidden);
    add("final_layer_norm", None, self.hidden);
    add("fc1", Some(self.hidden), self.intermediate);
    add("fc2", Some(self.intermediate), self.hidden);
    Ok(shapes)
  }
}

impl ModelConfig {
  pub fn open(dir: &Path) -> Result<Self> {
    let config: Self = read_config(&dir.join("model.json"))?;
    config.validate()?;
    Ok(config)
  }

  pub fn validate(&self) -> Result<()> {
    self.decoder.validate()?;
    let max_id = i32::MAX as usize;
    if self.schema_version != MODEL_SCHEMA {
      return Err(format!("model.json requires OPT schema {MODEL_SCHEMA}").into());
    }
    if self.embedding == 0
      || !(1..=max_id).contains(&self.vocabulary)
      || self.position_offset != 2
      || !(self.decoder.capacity..=max_id - 2).contains(&self.positions)
      || !(1..=4096).contains(&self.block_rows)
      || self.pad == self.bos
      || self.pad == self.eos
      || self.embedding > MAX_FP16_ELEMENTS / self.block_rows.max(self.decoder.hidden)
      || self.decoder.hidden > MAX_FP16_ELEMENTS / (self.positions + self.position_offset)
    {
      return Err("Unsupported OPT input/output configuration".into());
    }
    for token in [self.bos, self.eos, self.pad] {
      self.validate_token(token)?;
    }
    Ok(())
  }

  pub fn validate_token(self, token: u32) -> Result<()> {
    if token as usize >= self.vocabulary {
      return Err(format!("OPT token {token} exceeds vocabulary").into());
    }
    Ok(())
  }

  pub fn io_shapes(self) -> BTreeMap<String, Vec<usize>> {
    let hidden = self.decoder.hidden;
    [
      ("embed_tokens", vec![self.embedding, self.vocabulary]),
      (
        "embed_positions",
        vec![hidden, self.positions + self.position_offset],
      ),
      ("project_in", vec![self.embedding, hidden]),
      ("project_out", vec![hidden, self.embedding]),
    ]
    .into_iter()
    .map(|(name, shape)| (format!("decoder.{name}.weight"), shape))
    .collect()
  }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Variant {
  #[default]
  MergedKv,
  MergedKvFc1Split2,
  CompiledFfnFinish,
  CompiledDecoder,
  CompiledFullgraph,
}

impl Variant {
  pub fn kind(self) -> Option<&'static str> {
    match self {
      Self::CompiledFfnFinish => Some("ffn-finish"),
      Self::CompiledDecoder => Some("decoders"),
      Self::CompiledFullgraph => Some("fullgraph"),
      _ => None,
    }
  }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum KvTransfer {
  #[default]
  DeviceCopy,
  MappedSlot,
}

/// The canonical cache is head-major. A narrow output always supplies slot zero.
pub fn kv_transfer_slots(
  current: bool,
  position: usize,
  capacity: usize,
) -> Result<(usize, usize)> {
  if position >= capacity {
    return Err("OPT cache slot exceeds capacity".into());
  }
  Ok((if current { 0 } else { position }, position))
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum PrefillHead {
  #[default]
  EveryToken,
  LastToken,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Projection {
  #[default]
  Auto,
  Fcl,
  NbgQkv,
  NbgOutput,
  Nbg,
}

impl Projection {
  pub fn compiled_query(self) -> bool {
    matches!(self, Self::Nbg | Self::NbgQkv)
  }

  pub fn compiled_output(self) -> bool {
    matches!(self, Self::Nbg | Self::NbgOutput)
  }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum HistoryMode {
  #[default]
  Reset,
  Reuse,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Readback {
  #[default]
  None,
  Logits,
  Kv,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Transport {
  #[default]
  Sdk,
  Mapped,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct GraphOptions {
  pub pack_id: String,
  pub variant: Variant,
  pub block: usize,
  pub prefill_head: PrefillHead,
  pub projection_backend: Projection,
  pub history_mode: HistoryMode,
  pub kv_transfer: KvTransfer,
  pub readback: Readback,
  pub readback_transport: Transport,
  pub cache_first_layer: usize,
  pub cache_last_layer: usize,
  pub max_new_tokens: usize,
  pub warmups: usize,
  pub repeats: usize,
  pub benchmark: bool,
  pub package: Option<PathBuf>,
}

impl Default for GraphOptions {
  fn default() -> Self {
    Self {
      pack_id: String::new(),
      variant: Variant::default(),
      block: 1,
      prefill_head: PrefillHead::default(),
      projection_backend: Projection::default(),
      history_mode: HistoryMode::default(),
      kv_transfer: KvTransfer::default(),
      readback: Readback::default(),
      readback_transport: Transport::default(),
      cache_first_layer: 0,
      cache_last_layer: 0,
      max_new_tokens: 8,
      warmups: 0,
      repeats: 1,
      benchmark: false,
      package: None,
    }
  }
}

fn valid_relative(path: &Path) -> bool {
  !path.as_os_str().is_empty() && path.components().all(|c| matches!(c, Component::Normal(_)))
}

impl GraphOptions {
  /// The fixed EP probe runs its own warmup, then maps logits and the raw
  /// present K/V outputs together, before any later request can overwrite them.
  pub fn model_check(&self, config: ModelConfig, prompts: &[Vec<u32>]) -> bool {
    config.decoder.capacity == 64
      && config.decoder.layers == 24
      && matches!(prompts, [row] if row.len() == 17)
      && self.variant == Variant::CompiledFullgraph
      && self.kv_transfer == KvTransfer::DeviceCopy
      && self.history_mode == HistoryMode::Reset
      && self.readback == Readback::Logits
      && self.readback_transport == Transport::Mapped
      && self.block == 1
      && self.max_new_tokens == 16
      && !self.benchmark
      && self.warmups == 0
      && self.repeats == 1
  }

  pub fn prompt_chunks(&self, length: usize, position: usize) -> Result<Vec<(usize, usize)>> {
    if self.variant != Variant::CompiledFullgraph || self.block == 1 {
      return crate::session::plan_prefill(length, self.block, position);
    }
    if position != 0 || length == 0 || self.block != 16 {
      return Err("OPT headless prefill requires a fresh nonempty prompt".into());
    }
    // Only the M1 graph has a prediction head, including for exact multiples of M16.
    let prefix = ((length - 1) / self.block) * self.block;
    Ok(
      (0..prefix)
        .step_by(self.block)
        .map(|i| (i, self.block))
        .chain((prefix..length).map(|i| (i, 1)))
        .collect(),
    )
  }

  pub fn open(dir: &Path, model: &ModelConfig) -> Result<Self> {
    let settings = RunSettings::open(dir)?;
    let options: Self = serde_json::from_value(settings.into_value())?;
    if !artifacts::valid_id(&options.pack_id) {
      return Err("OPT requests require a weight pack ID".into());
    }
    options.validate(model)?;
    Ok(options)
  }

  pub fn validate(&self, model: &ModelConfig) -> Result<()> {
    model.validate()?;
    let d = model.decoder;
    let full = self.variant == Variant::CompiledFullgraph;
    let ffn = self.variant == Variant::CompiledFfnFinish;
    let mapped = self.kv_transfer == KvTransfer::MappedSlot;
    if self.variant.kind().is_some() != self.package.is_some()
      || self.package.as_deref().is_some_and(|p| !valid_relative(p))
    {
      return Err("Only compiled OPT variants require a bundle-relative package path".into());
    }
    if !(1..=u32::MAX as usize).contains(&self.max_new_tokens)
      || self.warmups > 5
      || !(1..=20).contains(&self.repeats)
      || (!self.benchmark && (self.warmups != 0 || self.repeats != 1))
      || (self.benchmark
        && (self.readback != Readback::None || self.history_mode != HistoryMode::Reset))
    {
      return Err("Unsupported OPT request limits, history or benchmark options".into());
    }
    if mapped
      && (!full
        || self.history_mode != HistoryMode::Reset
        || !matches!(d.capacity, 64 | 128 | 256 | 512))
    {
      return Err("Mapped-slot OPT KV requires a fixed fullgraph and request reset".into());
    }
    if !matches!(self.block, 1 | 4 | 8 | 16)
      || d.capacity % self.block != 0
      || (self.variant == Variant::CompiledDecoder && self.block != 1)
      || (self.variant == Variant::MergedKvFc1Split2 && d.intermediate % 2 != 0)
      || (!ffn && self.projection_backend != Projection::Auto)
      || (ffn && !matches!(self.block, 1 | 16))
      || (ffn
        && self.block == 16
        && matches!(
          self.projection_backend,
          Projection::NbgQkv | Projection::NbgOutput
        ))
      || (full
        && !((self.block == 1 && self.prefill_head == PrefillHead::EveryToken)
          || (mapped && self.block == 16 && self.prefill_head == PrefillHead::LastToken)))
    {
      return Err("OPT block, head or projection is incompatible with this variant".into());
    }
    let first = self.cache_first_layer;
    let last = self.cache_last_layer;
    if (self.readback == Readback::None && self.readback_transport == Transport::Mapped)
      || (self.readback == Readback::Kv && (first == 0 || first > last || last > d.layers.min(32)))
      || (self.readback != Readback::Kv && (first != 0 || last != 0))
    {
      return Err("OPT readback requires a matching transport and layer range".into());
    }
    Ok(())
  }

  pub fn package_dir(&self, request: &Path) -> Result<Option<PathBuf>> {
    let Some(relative) = &self.package else {
      return Ok(None);
    };
    let request = request.canonicalize()?;
    let base = request
      .parent()
      .ok_or("OPT request must be inside a bundle")?;
    if !valid_relative(relative) {
      return Err("OPT package path escapes its bundle".into());
    }
    let mut dir = base.to_owned();
    for part in relative {
      dir.push(part);
      if !dir.symlink_metadata()?.is_dir() {
        return Err("Expected real directories inside the OPT bundle".into());
      }
    }
    Ok(Some(dir))
  }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ResidentOptions {
  pub pack_id: String,
  #[serde(default = "default_maximum")]
  pub max_new_tokens: u32,
  #[serde(default)]
  pub warmups: usize,
  #[serde(default = "one_repeat")]
  pub repeats: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub seed: Option<u32>,
}

fn default_maximum() -> u32 {
  8
}
fn one_repeat() -> usize {
  1
}

impl ResidentOptions {
  pub fn open(dir: &Path) -> Result<Self> {
    let raw = RunSettings::open(dir)?.into_value();
    if raw.get("seed").is_some_and(|v| v.is_null()) {
      return Err("OPT sampling requires an explicit uint32 seed".into());
    }
    let options: Self = serde_json::from_value(raw)?;
    if !artifacts::valid_id(&options.pack_id)
      || options.warmups > 5
      || !(1..=20).contains(&options.repeats)
    {
      return Err("Invalid resident OPT pack ID, warmups or repetitions".into());
    }
    Ok(options)
  }
}

pub struct GraphRequest {
  pub config: ModelConfig,
  pub options: GraphOptions,
  pub requests: Vec<Vec<u32>>,
  pub expected: Vec<Vec<u32>>,
}

impl GraphRequest {
  pub fn open(dir: &Path) -> Result<Self> {
    let config = ModelConfig::open(dir)?;
    let options = GraphOptions::open(dir, &config)?;
    let read = |name: &str| {
      read_requests(
        &dir.join(name),
        config.vocabulary as u32,
        config.decoder.capacity,
      )
    };
    let requests = read("requests.txt")?;
    let expected = read("expected.txt")?;
    if requests.len() != expected.len() {
      return Err("OPT expected rows must match request count".into());
    }
    for (prompt, row) in requests.iter().zip(&expected) {
      let limit = options
        .max_new_tokens
        .min(config.decoder.capacity - prompt.len() + 1);
      if row.len() > limit
        || row[..row.len() - 1].contains(&config.eos)
        || (row.len() < limit && row.last() != Some(&config.eos))
      {
        return Err("OPT expected rows must stop at EOS or the generation limit".into());
      }
    }
    if options.history_mode == HistoryMode::Reuse {
      // Preflight includes the pending final token. Execution checks the actual predictions.
      for (pair, tokens) in requests.windows(2).zip(&expected) {
        let mut previous = pair[0].clone();
        previous.extend_from_slice(tokens);
        crate::generation::retained_positions(Some(&previous), &pair[1])?;
      }
    }
    Ok(Self {
      config,
      options,
      requests,
      expected,
    })
  }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum KvUpdate {
  Scatter,
  Select,
  NarrowSelect,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
  pub cache_dtype: Option<Dtype>,
  pub kv_update: Option<KvUpdate>,
}

pub type Entry = artifacts::Entry<Metadata>;
pub type Manifest = artifacts::Manifest<Metadata>;

#[path = "manifest.rs"]
mod manifest;
pub use manifest::{expected_ports, source_weights};

#[cfg(test)]
#[path = "../../../../tests/unit/models/opt_plan.rs"]
mod tests;
