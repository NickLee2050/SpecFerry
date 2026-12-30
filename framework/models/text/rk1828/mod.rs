//! One-token graph adapters for Qwen3.5 and Gemma4 text decoders.
//! The caller owns placement and the supervised graph lifetime.

mod delta_transfer;
mod model;
pub mod profile;
pub mod routing;
pub mod rows;
pub use model::gemma;
pub use model::{prefill, qwen, resident};
pub use model::{QwenPipeline, Schedule, TextDecoder, TextModel};
// Existing users can migrate without changing their deployment command.
pub use model::TextDecoder as DenseModel;

use crate::fp16::{from_float, to_float};
use crate::graph::{Graph, TensorLayout};
use crate::qwen4_delta::{DeltaM1, DeltaTeam};
use crate::runtime::kv::AttentionCache;
use crate::runtime::tensor::write_words;
use crate::runtime::Result;
use std::path::Path;

const LANES: usize = 16;
const QWEN_WIDTH: usize = 4096;
const QWEN_PROJECTION: usize = 12352;
const SMALL_WIDTH: usize = 1024;
const GEMMA_WIDTH: usize = 2560;
const UNIFIED_WIDTH: usize = 3840;
const MOE_WIDTH: usize = 2816;

/// Transfer order for complete Qwen3.5-9B M64 blocks. Partial blocks and
/// other widths always use the ordinary path, including optional tail reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeltaTransfer {
  #[default]
  Whole,
  Serial,
  Overlap,
}

impl DeltaTransfer {
  fn split(self, width: usize, count: usize, valid: usize) -> bool {
    self != Self::Whole && width == QWEN_WIDTH && count == 64 && valid == 64
  }
}

thread_local! {
  // Sum per-owner file I/O on audited calls only. Concurrent owners may overlap.
  static SNAPSHOT_WRITES: std::cell::Cell<std::time::Duration> =
    const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

fn write_audit(path: &Path, words: &[u16]) -> Result<()> {
  let start = std::time::Instant::now();
  write_words(path, words, u16::to_le_bytes)?;
  SNAPSHOT_WRITES.with(|total| total.set(total.get() + start.elapsed()));
  Ok(())
}

const PLE_WIDTH: usize = 256;
const GEMMA_LAYERS: usize = 42;

fn row(graph: &Graph, name: &str, values: &[u16]) -> Result<()> {
  if values.iter().any(|v| v & 0x7c00 == 0x7c00) {
    return Err(format!("Non-finite value in {name}").into());
  }
  graph
    .bind_fp16_tensor(
      name,
      false,
      TensorLayout::Undefined,
      &[1, 1, values.len() as u32],
    )?
    .write(values)?;
  Ok(())
}

fn read(graph: &Graph, name: &str, layout: TensorLayout, shape: &[u32]) -> Result<Vec<u16>> {
  let mut values = vec![0; shape.iter().map(|&x| x as usize).product()];
  graph
    .bind_fp16_tensor(name, true, layout, shape)?
    .read(&mut values)?;
  if values.iter().any(|v| v & 0x7c00 == 0x7c00) {
    return Err(format!("Non-finite output in {name}").into());
  }
  Ok(values)
}

fn result(graph: &Graph, width: usize) -> Result<Vec<u16>> {
  read(
    graph,
    "result",
    TensorLayout::Undefined,
    &[1, 1, width as u32],
  )
}

/// Both graphs must belong to the same layer as the FP32 weights in state.
pub fn qwen_delta(
  projection: &Graph,
  output: &Graph,
  state: &mut DeltaM1,
  hidden: &[u16],
) -> Result<Vec<u16>> {
  qwen_delta_with_team(projection, output, state, hidden, None)
}

fn qwen_delta_with_team(
  projection: &Graph,
  output: &Graph,
  state: &mut DeltaM1,
  hidden: &[u16],
  team: Option<&DeltaTeam>,
) -> Result<Vec<u16>> {
  if !matches!(hidden.len(), QWEN_WIDTH | SMALL_WIDTH) {
    return Err("Unexpected Qwen3.5 hidden width".into());
  }
  qwen_delta_rows(projection, output, state, hidden, (1, 1), team, None)
}

/// Both linear maps accept padded rows. Only valid rows may update the
/// convolution taps and the recurrent state, in their original token order.
fn qwen_delta_rows(
  projection: &Graph,
  output: &Graph,
  state: &mut DeltaM1,
  hidden: &[u16],
  (count, valid): (usize, usize),
  team: Option<&DeltaTeam>,
  audit: Option<(&Path, usize)>,
) -> Result<Vec<u16>> {
  let block = project_delta(
    projection,
    hidden,
    count,
    valid,
    DeltaInput::Separate,
    false,
    DeltaTransfer::Whole,
  )?;
  finish_delta_rows(block, output, state, hidden, team, audit)
}

fn finish_delta_rows(
  block: DeltaBlock<'_>,
  output: &Graph,
  state: &mut DeltaM1,
  hidden: &[u16],
  team: Option<&DeltaTeam>,
  audit: Option<(&Path, usize)>,
) -> Result<Vec<u16>> {
  let valid = block.valid;
  let count = block.features.len() / block.features_per_row;
  let mut block = block;
  let mixed = match block.split {
    None => block.advance(state, team)?,
    Some((projection, mode)) => delta_transfer::advance(
      projection,
      output,
      mode,
      state,
      team.ok_or("Missing shared DeltaNet workers")?,
      &mut block.features,
    )?,
  };
  if let Some((dir, position)) = audit {
    // Capture both sides of the recurrence, excluding padded rows.
    for (label, data) in [("projection", &block.features), ("mixed", &mixed)] {
      write_audit(
        &dir.join(format!("l0-{label}-p{position}.f16")),
        &data[..valid * (data.len() / count)],
      )?;
    }
  }
  if block.split.is_none() {
    rows::write_rows(output, "mixed", count, &mixed)?;
  }
  output_delta(output, hidden, count, valid, block.input, block.trim_rows)
}

/// A shared residual stays in its own output graph's input allocation. A
/// previous result can feed both consumers only while that producer is idle.
#[derive(Clone, Copy)]
enum DeltaInput<'a> {
  Separate,
  Shared(&'a Graph),
  Previous(&'a Graph),
}

struct DeltaBlock<'a> {
  input: DeltaInput<'a>,
  split: Option<(&'a Graph, DeltaTransfer)>,
  features: Vec<u16>,
  features_per_row: usize,
  values_per_row: usize,
  valid: usize,
  trim_rows: bool,
}

fn project_delta<'a>(
  projection: &'a Graph,
  hidden: &[u16],
  count: usize,
  valid: usize,
  input: DeltaInput<'a>,
  trim_rows: bool,
  transfer: DeltaTransfer,
) -> Result<DeltaBlock<'a>> {
  if !matches!(count, 1 | 8 | 16 | 32 | 64 | 128) || !(1..=count).contains(&valid) {
    return Err("Unexpected Qwen3.5 projection rows".into());
  }
  let width = hidden.len() / count;
  let (features_per_row, values_per_row) = match width {
    QWEN_WIDTH => (QWEN_PROJECTION, QWEN_WIDTH),
    SMALL_WIDTH => (8224, 2048),
    _ => return Err("Unexpected Qwen3.5 projection width".into()),
  };
  if hidden.len() != count * width {
    return Err("Incomplete Qwen3.5 projection input".into());
  }
  let shape = &[1, count as u32, width as u32];
  crate::timing::projection_graph(|| -> Result<()> {
    match input {
      DeltaInput::Separate => {
        rows::write_rows(projection, "hidden", count, hidden)?;
        projection.run()?;
      }
      DeltaInput::Shared(output) => {
        if hidden.iter().any(|v| v & 0x7c00 == 0x7c00) {
          return Err("Non-finite shared DeltaNet input".into());
        }
        let src = output.bind_fp16_tensor("hidden", false, TensorLayout::Undefined, shape)?;
        let dst = projection.bind_fp16_tensor("hidden", false, TensorLayout::Undefined, shape)?;
        projection.run_with_shared_tensor(&src, &dst, hidden)?;
      }
      DeltaInput::Previous(source) => {
        let src = source.bind_fp16_tensor("result", true, TensorLayout::Undefined, shape)?;
        let dst = projection.bind_fp16_tensor("hidden", false, TensorLayout::Undefined, shape)?;
        projection.run_with_tensor(&src, &dst)?;
      }
    }
    Ok(())
  })?;
  let split = transfer
    .split(width, count, valid)
    .then_some((projection, transfer));
  let features = if split.is_some() {
    // The owner will read the first half immediately before dispatch and
    // the second half while processing the first. Keep both for auditing.
    vec![0; count * features_per_row]
  } else {
    rows::read_rows(
      projection,
      "projection",
      count,
      features_per_row,
      valid,
      trim_rows,
    )?
  };
  Ok(DeltaBlock {
    input,
    split,
    features,
    features_per_row,
    values_per_row,
    valid,
    trim_rows,
  })
}

impl DeltaBlock<'_> {
  fn advance(&self, state: &mut DeltaM1, team: Option<&DeltaTeam>) -> Result<Vec<u16>> {
    let _conversion_and_state = crate::timing::Activity::Delta.start();
    let Self {
      ref features,
      features_per_row,
      values_per_row,
      valid,
      ..
    } = *self;
    let count = features.len() / features_per_row;
    let mut mixed = vec![0; count * values_per_row];
    if let Some(workers) = team.filter(|t| t.block_prefill && valid > 1) {
      workers.advance_rows(
        state,
        &features[..valid * features_per_row],
        &mut mixed[..valid * values_per_row],
      )?;
      return Ok(mixed);
    }
    let mut projected = vec![0.; features_per_row];
    let mut values = vec![0.; values_per_row];
    for (src, dst) in features
      .chunks_exact(features_per_row)
      .zip(mixed.chunks_exact_mut(values_per_row))
      .take(valid)
    {
      for (x, &y) in projected.iter_mut().zip(src) {
        *x = to_float(y);
      }
      match team {
        Some(team) => team.advance(state, &projected, &mut values)?,
        None => state.advance(&projected, &mut values)?,
      }
      for (x, &y) in dst.iter_mut().zip(&values) {
        *x = from_float(y);
      }
    }
    Ok(mixed)
  }
}

fn output_delta(
  output: &Graph,
  hidden: &[u16],
  count: usize,
  valid: usize,
  input: DeltaInput<'_>,
  trim_rows: bool,
) -> Result<Vec<u16>> {
  let width = hidden.len() / count;
  match input {
    DeltaInput::Separate => {
      rows::write_rows(output, "hidden", count, hidden)?;
      output.run()?;
    }
    DeltaInput::Shared(owner) => {
      if !std::ptr::eq(owner, output) {
        return Err("Shared DeltaNet input changed owners".into());
      }
      output.run()?;
    }
    DeltaInput::Previous(source) => {
      let shape = &[1, count as u32, width as u32];
      let src = source.bind_fp16_tensor("result", true, TensorLayout::Undefined, shape)?;
      let dst = output.bind_fp16_tensor("hidden", false, TensorLayout::Undefined, shape)?;
      output.run_with_tensor(&src, &dst)?;
    }
  }
  let mut result = rows::read_rows(output, "result", count, width, valid, trim_rows)?;
  result[valid * width..].fill(0);
  Ok(result)
}

/// Scaled main embedding and unscaled per-layer table row for the current token.
pub fn gemma_inputs(graph: &Graph, hidden: &[u16], table: &[u16]) -> Result<Vec<u16>> {
  row(graph, "hidden", hidden)?;
  row(graph, "table", table)?;
  graph.run()?;
  read(
    graph,
    "ple",
    TensorLayout::Nchw,
    &[1, 1, GEMMA_LAYERS as u32, PLE_WIDTH as u32],
  )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
  Qwen,
  QwenSmall,
  GemmaLocal,
  GemmaGlobal,
  MoeLocal,
  MoeGlobal,
  UnifiedLocal,
  UnifiedGlobal,
}

impl Attention {
  // The current token is one of the W visible keys. Storage and RoPE
  // positions remain absolute so later readers see the original prefix.
  fn window(self, capacity: usize) -> usize {
    match self {
      Self::GemmaLocal => 512,
      Self::UnifiedLocal | Self::MoeLocal => 1024,
      _ => capacity,
    }
  }

  fn dimensions(self) -> (usize, usize) {
    match self {
      Self::Qwen => (4, 256),
      Self::QwenSmall | Self::GemmaLocal => (2, 256),
      Self::GemmaGlobal | Self::MoeGlobal => (2, 512),
      Self::MoeLocal | Self::UnifiedLocal => (8, 256),
      Self::UnifiedGlobal => (1, 512),
    }
  }

  fn unified(index: usize) -> Result<Self> {
    if index >= 48 {
      return Err("Invalid Gemma4-12B layer".into());
    }
    Ok(if index % 6 == 5 {
      Self::UnifiedGlobal
    } else {
      Self::UnifiedLocal
    })
  }

  fn moe(index: usize) -> Result<Self> {
    if index >= 30 {
      return Err("Invalid Gemma MoE layer".into());
    }
    Ok(if index % 6 == 5 {
      Self::MoeGlobal
    } else {
      Self::MoeLocal
    })
  }

  pub fn gemma(index: usize) -> Result<(Self, usize)> {
    if index >= GEMMA_LAYERS {
      return Err("Invalid Gemma layer".into());
    }
    let (kind, last) = if index % 6 == 5 {
      (Self::GemmaGlobal, 23)
    } else {
      (Self::GemmaLocal, 22)
    };
    Ok((kind, index.min(last)))
  }
}

/// The extra row lets a shared layer read the final producer update even at capacity.
pub struct History {
  kind: Attention,
  owner: usize,
  capacity: usize,
  cache: AttentionCache,
}

impl History {
  pub fn new(kind: Attention, owner: usize, capacity: usize) -> Result<Self> {
    let valid = match kind {
      Attention::Qwen => owner < 32 && owner % 4 == 3,
      Attention::QwenSmall => owner < 24 && owner % 4 == 3,
      Attention::MoeLocal | Attention::MoeGlobal => Attention::moe(owner)? == kind,
      Attention::UnifiedLocal | Attention::UnifiedGlobal => Attention::unified(owner)? == kind,
      _ => Attention::gemma(owner)? == (kind, owner),
    };
    if !valid || !matches!(capacity, 128 | 512 | 1024 | 2048) {
      return Err("Unexpected dense history owner or capacity".into());
    }
    let (heads, width) = kind.dimensions();
    Ok(Self {
      kind,
      owner,
      capacity,
      cache: AttentionCache::new(capacity + 1, heads, width, LANES)?,
    })
  }

  pub fn reset(&mut self) {
    self.cache.reset();
  }

  /// Return committed keys, then values, with no blocked-layout padding.
  pub fn snapshot_kv(&self, expected: usize) -> Result<Vec<u16>> {
    if self.cache.occupied() != expected {
      return Err("KV length differs from committed rows".into());
    }
    let (k, v, _) = self.cache.inputs()?;
    let (heads, width) = self.kind.dimensions();
    let mut kv = Vec::with_capacity(2 * expected * width * heads);
    for words in [k, v] {
      for stripe in words[..expected * width * LANES].chunks_exact(LANES) {
        if stripe[..heads].iter().any(|word| word & 0x7c00 == 0x7c00) {
          return Err("Non-finite Qwen KV state".into());
        }
        kv.extend_from_slice(&stripe[..heads]);
      }
    }
    Ok(kv)
  }

  fn shared(&self, layer: usize, position: usize) -> Result<bool> {
    let shared = layer != self.owner;
    if position >= self.capacity
      || self.cache.occupied() != position + usize::from(shared)
      || (shared
        && (matches!(self.kind, Attention::Qwen | Attention::QwenSmall)
          || Attention::gemma(layer)? != (self.kind, self.owner)))
    {
      return Err("Missing, stale or incompatible attention history".into());
    }
    Ok(shared)
  }

  fn ports(&self, shared: bool) -> Result<(&[u16], &[u16], Vec<u16>)> {
    let (keys, values, mask) = self.cache.inputs()?;
    let mut mask = mask[..self.capacity * LANES].to_vec();
    let end = self.cache.occupied() + usize::from(!shared);
    let expired = end.saturating_sub(self.kind.window(self.capacity));
    for slot in mask[..expired * LANES].chunks_exact_mut(LANES) {
      slot[0] = from_float(-10_000.);
    }
    let mut n = keys.len();
    if !shared {
      // The producer graph appends the current token after the fixed-size prefix.
      n -= self.kind.dimensions().1 * LANES;
      mask[(self.capacity - 1) * LANES] = 0;
    }
    Ok((&keys[..n], &values[..n], mask))
  }

  pub fn step(&mut self, graph: &Graph, token: AttentionToken<'_>) -> Result<Vec<u16>> {
    self.step_with_sync(graph, token, false)
  }

  fn step_with_sync(
    &mut self,
    graph: &Graph,
    token: AttentionToken<'_>,
    ranged: bool,
  ) -> Result<Vec<u16>> {
    let shared = self.shared(token.layer, token.position)?;
    let (heads, width) = self.kind.dimensions();
    let (keys, values, mask) = self.ports(shared)?;
    let slots = self.capacity - usize::from(!shared);
    for (name, data) in [("key", keys), ("value", values)] {
      let input = graph.bind_fp16_tensor(
        name,
        false,
        TensorLayout::Nc1hwc2,
        &[1, 1, slots as u32, width as u32, LANES as u32],
      )?;
      if ranged && token.position > 0 {
        // Producers append the current row inside their graph. A shared consumer
        // reads that row immediately, so it advances one slot ahead of the producer.
        let stripe = width * LANES;
        let offset = (token.position - usize::from(!shared)) * stripe;
        input.write_range(offset * 2, &data[offset..offset + stripe])?;
      } else {
        // Initialize every graph independently, including after a request reset.
        input.write(data)?;
      }
    }
    graph
      .bind_fp16_tensor(
        "mask",
        false,
        TensorLayout::Nc1hwc2,
        &[1, 1, 1, self.capacity as u32, LANES as u32],
      )?
      .write(&mask)?;
    row(graph, "hidden", token.hidden)?;
    row(graph, "cos", token.cos)?;
    row(graph, "sin", token.sin)?;
    let hidden_width = match (self.kind, token.ple) {
      (Attention::Qwen, None) => QWEN_WIDTH,
      (Attention::QwenSmall, None) => SMALL_WIDTH,
      (Attention::MoeLocal | Attention::MoeGlobal, None) => MOE_WIDTH,
      (Attention::UnifiedLocal | Attention::UnifiedGlobal, None) => UNIFIED_WIDTH,
      (Attention::GemmaGlobal | Attention::GemmaLocal, Some(ple)) => {
        row(graph, "ple", ple)?;
        GEMMA_WIDTH
      }
      _ => return Err("Incompatible per-layer input".into()),
    };
    graph.run()?;
    let output = result(graph, hidden_width)?;
    if !shared {
      let shape = [1, heads as u32, 1, width as u32];
      let key = read(graph, "new_key", TensorLayout::Nchw, &shape)?;
      let value = read(graph, "new_value", TensorLayout::Nchw, &shape)?;
      self.cache.append_row(&key, &value)?;
    }
    Ok(output)
  }
}

pub struct AttentionToken<'a> {
  pub layer: usize,
  pub position: usize,
  pub hidden: &'a [u16],
  pub cos: &'a [u16],
  pub sin: &'a [u16],
  pub ple: Option<&'a [u16]>,
}

/// Explicit greedy override. Keep the first token ID on tied logits across ranges.
fn greedy<'a>(model: TextModel, heads: impl AsRef<[&'a Graph]>, hidden: &[u16]) -> Result<u32> {
  let suppressed = model.suppressed_tokens();
  let heads = heads.as_ref();
  let width = model.head_width(hidden.len(), heads.len())?;
  let mut best = (f32::NEG_INFINITY, 0);
  for (part, head) in heads.iter().enumerate() {
    row(head, "hidden", hidden)?;
    head.run()?;
    let values = read(head, "logits", TensorLayout::Undefined, &[1, 1, width])?;
    for (i, value) in values.into_iter().enumerate() {
      let id = part as u32 * width + i as u32;
      // Gemma4-12B excludes these two multimodal tokens in its generation policy.
      if suppressed.contains(&id) {
        continue;
      }
      let score = to_float(value);
      if score > best.0 {
        best = (score, id);
      }
    }
  }
  Ok(best.1)
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn suppression_depends_on_model_policy() {
    assert_eq!(
      TextModel::Gemma4Unified.suppressed_tokens(),
      &[258882, 258883]
    );
    for model in [TextModel::Gemma4, TextModel::Gemma4Moe, TextModel::Qwen35] {
      assert!(model.suppressed_tokens().is_empty());
    }
  }

  #[test]
  fn vocabulary_ranges_cover_the_same_ids() {
    assert!(TextModel::Gemma4.head_width(QWEN_WIDTH, 4).is_err());
    for n in [4, 8] {
      assert_eq!(
        TextModel::Gemma4Unified
          .head_width(UNIFIED_WIDTH, n)
          .unwrap()
          * n as u32,
        262144
      );
    }
    assert!(TextModel::Gemma4.head_width(GEMMA_WIDTH, 8).is_err());
    assert!(TextModel::Gemma4Unified
      .head_width(UNIFIED_WIDTH, 6)
      .is_err());
  }
  #[test]
  fn unified_kv_geometry() {
    for i in [0, 5, 42, 47] {
      let kind = Attention::unified(i).unwrap();
      assert_eq!(
        kind.dimensions(),
        if i % 6 == 5 { (1, 512) } else { (8, 256) }
      );
      let history = History::new(kind, i, 512).unwrap();
      assert!(!history.shared(i, 0).unwrap());
    }
    assert!(Attention::unified(48).is_err());
  }

  #[test]
  fn moe_layers_own_their_history() {
    for layer in 0..30 {
      let kind = Attention::moe(layer).unwrap();
      let (heads, width) = if layer % 6 == 5 { (2, 512) } else { (8, 256) };
      assert_eq!(kind.dimensions(), (heads, width));
      let mut history = History::new(kind, layer, 128).unwrap();
      let row = vec![1; width * heads];
      history.cache.append_row(&row, &row).unwrap();
      assert!(!history.shared(layer, 1).unwrap());
      assert!(history.shared((layer + 1) % 30, 0).is_err());
      assert_eq!(history.ports(false).unwrap().0.len(), 127 * width * LANES);
    }
  }

  #[test]
  fn decode_expires_only_local_keys_and_resets_before_reuse() {
    for (kind, owner, window) in [
      (Attention::GemmaLocal, 22, 512),
      (Attention::UnifiedLocal, 0, 1024),
      (Attention::MoeLocal, 0, 1024),
      (Attention::Qwen, 3, 2048),
    ] {
      let mut bank = History::new(kind, owner, 2048).unwrap();
      let (heads, width) = kind.dimensions();
      let row = vec![1; heads * width];
      for position in 0..2048 {
        let boundary = matches!(position, 511..=513 | 1023..=1025 | 2047);
        if boundary {
          let (_, _, mask) = bank.ports(false).unwrap();
          for slot in 0..2048 {
            let live = slot == 2047 || (slot < position && slot + window > position);
            assert_eq!(mask[slot * LANES] == 0, live);
          }
        }
        bank.cache.append_row(&row, &row).unwrap();
        if boundary && kind == Attention::GemmaLocal {
          let (_, _, mask) = bank.ports(true).unwrap();
          for slot in 0..2048 {
            let live = slot <= position && slot + window > position;
            assert_eq!(mask[slot * LANES] == 0, live);
          }
        }
      }
      assert!(bank.shared(owner, 2048).is_err());
      bank.reset();
      let (_, _, mask) = bank.ports(false).unwrap();
      assert_ne!(mask[0], 0);
      assert_eq!(mask[2047 * LANES], 0);
    }
  }

  #[test]
  fn shared_layers_read_current_and_final_row_without_appending() {
    for (kind, owner, consumer, wrong) in [
      (Attention::GemmaLocal, 22, 24, 29),
      (Attention::GemmaGlobal, 23, 41, 40),
    ] {
      let mut bank = History::new(kind, owner, 128).unwrap();
      let (_, width) = kind.dimensions();
      for position in 0..128 {
        assert!(bank.shared(consumer, position).is_err());
        assert!(!bank.shared(owner, position).unwrap());
        let (past, _, mask) = bank.ports(false).unwrap();
        assert_eq!(past.len(), 127 * width * LANES);
        assert_eq!(mask[127 * LANES], 0);
        let row = vec![position as u16 + 1; 2 * width];
        bank.cache.append_row(&row, &row).unwrap();
        assert!(bank.shared(owner, position).is_err());
        assert!(bank.shared(wrong, position).is_err());
        for _ in 0..2 {
          assert!(bank.shared(consumer, position).unwrap());
          let (keys, _, mask) = bank.ports(true).unwrap();
          assert_eq!(keys[position * width * LANES + 1], row[0]);
          assert_eq!(mask[position * LANES], 0);
          if position < 127 {
            assert_ne!(mask[(position + 1) * LANES], 0);
          }
        }
      }
      assert!(bank.shared(owner, 128).is_err());
      bank.reset();
      assert!(!bank.shared(owner, 0).unwrap());
    }
  }
}
