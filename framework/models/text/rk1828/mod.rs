//! One-token graph adapters for Qwen3.5-9B and Gemma4 text decoders.
//! The caller owns placement and the supervised graph lifetime.

mod model;
mod rows;
pub use model::{gemma, QwenPipeline, Schedule, TextDecoder};

use crate::fp16::{from_float, to_float};
use crate::graph::{Graph, TensorLayout};
use crate::qwen4_delta::{DeltaM1, DeltaTeam};
use crate::runtime::kv::AttentionCache;
use crate::runtime::Result;
use specferry_inference::text::{
  rk1828::{supported_capacity, TextModel},
  Layer, E4B_PLE_WIDTH as PLE_WIDTH, GEMMA4_12B, GEMMA4_E4B, QWEN35_9B,
};

const LANES: usize = 16;
const QWEN_WIDTH: usize = QWEN35_9B.hidden;
const GEMMA_WIDTH: usize = GEMMA4_E4B.hidden;
const UNIFIED_WIDTH: usize = GEMMA4_12B.hidden;
const GEMMA_LAYERS: usize = GEMMA4_E4B.layers;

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
fn qwen_delta(
  projection: &Graph,
  output: &Graph,
  state: &mut DeltaM1,
  hidden: &[u16],
  team: Option<&DeltaTeam>,
) -> Result<Vec<u16>> {
  if hidden.len() != QWEN_WIDTH {
    return Err("Unexpected Qwen3.5-9B hidden width".into());
  }
  row(projection, "hidden", hidden)?;
  projection.run()?;
  let features = read(
    projection,
    "projection",
    TensorLayout::Undefined,
    &[1, 1, 12352],
  )?;
  let projected: Vec<_> = features.into_iter().map(to_float).collect();
  let mut mixed = vec![0.; QWEN_WIDTH];
  match team {
    Some(team) => team.advance(state, &projected, &mut mixed)?,
    None => state.advance(&projected, &mut mixed)?,
  }
  let mixed: Vec<_> = mixed.into_iter().map(from_float).collect();
  row(output, "mixed", &mixed)?;
  row(output, "hidden", hidden)?;
  output.run()?;
  result(output, QWEN_WIDTH)
}

/// Scaled main embedding and unscaled per-layer table row for the current token.
fn gemma_inputs(graph: &Graph, hidden: &[u16], table: &[u16]) -> Result<Vec<u16>> {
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

/// The extra row lets a shared layer read the final producer update even at capacity.
struct History {
  model: TextModel,
  layer: Layer,
  capacity: usize,
  cache: AttentionCache,
}

impl History {
  fn new(model: TextModel, owner: usize, capacity: usize) -> Result<Self> {
    let layer = model.family().layer(owner)?;
    if layer.heads == 0 || layer.owner != owner || !supported_capacity(capacity) {
      return Err("Unexpected dense history owner or capacity".into());
    }
    Ok(Self {
      model,
      layer,
      capacity,
      cache: AttentionCache::new(capacity + 1, layer.heads, layer.width, LANES)?,
    })
  }

  // The current token is one of the W visible keys. Storage and RoPE positions stay absolute.
  fn window(&self) -> usize {
    if self.layer.kind == "sliding_attention" {
      self.model.family().window().unwrap_or(self.capacity)
    } else {
      self.capacity
    }
  }

  fn reset(&mut self) {
    self.cache.reset();
  }

  fn shared(&self, layer: usize, position: usize) -> Result<bool> {
    let shared = layer != self.layer.owner;
    if position >= self.capacity
      || self.cache.occupied() != position + usize::from(shared)
      || (shared && self.model.family().layer(layer)? != self.layer)
    {
      return Err("Missing, stale or incompatible attention history".into());
    }
    Ok(shared)
  }

  fn ports(&self, shared: bool) -> Result<(&[u16], &[u16], Vec<u16>)> {
    let (keys, values, mask) = self.cache.inputs()?;
    let mut mask = mask[..self.capacity * LANES].to_vec();
    let end = self.cache.occupied() + usize::from(!shared);
    let expired = end.saturating_sub(self.window());
    for slot in mask[..expired * LANES].chunks_exact_mut(LANES) {
      slot[0] = from_float(-10_000.);
    }
    let mut n = keys.len();
    if !shared {
      // The producer graph appends the current token after the fixed-size prefix.
      n -= self.layer.width * LANES;
      mask[(self.capacity - 1) * LANES] = 0;
    }
    Ok((&keys[..n], &values[..n], mask))
  }

  fn step_with_sync(
    &mut self,
    graph: &Graph,
    token: AttentionToken<'_>,
    ranged: bool,
  ) -> Result<Vec<u16>> {
    let shared = self.shared(token.layer, token.position)?;
    let Layer { heads, width, .. } = self.layer;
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
    match (self.model, token.ple) {
      (TextModel::Gemma4, Some(ple)) => row(graph, "ple", ple)?,
      (TextModel::Gemma4, None) | (_, Some(_)) => {
        return Err("Incompatible per-layer input".into())
      }
      (_, None) => (),
    }
    let hidden_width = self.model.family().dimensions().hidden;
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

struct AttentionToken<'a> {
  layer: usize,
  position: usize,
  hidden: &'a [u16],
  cos: &'a [u16],
  sin: &'a [u16],
  ple: Option<&'a [u16]>,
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
      let history = History::new(TextModel::Gemma4Unified, i, 512).unwrap();
      assert_eq!(
        (history.layer.heads, history.layer.width),
        if i % 6 == 5 { (1, 512) } else { (8, 256) }
      );
      assert!(!history.shared(i, 0).unwrap());
    }
    assert!(History::new(TextModel::Gemma4Unified, 48, 512).is_err());
  }

  #[test]
  fn moe_layers_own_their_history() {
    for layer in 0..30 {
      let mut history = History::new(TextModel::Gemma4Moe, layer, 128).unwrap();
      let (heads, width) = if layer % 6 == 5 { (2, 512) } else { (8, 256) };
      assert_eq!((history.layer.heads, history.layer.width), (heads, width));
      let row = vec![1; width * heads];
      history.cache.append_row(&row, &row).unwrap();
      assert!(!history.shared(layer, 1).unwrap());
      assert!(history.shared((layer + 1) % 30, 0).is_err());
      assert_eq!(history.ports(false).unwrap().0.len(), 127 * width * LANES);
    }
  }

  #[test]
  fn decode_expires_only_local_keys_and_resets_before_reuse() {
    for (model, owner, window) in [
      (TextModel::Gemma4, 22, 512),
      (TextModel::Gemma4Unified, 0, 1024),
      (TextModel::Gemma4Moe, 0, 1024),
      (TextModel::Qwen35, 3, 2048),
    ] {
      let mut bank = History::new(model, owner, 2048).unwrap();
      let Layer { heads, width, .. } = bank.layer;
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
        if boundary && model == TextModel::Gemma4 {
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
    for (owner, consumer, wrong) in [(22, 24, 29), (23, 41, 40)] {
      let mut bank = History::new(TextModel::Gemma4, owner, 128).unwrap();
      let width = bank.layer.width;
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
