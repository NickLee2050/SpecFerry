//! Post-norm OPT with either resident operator graphs or a partitioned execution plan.
mod execution;
mod graph;
mod layer;
mod partitioned;
mod prefill;
mod report;
mod resident;

pub use execution::{execute, execute_partitioned};
pub use layer::{hidden_spec, validate_model_weights, validate_weights};
pub use resident::{DecoderSlice, InputEmbedding, Model, OutputProjection};
pub use specferry_inference::opt_plan::*;

use crate::api::*;
use specferry_inference::sdk_timing::SdkScope;

fn run(graph: &GraphBuilder, role: &str) -> Result<()> {
  let _scope = SdkScope::new("role", role);
  if !graph.graph.is_verified() {
    return Err(format!("OPT graph {role} lost verification").into());
  }
  graph.graph.run()
}

fn control_bytes(tokens: &[u32], position: usize) -> Vec<u8> {
  tokens
    .iter()
    .copied()
    .chain((position..position + tokens.len()).map(|i| i as u32))
    .chain([(position / tokens.len()) as u32])
    .flat_map(u32::to_le_bytes)
    .collect()
}

fn attention_mask(capacity: usize, position: usize, block: usize) -> Vec<u8> {
  let mut mask = vec![0; block * capacity * 4];
  for (row, bytes) in mask.chunks_exact_mut(capacity * 4).enumerate() {
    for slot in bytes[4 * (position + row + 1)..].chunks_exact_mut(4) {
      slot.copy_from_slice(&(-1e9f32).to_le_bytes());
    }
  }
  mask
}

fn kv_indices(heads: usize, position: usize) -> Vec<u8> {
  (0..heads)
    .flat_map(|head| [head as u32, position as u32])
    .flat_map(u32::to_le_bytes)
    .collect()
}

#[cfg(test)]
#[path = "../../../../tests/unit/models/opt_np101.rs"]
mod tests;
