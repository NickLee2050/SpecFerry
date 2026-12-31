//! Shorter attention inputs share the same logical cache and rotary positions.
//! Only the physical mask and history port change. Linear attention is unaffected.

use super::{Graph, Result};
use crate::graph::TensorLayout;
use specferry_inference::text::qwen_delta_layer;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Default)]
pub struct HistoryShapes(BTreeMap<usize, BTreeSet<(usize, usize)>>);

impl HistoryShapes {
  pub fn parse(table: &str, logical: usize, layers: usize) -> Result<Self> {
    let mut result = Self::default();
    if logical != 2048 || layers == 0 || layers % 4 != 0 {
      return Err("Short attention inputs require a C2048 Qwen layer group".into());
    }
    for row in table.lines() {
      let mut fields = row.split('\t');
      let mut read = || -> Result<usize> {
        Ok(
          fields
            .next()
            .ok_or("Missing attention shape field")?
            .parse()?,
        )
      };
      let (layer, rows, capacity) = (read()?, read()?, read()?);
      if fields.next().is_some()
        || layer >= layers
        || qwen_delta_layer(layer)
        || !matches!(rows, 32 | 64 | 128)
        || !matches!(capacity, 512 | 1024)
        || capacity >= logical
        || !result.0.entry(layer).or_default().insert((rows, capacity))
      {
        return Err("Invalid or duplicate extra attention shape".into());
      }
    }
    if result.0.len() != layers / 4 {
      return Err("Missing attention shapes in the extra history table".into());
    }
    Ok(result)
  }

  pub fn present(&self) -> bool {
    !self.0.is_empty()
  }

  pub fn layers(&self) -> impl Iterator<Item = (usize, &BTreeSet<(usize, usize)>)> {
    self.0.iter().map(|(&layer, shapes)| (layer, shapes))
  }

  pub(super) fn check(&self, layer: usize, graph: &Graph, fixed_columns: usize) -> Result<()> {
    let shapes = self.0.get(&layer).ok_or("Missing history shape")?;
    for &(rows, capacity) in shapes {
      graph.find_shape(
        "bundle",
        false,
        TensorLayout::Undefined,
        &[1, rows as u32, (fixed_columns + capacity) as u32],
      )?;
    }
    Ok(())
  }

  pub(super) fn choose(&self, layer: usize, rows: usize, position: usize, logical: usize) -> usize {
    // The graph reserves two blocks for the repeated current KV.
    // The final partial chunk still consumes its complete physical width.
    self
      .0
      .get(&layer)
      .and_then(|shapes| {
        shapes
          .range((rows, position + 2 * rows)..=(rows, usize::MAX))
          .next()
          .map(|&(_, capacity)| capacity)
      })
      .unwrap_or(logical)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn capacity_depends_on_both_position_and_invocation_width() {
    let shapes = HistoryShapes::parse("3\t64\t512\n3\t64\t1024\n7\t128\t512", 2048, 8).unwrap();
    assert_eq!(shapes.choose(3, 64, 384, 2048), 512);
    assert_eq!(shapes.choose(3, 64, 448, 2048), 1024);
    assert_eq!(shapes.choose(3, 64, 960, 2048), 2048);
    assert_eq!(shapes.choose(7, 128, 256, 2048), 512);
    assert_eq!(shapes.choose(3, 128, 0, 2048), 2048);
    assert_eq!(shapes.choose(7, 64, 0, 2048), 2048);
    assert_eq!(shapes.choose(7, 1, 0, 2048), 2048);
  }

  #[test]
  fn sidecar_has_one_valid_set_per_attention_layer() {
    for bad in [
      "",
      "3\t1\t512",
      "1\t64\t512",
      "3\t32\t256",
      "3\t64\t2048",
      "3\t64\t512\t0",
      "3\t64\t512\n3\t64\t512",
      "7\t64\t512",
    ] {
      assert!(HistoryShapes::parse(bad, 2048, 4).is_err());
    }
    assert!(HistoryShapes::parse("3\t64\t512", 2048, 8).is_err());
    assert!(HistoryShapes::parse("3\t64\t512", 512, 4).is_err());
  }
}
