//! Plan a single prompt without padding persistent model state.
//! The adapter owns graph shapes, history layouts and causal masking.
use super::Result;

/// The first M1 position can fall in Prefill or on the first Decode step.
#[derive(Clone, Copy)]
pub struct PromptPlan {
  rows: usize,
  first_single: usize,
}

impl PromptPlan {
  pub fn new(length: usize, rows: usize, max_tail: usize, capacity: usize) -> Result<Self> {
    if rows == 0 || length == 0 || (rows > 1 && max_tail >= rows) {
      return Err("Expected nonempty input and a tail shorter than the wide graph".into());
    }
    let remainder = length % rows;
    let first_single = if rows == 1 {
      0
    } else if remainder <= max_tail {
      length - remainder
    } else {
      length
    };
    if length > capacity || first_single.div_ceil(rows) > capacity / rows {
      return Err("Padded prompt exceeds the compiled context".into());
    }
    Ok(Self { rows, first_single })
  }

  /// Some wide graphs reserve extra space for current rows. Switch to M1
  /// at the last complete block boundary that still fits the wide bank.
  pub fn limit_wide_rows(mut self, limit: usize) -> Self {
    self.first_single = self.first_single.min(limit / self.rows * self.rows);
    self
  }

  /// Allow a padded partial block before switching banks, e.g. 64 + 1.
  pub fn reserve_tail(mut self, first_single: usize) -> Self {
    self.first_single = self.first_single.min(first_single);
    self
  }

  /// Keep consecutive valid positions even when the last wide graph pads.
  pub fn chunks(
    self,
    mut position: usize,
    mut tokens: &[u32],
  ) -> impl Iterator<Item = (usize, &[u32], bool)> {
    std::iter::from_fn(move || {
      if tokens.is_empty() {
        return None;
      }
      let wide = position < self.first_single;
      let count = if wide {
        self
          .rows
          .min(tokens.len())
          .min(self.first_single - position)
      } else {
        1
      };
      let (ids, rest) = tokens.split_at(count);
      let chunk = (position, ids, wide);
      position += count;
      tokens = rest;
      Some(chunk)
    })
  }

  pub fn incremental(&self, position: usize, has_wide_graph: bool) -> bool {
    // A layer with no wide graph has kept its M1 inputs current throughout.
    position != 0 && !(has_wide_graph && position == self.first_single)
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::generation::{GenerationPolicy, Mode, Phase};

  #[test]
  fn partial_last_block_can_hand_off_to_a_single_row() {
    let plan = PromptPlan::new(449, 128, 1, 2048)
      .unwrap()
      .reserve_tail(448);
    let pieces: Vec<_> = plan
      .chunks(0, &[1; 449])
      .skip(3)
      .map(|(p, ids, wide)| (p, ids.len(), wide))
      .collect();
    assert_eq!(pieces, [(384, 64, true), (448, 1, false)]);
    assert!(!plan.incremental(448, true));
    assert!(plan.incremental(449, true));
  }

  #[test]
  fn reject_empty_and_ambiguous_plans() {
    assert!(PromptPlan::new(0, 128, 0, 512).is_err());
    assert!(PromptPlan::new(1, 0, 0, 512).is_err());
    assert!(PromptPlan::new(1, 128, 128, 512).is_err());
  }

  #[test]
  fn reserved_rows_switch_banks_once_without_losing_a_partial_block() {
    let plan = PromptPlan::new(1923, 128, 0, 2048)
      .unwrap()
      .limit_wide_rows(1920);
    let ids = [1; 1923];
    let chunks: Vec<_> = plan.chunks(0, &ids).map(|(p, b, _)| (p, b.len())).collect();
    assert_eq!(
      &chunks[14..],
      &[(1792, 128), (1920, 1), (1921, 1), (1922, 1)]
    );
    assert!(!plan.incremental(1920, true));
    assert!(plan.incremental(1921, true));
  }

  #[test]
  fn short_tail_moves_the_only_graph_switch_before_the_first_decode() {
    for (length, max_tail, first_single) in [
      (383, 2, 383),
      (384, 2, 384),
      (385, 0, 385),
      (385, 1, 384),
      (386, 1, 386),
      (386, 2, 384),
      (387, 2, 387),
      (511, 2, 511),
    ] {
      let plan = PromptPlan::new(length, 128, max_tail, 512).unwrap();
      assert_eq!(plan.first_single, first_single);
      let policy = GenerationPolicy::new(32, &[1], 512).unwrap();
      let mut switches = Vec::new();
      let mut consumed = 0;
      let replay = policy
        .run(
          &vec![3; length],
          Mode::Forced(&[7]),
          0,
          |tokens, start, phase| {
            for (position, ids, wide) in plan.chunks(start, tokens) {
              assert_eq!(position, consumed);
              assert_eq!(wide, position < first_single);
              assert_eq!(
                ids.len(),
                if wide {
                  128.min(first_single - position)
                } else {
                  1
                }
              );
              assert_eq!(phase == Phase::Decode, position == length);
              // Layers without a second graph retain their M1 history.
              assert_eq!(plan.incremental(position, false), position != 0);
              if !plan.incremental(position, true) {
                switches.push(position);
              }
              consumed += ids.len();
            }
            Ok(Some(2))
          },
        )
        .unwrap();
      assert_eq!(switches, [0, first_single]);
      assert_eq!(consumed, length + 1);
      assert_eq!(replay.ids, [2, 2]);
    }
  }

  #[test]
  fn tail_padding_and_m1_only_requests_respect_capacity() {
    assert!(PromptPlan::new(97, 48, 0, 128).is_err());
    assert_eq!(PromptPlan::new(97, 48, 1, 128).unwrap().first_single, 96);
    assert!(PromptPlan::new(129, 128, 1, 128).is_err());
    assert_eq!(PromptPlan::new(512, 128, 2, 512).unwrap().first_single, 512);
    for (length, rows) in [(2, 128), (385, 1)] {
      let plan = PromptPlan::new(length, rows, 2, 512).unwrap();
      assert_eq!(plan.first_single, 0);
      assert!(!plan.incremental(0, true));
      assert!(plan.incremental(length, true));
    }
  }
}
