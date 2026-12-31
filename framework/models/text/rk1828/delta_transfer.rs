//! Split only the transfers and host recurrence. The graph owner keeps the
//! original compact M64 descriptors, fixed allocations and residual binding.
use super::QWEN_PROJECTION as FEATURES;
use super::{DeltaM1, DeltaTeam, DeltaTransfer, Graph, Result, TensorLayout, QWEN_WIDTH};

const ROWS: usize = 64;
const HALF: usize = ROWS / 2;

fn finite(words: &[u16], name: &str) -> std::result::Result<(), String> {
  if words.iter().any(|v| v & 0x7c00 == 0x7c00) {
    return Err(format!("Non-finite value in DeltaNet {name}"));
  }
  Ok(())
}

pub(super) fn advance(
  projection: &Graph,
  output: &Graph,
  mode: DeltaTransfer,
  state: &mut DeltaM1,
  team: &DeltaTeam,
  features: &mut [u16],
) -> Result<Vec<u16>> {
  if mode == DeltaTransfer::Whole || features.len() != ROWS * FEATURES {
    return Err("Invalid M64 transfer".into());
  }
  let input = projection.bind_fp16_tensor(
    "projection",
    true,
    TensorLayout::Undefined,
    &[1, ROWS as u32, FEATURES as u32],
  )?;
  let target = output.bind_fp16_tensor(
    "mixed",
    false,
    TensorLayout::Undefined,
    &[1, ROWS as u32, QWEN_WIDTH as u32],
  )?;
  let read = |offset, words: &mut [u16]| {
    input.read_range(offset, words)?;
    finite(words, "projection")
  };
  let write = |offset, words: &[u16]| {
    finite(words, "mixed")?;
    target.write_range(offset, words)
  };
  read(0, &mut features[..HALF * FEATURES])?;
  let mut mixed = vec![0; ROWS * QWEN_WIDTH];
  {
    // One logical state interval. The second read and first write are nested
    // in it and must not be added to its duration.
    let _state = crate::timing::Activity::Delta.start();
    team.advance_halves(
      state,
      features,
      &mut mixed,
      mode == DeltaTransfer::Overlap,
      |tail| read(std::mem::size_of_val(tail), tail),
      |head| write(0, head),
    )?;
  }
  let (head, tail) = mixed.split_at(HALF * QWEN_WIDTH);
  write(std::mem::size_of_val(head), tail)?;
  Ok(mixed)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn only_opted_in_full_m64_uses_two_equal_ranges() {
    for mode in [DeltaTransfer::Serial, DeltaTransfer::Overlap] {
      assert!(mode.split(QWEN_WIDTH, 64, 64));
      for (rows, valid) in [(1, 1), (32, 32), (64, 1), (64, 63), (128, 64), (128, 128)] {
        assert!(!mode.split(QWEN_WIDTH, rows, valid));
      }
      assert!(!mode.split(super::super::SMALL_WIDTH, 64, 64));
    }
    assert!(!DeltaTransfer::default().split(QWEN_WIDTH, 64, 64));
    assert_eq!(HALF * FEATURES * 2, 790528);
    assert_eq!(HALF * QWEN_WIDTH * 2, 262144);
    for word in [0x7c00, 0xfc00, 0x7e00] {
      assert!(finite(&[0, word], "projection").is_err());
      assert!(finite(&[word, 0], "mixed").is_err());
    }
  }
}
