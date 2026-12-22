#[cfg(any(
  not(feature = "native-delta"),
  all(test, feature = "delta-reference-test")
))]
#[cfg_attr(feature = "delta-reference-test", allow(dead_code))]
mod legacy;
#[cfg(not(feature = "native-delta"))]
pub use legacy::{DeltaM1, DeltaTeam};

#[cfg(feature = "native-delta")]
mod native;
#[cfg(feature = "native-delta")]
pub use native::{DeltaM1, DeltaTeam};

#[cfg(test)]
mod tests {
  #[cfg(feature = "delta-reference-test")]
  use super::legacy::DeltaM1 as Reference;
  #[cfg(not(feature = "delta-reference-test"))]
  use super::DeltaM1 as Reference;
  use super::{DeltaM1, DeltaTeam};

  #[test]
  fn decode_team_preserves_recurrent_state_bits_and_rejects_bad_lengths() {
    assert!(DeltaTeam::for_decode(1).unwrap().is_none());
    assert!(DeltaTeam::for_decode(3).is_err());
    let values = |n: usize| {
      (0..n)
        .map(|i| (i as f32 % 17.0 - 8.0) / 16.0)
        .collect::<Vec<_>>()
    };
    let weights = values(32960);
    let mut input = values(12352);
    let same = |left: &[f32], right: &[f32]| {
      assert_eq!(left.len(), right.len());
      assert!(left
        .iter()
        .zip(right)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    };
    for (count, silu) in [(2, false), (4, false), (4, true)] {
      let team = DeltaTeam::for_decode(count).unwrap().unwrap();
      let mut original = if silu {
        Reference::qwen35_9b(&weights)
      } else {
        Reference::new(&weights)
      }
      .unwrap();
      let mut candidate = if silu {
        DeltaM1::qwen35_9b(&weights)
      } else {
        DeltaM1::new(&weights)
      }
      .unwrap();
      let mut expected = vec![0.0; 4096];
      let mut actual = vec![42.0; 4096];
      assert!(team.advance(&mut candidate, &[], &mut actual).is_err());
      assert!(actual.iter().all(|&v| v == 42.0));
      for _ in 0..3 {
        input.rotate_left(1);
        original.advance(&input, &mut expected).unwrap();
        team.advance(&mut candidate, &input, &mut actual).unwrap();
        same(&expected, &actual);
        let (taps, recurrent) = original.snapshot().unwrap();
        let (other_taps, other_recurrent) = candidate.snapshot().unwrap();
        same(&taps, &other_taps);
        same(&recurrent, &other_recurrent);
      }
    }
  }

  #[test]
  fn snapshot_preserves_state_bits_and_is_independent_of_reset() {
    let mut delta = DeltaM1::new(&vec![0.0; 32960]).unwrap();
    let (mut convolution, mut recurrent) = delta.snapshot().unwrap();
    convolution[8191] = -0.0;
    *recurrent.last_mut().unwrap() = 1.25;
    delta.restore(&convolution, &recurrent).unwrap();
    let (taps, state) = delta.snapshot().unwrap();
    delta.reset();
    assert_eq!(taps[8191].to_bits(), (-0.0f32).to_bits());
    assert_eq!(state, recurrent);
    assert_eq!(delta.snapshot().unwrap().1.last(), Some(&0.0));
  }

  #[test]
  fn rejects_incomplete_buffers_before_touching_state() {
    assert!(DeltaM1::new(&[]).is_err());
    let mut delta = DeltaM1::new(&vec![0.0; 32960]).unwrap();
    let mut output = vec![42.0; 4096];
    assert!(delta.restore(&[], &[]).is_err());
    assert!(delta.advance(&[1.0], &mut output).is_err());
    assert!(output.iter().all(|&value| value == 42.0));
    delta.advance(&vec![0.0; 12352], &mut output).unwrap();
    assert!(output.iter().all(|&value| value == 0.0));
    delta.reset();
  }
}
