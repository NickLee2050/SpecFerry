mod native;
pub use native::{BlockKernel, DeltaM1, DeltaTeam};
pub(crate) use native::{BlockPermits, DeltaTimes, DispatchPool};

#[cfg(test)]
#[path = "../../../../../tests/unit/models/qwen4/rk1828/delta_m1.rs"]
mod reference;

#[cfg(test)]
mod tests {
  use super::reference::Reference;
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
    for (count, silu) in [(2, false), (4, false), (4, true)] {
      let team = DeltaTeam::for_decode(count).unwrap().unwrap();
      let mut original = Reference::new(&weights, silu);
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
      for step in 1..=3 {
        input.rotate_left(1);
        original.advance(&input, &mut expected);
        team.advance(&mut candidate, &input, &mut actual).unwrap();
        let (other_taps, other_recurrent) = candidate.snapshot().unwrap();
        for (kind, left, right) in [
          ("convolution", &original.taps, &other_taps),
          ("recurrent", &original.state, &other_recurrent),
          ("output", &expected, &actual),
        ] {
          assert_eq!(left.len(), right.len());
          if let Some((i, (a, b))) = left
            .iter()
            .zip(right)
            .enumerate()
            .find(|(_, (a, b))| a.to_bits() != b.to_bits())
          {
            panic!(
              "threads={count} silu={silu} step={step} {kind}[{i}]: {a:?} vs {b:?} \
               ({:08x} vs {:08x})",
              a.to_bits(),
              b.to_bits()
            );
          }
        }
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
