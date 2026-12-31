//! Generation measurements exclude model loading, resets and warmup.
pub fn decode_rate(tokens: usize, first: f64, wall: f64) -> Option<f64> {
  if first < 0. {
    return None;
  }
  output_rate(tokens.saturating_sub(1), wall - first)
}

/// Optimistic planning only. This does not extend any live deadline.
pub fn forecast(cap: usize, rate: f64) -> f64 {
  if cap < 2 || !rate.is_finite() || rate <= 0. {
    return f64::INFINITY;
  }
  (cap - 1) as f64 / rate / 1.25
}

// Intervals exclude TTFT. The wall timer may include work after the last token.
pub fn valid_intervals(tokens: usize, first: f64, wall: f64, times: &[f64]) -> bool {
  times.len() == tokens.saturating_sub(1)
    && times.iter().all(|v| v.is_finite() && *v > 0.)
    && first >= 0.
    && first <= wall
    && wall.is_finite()
    && first + times.iter().sum::<f64>() <= wall + 1e-6
}

pub fn output_rate(tokens: usize, wall: f64) -> Option<f64> {
  (tokens > 0 && wall.is_finite() && wall > 0.)
    .then(|| tokens as f64 / wall)
    .filter(|v| v.is_finite())
}

#[test]
fn generation_intervals_exclude_first() {
  assert!(valid_intervals(3, 1., 1.7, &[0.2, 0.5]));
  assert!(!valid_intervals(3, 1., 1.6, &[0.2, 0.5]));
  assert!(!valid_intervals(2, 1., 2., &[0.]));
  assert_eq!(output_rate(1, 2.), Some(0.5));
  assert_eq!(decode_rate(3, 1., 5.), Some(0.5));
  assert_eq!(decode_rate(1, 1., 2.), None);
  assert_eq!(decode_rate(0, 0., 0.), None);
  for (first, wall) in [(-1., 2.), (1., 1.), (f64::NAN, 1.), (1., f64::INFINITY)] {
    assert_eq!(decode_rate(2, first, wall), None);
  }
}
