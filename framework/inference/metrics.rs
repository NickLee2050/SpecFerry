//! Generation measurements exclude model loading, resets and warmup.
pub fn decode_rate(tokens: usize, first: f64, wall: f64) -> Option<f64> {
  (tokens > 1 && first >= 0. && wall.is_finite() && wall > first)
    .then(|| (tokens - 1) as f64 / (wall - first))
    .filter(|rate| rate.is_finite())
}

/// Optimistic planning only. This does not extend any live deadline.
pub fn forecast(cap: usize, rate: f64) -> f64 {
  if cap < 2 || !rate.is_finite() || rate <= 0. {
    return f64::INFINITY;
  }
  (cap - 1) as f64 / rate / 1.25
}
