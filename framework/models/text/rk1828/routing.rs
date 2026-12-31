//! Gemma4 top-eight selection on the host. Keep the residual on the producing card.
use crate::fp16::{from_float, to_float};
use crate::graph::{Graph, TensorLayout::Undefined};
use std::time::{Duration, Instant};

pub fn route(scores: &[u16], scale: &[f32], weights: &mut [u16]) -> Result<(), &'static str> {
  if scores.is_empty()
    || scores.len() != weights.len()
    || scores.len() % 64 != 0
    || scale.len() != 64
  {
    return Err("Invalid router geometry");
  }
  for (p, out) in scores.chunks_exact(64).zip(weights.chunks_exact_mut(64)) {
    if p.iter().any(|&x| !(0.0..=1.0).contains(&to_float(x))) {
      return Err("Invalid probability");
    }
    let mut ids = std::array::from_fn::<_, 64, _>(|i| i);
    ids.select_nth_unstable_by(7, |&a, &b| {
      (p[b] & 0x7fff).cmp(&(p[a] & 0x7fff)).then(a.cmp(&b))
    });
    let top = &ids[..8];
    let sum: f32 = top.iter().map(|&i| to_float(p[i])).sum();
    if sum <= 0.0 {
      return Err("Empty router selection");
    }
    out.fill(0);
    for &i in top {
      out[i] = from_float(to_float(p[i]) / sum * scale[i]);
      if !to_float(out[i]).is_finite() {
        return Err("Invalid scale");
      }
    }
  }
  Ok(())
}

pub struct RoutedLayer<'a> {
  attention: &'a Graph,
  ffn: &'a Graph,
  scale: [f32; 64],
  pub scores: Vec<u16>,
  pub weights: Vec<u16>,
  pub(super) relay_time: Duration,
}

fn supports_rows(rows: usize, attention_shapes: usize, ffn_shapes: usize) -> bool {
  match rows {
    1 | 16 | 128 => true,
    64 => matches!((attention_shapes, ffn_shapes), (2, 2) | (3, 3)),
    _ => false,
  }
}

impl<'a> RoutedLayer<'a> {
  pub fn new(
    attention: &'a Graph,
    ffn: &'a Graph,
    rows: usize,
    scale: [f32; 64],
  ) -> Result<Self, String> {
    if !supports_rows(rows, attention.shape_count(), ffn.shape_count())
      || !attention.core_mask().is_power_of_two()
      || ffn.core_mask() != 255
      || !scale.iter().all(|s| s.is_finite())
    {
      return Err("Unsupported Gemma routing pair".into());
    }
    Ok(Self {
      attention,
      ffn,
      scale,
      scores: vec![0; rows * 64],
      weights: vec![0; rows * 64],
      relay_time: Duration::ZERO,
    })
  }

  /// Caller uploads the packed attention inputs and consumes KV and FFN outputs.
  /// Never silently substitute a host copy for an incompatible residual binding.
  pub fn execute(&mut self) -> Result<[Duration; 5], String> {
    self.execute_with_relay(None)
  }

  pub fn execute_with_relay(&mut self, relay: Option<&mut [u16]>) -> Result<[Duration; 5], String> {
    self.execute_checked(relay, None)
  }

  pub(super) fn execute_checked(
    &mut self,
    relay: Option<&mut [u16]>,
    diagnostic: Option<&mut usize>,
  ) -> Result<[Duration; 5], String> {
    let rows = (self.scores.len() / 64) as u32;
    let hidden = &[rows, super::MOE_WIDTH as u32];
    let residual = self
      .attention
      .bind_fp16_tensor("residual", true, Undefined, hidden)?;
    let input = self
      .ffn
      .bind_fp16_tensor("residual", false, Undefined, hidden)?;
    let prob = self
      .attention
      .bind_fp16_tensor("scores", true, Undefined, &[rows, 64])?;
    let scales = self
      .ffn
      .bind_fp16_tensor("scales", false, Undefined, &[rows, 64])?;
    let start = Instant::now();
    self.attention.run()?;
    let a = Instant::now();
    prob.read(&mut self.scores)?;
    let b = Instant::now();
    if let Some(counter) = diagnostic {
      for row in self.scores.chunks_exact_mut(64) {
        let sum = row.iter().map(|&x| to_float(x)).sum::<f32>();
        if !sum.is_finite() || sum <= 0.0 || row.iter().any(|&x| to_float(x) < 0.0) {
          return Err("Invalid diagnostic router mass".into());
        }
        if (sum - 1.0).abs() > 0.01 || row.iter().any(|&x| to_float(x) > 1.0) {
          *counter += 1;
          // A common positive scale cancels in the top-eight normalization.
          if row.iter().any(|&x| to_float(x) > 1.0) {
            for x in row {
              *x = from_float(to_float(*x) / sum);
            }
          }
        }
      }
    }
    route(&self.scores, &self.scale, &mut self.weights)?;
    let c = Instant::now();
    scales.write(&self.weights)?;
    let d = Instant::now();
    self.relay_time = Duration::ZERO;
    if let Some(buffer) = relay {
      residual.read(buffer)?;
      input.write(buffer)?;
      self.relay_time = d.elapsed();
      self.ffn.run()?;
    } else {
      self.ffn.run_with_tensor(&residual, &input)?;
    }
    Ok([a - start, b - a, c - b, d - c, d.elapsed()])
  }
}

/// Convert compact [row, K/V, head, column] updates to RKNN3 NC1HWC2 history.
pub fn pack_updates(dst: &mut [u16], kv: &[u16], heads: usize, dim: usize) {
  let channels = 2 * heads;
  assert!(channels <= 16 && dim > 0 && heads > 0);
  assert_eq!(kv.len() % (dim * channels), 0);
  assert_eq!(dst.len(), kv.len() / channels * 16);
  for (row, source) in dst
    .chunks_exact_mut(dim * 16)
    .zip(kv.chunks_exact(dim * channels))
  {
    for (col, lanes) in row.chunks_exact_mut(16).enumerate() {
      for channel in 0..channels {
        lanes[channel] = source[channel * dim + col];
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn m64_requires_matching_shape_sets() {
    for n in 1..=4 {
      for m in 1..=4 {
        assert_eq!(supports_rows(64, n, m), n == m && matches!(n, 2 | 3));
      }
    }
    assert!(supports_rows(1, 1, 3));
    assert!(!supports_rows(32, 3, 3));
  }

  #[test]
  fn select_per_row_then_scale() {
    let mut scores = [from_float(0.0); 128];
    scores[0..8].fill(from_float(0.125));
    scores[64 + 56..].fill(from_float(0.125));
    let mut out = [0xffff; 128];
    let mut scale = [1.; 64];
    scale[63] = 2.;
    route(&scores, &scale, &mut out).unwrap();
    assert_eq!(out[..127], scores[..127]);
    assert_eq!(to_float(out[127]), 0.25);
    scores[0] = 0x7e00;
    assert!(route(&scores, &scale, &mut out).is_err());
    assert!(route(&[0; 64], &scale, &mut out[..64]).is_err());
  }
}
