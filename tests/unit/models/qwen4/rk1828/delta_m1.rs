//! Independent scalar oracle. Keep tensors in their unsharded deployment order
//! and reduce one state column at a time, without calling the production kernel.
use super::DeltaM1;

const D: usize = 128;
const Q: usize = 16 * D;
const V: usize = 32 * D;
const CHANNELS: usize = 2 * Q + V;
const FILTER: usize = CHANNELS * 4;

pub(super) struct Reference<'a> {
  weights: &'a [f32],
  silu: bool,
  pub(super) taps: Vec<f32>,
  pub(super) state: Vec<f32>,
}

impl<'a> Reference<'a> {
  pub(super) fn new(weights: &'a [f32], silu: bool) -> Self {
    Self {
      weights,
      silu,
      taps: vec![0.; FILTER],
      state: vec![0.; V * D],
    }
  }

  pub(super) fn advance(&mut self, x: &[f32], output: &mut [f32]) {
    let sigmoid = |v: f32| 1. / (1. + (-v).exp());
    let square_sum = |v: &[f32]| v.iter().fold(0., |s, &a| s + a * a);
    let mut filtered = vec![0.; CHANNELS];
    for (c, history) in self.taps.chunks_exact_mut(4).enumerate() {
      history.rotate_left(1);
      history[3] = x[c];
      let a = (0..4).fold(0., |s, t| s + history[t] * self.weights[c * 4 + t]);
      filtered[c] = a * sigmoid(a);
    }
    for (h, row) in filtered[..2 * Q].chunks_exact_mut(D).enumerate() {
      let scale = if h < 16 { 1. / (D as f32).sqrt() } else { 1. };
      let gain = scale / (square_sum(row) + 1e-6).sqrt();
      for v in row {
        *v *= gain;
      }
    }
    for (h, y) in output.chunks_exact_mut(D).enumerate() {
      let a = x[CHANNELS + V + h] + self.weights[FILTER + h];
      let dt = a.max(0.) + (-a.abs()).exp().ln_1p();
      let decay = (-self.weights[FILTER + 32 + h].exp() * dt).exp();
      let beta = sigmoid(x[CHANNELS + V + 32 + h]);
      let q = h / 2 * D;
      for (j, out) in y.iter_mut().enumerate() {
        let mut prediction = 0.;
        for i in 0..D {
          let s = &mut self.state[(h * D + i) * D + j];
          *s *= decay;
          prediction += *s * filtered[Q + q + i];
        }
        let delta = (filtered[2 * Q + h * D + j] - prediction) * beta;
        *out = 0.;
        for i in 0..D {
          let s = &mut self.state[(h * D + i) * D + j];
          *s += filtered[Q + q + i] * delta;
          *out += *s * filtered[q + i];
        }
      }
      let norm = 1. / (square_sum(y) / D as f32 + 1e-6).sqrt();
      for (j, out) in y.iter_mut().enumerate() {
        let gate = x[CHANNELS + h * D + j];
        let gain = sigmoid(gate) * if self.silu { gate } else { 1. };
        *out = *out * norm * self.weights[FILTER + 64 + j] * gain;
      }
    }
  }
}

#[test]
fn grouped_heads_advance_independently_and_reject_partial_output() {
  let mut weights = vec![0.; FILTER + 64 + D];
  weights[FILTER + 64..].fill(1.);
  for taps in weights[..FILTER].chunks_exact_mut(4) {
    taps[3] = 1.;
  }
  let mut x = vec![0.; CHANNELS + V + 64];
  let query = 3 * D + 17;
  x[query] = 2.;
  x[Q + query] = 3.;
  let heads = [(6, 1., -0.5, 0., 0.5), (7, -0.75, 0.25, 0.5, -0.25)];
  let sigmoid = |v: f64| 1. / (1. + (-v).exp());
  let q = 2. * sigmoid(2.);
  let k = 3. * sigmoid(3.);
  let q = q / ((q * q + 1e-6) * D as f64).sqrt();
  let k = k / (k * k + 1e-6).sqrt();
  for silu in [true, false] {
    let mut model = if silu {
      DeltaM1::qwen35_9b(&weights)
    } else {
      DeltaM1::new(&weights)
    }
    .unwrap();
    let mut y = vec![9.; V];
    let (mut taps, mut state) = model.snapshot().unwrap();
    taps[4 * query + 2] = 5.;
    let mut expected = [0.25f64, -0.125];
    for (h, v, gate, dt, beta) in heads {
      let c = h * D + 5;
      x[2 * Q + c] = v;
      x[CHANNELS + c] = gate;
      x[CHANNELS + V + h] = dt;
      x[CHANNELS + V + 32 + h] = beta;
      state[(h * D + 17) * D + 5] = expected[h - 6] as f32;
    }
    model.restore(&taps, &state).unwrap();
    for step in 0..2 {
      model.advance(&x, &mut y).unwrap();
      let (taps, state) = model.snapshot().unwrap();
      assert_eq!(taps[4 * query + 3], 2.);
      assert_eq!(taps[4 * query + 1 - step], 5.);
      assert_eq!(y[0], 0.);
      for (h, v, gate, dt, beta) in heads {
        let decayed = expected[h - 6] * sigmoid(-f64::from(dt));
        let value = f64::from(v) * sigmoid(v.into());
        expected[h - 6] = decayed + k * sigmoid(beta.into()) * (value - k * decayed);
        let actual = state[(h * D + 17) * D + 5];
        assert!((f64::from(actual) - expected[h - 6]).abs() < 1e-6);
        let raw = expected[h - 6] * q;
        let activation = sigmoid(gate.into()) * if silu { gate.into() } else { 1. };
        let result = raw / (raw * raw / D as f64 + 1e-6).sqrt() * activation;
        assert!((f64::from(y[h * D + 5]) - result).abs() < 1e-6);
      }
    }
    let before = model.snapshot().unwrap();
    assert!(model.advance(&x, &mut y[1..]).is_err());
    assert_eq!(before, model.snapshot().unwrap());
  }
}

#[test]
#[ignore = "set SPECFERRY_QWEN4_PROBE to an archived W8A16 layer-0 probe"]
fn archived_projection() -> crate::runtime::Result<()> {
  use crate::runtime::tensor::{read_f32, read_words};
  use std::path::PathBuf;
  let root = PathBuf::from(std::env::var("SPECFERRY_QWEN4_PROBE")?);
  let split = root.join("delta-fp32-host");
  let past = root.join("layer0-state-probe/delta");
  let mut weights = Vec::new();
  for (name, n) in [
    ("conv1d.weight", FILTER),
    ("dt_bias", 32),
    ("A_log", 32),
    ("norm.weight", D),
  ] {
    let words = read_words(&split.join(format!("weights/{name}.bf16")))?;
    assert_eq!(words.len(), n);
    weights.extend(
      words
        .into_iter()
        .map(|word| f32::from_bits(u32::from(word) << 16)),
    );
  }
  let mut model = DeltaM1::new(&weights)?;
  let taps: Vec<_> = read_words(&past.join("past_convolution.f16"))?
    .into_iter()
    .map(crate::fp16::to_float)
    .collect();
  assert!(taps.iter().all(|x| x.is_finite()));
  model.restore(&taps, &read_f32(&past.join("past_recurrent.f32"))?)?;
  let mut out = vec![0.; V];
  model.advance(
    &read_f32(&split.join("w8a16-board/projection.f32"))?,
    &mut out,
  )?;
  let (taps, state) = model.snapshot()?;
  for (name, actual) in [
    ("pre_output_projection", out),
    ("convolution", taps),
    ("recurrent", state),
  ] {
    let expected = read_f32(&split.join(format!("w8a16-host-warm/{name}.f32")))?;
    assert_eq!(actual.len(), expected.len());
    let mut error = 0.;
    let mut norm = 0.;
    for (x, y) in actual.into_iter().zip(expected) {
      error += (f64::from(x) - f64::from(y)).powi(2);
      norm += f64::from(y).powi(2);
    }
    assert!((error / norm).sqrt() < 2e-6, "{name}");
  }
  Ok(())
}
