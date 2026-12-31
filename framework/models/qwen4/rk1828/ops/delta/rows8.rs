//! Prepare eight consecutive rows for a key and its one or two value heads.
//! The state stays in deployment order. Each rank owns its stack scratch.
#[path = "rows8_window.rs"]
mod window;
use super::{
  normalize, sigmoid, square_sum, thread_cpu, update_stripe32, update_tile32, BlockKernel, Layer,
  Shape, Shard, EPSILON, KEYS, LOCAL, SHARDS, TAPS, WIDTH,
};
use specferry_inference::fp16::{from_float, to_float};
use std::time::Duration;

const WINDOW: usize = 8;
type Row = [f32; WIDTH];

pub(super) fn prepare_window() -> Result<(), String> {
  window::check_fpcr()?;
  // Build the shared table when selecting the kernel, before the first request.
  window::gate_table();
  Ok(())
}

fn unpack(src: &[u16], head: usize, dst: &mut Row) {
  let start = head * WIDTH;
  for (x, &bits) in dst.iter_mut().zip(&src[start..start + WIDTH]) {
    *x = to_float(bits);
  }
}

fn filter(row: &mut Row, taps: &mut [f32], local: usize, weights: &[f32], global: usize) {
  const N: usize = WIDTH * TAPS;
  let history = &mut taps[local * N..][..N];
  let kernel = &weights[global * N..][..N];
  for ((x, h), w) in row
    .iter_mut()
    .zip(history.chunks_exact_mut(TAPS))
    .zip(kernel.chunks_exact(TAPS))
  {
    h.copy_within(1.., 0);
    h[TAPS - 1] = *x;
    let sum = h.iter().zip(w).fold(0., |s, (h, w)| s + h * w);
    *x = sum * sigmoid(sum);
  }
}

#[inline]
fn convert(sample: bool, total: &mut Duration, work: impl FnOnce()) -> Result<(), String> {
  let start = sample.then(thread_cpu).transpose()?;
  work();
  if let Some(start) = start {
    *total += thread_cpu()? - start;
  }
  Ok(())
}

/// Keep 32 independent columns live across a window. Read out state t before
/// decaying it for t+1. Only the final token leaves its undecayed update in
/// the plane. Every dot product still visits the 128 rows in ascending order.
#[inline(never)]
fn fused_window(
  plane: &mut [f32],
  query: &[Row],
  key: &[Row],
  value: &[Row],
  beta: &[f32],
  decay: &[f32],
  result: &mut [Row],
) {
  use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vmulq_n_f32, vst1q_f32, vsubq_f32};

  const REGS: usize = 8;
  const LANES: usize = 4;
  const TILE: usize = REGS * LANES;
  const { assert!(WIDTH % TILE == 0) };
  assert_eq!(plane.len(), WIDTH * WIDTH);
  let last = result.len() - 1;
  // SAFETY: set_block_kernel checks NEON. Rows have WIDTH elements, and each
  // vector ends at or before the tile boundary. Mutable slices are disjoint.
  // Keep the original separate FP32 multiplies and adds, including at a join.
  unsafe {
    for base in (0..WIDTH).step_by(TILE) {
      let zero = vdupq_n_f32(0.);
      let mut pred = [zero; REGS];
      for (i, &k) in key[0].iter().enumerate() {
        let row = plane.as_mut_ptr().add(i * WIDTH + base);
        for r in 0..REGS {
          let p = row.add(r * LANES);
          let d = vmulq_n_f32(vld1q_f32(p), decay[0]);
          vst1q_f32(p, d);
          pred[r] = vaddq_f32(pred[r], vmulq_n_f32(d, k));
        }
      }
      for t in 0..=last {
        let mut delta = [zero; REGS];
        for r in 0..REGS {
          let v = vld1q_f32(value[t].as_ptr().add(base + r * LANES));
          delta[r] = vmulq_n_f32(vsubq_f32(v, pred[r]), beta[t]);
        }
        pred.fill(zero);
        let mut out = [zero; REGS];
        let q = &query[t];
        let k = &key[t];
        if t != last {
          let next_key = &key[t + 1];
          let next_decay = decay[t + 1];
          for i in 0..WIDTH {
            let row = plane.as_mut_ptr().add(i * WIDTH + base);
            for r in 0..REGS {
              let p = row.add(r * LANES);
              let state = vaddq_f32(vld1q_f32(p), vmulq_n_f32(delta[r], k[i]));
              out[r] = vaddq_f32(out[r], vmulq_n_f32(state, q[i]));
              let d = vmulq_n_f32(state, next_decay);
              vst1q_f32(p, d);
              pred[r] = vaddq_f32(pred[r], vmulq_n_f32(d, next_key[i]));
            }
          }
        } else {
          for i in 0..WIDTH {
            let row = plane.as_mut_ptr().add(i * WIDTH + base);
            for r in 0..REGS {
              let p = row.add(r * LANES);
              let state = vaddq_f32(vld1q_f32(p), vmulq_n_f32(delta[r], k[i]));
              vst1q_f32(p, state);
              out[r] = vaddq_f32(out[r], vmulq_n_f32(state, q[i]));
            }
          }
        }
        for r in 0..REGS {
          vst1q_f32(result[t].as_mut_ptr().add(base + r * LANES), out[r]);
        }
      }
    }
  }
}

pub(super) fn advance<const TIMED: bool, const GROUP: usize>(
  shard: &mut Shard,
  rank: usize,
  layer: &Layer,
  input: &[u16],
  output: &mut Vec<u16>,
  kernel: BlockKernel,
) -> Result<(Duration, Duration), String> {
  let shape = const { Shape::new(GROUP) };
  let stride = shape.projection;
  let optimized = kernel == BlockKernel::Rows8Window;
  if optimized {
    window::check_fpcr()?;
  }
  let lookup = optimized.then(window::gate_table);
  let unpack = if optimized { window::widen } else { unpack };
  let filter = if optimized { window::filter4 } else { filter };
  let width = shape.value / SHARDS;
  let gates = shape.channels + shape.value;
  let w = &layer.weights;
  let norm = &w[shape.filter + 2 * shape.heads..];
  output.resize(input.len() / stride * width, 0);
  let mut q = [[0.; WIDTH]; WINDOW];
  let mut k = [[0.; WIDTH]; WINDOW];
  let mut v = [[0.; WIDTH]; WINDOW];
  let mut gate = [[0.; WIDTH]; WINDOW];
  let mut beta = [0.; WINDOW];
  let mut a = [0.; WINDOW];
  let mut mixed = [[0.; WIDTH]; WINDOW];
  let mut sampled = Duration::ZERO;
  let mut conversion = Duration::ZERO;
  for local in 0..LOCAL {
    let key = rank * LOCAL + local;
    let chunks = input
      .chunks(WINDOW * stride)
      .zip(output.chunks_mut(WINDOW * width));
    for (index, (src, dst)) in chunks.enumerate() {
      // Sample one key per four windows (1/16 for full M128) and
      // always include the first window, even in a short final block.
      let sample = TIMED && local == rank % LOCAL && index % 4 == 0;
      let start = sample.then(thread_cpu).transpose()?;
      let rows = src.len() / stride;
      convert(sample, &mut conversion, || {
        for (t, row) in src.chunks_exact(stride).enumerate() {
          unpack(row, key, &mut q[t]);
          unpack(row, KEYS + key, &mut k[t]);
        }
      })?;
      for t in 0..rows {
        filter(&mut q[t], &mut shard.taps, local, w, key);
        filter(&mut k[t], &mut shard.taps, LOCAL + local, w, KEYS + key);
        normalize(&mut q[t], 1. / (WIDTH as f32).sqrt());
        normalize(&mut k[t], 1.);
      }
      for h in GROUP * local..GROUP * local + GROUP {
        let head = rank * GROUP * LOCAL + h;
        let rate = -w[shape.filter + shape.heads + head].exp();
        convert(sample, &mut conversion, || {
          for (t, row) in src.chunks_exact(stride).enumerate() {
            unpack(row, 2 * KEYS + head, &mut v[t]);
            if let Some(table) = lookup {
              let z = &row[shape.channels + head * WIDTH..][..WIDTH];
              for (gain, &bits) in gate[t].iter_mut().zip(z) {
                *gain = table[bits as usize];
              }
            } else {
              unpack(&row[shape.channels..], head, &mut gate[t]);
            }
            a[t] = to_float(row[gates + head]);
            beta[t] = to_float(row[gates + shape.heads + head]);
          }
        })?;
        for t in 0..rows {
          filter(
            &mut v[t],
            &mut shard.taps,
            2 * LOCAL + h,
            w,
            2 * KEYS + head,
          );
          let x = a[t] + w[shape.filter + head];
          a[t] = (rate * (x.max(0.) + (-x.abs()).exp().ln_1p())).exp();
          beta[t] = sigmoid(beta[t]);
        }
        // Keep one state plane active across the window before applying
        // normalization and gating. Preserve time order within each head.
        let plane = &mut shard.state[h * WIDTH * WIDTH..][..WIDTH * WIDTH];
        if optimized {
          // Every column has its own recurrence. Hold a stripe through the
          // whole window while retaining both original passes per token.
          for base in (0..WIDTH).step_by(32) {
            for t in 0..rows {
              update_tile32(
                plane,
                base,
                &q[t],
                &k[t],
                &v[t],
                beta[t],
                a[t],
                &mut mixed[t],
              );
            }
          }
        } else if kernel == BlockKernel::Rows8Fused {
          fused_window(plane, &q, &k, &v, &beta, &a, &mut mixed[..rows]);
        } else {
          for t in 0..rows {
            update_stripe32(plane, &q[t], &k[t], &v[t], beta[t], a[t], &mut mixed[t]);
          }
        }
        for t in 0..rows {
          let scale = 1. / (square_sum(&mixed[t]) / WIDTH as f32 + EPSILON).sqrt();
          for j in 0..WIDTH {
            let g = gate[t][j];
            let gain = if optimized { g } else { g * sigmoid(g) };
            mixed[t][j] = mixed[t][j] * scale * norm[j] * gain;
          }
        }
        convert(sample, &mut conversion, || {
          for (t, row) in dst.chunks_exact_mut(width).enumerate() {
            let target = &mut row[h * WIDTH..][..WIDTH];
            if optimized {
              window::narrow(&mixed[t], target);
            } else {
              for (word, &x) in target.iter_mut().zip(&mixed[t]) {
                *word = from_float(x);
              }
            }
          }
        })?;
      }
      if let Some(start) = start {
        sampled += thread_cpu()? - start;
      }
    }
  }
  Ok((sampled, conversion))
}
