//! Independent conversion and temporal filtering for Rows8Window.
//! Recurrence and normalization use the same FP32 arithmetic as Rows8.
use super::{sigmoid, to_float, Row, TAPS, WIDTH};
#[cfg(test)]
use specferry_inference::fp16::from_float;

// Only the 16-bit gate input has a finite lookup domain. The other SiLU
// operands after the temporal filter are FP32 and still use the original exp.
pub(super) fn gate_table() -> &'static [f32] {
  static TABLE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
  TABLE.get_or_init(|| {
    (0..=u16::MAX)
      .map(|bits| {
        let g = to_float(bits);
        if g.is_finite() {
          g * sigmoid(g)
        } else {
          f32::NAN
        }
      })
      .collect()
  })
}

#[inline(never)]
pub(super) fn filter4(
  row: &mut Row,
  taps: &mut [f32],
  local: usize,
  weights: &[f32],
  global: usize,
) {
  use std::arch::aarch64::{
    float32x4x4_t, vaddq_f32, vdupq_n_f32, vld1q_f32, vld4q_f32, vmulq_f32, vst1q_f32, vst4q_f32,
  };
  const N: usize = WIDTH * TAPS;
  const { assert!(TAPS == 4 && WIDTH % 4 == 0) };
  let history = &mut taps[local * N..][..N];
  let kernel = &weights[global * N..][..N];
  // SAFETY: Rows8 requires NEON. Four channels occupy 16 adjacent history
  // words. All four products are added in the order used by scalar filter.
  unsafe {
    for i in (0..WIDTH).step_by(4) {
      let p = history.as_mut_ptr().add(i * TAPS);
      let h = vld4q_f32(p);
      let w = vld4q_f32(kernel.as_ptr().add(i * TAPS));
      let value = vld1q_f32(row.as_ptr().add(i));
      vst4q_f32(p, float32x4x4_t(h.1, h.2, h.3, value));
      let x = vaddq_f32(vdupq_n_f32(0.), vmulq_f32(h.1, w.0));
      let x = vaddq_f32(x, vmulq_f32(h.2, w.1));
      let x = vaddq_f32(x, vmulq_f32(h.3, w.2));
      let x = vaddq_f32(x, vmulq_f32(value, w.3));
      vst1q_f32(row.as_mut_ptr().add(i), x);
    }
  }
  for x in row {
    *x *= sigmoid(*x);
  }
}

// Binary16 storage conversion only, with the same FP32 arithmetic as rows8.
// Each worker checks FPCR. The graph adapter rejects non-finite inputs.
pub(super) fn widen(src: &[u16], head: usize, dst: &mut Row) {
  let input = &src[head * WIDTH..][..WIDTH];
  const { assert!(WIDTH % 16 == 0) };
  for i in (0..WIDTH).step_by(16) {
    // SAFETY: 16 readable half words and 16 disjoint writable floats.
    unsafe {
      std::arch::asm!(
        "ldp q0, q2, [{src}]",
        "fcvtl2 v1.4s, v0.8h",
        "fcvtl2 v3.4s, v2.8h",
        "fcvtl v0.4s, v0.4h",
        "fcvtl v2.4s, v2.4h",
        "stp q0, q1, [{dst}]",
        "stp q2, q3, [{dst}, #32]",
        src = in(reg) input.as_ptr().add(i), dst = in(reg) dst.as_mut_ptr().add(i),
        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
        options(nostack)
      );
    }
  }
}

pub(super) fn narrow(src: &Row, dst: &mut [u16]) {
  assert_eq!(dst.len(), WIDTH);
  const { assert!(WIDTH % 16 == 0) };
  for i in (0..WIDTH).step_by(16) {
    // SAFETY: 16 readable floats and 16 disjoint writable half words.
    unsafe {
      std::arch::asm!(
        "ldp q0, q1, [{src}]",
        "ldp q2, q3, [{src}, #32]",
        "fcvtn v0.4h, v0.4s",
        "fcvtn v2.4h, v2.4s",
        "fcvtn2 v0.8h, v1.4s",
        "fcvtn2 v2.8h, v3.4s",
        "stp q0, q2, [{dst}]",
        src = in(reg) src.as_ptr().add(i), dst = in(reg) dst.as_mut_ptr().add(i),
        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
        options(nostack)
      );
    }
  }
}

// A worker's FP environment can differ from the owner's. Do not modify it.
// Reject enabled exception traps, half flush-to-zero, non-default rounding,
// flush-to-zero, default NaN mode and alternative half precision.
pub(super) fn check_fpcr() -> Result<(), String> {
  let control: u64;
  // SAFETY: read-only access to the current thread's FP control register.
  unsafe {
    std::arch::asm!("mrs {}, fpcr", out(reg) control, options(nostack, nomem, preserves_flags));
  }
  if control & ((31 << 8) | (1 << 15) | (1 << 19) | (31 << 22)) != 0 {
    return Err(format!(
      "Rows8Window requires default FP16 conversion, FPCR={control:#x}"
    ));
  }
  Ok(())
}

#[test]
fn conversion_preserves_finite_half_words_and_ties_to_even() {
  if !std::arch::is_aarch64_feature_detected!("neon") {
    return;
  }
  check_fpcr().unwrap();
  let mut values = [0.; WIDTH];
  let mut packed = [0; WIDTH];
  for sign in [0u16, 0x8000] {
    for start in (0..0x7c00).step_by(WIDTH) {
      let words: [u16; WIDTH] = std::array::from_fn(|i| sign | (start + i) as u16);
      widen(&words, 0, &mut values);
      for i in 0..WIDTH {
        assert_eq!(values[i].to_bits(), to_float(words[i]).to_bits());
      }
      narrow(&values, &mut packed);
      assert_eq!(packed, words);
      for delta in [-1i32, 0, 1] {
        for i in 0..WIDTH {
          let lo = (start + i) as u16;
          let hi = if lo == 0x7bff {
            65536.
          } else {
            to_float(lo + 1)
          };
          let mid = (to_float(lo) + hi) * 0.5;
          let magnitude = mid.to_bits().wrapping_add_signed(delta);
          values[i] = f32::from_bits((u32::from(sign) << 16) | magnitude);
        }
        narrow(&values, &mut packed);
        for i in 0..WIDTH {
          assert_eq!(packed[i], from_float(values[i]));
        }
      }
    }
  }
}
