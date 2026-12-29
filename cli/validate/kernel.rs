//! Dispatch once per analysis. Vectorize conversion and multiplication only.
//! Accumulating across SIMD lanes would change the order of floating-point additions.
use super::{Dtype, Result};
use clap::ValueEnum;
use serde::Serialize;

pub(super) const TILE: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kernel {
  Auto,
  Scalar,
  Avx2,
  Avx512,
  Neon,
}

#[derive(Clone, Copy)]
pub(super) struct Decoder(Kernel);

impl Kernel {
  pub(super) fn select(self) -> Result<Decoder> {
    let available = |k| match k {
      Self::Scalar => true,
      #[cfg(target_arch = "x86_64")]
      Self::Avx2 => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c"),
      #[cfg(all(target_arch = "x86_64", specferry_avx512))]
      Self::Avx512 => {
        is_x86_feature_detected!("avx512f")
          && is_x86_feature_detected!("avx2")
          && is_x86_feature_detected!("f16c")
      }
      #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
      Self::Neon => std::arch::is_aarch64_feature_detected!("neon"),
      _ => false,
    };
    if self == Self::Auto {
      for kernel in [Self::Avx512, Self::Avx2, Self::Neon, Self::Scalar] {
        if available(kernel) {
          return Ok(Decoder(kernel));
        }
      }
    } else if available(self) {
      return Ok(Decoder(self));
    }
    Err(format!("Comparison kernel {self:?} unavailable on this CPU or build").into())
  }
}

impl Decoder {
  pub(super) fn kernel(self) -> Kernel {
    self.0
  }

  pub(super) fn decode(self, dtype: Dtype, bytes: &[u8], out: &mut [f64]) {
    self.convert::<false>(dtype, bytes, out);
  }

  pub(super) fn norm(self, dtype: Dtype, bytes: &[u8], mut sum: f64) -> f64 {
    let width = dtype.width();
    let mut products = [0.; TILE];
    for chunk in bytes.chunks(TILE * width) {
      let values = &mut products[..chunk.len() / width];
      self.convert::<true>(dtype, chunk, values);
      for &value in values.iter() {
        sum += value;
      }
    }
    sum
  }

  #[inline]
  fn convert<const SQUARE: bool>(self, dtype: Dtype, bytes: &[u8], out: &mut [f64]) {
    let width = dtype.width();
    // The tail is scalar. Validate slice lengths before any unaligned vector access.
    assert_eq!(bytes.len() / width, out.len());
    let count = match dtype {
      // SAFETY: Decoder is private and created only after checking all required ISA features.
      Dtype::F16 | Dtype::Bf16 | Dtype::F32 => match self.0 {
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { x86::avx2::<SQUARE>(dtype, bytes, out) },
        #[cfg(all(target_arch = "x86_64", specferry_avx512))]
        Kernel::Avx512 => unsafe { x86::avx512::<SQUARE>(dtype, bytes, out) },
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Kernel::Neon => unsafe { arm::neon::<SQUARE>(dtype, bytes, out) },
        _ => 0,
      },
      _ => 0,
    };
    for (slot, raw) in out[count..]
      .iter_mut()
      .zip(bytes[count * width..].chunks_exact(width))
    {
      let value = dtype.decode(raw);
      *slot = if SQUARE { value * value } else { value };
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn vector_conversion_matches_scalar_including_subnormals_and_unaligned_tails() {
    let words: Vec<_> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    let singles: Vec<_> = [
      0, 0x80000000, 1, 0x80000001, 0x7f7fffff, 0x7f800000, 0x7fc00000, 0xff800000, 0x80000000,
      0x3f800000, 0xbf800000,
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect();
    for k in [Kernel::Auto, Kernel::Avx2, Kernel::Avx512, Kernel::Neon] {
      let Ok(decoder) = k.select() else { continue };
      for (dtype, bytes) in [
        (Dtype::F16, &words),
        (Dtype::Bf16, &words),
        (Dtype::F32, &singles),
      ] {
        let mut unaligned = vec![0x55];
        unaligned.extend_from_slice(bytes);
        for part in unaligned[1..].chunks(127 * dtype.width()) {
          let mut values = [0.; TILE];
          decoder.decode(dtype, part, &mut values[..part.len() / dtype.width()]);
          for (bits, value) in part.chunks_exact(dtype.width()).zip(values) {
            let reference = dtype.decode(bits);
            assert!(
              (reference.is_nan() && value.is_nan()) || reference.to_bits() == value.to_bits(),
              "{k:?} {dtype:?} {bits:?}"
            );
          }
        }
      }
    }
  }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
  use super::Dtype;
  use std::arch::x86_64::*;

  // Decode exactly eight words. Both x86 kernels use the same F16C conversion.
  #[target_feature(enable = "avx2,f16c")]
  unsafe fn load(dtype: Dtype, ptr: *const u8) -> __m256 {
    match dtype {
      Dtype::F32 => _mm256_loadu_ps(ptr.cast()),
      Dtype::F16 => _mm256_cvtph_ps(_mm_loadu_si128(ptr.cast())),
      Dtype::Bf16 => {
        let bits = _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr.cast()));
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(bits))
      }
      _ => unreachable!(),
    }
  }

  #[target_feature(enable = "avx2,f16c")]
  pub(super) unsafe fn avx2<const SQUARE: bool>(
    dtype: Dtype,
    bytes: &[u8],
    out: &mut [f64],
  ) -> usize {
    let count = out.len() / 8 * 8;
    for i in (0..count).step_by(8) {
      let words = load(dtype, bytes.as_ptr().add(i * dtype.width()));
      let low = _mm256_cvtps_pd(_mm256_castps256_ps128(words));
      let high = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(words));
      let dst = out.as_mut_ptr().add(i);
      _mm256_storeu_pd(dst, if SQUARE { _mm256_mul_pd(low, low) } else { low });
      _mm256_storeu_pd(
        dst.add(4),
        if SQUARE {
          _mm256_mul_pd(high, high)
        } else {
          high
        },
      );
    }
    count
  }

  #[cfg(specferry_avx512)]
  #[target_feature(enable = "avx512f,avx2,f16c")]
  pub(super) unsafe fn avx512<const SQUARE: bool>(
    dtype: Dtype,
    bytes: &[u8],
    out: &mut [f64],
  ) -> usize {
    let count = out.len() / 8 * 8;
    for i in (0..count).step_by(8) {
      let words = load(dtype, bytes.as_ptr().add(i * dtype.width()));
      let values = _mm512_cvtps_pd(words);
      let result = if SQUARE {
        _mm512_mul_pd(values, values)
      } else {
        values
      };
      _mm512_storeu_pd(out.as_mut_ptr().add(i), result);
    }
    count
  }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod arm {
  use super::Dtype;
  use std::arch::aarch64::*;

  // Use integer exponent expansion so baseline NEON needs no optional FP16 arithmetic.
  #[target_feature(enable = "neon")]
  unsafe fn half(bits: uint32x4_t) -> float32x4_t {
    let sign = vshlq_n_u32::<16>(vandq_u32(bits, vdupq_n_u32(0x8000)));
    let mag = vandq_u32(bits, vdupq_n_u32(0x7fff));
    let bias = vbslq_u32(
      vcgeq_u32(mag, vdupq_n_u32(0x7c00)),
      vdupq_n_u32(0x70000000), // NaN or infinity
      vdupq_n_u32(0x38000000),
    );
    let normal = vaddq_u32(vshlq_n_u32::<13>(mag), bias);
    let tiny = vmulq_n_f32(vcvtq_f32_u32(mag), f32::from_bits(103 << 23));
    let value = vbslq_u32(
      vcltq_u32(mag, vdupq_n_u32(0x400)),
      vreinterpretq_u32_f32(tiny),
      normal,
    );
    vreinterpretq_f32_u32(vorrq_u32(value, sign))
  }

  #[target_feature(enable = "neon")]
  pub(super) unsafe fn neon<const SQUARE: bool>(
    dtype: Dtype,
    bytes: &[u8],
    out: &mut [f64],
  ) -> usize {
    let count = out.len() / 4 * 4;
    for i in (0..count).step_by(4) {
      let ptr = bytes.as_ptr().add(i * dtype.width());
      let words = match dtype {
        Dtype::F32 => vld1q_f32(ptr.cast()),
        Dtype::F16 => half(vmovl_u16(vld1_u16(ptr.cast()))),
        Dtype::Bf16 => vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vld1_u16(ptr.cast())))),
        _ => unreachable!(),
      };
      let low = vcvt_f64_f32(vget_low_f32(words));
      let high = vcvt_f64_f32(vget_high_f32(words));
      let dst = out.as_mut_ptr().add(i);
      vst1q_f64(dst, if SQUARE { vmulq_f64(low, low) } else { low });
      vst1q_f64(
        dst.add(2),
        if SQUARE { vmulq_f64(high, high) } else { high },
      );
    }
    count
  }
}
