/// Check little-endian binary16 data without converting or accepting a partial word.
pub fn finite_fp16(bytes: &[u8]) -> bool {
    bytes.len() % 2 == 0 && bytes.chunks_exact(2).all(|pair| pair[1] & 0x7c != 0x7c)
}

pub(crate) fn to_float(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let fraction = u32::from(bits & 0x03ff);
    let exponent = u32::from((bits >> 10) & 31);
    match exponent {
        0 if fraction == 0 => f32::from_bits(sign),
        0 => {
            let value = fraction as f32 * f32::from_bits((127 - 24) << 23);
            f32::from_bits(sign | value.to_bits())
        }
        31 => f32::from_bits(sign | 0x7f80_0000 | (fraction << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (fraction << 13)),
    }
}

pub(crate) fn from_float(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let magnitude = bits & 0x7fff_ffff;
    let half = if magnitude >= 0x7f80_0000 {
        if magnitude == 0x7f80_0000 {
            0x7c00
        } else {
            0x7c00 | ((magnitude >> 13) & 0x03ff).max(1)
        }
    } else if magnitude >= 0x4780_0000 {
        0x7c00
    } else if magnitude >= 0x3880_0000 {
        // Round the discarded 13 bits to nearest, with ties to even.
        (magnitude - 0x3800_0000 + 0x0fff + ((magnitude >> 13) & 1)) >> 13
    } else if magnitude >= 0x3300_0000 {
        let exponent = magnitude >> 23;
        let shift = 126 - exponent;
        let mantissa = (magnitude & 0x007f_ffff) | 0x0080_0000;
        let halfway = 1 << (shift - 1);
        (mantissa + halfway - 1 + ((mantissa >> shift) & 1)) >> shift
    } else {
        0
    };
    sign | half as u16
}

#[cfg(test)]
mod tests {
    use super::{finite_fp16, from_float, to_float};

    #[test]
    fn rejects_truncated_and_nonfinite_half_words() {
        assert!(finite_fp16(&[0, 0x80, 0xff, 0x7b]));
        assert!(!finite_fp16(&[0]));
        assert!(!finite_fp16(&[0, 0xfc]));
        assert!(!finite_fp16(&[1, 0x7c]));
    }

    #[test]
    fn preserves_every_binary16_bit_pattern() {
        for bits in 0..=u16::MAX {
            assert_eq!(from_float(to_float(bits)), bits);
        }
    }

    #[test]
    fn rounds_halfway_between_binary16_values_to_even() {
        assert_eq!(from_float(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(from_float(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(from_float(f32::from_bits((127 - 25) << 23)), 0);
    }
}
