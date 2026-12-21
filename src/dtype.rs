use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32,
    KESTREL_DTYPE_UINT8, KESTREL_DTYPE_UINT32, KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED,
    KestrelStatus,
};

use crate::view::ViewRef;

const F16_SIGN_MASK: u32 = 0x8000;
const F16_EXP_MASK: u16 = 0x7C00;
const F16_MANT_MASK: u32 = 0x03FF;
const F16_IMPLICIT_BIT: u16 = 0x0400;
const F16_QUIET_BIT: u16 = 0x0200;
const F32_IMPLICIT_BIT: u32 = 0x0080_0000;
const F32_MANT_MASK: u32 = 0x007F_FFFF;
const F32_EXP_INF: u32 = 0xFF;
const F32_TO_F16_SHIFT: u32 = 13;
const F32_TO_F16_SUBNORMAL_LIMIT: i32 = -25;

const BF16_QUIET_BIT: u16 = 0x0040;
const BF16_ROUND_BIAS: u32 = 0x7FFF;

pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & F16_SIGN_MASK) << 16;
    let exp = ((bits as u32) >> 10) & 0x1F;
    let mant = (bits as u32) & F16_MANT_MASK;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut normalized = mant;
        let mut unbiased = -14i32;
        while normalized & u32::from(F16_IMPLICIT_BIT) == 0 {
            normalized <<= 1;
            unbiased -= 1;
        }
        let f32_exp = (unbiased + 127) as u32;
        let f32_mant = (normalized & F16_MANT_MASK) << F32_TO_F16_SHIFT;
        return f32::from_bits(sign | (f32_exp << 23) | f32_mant);
    }
    if exp == 31 {
        return f32::from_bits(sign | (F32_EXP_INF << 23) | (mant << F32_TO_F16_SHIFT));
    }
    let f32_exp = exp + (127 - 15);
    f32::from_bits(sign | (f32_exp << 23) | (mant << F32_TO_F16_SHIFT))
}

fn round_shift(value: u32, shift: u32) -> (u16, bool) {
    let remainder_mask = (1u32 << shift) - 1;
    let truncated = value >> shift;
    let remainder = value & remainder_mask;
    let half = 1u32 << (shift - 1);
    let round_up = remainder > half || (remainder == half && (truncated & 1) == 1);
    let rounded = if round_up { truncated + 1 } else { truncated };
    (
        (rounded & F16_MANT_MASK) as u16,
        rounded >= u32::from(F16_IMPLICIT_BIT),
    )
}

pub(crate) fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & F16_SIGN_MASK) as u16;
    let exp = ((bits >> 23) & 0xFF) as u16;
    let mant = bits & F32_MANT_MASK;
    if u32::from(exp) == F32_EXP_INF {
        if mant == 0 {
            return sign | F16_EXP_MASK;
        }
        let payload = ((mant >> F32_TO_F16_SHIFT) as u16) | F16_QUIET_BIT;
        return sign | F16_EXP_MASK | payload;
    }
    let unbiased = i32::from(exp) - 127;
    if unbiased > 15 {
        return sign | F16_EXP_MASK;
    }
    if unbiased >= -14 {
        let half_exp = exp - (127 - 15);
        let (mantissa, carry) = round_shift(mant, F32_TO_F16_SHIFT);
        if carry {
            let next_exp = half_exp + 1;
            if next_exp >= 31 {
                return sign | F16_EXP_MASK;
            }
            return sign | (next_exp << 10);
        }
        return sign | (half_exp << 10) | mantissa;
    }
    if unbiased < F32_TO_F16_SUBNORMAL_LIMIT {
        return sign;
    }
    let full_mant = mant | F32_IMPLICIT_BIT;
    let shift = (-unbiased - 1) as u32;
    let (mantissa, carry) = round_shift(full_mant, shift);
    if carry {
        return sign | F16_IMPLICIT_BIT;
    }
    sign | mantissa
}

pub(crate) fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub(crate) fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & F32_MANT_MASK;
    if exp == F32_EXP_INF {
        let high = (bits >> 16) as u16;
        if mant == 0 {
            return high;
        }
        return high | BF16_QUIET_BIT;
    }
    let rounding_bias = BF16_ROUND_BIAS + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

pub(crate) fn is_float_dtype(dtype: u32) -> bool {
    matches!(
        dtype,
        KESTREL_DTYPE_F32 | KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16
    )
}

pub(crate) fn require_float_dtype(view: &ViewRef) -> Result<(), KestrelStatus> {
    if is_float_dtype(view.dtype()) {
        Ok(())
    } else {
        Err(KESTREL_ERR_UNSUPPORTED)
    }
}

pub(crate) fn require_dtype(view: &ViewRef, dtype: u32) -> Result<(), KestrelStatus> {
    if view.dtype() == dtype {
        Ok(())
    } else {
        Err(KESTREL_ERR_INVALID_ARG)
    }
}

pub(crate) fn dtype_size(dtype: u32) -> Option<u64> {
    match dtype {
        KESTREL_DTYPE_F32 | KESTREL_DTYPE_UINT32 | KESTREL_DTYPE_INT32 => Some(4),
        KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => Some(2),
        KESTREL_DTYPE_UINT8 => Some(1),
        _ => None,
    }
}

/// CPU reference kernels accumulate in binary64. Round only at the FP32
/// tensor boundary, before any optional storage conversion to FP16 or BF16.
/// IEEE overflow, signed zero and NaN are observable kernel results.
#[inline]
pub(crate) fn round_f32(value: f64) -> f32 {
    value as f32
}

pub(crate) fn round_to_dtype(value: f32, dtype: u32) -> f32 {
    match dtype {
        KESTREL_DTYPE_F32 => value,
        KESTREL_DTYPE_F16 => f16_bits_to_f32(f32_to_f16_bits(value)),
        KESTREL_DTYPE_BF16 => bf16_bits_to_f32(f32_to_bf16_bits(value)),
        _ => value,
    }
}

pub(crate) fn e4m3_decode(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (byte >> 3) & 0x0F;
    let frac = byte & 0x07;
    if exp == 0 {
        return sign * (frac as f32) / 512.0;
    }
    if exp == 15 && frac == 7 {
        return f32::NAN;
    }
    let mantissa = 1.0 + (frac as f32) / 8.0;
    let scale = 2.0f32.powi(i32::from(exp) - 7);
    sign * mantissa * scale
}

pub(crate) fn e4m3_encode(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7F;
    }
    let sign = if value.is_sign_negative() { 0x80 } else { 0 };
    let magnitude = value.abs().min(448.0);
    if magnitude == 0.0 {
        return sign;
    }
    let mut low = 0u8;
    let mut high = 0x7Eu8;
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if e4m3_decode(mid) <= magnitude {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    let lower = low;
    let upper = (low + 1).min(0x7E);
    let chosen = if upper == lower {
        lower
    } else {
        let low_value = e4m3_decode(lower);
        let upper_value = e4m3_decode(upper);
        let low_diff = magnitude - low_value;
        let upper_diff = upper_value - magnitude;
        if upper_diff < low_diff || (upper & 1 == 0 && upper_diff <= low_diff) {
            upper
        } else {
            lower
        }
    };
    sign | chosen
}
