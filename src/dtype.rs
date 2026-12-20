use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32,
    KESTREL_DTYPE_UINT8, KESTREL_DTYPE_UINT32, KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED,
    KestrelStatus,
};

use crate::view::ViewRef;

const F16_SIGN_MASK: u32 = 0x8000;
const F16_EXP_MASK: u32 = 0x7C00;
const F16_MANT_MASK: u32 = 0x03FF;
const F16_IMPLICIT_BIT: u32 = 0x0400;
const F16_QUIET_BIT: u32 = 0x0200;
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
        while normalized & F16_IMPLICIT_BIT == 0 {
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

fn round_shift(value: u32, shift: u32) -> (u32, bool) {
    let remainder_mask = (1u32 << shift) - 1;
    let truncated = value >> shift;
    let remainder = value & remainder_mask;
    let half = 1u32 << (shift - 1);
    let round_up = remainder > half || (remainder == half && (truncated & 1) == 1);
    let rounded = if round_up { truncated + 1 } else { truncated };
    (rounded & F16_MANT_MASK, rounded >= F16_IMPLICIT_BIT)
}

pub(crate) fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & F16_SIGN_MASK) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & F32_MANT_MASK;
    if exp == F32_EXP_INF as i32 {
        if mant == 0 {
            return sign | F16_EXP_MASK as u16;
        }
        let payload = ((mant >> F32_TO_F16_SHIFT) as u16) | F16_QUIET_BIT as u16;
        return sign | F16_EXP_MASK as u16 | payload;
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | F16_EXP_MASK as u16;
    }
    if unbiased >= -14 {
        let half_exp = (unbiased + 15) as u16;
        let (mantissa, carry) = round_shift(mant, F32_TO_F16_SHIFT);
        if carry {
            let next_exp = half_exp + 1;
            if next_exp >= 31 {
                return sign | F16_EXP_MASK as u16;
            }
            return sign | (next_exp << 10);
        }
        return sign | (half_exp << 10) | mantissa as u16;
    }
    if unbiased < F32_TO_F16_SUBNORMAL_LIMIT {
        return sign;
    }
    let full_mant = mant | F32_IMPLICIT_BIT;
    let shift = (-unbiased - 1) as u32;
    let (mantissa, carry) = round_shift(full_mant, shift);
    if carry {
        return sign | F16_IMPLICIT_BIT as u16;
    }
    sign | mantissa as u16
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
