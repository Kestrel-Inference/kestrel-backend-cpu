use crate::dtype::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};

#[test]
fn f16_zero_and_sign_roundtrip() {
    assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0);
    assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
}

#[test]
fn f16_infinity_and_nan() {
    assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
    assert_eq!(f16_bits_to_f32(0x7C00), f32::INFINITY);
    assert_eq!(f16_bits_to_f32(0xFC00), f32::NEG_INFINITY);

    for bits in [0x7E00u16, 0x7E01, 0xFE00, 0x7FFF] {
        let value = f16_bits_to_f32(bits);
        assert!(value.is_nan());
    }
    let nan_bits = f32_to_f16_bits(f32::NAN);
    assert_eq!(nan_bits & 0x7C00, 0x7C00);
    assert_ne!(nan_bits & 0x03FF, 0);
    assert!(f16_bits_to_f32(nan_bits).is_nan());
    let negative_nan_bits = f32_to_f16_bits(-f32::NAN);
    assert_eq!(negative_nan_bits & 0x8000, 0x8000);
    assert_eq!(negative_nan_bits & 0x7C00, 0x7C00);
    assert_ne!(negative_nan_bits & 0x03FF, 0);
}

#[test]
fn f16_subnormals_and_rounding_ties() {
    let min_subnormal = 2.0f32.powi(-24);
    assert_eq!(f16_bits_to_f32(0x0001), min_subnormal);
    assert_eq!(f32_to_f16_bits(min_subnormal), 0x0001);
    assert_eq!(f32_to_f16_bits(2.0f32.powi(-25)), 0);
    let just_above = f32::from_bits(2.0f32.powi(-25).to_bits() + 1);
    assert_eq!(f32_to_f16_bits(just_above), 0x0001);

    let max_subnormal = 1023.0f32 * 2.0f32.powi(-24);
    assert_eq!(f16_bits_to_f32(0x03FF), max_subnormal);
    assert_eq!(f32_to_f16_bits(max_subnormal), 0x03FF);
    assert_eq!(f16_bits_to_f32(0x0400), 2.0f32.powi(-14));
    assert_eq!(f32_to_f16_bits(2.0f32.powi(-14)), 0x0400);

    assert_eq!(f32_to_f16_bits(2047.0 * 2.0f32.powi(-25)), 0x0400);
    assert_eq!(f32_to_f16_bits(2045.0 * 2.0f32.powi(-25)), 0x03FE);

    assert_eq!(f32_to_f16_bits(1.0 + 2.0f32.powi(-11)), 0x3C00);
    assert_eq!(f32_to_f16_bits(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3C02);
    assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
    assert_eq!(f16_bits_to_f32(0x3C02), 1.0 + 2.0f32.powi(-9));
}

#[test]
fn f16_overflow_and_exhaustive_non_nan_roundtrip() {
    assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF);
    assert_eq!(f32_to_f16_bits(65520.0), 0x7C00);
    assert_eq!(f32_to_f16_bits(100000.0), 0x7C00);
    assert_eq!(f32_to_f16_bits(-100000.0), 0xFC00);

    for bits in 0..=u16::MAX {
        let value = f16_bits_to_f32(bits);
        if value.is_nan() {
            let back = f32_to_f16_bits(value);
            assert_eq!(back & 0x7C00, 0x7C00);
            assert_ne!(back & 0x03FF, 0);
        } else {
            assert_eq!(f32_to_f16_bits(value), bits, "f16 bits {bits:#06x}");
        }
    }
}

#[test]
fn bf16_special_values_and_rounding_ties() {
    assert_eq!(f32_to_bf16_bits(0.0), 0x0000);
    assert_eq!(f32_to_bf16_bits(-0.0), 0x8000);
    assert_eq!(bf16_bits_to_f32(0x0000).to_bits(), 0);
    assert_eq!(bf16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7F80);
    assert_eq!(f32_to_bf16_bits(f32::NEG_INFINITY), 0xFF80);
    assert_eq!(bf16_bits_to_f32(0x7F80), f32::INFINITY);
    assert_eq!(bf16_bits_to_f32(0xFF80), f32::NEG_INFINITY);

    assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
    assert_eq!(f32_to_bf16_bits(1.0 + 2.0f32.powi(-8)), 0x3F80);
    assert_eq!(f32_to_bf16_bits(1.0 + 3.0 * 2.0f32.powi(-8)), 0x3F82);
    assert_eq!(bf16_bits_to_f32(0x3F80), 1.0);
    assert_eq!(bf16_bits_to_f32(0x3F82), 1.0 + 2.0f32.powi(-6));

    assert_eq!(f32_to_bf16_bits(f32::MAX), 0x7F80);
    assert_eq!(f32_to_bf16_bits(f32::MIN), 0xFF80);

    let nan_bits = f32_to_bf16_bits(f32::NAN);
    assert_eq!(nan_bits & 0x7F80, 0x7F80);
    assert_ne!(nan_bits & 0x007F, 0);
    assert!(bf16_bits_to_f32(nan_bits).is_nan());
    let negative_nan = f32_to_bf16_bits(-f32::NAN);
    assert_eq!(negative_nan & 0x8000, 0x8000);
    assert_eq!(negative_nan & 0x7F80, 0x7F80);
    assert_ne!(negative_nan & 0x007F, 0);
}

#[test]
fn bf16_exhaustive_non_nan_roundtrip() {
    for bits in 0..=u16::MAX {
        let value = bf16_bits_to_f32(bits);
        if value.is_nan() {
            let back = f32_to_bf16_bits(value);
            assert_eq!(back & 0x7F80, 0x7F80);
            assert_ne!(back & 0x007F, 0);
        } else {
            assert_eq!(f32_to_bf16_bits(value), bits, "bf16 bits {bits:#06x}");
        }
    }
}

#[test]
fn reference_accumulator_rounds_to_nearest_even_at_tensor_boundaries() {
    use crate::dtype::round_f32;
    let half_step = 2.0_f64.powi(-24);
    assert_eq!(round_f32(1.0 + half_step).to_bits(), 0x3f80_0000);
    assert_eq!(round_f32(1.0 + 3.0 * half_step).to_bits(), 0x3f80_0002);
    assert_eq!(round_f32(-2.0_f64.powi(-150)).to_bits(), 0x8000_0000);
    assert_eq!(round_f32(f64::MAX), f32::INFINITY);
    assert!(round_f32(f64::NAN).is_nan());
}
