// SPDX-License-Identifier: Apache-2.0

//! Reference activations accumulate in f64 and round once at the output.

use crate::dtype::round_f32;

pub(crate) fn sigmoid_f32(value: f32) -> f32 {
    let value = value as f64;
    round_f32(1.0 / (1.0 + (-value).exp()))
}

pub(crate) fn silu_f32(value: f32) -> f32 {
    let value = value as f64;
    round_f32(value / (1.0 + (-value).exp()))
}

pub(crate) fn softplus_f32(value: f32) -> f32 {
    let value = value as f64;
    round_f32(value.max(0.0) + (-value.abs()).exp().ln_1p())
}
