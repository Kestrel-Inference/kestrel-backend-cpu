use kestrel_backend_abi::{KESTREL_ERR_INVALID_ARG, KestrelStatus};

use crate::util::try_vec_f32;

pub(crate) fn sigmoid_f32(value: f32) -> f32 {
    let value = value as f64;
    (1.0 / (1.0 + (-value).exp())) as f32
}

pub(crate) fn silu_f32(value: f32) -> f32 {
    let value = value as f64;
    (value / (1.0 + (-value).exp())) as f32
}

pub(crate) fn softplus_f32(value: f32) -> f32 {
    let value = value as f64;
    (value.max(0.0) + (-value.abs()).exp().ln_1p()) as f32
}

pub(crate) fn row_slice(values: &[f32], start: usize, len: usize) -> Result<&[f32], KestrelStatus> {
    let end = start.checked_add(len).ok_or(KESTREL_ERR_INVALID_ARG)?;
    values.get(start..end).ok_or(KESTREL_ERR_INVALID_ARG)
}

pub(crate) fn row_slice_mut(
    values: &mut [f32],
    start: usize,
    len: usize,
) -> Result<&mut [f32], KestrelStatus> {
    let end = start.checked_add(len).ok_or(KESTREL_ERR_INVALID_ARG)?;
    values.get_mut(start..end).ok_or(KESTREL_ERR_INVALID_ARG)
}

pub(crate) fn dot_f64(a: &[f32], b: &[f32]) -> Result<f64, KestrelStatus> {
    if a.len() != b.len() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut sum = 0.0f64;
    for (&left, &right) in a.iter().zip(b.iter()) {
        sum += (left as f64) * (right as f64);
    }
    Ok(sum)
}

/// Grouped RMSNorm: groups per row, each group has group_size elements; gamma is
/// [groups * group_size] effective gamma applied elementwise.
pub(crate) fn grouped_rms_norm(
    input: &[f32],
    rows: usize,
    groups: usize,
    group_size: usize,
    gamma: &[f32],
    eps: f32,
) -> Result<Vec<f32>, KestrelStatus> {
    if group_size == 0 || groups == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let channel = groups
        .checked_mul(group_size)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let total = rows.checked_mul(channel).ok_or(KESTREL_ERR_INVALID_ARG)?;
    if input.len() != total || gamma.len() != channel {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut out = try_vec_f32(total)?;
    let group_size_f = group_size as f64;
    let eps_f = eps as f64;
    for row in 0..rows {
        let row_base = row.checked_mul(channel).ok_or(KESTREL_ERR_INVALID_ARG)?;
        for group in 0..groups {
            let group_offset = group
                .checked_mul(group_size)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let input_start = row_base
                .checked_add(group_offset)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let src = row_slice(input, input_start, group_size)?;
            let mut sum_squares = 0.0f64;
            for &value in src {
                let value = value as f64;
                sum_squares += value * value;
            }
            let inv_scale = 1.0 / (sum_squares / group_size_f + eps_f).sqrt();
            let dst = row_slice_mut(&mut out, input_start, group_size)?;
            let gamma_part = row_slice(gamma, group_offset, group_size)?;
            for ((out_value, &input_value), &gamma_value) in
                dst.iter_mut().zip(src.iter()).zip(gamma_part.iter())
            {
                *out_value = ((input_value as f64) * inv_scale * (gamma_value as f64)) as f32;
            }
        }
    }
    Ok(out)
}

/// Applies one causal depthwise conv step with history stored oldest -> newest.
/// `history` has length (kernel - 1) * dilation.
pub(crate) fn causal_conv_step(
    weight_row: &[f32],
    history: &mut [f32],
    current: f32,
    kernel: usize,
    dilation: usize,
) -> Result<f32, KestrelStatus> {
    if kernel == 0 || dilation == 0 || weight_row.len() != kernel {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let expected_history = (kernel - 1)
        .checked_mul(dilation)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if history.len() != expected_history {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut sum = 0.0f64;
    for index in 0..kernel.saturating_sub(1) {
        let weight = *weight_row.get(index).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let hist_index = index.checked_mul(dilation).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let tap = *history.get(hist_index).ok_or(KESTREL_ERR_INVALID_ARG)?;
        sum += (weight as f64) * (tap as f64);
    }
    let current_weight = *weight_row.get(kernel - 1).ok_or(KESTREL_ERR_INVALID_ARG)?;
    sum += (current_weight as f64) * (current as f64);
    let result = sum as f32;
    if !history.is_empty() {
        history.copy_within(1.., 0);
        if let Some(last) = history.last_mut() {
            *last = current;
        }
    }
    Ok(result)
}
