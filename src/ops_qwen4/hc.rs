use crate::dtype::round_f32;
use core::mem::size_of;

use kestrel_backend_abi::*;
use kestrel_model_qwen4_ext::{KestrelHyperConnectionPostArgs, KestrelHyperConnectionPreArgs};

use crate::dtype::require_float_dtype;
use crate::util::{guard, try_vec_f32};
use crate::view::{parse_required_view, parse_view};

use super::math::{grouped_rms_norm, row_slice, sigmoid_f32, silu_f32};
use super::{
    expect_view_shape, expect_weight_shape, to_usize, validate_context_stream, weight_ref,
};

pub(crate) unsafe fn hyper_connection_pre_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelHyperConnectionPreArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelHyperConnectionPreArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.hc_count == 0 || args_ref.hidden_size == 0 || args_ref.lowrank == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if !args_ref.eps.is_finite() || args_ref.eps <= 0.0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let inject_weight = if args_ref.inject_weight.is_null() {
        None
    } else {
        Some(unsafe { weight_ref(args_ref.inject_weight)? })
    };
    let inject_out = unsafe { parse_view(&args_ref.inject_out)? };
    if inject_weight.is_some() != inject_out.is_some() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let input = unsafe { parse_required_view(&args_ref.input)? };
    let norm_weight = unsafe { parse_required_view(&args_ref.norm_weight)? };
    let mixed_out = unsafe { parse_required_view(&args_ref.mixed_out)? };
    let down = unsafe { weight_ref(args_ref.down_weight)? };
    let up = unsafe { weight_ref(args_ref.up_weight)? };
    require_float_dtype(&input)?;
    require_float_dtype(&norm_weight)?;
    require_float_dtype(&mixed_out)?;
    if norm_weight.dtype() != input.dtype() || mixed_out.dtype() != input.dtype() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if let Some(ref view) = inject_out {
        require_float_dtype(view)?;
        if view.dtype() != input.dtype() {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let hc = args_ref.hc_count as u64;
    let hidden = args_ref.hidden_size as u64;
    let lowrank = args_ref.lowrank as u64;
    let channel = hc.checked_mul(hidden).ok_or(KESTREL_ERR_INVALID_ARG)?;
    if input.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens = input.shape()[0];
    expect_view_shape(&input, &[tokens, channel])?;
    expect_view_shape(&norm_weight, &[channel])?;
    expect_view_shape(&mixed_out, &[tokens, hidden])?;
    if let Some(ref view) = inject_out {
        expect_view_shape(view, &[tokens, hc])?;
    }
    expect_weight_shape(&down, lowrank, channel)?;
    expect_weight_shape(&up, channel, lowrank)?;
    if let Some(ref inject) = inject_weight {
        expect_weight_shape(inject, hc, channel)?;
    }
    if tokens == 0 {
        return Ok(());
    }
    let tokens_usize = to_usize(tokens)?;
    let hc_usize = to_usize(hc)?;
    let hidden_usize = to_usize(hidden)?;
    let channel_usize = to_usize(channel)?;
    let input_values = input.read_f32()?;
    let norm_values = norm_weight.read_f32()?;
    let hn = grouped_rms_norm(
        &input_values,
        tokens_usize,
        hc_usize,
        hidden_usize,
        &norm_values,
        args_ref.eps,
    )?;
    let mut low = down.matmul_rows(&hn, tokens_usize)?;
    let hc_f64 = hc_usize as f64;
    for value in &mut low {
        let scaled = (*value as f64) / hc_f64;
        *value = silu_f32(round_f32(scaled));
    }
    let mut up = up.matmul_rows(&low, tokens_usize)?;
    for value in &mut up {
        *value = sigmoid_f32(*value);
    }
    let mixed_values = mix_channels(
        &up,
        &hn,
        tokens_usize,
        channel_usize,
        hidden_usize,
        hc_usize,
    )?;
    mixed_out.write_f32(&mixed_values)?;

    if let (Some(ref inject), Some(ref inject_out_view)) = (inject_weight, inject_out) {
        let mut inject_raw = inject.matmul_rows(&hn, tokens_usize)?;
        for value in &mut inject_raw {
            let scaled = round_f32((*value as f64) / hc_f64);
            *value = 2.0 * sigmoid_f32(scaled);
        }
        inject_out_view.write_f32(&inject_raw)?;
    }
    Ok(())
}

fn mix_channels(
    up: &[f32],
    hn: &[f32],
    tokens_usize: usize,
    channel_usize: usize,
    hidden_usize: usize,
    hc_usize: usize,
) -> Result<Vec<f32>, KestrelStatus> {
    let mixed_len = tokens_usize
        .checked_mul(hidden_usize)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let mut mixed_values = try_vec_f32(mixed_len)?;
    let inv_hc = 1.0f64 / hc_usize as f64;
    for token in 0..tokens_usize {
        let up_row = row_slice(up, token * channel_usize, channel_usize)?;
        let hn_row = row_slice(hn, token * channel_usize, channel_usize)?;
        let mixed_row = row_slice_mut_checked(&mut mixed_values, token, hidden_usize)?;
        for (dim, mixed_value) in mixed_row.iter_mut().enumerate() {
            let mut sum = 0.0f64;
            for stream in 0..hc_usize {
                let offset = stream
                    .checked_mul(hidden_usize)
                    .and_then(|base| base.checked_add(dim))
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let up_value = *up_row.get(offset).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let hn_value = *hn_row.get(offset).ok_or(KESTREL_ERR_INVALID_ARG)?;
                sum += (up_value as f64) * (hn_value as f64);
            }
            *mixed_value = round_f32(sum * inv_hc);
        }
    }
    Ok(mixed_values)
}

fn row_slice_mut_checked(
    values: &mut [f32],
    row: usize,
    width: usize,
) -> Result<&mut [f32], KestrelStatus> {
    let start = row.checked_mul(width).ok_or(KESTREL_ERR_INVALID_ARG)?;
    let end = start.checked_add(width).ok_or(KESTREL_ERR_INVALID_ARG)?;
    values.get_mut(start..end).ok_or(KESTREL_ERR_INVALID_ARG)
}

pub(crate) unsafe fn hyper_connection_post_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelHyperConnectionPostArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelHyperConnectionPostArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.hc_count == 0 || args_ref.hidden_size == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let residual = unsafe { parse_required_view(&args_ref.residual)? };
    let block_out = unsafe { parse_required_view(&args_ref.block_out)? };
    let inject_w = unsafe { parse_required_view(&args_ref.inject_w)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    require_float_dtype(&residual)?;
    for view in [&block_out, &inject_w, &out] {
        require_float_dtype(view)?;
        if view.dtype() != residual.dtype() {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let hc = args_ref.hc_count as u64;
    let hidden = args_ref.hidden_size as u64;
    let channel = hc.checked_mul(hidden).ok_or(KESTREL_ERR_INVALID_ARG)?;
    if residual.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens = residual.shape()[0];
    expect_view_shape(&residual, &[tokens, channel])?;
    expect_view_shape(&block_out, &[tokens, hidden])?;
    expect_view_shape(&inject_w, &[tokens, hc])?;
    expect_view_shape(&out, &[tokens, channel])?;
    if tokens == 0 {
        return Ok(());
    }
    let tokens_usize = to_usize(tokens)?;
    let hc_usize = to_usize(hc)?;
    let hidden_usize = to_usize(hidden)?;
    let channel_usize = to_usize(channel)?;
    let residual_values = residual.read_f32()?;
    let block_values = block_out.read_f32()?;
    let inject_values = inject_w.read_f32()?;
    let out_len = tokens_usize
        .checked_mul(channel_usize)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let mut out_values = try_vec_f32(out_len)?;
    for token in 0..tokens_usize {
        let residual_row = row_slice(
            &residual_values,
            token
                .checked_mul(channel_usize)
                .ok_or(KESTREL_ERR_INVALID_ARG)?,
            channel_usize,
        )?;
        let block_row = row_slice(
            &block_values,
            token
                .checked_mul(hidden_usize)
                .ok_or(KESTREL_ERR_INVALID_ARG)?,
            hidden_usize,
        )?;
        let inject_row = row_slice(
            &inject_values,
            token.checked_mul(hc_usize).ok_or(KESTREL_ERR_INVALID_ARG)?,
            hc_usize,
        )?;
        let out_row = row_slice_mut_checked(&mut out_values, token, channel_usize)?;
        for stream in 0..hc_usize {
            let inject_value = *inject_row.get(stream).ok_or(KESTREL_ERR_INVALID_ARG)?;
            for dim in 0..hidden_usize {
                let index = stream
                    .checked_mul(hidden_usize)
                    .and_then(|base| base.checked_add(dim))
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let residual_value = *residual_row.get(index).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let block_value = *block_row.get(dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let value = residual_value + block_value * inject_value;
                *out_row.get_mut(index).ok_or(KESTREL_ERR_INVALID_ARG)? = value;
            }
        }
    }
    out.write_f32(&out_values)
}

pub(crate) unsafe extern "C" fn api_hyper_connection_pre(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelHyperConnectionPreArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { hyper_connection_pre_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}

pub(crate) unsafe extern "C" fn api_hyper_connection_post(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelHyperConnectionPostArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { hyper_connection_post_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
