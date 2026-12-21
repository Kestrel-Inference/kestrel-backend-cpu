use crate::dtype::round_f32;
use core::mem::size_of;

use kestrel_backend_abi::*;
use kestrel_model_mistral5_ext::*;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::util::try_vec_f32;
use crate::view::parse_required_view;

use super::math::{clamped_relu2_f32, sigmoid_f32};
use super::{check_args_header, expect_view_shape, to_usize, validate_context_stream};

pub(crate) unsafe fn wide_read_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5WideReadArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_args_header(args, args_ref.struct_size, args_ref.flags, 0)?;
    let streams = unsafe { parse_required_view(&args_ref.streams)? };
    let read_logit = unsafe { parse_required_view(&args_ref.read_logit)? };
    let norm_weight = unsafe { parse_required_view(&args_ref.norm_weight)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    require_float_dtype(&streams)?;
    require_float_dtype(&norm_weight)?;
    require_float_dtype(&out)?;
    require_dtype(&read_logit, KESTREL_DTYPE_F32)?;
    if norm_weight.dtype() != streams.dtype() || out.dtype() != streams.dtype() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.num_streams == 0
        || args_ref.hidden_size == 0
        || !args_ref.eps.is_finite()
        || args_ref.eps < 0.0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let streams_streams_u64 = u64::from(args_ref.num_streams);
    let hidden_u64 = u64::from(args_ref.hidden_size);
    let width = streams_streams_u64
        .checked_mul(hidden_u64)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if streams.rank() != 2 || out.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens_u64 = streams.shape()[0];
    expect_view_shape(&streams, &[tokens_u64, width])?;
    expect_view_shape(&out, &[tokens_u64, hidden_u64])?;
    expect_view_shape(&read_logit, &[streams_streams_u64])?;
    expect_view_shape(&norm_weight, &[hidden_u64])?;
    if out.overlaps(&streams) || out.overlaps(&read_logit) || out.overlaps(&norm_weight) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens = to_usize(tokens_u64)?;
    if tokens == 0 {
        return Ok(());
    }
    let hidden = to_usize(hidden_u64)?;
    let stream_values = streams.read_f32()?;
    let logit_values = read_logit.read_f32()?;
    let norm_values = norm_weight.read_f32()?;
    let factors: Vec<f32> = logit_values
        .iter()
        .map(|&value| sigmoid_f32(value))
        .collect();
    let mut out_values = try_vec_f32(tokens.checked_mul(hidden).ok_or(KESTREL_ERR_INVALID_ARG)?)?;
    for token in 0..tokens {
        let row_base = token.checked_mul(hidden).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let stream_row = token
            .checked_mul(stream_values.len() / tokens)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let mut sum_squares = 0.0f64;
        let mut mix = try_vec_f32(hidden)?;
        for (d, mix_value) in mix.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for (s, &factor) in factors.iter().enumerate() {
                let index = stream_row
                    .checked_add(s.checked_mul(hidden).ok_or(KESTREL_ERR_INVALID_ARG)?)
                    .and_then(|base| base.checked_add(d))
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let value = *stream_values.get(index).ok_or(KESTREL_ERR_INVALID_ARG)?;
                acc += f64::from(factor) * f64::from(value);
            }
            let value = round_f32(acc);
            *mix_value = value;
            sum_squares += f64::from(value) * f64::from(value);
        }
        let rstd = 1.0 / (sum_squares / hidden as f64 + f64::from(args_ref.eps)).sqrt();
        for (d, (&mix_value, &norm_value)) in mix.iter().zip(norm_values.iter()).enumerate() {
            let out_index = row_base.checked_add(d).ok_or(KESTREL_ERR_INVALID_ARG)?;
            out_values[out_index] =
                round_f32((f64::from(mix_value) * rstd) * f64::from(norm_value));
        }
    }
    out.write_f32(&out_values)
}

pub(crate) unsafe fn wide_write_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5WideWriteArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_args_header(args, args_ref.struct_size, args_ref.flags, 0)?;
    let streams = unsafe { parse_required_view(&args_ref.streams)? };
    let update = unsafe { parse_required_view(&args_ref.update)? };
    let extra = unsafe { crate::view::parse_view(&args_ref.extra_update)? };
    let write_logit = unsafe { parse_required_view(&args_ref.write_logit)? };
    let retention_logit = unsafe { parse_required_view(&args_ref.retention_logit)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    require_float_dtype(&streams)?;
    require_float_dtype(&update)?;
    require_float_dtype(&out)?;
    if update.dtype() != streams.dtype() || out.dtype() != streams.dtype() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    require_dtype(&write_logit, KESTREL_DTYPE_F32)?;
    require_dtype(&retention_logit, KESTREL_DTYPE_F32)?;
    if !args_ref.max_forget.is_finite() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.num_streams == 0 || args_ref.hidden_size == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let streams_count_u64 = u64::from(args_ref.num_streams);
    let hidden_u64 = u64::from(args_ref.hidden_size);
    let width = streams_count_u64
        .checked_mul(hidden_u64)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if streams.rank() != 2 || update.rank() != 2 || out.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens_u64 = streams.shape()[0];
    expect_view_shape(&streams, &[tokens_u64, width])?;
    expect_view_shape(&out, &[tokens_u64, width])?;
    expect_view_shape(&update, &[tokens_u64, hidden_u64])?;
    if let Some(extra_view) = extra.as_ref() {
        require_float_dtype(extra_view)?;
        if extra_view.dtype() != streams.dtype() {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        if extra_view.rank() != 2 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        expect_view_shape(extra_view, &[tokens_u64, hidden_u64])?;
        if out.overlaps(extra_view) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    expect_view_shape(&write_logit, &[streams_count_u64])?;
    expect_view_shape(&retention_logit, &[streams_count_u64])?;
    if out.overlaps(&streams) || out.overlaps(&update) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if out.overlaps(&write_logit) || out.overlaps(&retention_logit) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens = to_usize(tokens_u64)?;
    if tokens == 0 {
        return Ok(());
    }
    let streams_count = to_usize(streams_count_u64)?;
    let hidden = to_usize(hidden_u64)?;
    let stream_values = streams.read_f32()?;
    let update_values = update.read_f32()?;
    let extra_values = match extra.as_ref() {
        Some(view) => Some(view.read_f32()?),
        None => None,
    };
    let write_logits = write_logit.read_f32()?;
    let retention_logits = retention_logit.read_f32()?;
    let mut total_update = try_vec_f32(tokens.checked_mul(hidden).ok_or(KESTREL_ERR_INVALID_ARG)?)?;
    for index in 0..total_update.len() {
        let mut value = f64::from(update_values[index]);
        if let Some(extra_values) = &extra_values {
            value += f64::from(extra_values[index]);
        }
        total_update[index] = round_f32(value);
    }
    let mut out_values = try_vec_f32(
        tokens
            .checked_mul(streams_count * hidden)
            .ok_or(KESTREL_ERR_INVALID_ARG)?,
    )?;
    for s in 0..streams_count {
        let write = 2.0 * sigmoid_f32(write_logits[s]);
        let retention = 1.0 - args_ref.max_forget * sigmoid_f32(-retention_logits[s]);
        for token in 0..tokens {
            let stream_row = token
                .checked_mul(streams_count)
                .and_then(|row| row.checked_add(s))
                .and_then(|row| row.checked_mul(hidden))
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let out_row_base = token
                .checked_mul(streams_count)
                .and_then(|row| row.checked_add(s))
                .and_then(|row| row.checked_mul(hidden))
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let update_base = token.checked_mul(hidden).ok_or(KESTREL_ERR_INVALID_ARG)?;
            for d in 0..hidden {
                let stream_value = stream_values[stream_row + d];
                let update_value = total_update[update_base + d];
                out_values[out_row_base + d] = round_f32(
                    f64::from(stream_value) * f64::from(retention)
                        + f64::from(update_value) * f64::from(write),
                );
            }
        }
    }
    out.write_f32(&out_values)
}

pub(crate) unsafe fn clamped_relu2_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5ClampedRelu2Args,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_args_header(args, args_ref.struct_size, args_ref.flags, 0)?;
    let input = unsafe { parse_required_view(&args_ref.input)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    require_float_dtype(&input)?;
    require_float_dtype(&out)?;
    if input.dtype() != out.dtype() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if !args_ref.clamp_scale.is_finite() || args_ref.clamp_scale <= 0.0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if input.rank() != 2 || out.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rows_u64 = input.shape()[0];
    let cols_u64 = input.shape()[1];
    expect_view_shape(&out, &[rows_u64, cols_u64])?;
    if out.overlaps(&input) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rows = to_usize(rows_u64)?;
    let cols = to_usize(cols_u64)?;
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let values = input.read_f32()?;
    let mut out_values = try_vec_f32(values.len())?;
    for (index, &value) in values.iter().enumerate() {
        out_values[index] = clamped_relu2_f32(value, args_ref.clamp_scale);
    }
    out.write_f32(&out_values)
}

pub(crate) unsafe extern "C" fn api_wide_read(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5WideReadArgs,
) -> KestrelStatus {
    super::api_guard(|| unsafe { wide_read_impl(context, stream, args) })
}

pub(crate) unsafe extern "C" fn api_wide_write(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5WideWriteArgs,
) -> KestrelStatus {
    super::api_guard(|| unsafe { wide_write_impl(context, stream, args) })
}

pub(crate) unsafe extern "C" fn api_clamped_relu2(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5ClampedRelu2Args,
) -> KestrelStatus {
    super::api_guard(|| unsafe { clamped_relu2_impl(context, stream, args) })
}

const _: () = {
    let _ = size_of::<KestrelMistral5WideReadArgs>();
};
