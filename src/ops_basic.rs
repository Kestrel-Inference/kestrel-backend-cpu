use crate::dtype::round_f32;
use core::mem::size_of;

use kestrel_backend_abi::*;

use crate::dtype::require_float_dtype;
use crate::handles::{MAGIC_CONTEXT, MAGIC_STREAM, RefContext, RefStream, validate_magic};
use crate::util::{guard, try_vec_f32};
use crate::view::parse_required_view;

pub(crate) unsafe fn rms_norm_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelRmsNormArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelRmsNormArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let input = unsafe { parse_required_view(&args_ref.input)? };
    let weight = unsafe { parse_required_view(&args_ref.weight)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    require_float_dtype(&input)?;
    require_float_dtype(&weight)?;
    require_float_dtype(&out)?;
    if input.dtype() != weight.dtype() || input.dtype() != out.dtype() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if input.rank() != 2 || weight.rank() != 1 || out.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if input.shape() != out.shape() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rows = input.shape()[0];
    let hidden = input.shape()[1];
    if hidden == 0 || weight.shape()[0] != hidden {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if !args_ref.eps.is_finite() || args_ref.eps < 0.0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if rows == 0 {
        return Ok(());
    }
    let rows_usize = usize::try_from(rows).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let hidden_usize = usize::try_from(hidden).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let total = rows_usize
        .checked_mul(hidden_usize)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let input_values = input.read_f32()?;
    let weight_values = weight.read_f32()?;
    if input_values.len() != total || weight_values.len() != hidden_usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut out_values = try_vec_f32(total)?;
    let eps = args_ref.eps as f64;
    let hidden_f = hidden_usize as f64;
    for row in 0..rows_usize {
        let start = row
            .checked_mul(hidden_usize)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let end = start
            .checked_add(hidden_usize)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let input_row = input_values
            .get(start..end)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let mut sum_squares = 0.0f64;
        for &value in input_row {
            let value = value as f64;
            sum_squares += value * value;
        }
        let inv_scale = 1.0 / (sum_squares / hidden_f + eps).sqrt();
        let out_row = out_values
            .get_mut(start..end)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        for ((out_value, &input_value), &weight_value) in out_row
            .iter_mut()
            .zip(input_row.iter())
            .zip(weight_values.iter())
        {
            *out_value = round_f32((input_value as f64) * inv_scale * (weight_value as f64));
        }
    }
    out.write_f32(&out_values)
}

pub(crate) unsafe fn add_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelAddArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelAddArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let a = unsafe { parse_required_view(&args_ref.a)? };
    let b = unsafe { parse_required_view(&args_ref.b)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    require_float_dtype(&a)?;
    require_float_dtype(&b)?;
    require_float_dtype(&out)?;
    if a.dtype() != b.dtype() || a.dtype() != out.dtype() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if a.shape() != b.shape() || a.shape() != out.shape() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if a.numel() == 0 {
        return Ok(());
    }
    let a_values = a.read_f32()?;
    let b_values = b.read_f32()?;
    if a_values.len() != b_values.len() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut out_values = try_vec_f32(a_values.len())?;
    for ((out_value, &a_value), &b_value) in out_values
        .iter_mut()
        .zip(a_values.iter())
        .zip(b_values.iter())
    {
        *out_value = a_value + b_value;
    }
    out.write_f32(&out_values)
}

pub(crate) unsafe fn silu_and_mul_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelSiluMulArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelSiluMulArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let input = unsafe { parse_required_view(&args_ref.input)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    require_float_dtype(&input)?;
    require_float_dtype(&out)?;
    if input.dtype() != out.dtype() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if input.rank() != 2 || out.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rows = out.shape()[0];
    let width = out.shape()[1];
    let expected_input_width = width.checked_mul(2).ok_or(KESTREL_ERR_INVALID_ARG)?;
    if input.shape()[0] != rows || input.shape()[1] != expected_input_width {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if rows == 0 || width == 0 {
        return Ok(());
    }
    let rows_usize = usize::try_from(rows).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let width_usize = usize::try_from(width).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let input_width_usize = width_usize.checked_mul(2).ok_or(KESTREL_ERR_INVALID_ARG)?;
    let total = rows_usize
        .checked_mul(width_usize)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let input_total = rows_usize
        .checked_mul(input_width_usize)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let input_values = input.read_f32()?;
    if input_values.len() != input_total {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut out_values = try_vec_f32(total)?;
    for row in 0..rows_usize {
        let input_start = row
            .checked_mul(input_width_usize)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let gate_end = input_start
            .checked_add(width_usize)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let up_end = gate_end
            .checked_add(width_usize)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let gate = input_values
            .get(input_start..gate_end)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let up = input_values
            .get(gate_end..up_end)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let out_start = row
            .checked_mul(width_usize)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let out_end = out_start
            .checked_add(width_usize)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let out_row = out_values
            .get_mut(out_start..out_end)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        for index in 0..width_usize {
            let gate_value = gate[index] as f64;
            let silu = gate_value / (1.0 + (-gate_value).exp());
            out_row[index] = round_f32(silu * (up[index] as f64));
        }
    }
    out.write_f32(&out_values)
}

pub(crate) unsafe extern "C" fn api_rms_norm(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelRmsNormArgs,
) -> KestrelStatus {
    guard(|| match unsafe { rms_norm_impl(context, stream, args) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_add(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelAddArgs,
) -> KestrelStatus {
    guard(|| match unsafe { add_impl(context, stream, args) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_silu_and_mul(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelSiluMulArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { silu_and_mul_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
