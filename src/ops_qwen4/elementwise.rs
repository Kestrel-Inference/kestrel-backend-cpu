use core::mem::size_of;

use kestrel_backend_abi::*;

use crate::dtype::require_float_dtype;
use crate::util::{guard, try_vec_f32};
use crate::view::parse_required_view;

use super::math::sigmoid_f32;
use super::validate_context_stream;

pub(crate) unsafe fn sigmoid_mul_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelSigmoidMulArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelSigmoidMulArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let value = unsafe { parse_required_view(&args_ref.value)? };
    let gate = unsafe { parse_required_view(&args_ref.gate)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    require_float_dtype(&value)?;
    require_float_dtype(&gate)?;
    require_float_dtype(&out)?;
    if value.dtype() != gate.dtype() || value.dtype() != out.dtype() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if value.shape() != gate.shape() || value.shape() != out.shape() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if value.numel() == 0 {
        return Ok(());
    }
    let value_len = usize::try_from(value.numel()).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let value_values = value.read_f32()?;
    let gate_values = gate.read_f32()?;
    if value_values.len() != value_len || gate_values.len() != value_len {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut out_values = try_vec_f32(value_len)?;
    for ((out_value, &value_value), &gate_value) in out_values
        .iter_mut()
        .zip(value_values.iter())
        .zip(gate_values.iter())
    {
        *out_value = value_value * sigmoid_f32(gate_value);
    }
    out.write_f32(&out_values)
}

pub(crate) unsafe extern "C" fn api_sigmoid_mul(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelSigmoidMulArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { sigmoid_mul_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
