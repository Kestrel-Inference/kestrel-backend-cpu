use crate::dtype::round_f32;
use kestrel_backend_abi::*;

use crate::view::parse_required_view;

use super::{
    check_args_header, expect_shape, require_float_compute_views, require_owned,
    validate_context_stream,
};
use kestrel_model_glimmer_ext::*;

fn logit_softcap_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelGlimmerLogitSoftcapArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_args_header(args, args_ref.struct_size, args_ref.flags, 0)?;
    let input = unsafe { parse_required_view(&args_ref.input)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    require_owned(&input, context)?;
    require_owned(&out, context)?;
    require_float_compute_views(&[&input, &out])?;
    if input.rank() != 2 || out.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rows = input.shape()[0];
    let vocab = input.shape()[1];
    if vocab == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    expect_shape(&out, &[rows, vocab])?;
    if !args_ref.cap.is_finite() || args_ref.cap <= 0.0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if !args_ref.multiplier.is_finite() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if out.overlaps(&input) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if rows == 0 {
        return Ok(());
    }
    let mut values = input.read_f32()?;
    let cap = f64::from(args_ref.cap);
    let multiplier = f64::from(args_ref.multiplier);
    for value in &mut values {
        let scaled = f64::from(*value) * multiplier / cap;
        *value = round_f32(cap * scaled.tanh());
    }
    out.write_f32(&values)
}

pub(crate) unsafe extern "C" fn api_logit_softcap(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelGlimmerLogitSoftcapArgs,
) -> KestrelStatus {
    super::guard_impl(|| logit_softcap_impl(context, stream, args))
}
