use crate::dtype::round_f32;
use kestrel_backend_abi::*;
use kestrel_model_dflash2_ext::KestrelDflash2ConvArgs;

use crate::dtype::require_float_dtype;
use crate::util::{guard, try_vec_f32};
use crate::view::{ViewRef, parse_required_view};

use crate::handles::validate_context_stream_owned as validate_context_stream;
use crate::util::to_usize;

struct ConvDims {
    tokens: usize,
    hidden: usize,
    group_size: usize,
    kernel: usize,
    block_size: usize,
    side: usize,
    num_groups: usize,
    delta_width: usize,
}

struct ConvViews {
    input: ViewRef,
    delta: ViewRef,
    base_kernel: ViewRef,
    out: ViewRef,
}

fn validate_conv(
    args: &KestrelDflash2ConvArgs,
    views: &ConvViews,
) -> Result<ConvDims, KestrelStatus> {
    let hidden = u64::from(args.hidden_size);
    let group_size = u64::from(args.group_size);
    let kernel = u64::from(args.kernel_size);
    let block_size = u64::from(args.block_size);
    let side = u64::from(args.side);
    if hidden == 0 || group_size == 0 || hidden % group_size != 0 || block_size == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if kernel != 2 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    if side >= 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    require_float_dtype(&views.input)?;
    require_float_dtype(&views.delta)?;
    require_float_dtype(&views.base_kernel)?;
    require_float_dtype(&views.out)?;
    if views.delta.dtype() != views.input.dtype()
        || views.base_kernel.dtype() != views.input.dtype()
        || views.out.dtype() != views.input.dtype()
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if views.input.rank() != 2
        || views.delta.rank() != 2
        || views.out.rank() != 2
        || !matches!(views.base_kernel.rank(), 1 | 3)
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let num_groups = hidden / group_size;
    let delta_width = 2u64
        .checked_mul(kernel)
        .and_then(|value| value.checked_mul(num_groups))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let base_len = 2u64
        .checked_mul(kernel)
        .and_then(|value| value.checked_mul(hidden))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let tokens = views.input.shape()[0];
    let base_shape_ok = (views.base_kernel.rank() == 3
        && views.base_kernel.shape() == [2, kernel, hidden])
        || (views.base_kernel.rank() == 1 && views.base_kernel.shape() == [base_len]);
    if views.input.shape()[1] != hidden
        || views.out.shape() != views.input.shape()
        || views.delta.shape()[0] != tokens
        || views.delta.shape()[1] != delta_width
        || !base_shape_ok
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if !tokens.is_multiple_of(block_size) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if views.out.overlaps(&views.input)
        || views.out.overlaps(&views.delta)
        || views.out.overlaps(&views.base_kernel)
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(ConvDims {
        tokens: to_usize(tokens)?,
        hidden: to_usize(hidden)?,
        group_size: to_usize(group_size)?,
        kernel: to_usize(kernel)?,
        block_size: to_usize(block_size)?,
        side: to_usize(side)?,
        num_groups: to_usize(num_groups)?,
        delta_width: to_usize(delta_width)?,
    })
}

pub(crate) unsafe fn dflash2_conv_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelDflash2ConvArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < core::mem::size_of::<KestrelDflash2ConvArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let views = ConvViews {
        input: unsafe { parse_required_view(&args_ref.input)? },
        delta: unsafe { parse_required_view(&args_ref.delta)? },
        base_kernel: unsafe { parse_required_view(&args_ref.base_kernel)? },
        out: unsafe { parse_required_view(&args_ref.out)? },
    };
    let dims = validate_conv(args_ref, &views)?;
    if dims.tokens == 0 {
        return Ok(());
    }
    let input = views.input.read_f32()?;
    let delta = views.delta.read_f32()?;
    let base = views.base_kernel.read_f32()?;
    let total = dims
        .tokens
        .checked_mul(dims.hidden)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if input.len() != total
        || delta.len() != dims.tokens * dims.delta_width
        || base.len() != 2 * dims.kernel * dims.hidden
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut out = try_vec_f32(total)?;
    let hidden = dims.hidden;
    let groups = dims.num_groups;
    let group_size = dims.group_size;
    let kernel = dims.kernel;
    let delta_width = dims.delta_width;
    let side = dims.side;
    for block_start in (0..dims.tokens).step_by(dims.block_size) {
        for row_in_block in 0..dims.block_size {
            let token = block_start + row_in_block;
            let input_base = token * hidden;
            let delta_base = token * delta_width;
            for channel in 0..hidden {
                let group = channel / group_size;
                let mut sum = 0.0_f64;
                for tap in 0..kernel {
                    if row_in_block < tap {
                        continue;
                    }
                    let base_coeff = base[(side * kernel + tap) * hidden + channel] as f64;
                    let delta_coeff =
                        delta[delta_base + (side * kernel + tap) * groups + group] as f64;
                    let input_value = input[(token - tap) * hidden + channel] as f64;
                    sum += (base_coeff + delta_coeff) * input_value;
                }
                out[input_base + channel] = round_f32(sum);
            }
        }
    }
    views.out.write_f32(&out)
}

pub(crate) unsafe extern "C" fn api_dflash2_conv(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelDflash2ConvArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { dflash2_conv_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
