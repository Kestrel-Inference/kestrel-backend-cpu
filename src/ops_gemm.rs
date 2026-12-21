use crate::dtype::round_f32;
use core::mem::size_of;

use kestrel_backend_abi::*;

use crate::dtype::require_float_dtype;
use crate::handles::{
    MAGIC_CONTEXT, MAGIC_STREAM, MAGIC_WEIGHT, RefContext, RefPreparedWeight, RefStream,
    validate_magic,
};
use crate::util::{guard, try_vec_f32};
use crate::view::{parse_required_view, parse_view};

pub(crate) unsafe fn gemm_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelGemmArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelGemmArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    if args_ref.weight.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let weight_ptr = args_ref.weight.cast::<RefPreparedWeight>();
    unsafe { validate_magic(weight_ptr, MAGIC_WEIGHT)? };
    let weight = unsafe { &*weight_ptr };
    let a = unsafe { parse_required_view(&args_ref.a)? };
    let c = unsafe { parse_required_view(&args_ref.c)? };
    let bias = unsafe { parse_view(&args_ref.bias)? };
    require_float_dtype(&a)?;
    require_float_dtype(&c)?;
    if let Some(ref bias_view) = bias {
        require_float_dtype(bias_view)?;
    }
    if a.dtype() != c.dtype() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if let Some(ref bias_view) = bias
        && bias_view.dtype() != a.dtype()
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let [m, n, k] = gemm_shape(&a, &c, bias.as_ref(), weight)?;
    if !args_ref.alpha.is_finite() || !args_ref.beta.is_finite() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    let m_usize = usize::try_from(m).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let n_usize = usize::try_from(n).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let k_usize = usize::try_from(k).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let a_len = m_usize
        .checked_mul(k_usize)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let output_len = m_usize
        .checked_mul(n_usize)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    weight.validate_storage(n_usize, k_usize)?;
    let a_values = a.read_f32()?;
    if a_values.len() != a_len {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let bias_values = match bias {
        Some(ref bias_view) => {
            let values = bias_view.read_f32()?;
            if values.len() != n_usize {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            Some(values)
        }
        None => None,
    };
    let old_c = if args_ref.beta != 0.0 {
        let values = c.read_f32()?;
        if values.len() != output_len {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        Some(values)
    } else {
        None
    };
    let mut out_values = try_vec_f32(output_len)?;
    let alpha = args_ref.alpha as f64;
    let beta = args_ref.beta as f64;
    for row in 0..m_usize {
        let a_start = row.checked_mul(k_usize).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let a_end = a_start
            .checked_add(k_usize)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let a_row = a_values
            .get(a_start..a_end)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        for col in 0..n_usize {
            let sum = weight.dot_row_f64(col, a_row)?;
            let out_index = row
                .checked_mul(n_usize)
                .and_then(|base| base.checked_add(col))
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let mut value = alpha * sum;
            if let Some(ref old_values) = old_c {
                let old = *old_values.get(out_index).ok_or(KESTREL_ERR_INVALID_ARG)?;
                value += beta * (old as f64);
            }
            if let Some(ref bias_values) = bias_values {
                let bias_value = *bias_values.get(col).ok_or(KESTREL_ERR_INVALID_ARG)?;
                value += bias_value as f64;
            }
            *out_values
                .get_mut(out_index)
                .ok_or(KESTREL_ERR_INVALID_ARG)? = round_f32(value);
        }
    }
    c.write_f32(&out_values)
}

fn gemm_shape(
    a: &crate::view::ViewRef,
    c: &crate::view::ViewRef,
    bias: Option<&crate::view::ViewRef>,
    weight: &RefPreparedWeight,
) -> Result<[u64; 3], KestrelStatus> {
    if a.rank() != 2 || c.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let m = a.shape()[0];
    let k = a.shape()[1];
    let n = weight.shape[0];
    if weight.shape[1] != k {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if c.shape()[0] != m || c.shape()[1] != n {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if let Some(bias_view) = bias
        && (bias_view.rank() != 1 || bias_view.shape()[0] != n)
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok([m, n, k])
}

pub(crate) unsafe extern "C" fn api_gemm(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelGemmArgs,
) -> KestrelStatus {
    guard(|| match unsafe { gemm_impl(context, stream, args) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}
