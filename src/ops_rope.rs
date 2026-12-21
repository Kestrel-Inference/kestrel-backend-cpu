use crate::dtype::round_f32;
use core::mem::size_of;

use kestrel_backend_abi::*;

use crate::dtype::require_float_dtype;
use crate::handles::{MAGIC_CONTEXT, MAGIC_STREAM, RefContext, RefStream, validate_magic};
use crate::util::guard;
use crate::view::{parse_required_view, parse_view};

struct RotaryConfig {
    head_dim: usize,
    rotary_dim: usize,
    interleaved: bool,
}

fn rotate_in_place(
    values: &mut [f32],
    heads: usize,
    config: RotaryConfig,
    positions: &[u32],
    cache: &[f32],
) -> Result<(), KestrelStatus> {
    let tokens = positions.len();
    let head_dim = config.head_dim;
    let rotary_dim = config.rotary_dim;
    let half = rotary_dim / 2;
    let token_stride = heads.checked_mul(head_dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
    for token in 0..tokens {
        let position = positions
            .get(token)
            .copied()
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let position_usize = usize::try_from(position).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let cache_row = position_usize
            .checked_mul(rotary_dim)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let token_base = token
            .checked_mul(token_stride)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        for head in 0..heads {
            let head_base = token_base
                .checked_add(head.checked_mul(head_dim).ok_or(KESTREL_ERR_INVALID_ARG)?)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            for pair in 0..half {
                let cos = *cache.get(cache_row + pair).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let sin = *cache
                    .get(cache_row + pair + half)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let (first, second) = if config.interleaved {
                    (pair * 2, pair * 2 + 1)
                } else {
                    (pair, pair + half)
                };
                let first_index = head_base
                    .checked_add(first)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let second_index = head_base
                    .checked_add(second)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let x1 = *values.get(first_index).ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
                let x2 = *values.get(second_index).ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
                let cos = cos as f64;
                let sin = sin as f64;
                let y1 = x1 * cos - x2 * sin;
                let y2 = x2 * cos + x1 * sin;
                *values.get_mut(first_index).ok_or(KESTREL_ERR_INVALID_ARG)? = round_f32(y1);
                *values
                    .get_mut(second_index)
                    .ok_or(KESTREL_ERR_INVALID_ARG)? = round_f32(y2);
            }
        }
    }
    Ok(())
}

pub(crate) unsafe fn rope_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelRopeArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelRopeArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags & !KESTREL_ROPE_FLAG_INTERLEAVED != 0 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let interleaved = args_ref.flags & KESTREL_ROPE_FLAG_INTERLEAVED != 0;
    let q = unsafe { parse_required_view(&args_ref.q)? };
    let k = unsafe { parse_view(&args_ref.k)? };
    let positions = unsafe { parse_required_view(&args_ref.positions)? };
    let cache = unsafe { parse_required_view(&args_ref.cos_sin_cache)? };
    require_float_dtype(&q)?;
    if q.rank() != 3 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens_u = q.shape()[0];
    let q_heads_u = q.shape()[1];
    let head_dim_u = q.shape()[2];
    if positions.dtype() != KESTREL_DTYPE_UINT32
        || positions.rank() != 1
        || positions.shape()[0] != tokens_u
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if cache.dtype() != KESTREL_DTYPE_F32 || cache.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rotary_dim_u = args_ref.rotary_dim as u64;
    if rotary_dim_u == 0 || !rotary_dim_u.is_multiple_of(2) || rotary_dim_u > head_dim_u {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if cache.shape()[1] != rotary_dim_u {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let max_position = cache.shape()[0];
    if let Some(k_view) = k {
        if k_view.dtype() != q.dtype() {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        if k_view.rank() != 3 || k_view.shape()[0] != tokens_u || k_view.shape()[2] != head_dim_u {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    if tokens_u == 0 {
        return Ok(());
    }
    let tokens_usize = usize::try_from(tokens_u).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let q_heads = usize::try_from(q_heads_u).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let head_dim = usize::try_from(head_dim_u).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let rotary_dim = usize::try_from(rotary_dim_u).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let position_values = positions.read_u32()?;
    if position_values.len() != tokens_usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    for &position in &position_values {
        if position as u64 >= max_position {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let mut q_values = q.read_f32()?;
    let mut k_values = match k {
        Some(k_view) => Some(k_view.read_f32()?),
        None => None,
    };
    let cache_values = cache.read_f32()?;
    let q_config = RotaryConfig {
        head_dim,
        rotary_dim,
        interleaved,
    };
    rotate_in_place(
        &mut q_values,
        q_heads,
        q_config,
        &position_values,
        &cache_values,
    )?;
    if let Some(k_view) = k {
        let k_heads_u = k_view.shape()[1];
        let k_heads = usize::try_from(k_heads_u).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        if let Some(k_values) = k_values.as_mut() {
            rotate_in_place(
                k_values,
                k_heads,
                RotaryConfig {
                    head_dim,
                    rotary_dim,
                    interleaved,
                },
                &position_values,
                &cache_values,
            )?;
        }
    }
    q.write_f32(&q_values)?;
    if let (Some(k_view), Some(k_values)) = (k, k_values.as_deref()) {
        k_view.write_f32(k_values)?;
    }
    Ok(())
}

pub(crate) unsafe extern "C" fn api_rope(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelRopeArgs,
) -> KestrelStatus {
    guard(|| match unsafe { rope_impl(context, stream, args) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}
