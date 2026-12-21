use crate::dtype::round_f32;
use core::mem::size_of;

use kestrel_backend_abi::*;
use kestrel_model_dflash2_ext::KestrelDflash2AttentionArgs;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::util::{guard, try_vec_f32};
use crate::view::{ViewRef, parse_required_view};

use crate::handles::validate_context_stream_owned as validate_context_stream;
use crate::util::to_usize;

struct AttentionDims {
    tokens: usize,
    ring_size: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    group: usize,
    window_left: u64,
    scale: f64,
}

struct AttentionViews {
    q: ViewRef,
    k_cache: ViewRef,
    v_cache: ViewRef,
    out: ViewRef,
    positions: ViewRef,
}

fn validate_attention(
    args: &KestrelDflash2AttentionArgs,
    views: &AttentionViews,
) -> Result<AttentionDims, KestrelStatus> {
    let q_heads = u64::from(args.num_q_heads);
    let kv_heads = u64::from(args.num_kv_heads);
    let head_dim = u64::from(args.head_dim);
    let ring_size = u64::from(args.ring_size);
    let block_size = u64::from(args.block_size);
    if q_heads == 0
        || kv_heads == 0
        || q_heads % kv_heads != 0
        || head_dim == 0
        || ring_size == 0
        || block_size == 0
        || !args.softmax_scale.is_finite()
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    require_float_dtype(&views.q)?;
    require_float_dtype(&views.k_cache)?;
    require_float_dtype(&views.v_cache)?;
    require_float_dtype(&views.out)?;
    if views.k_cache.dtype() != views.q.dtype()
        || views.v_cache.dtype() != views.q.dtype()
        || views.out.dtype() != views.q.dtype()
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if views.q.rank() != 3
        || views.out.rank() != 3
        || views.k_cache.rank() != 3
        || views.v_cache.rank() != 3
        || views.positions.rank() != 1
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    require_dtype(&views.positions, KESTREL_DTYPE_UINT32)?;
    let tokens = views.q.shape()[0];
    if tokens != block_size
        || views.q.shape()[1] != q_heads
        || views.q.shape()[2] != head_dim
        || views.out.shape() != views.q.shape()
        || views.k_cache.shape() != views.v_cache.shape()
        || views.k_cache.shape()[0] != ring_size
        || views.k_cache.shape()[1] != kv_heads
        || views.k_cache.shape()[2] != head_dim
        || views.positions.shape()[0] != tokens
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if views.out.overlaps(&views.q)
        || views.out.overlaps(&views.k_cache)
        || views.out.overlaps(&views.v_cache)
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(AttentionDims {
        tokens: to_usize(tokens)?,
        ring_size: to_usize(ring_size)?,
        q_heads: to_usize(q_heads)?,
        kv_heads: to_usize(kv_heads)?,
        head_dim: to_usize(head_dim)?,
        group: to_usize(q_heads / kv_heads)?,
        window_left: u64::from(args.window_left),
        scale: f64::from(args.softmax_scale),
    })
}

fn validate_positions(positions: &[u32], expected: usize) -> Result<(), KestrelStatus> {
    if positions.len() != expected {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if positions.is_empty() {
        return Ok(());
    }
    let first = u64::from(positions[0]);
    for (index, &position) in positions.iter().enumerate() {
        if u64::from(position) != first + index as u64 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    Ok(())
}

struct RowAttention<'a> {
    dims: &'a AttentionDims,
    q: &'a [f32],
    k_cache: &'a [f32],
    v_cache: &'a [f32],
}

impl RowAttention<'_> {
    fn attend_row(
        &self,
        out_values: &mut [f32],
        row: usize,
        position: u64,
    ) -> Result<(), KestrelStatus> {
        let dims = self.dims;
        let hd = dims.head_dim;
        let start = position.saturating_sub(dims.window_left);
        let visible = position - start + 1;
        if visible > u64::from(u32::MAX) {
            return Err(KESTREL_ERR_UNSUPPORTED);
        }
        let mut accum: Vec<f64> = Vec::new();
        accum
            .try_reserve_exact(hd)
            .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        accum.resize(hd, 0.0);
        for head in 0..dims.q_heads {
            let kvh = head / dims.group;
            let q_base = (row * dims.q_heads + head) * hd;
            let mut max_score = 0.0_f64;
            let mut have_score = false;
            let mut sum = 0.0_f64;
            for k in start..=position {
                let slot = to_usize(k % dims.ring_size as u64)?;
                let kv_base = (slot * dims.kv_heads + kvh) * hd;
                let mut dot = 0.0_f64;
                for dim in 0..hd {
                    dot += f64::from(self.q[q_base + dim]) * f64::from(self.k_cache[kv_base + dim]);
                }
                let score = dot * dims.scale;
                if !have_score {
                    max_score = score;
                    sum = 1.0;
                    for (dim, value) in accum.iter_mut().enumerate() {
                        *value = f64::from(self.v_cache[kv_base + dim]);
                    }
                    have_score = true;
                } else if score > max_score {
                    let scale_old = (max_score - score).exp();
                    sum = sum * scale_old + 1.0;
                    for (dim, value) in accum.iter_mut().enumerate() {
                        *value = *value * scale_old + f64::from(self.v_cache[kv_base + dim]);
                    }
                    max_score = score;
                } else {
                    let weight = (score - max_score).exp();
                    sum += weight;
                    for (dim, value) in accum.iter_mut().enumerate() {
                        *value += weight * f64::from(self.v_cache[kv_base + dim]);
                    }
                }
            }
            let inv_sum = if have_score && sum > 0.0 && sum.is_finite() {
                1.0 / sum
            } else {
                0.0
            };
            for (dim, &value) in accum.iter().enumerate() {
                out_values[q_base + dim] = round_f32(value * inv_sum);
            }
            accum.fill(0.0);
        }
        Ok(())
    }
}

pub(crate) unsafe fn dflash2_attention_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelDflash2AttentionArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelDflash2AttentionArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let views = AttentionViews {
        q: unsafe { parse_required_view(&args_ref.q)? },
        k_cache: unsafe { parse_required_view(&args_ref.k_cache)? },
        v_cache: unsafe { parse_required_view(&args_ref.v_cache)? },
        out: unsafe { parse_required_view(&args_ref.out)? },
        positions: unsafe { parse_required_view(&args_ref.positions)? },
    };
    let dims = validate_attention(args_ref, &views)?;
    let positions = views.positions.read_u32()?;
    validate_positions(&positions, dims.tokens)?;
    if dims.tokens == 0 {
        return Ok(());
    }
    let q = views.q.read_f32()?;
    let k_cache = views.k_cache.read_f32()?;
    let v_cache = views.v_cache.read_f32()?;
    let q_len = dims
        .tokens
        .checked_mul(dims.q_heads)
        .and_then(|value| value.checked_mul(dims.head_dim))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let cache_len = dims
        .ring_size
        .checked_mul(dims.kv_heads)
        .and_then(|value| value.checked_mul(dims.head_dim))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if q.len() != q_len || k_cache.len() != cache_len || v_cache.len() != cache_len {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let ctx = RowAttention {
        dims: &dims,
        q: &q,
        k_cache: &k_cache,
        v_cache: &v_cache,
    };
    let mut out_values = try_vec_f32(q_len)?;
    for (row, &position) in positions.iter().enumerate() {
        ctx.attend_row(&mut out_values, row, u64::from(position))?;
    }
    views.out.write_f32(&out_values)
}

pub(crate) unsafe extern "C" fn api_dflash2_attention(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelDflash2AttentionArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { dflash2_attention_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
