use crate::dtype::round_f32;
use kestrel_backend_abi::*;
use kestrel_vision_ext::*;

use crate::dtype::require_dtype;
use crate::util::try_vec_f32;
use crate::view::parse_required_view;

use super::{
    check_header, expect_shape, guard_impl, require_float_compute_views, require_owned, to_usize,
    validate_session,
};

struct SdpaGeometry {
    total_tokens: usize,
    num_seqs: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    group: usize,
    head_dim: usize,
    cu_seqlens: Vec<usize>,
}

fn validate_sdpa(
    args: &KestrelVisionVarlenSdpaArgs,
    q: &crate::view::ViewRef,
    k: &crate::view::ViewRef,
    v: &crate::view::ViewRef,
    out: &crate::view::ViewRef,
    cu_seqlens: &crate::view::ViewRef,
) -> Result<SdpaGeometry, KestrelStatus> {
    let num_seqs = u64::from(args.num_seqs);
    let num_q_heads = u64::from(args.num_q_heads);
    let num_kv_heads = u64::from(args.num_kv_heads);
    let head_dim = u64::from(args.head_dim);
    if num_q_heads == 0
        || num_kv_heads == 0
        || num_q_heads % num_kv_heads != 0
        || head_dim == 0
        || !args.softmax_scale.is_finite()
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if q.rank() != 2 || k.rank() != 2 || v.rank() != 2 || out.rank() != 2 || cu_seqlens.rank() != 1
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let q_width = num_q_heads
        .checked_mul(head_dim)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let kv_width = num_kv_heads
        .checked_mul(head_dim)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let total_tokens = q.shape()[0];
    expect_shape(q, &[total_tokens, q_width])?;
    expect_shape(out, &[total_tokens, q_width])?;
    expect_shape(k, &[total_tokens, kv_width])?;
    expect_shape(v, &[total_tokens, kv_width])?;
    expect_shape(cu_seqlens, &[num_seqs + 1])?;
    let cu_values = cu_seqlens.read_i32()?;
    let expected_len = to_usize(num_seqs + 1)?;
    if cu_values.len() != expected_len || cu_values[0] != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let total_tokens_i64 = i64::try_from(total_tokens).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    if i64::from(cu_values[cu_values.len() - 1]) != total_tokens_i64 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    for index in 1..cu_values.len() {
        if cu_values[index] < 0 || cu_values[index] < cu_values[index - 1] {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let mut cu_usize = Vec::new();
    cu_usize
        .try_reserve_exact(cu_values.len())
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    for &value in &cu_values {
        if value < 0 || i64::from(value) > total_tokens_i64 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        cu_usize.push(to_usize(u64::from(value as u32))?);
    }
    Ok(SdpaGeometry {
        total_tokens: to_usize(total_tokens)?,
        num_seqs: to_usize(num_seqs)?,
        num_q_heads: to_usize(num_q_heads)?,
        num_kv_heads: to_usize(num_kv_heads)?,
        group: to_usize(num_q_heads / num_kv_heads)?,
        head_dim: to_usize(head_dim)?,
        cu_seqlens: cu_usize,
    })
}

fn varlen_sdpa_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionVarlenSdpaArgs,
) -> Result<(), KestrelStatus> {
    validate_session(context, stream)?;
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_header::<KestrelVisionVarlenSdpaArgs>(
        args_ref.struct_size,
        args_ref.flags,
        KESTREL_VISION_SDPA_FLAG_CAUSAL,
    )?;
    let q = unsafe { parse_required_view(&args_ref.q)? };
    let k = unsafe { parse_required_view(&args_ref.k)? };
    let v = unsafe { parse_required_view(&args_ref.v)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    let cu_seqlens = unsafe { parse_required_view(&args_ref.cu_seqlens)? };
    require_owned(&q, context)?;
    require_owned(&k, context)?;
    require_owned(&v, context)?;
    require_owned(&out, context)?;
    require_owned(&cu_seqlens, context)?;
    require_float_compute_views(&[&q, &k, &v, &out])?;
    require_dtype(&cu_seqlens, KESTREL_DTYPE_INT32)?;
    let geometry = validate_sdpa(args_ref, &q, &k, &v, &out, &cu_seqlens)?;
    if [&q, &k, &v, &cu_seqlens]
        .iter()
        .any(|input| out.overlaps(input))
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if geometry.total_tokens == 0 {
        return Ok(());
    }
    let q_values = q.read_f32()?;
    let k_values = k.read_f32()?;
    let v_values = v.read_f32()?;
    let total_out = sdpa_layout(&geometry, &q_values, &k_values, &v_values)?;
    let mut out_values = try_vec_f32(total_out)?;
    let causal = args_ref.flags & KESTREL_VISION_SDPA_FLAG_CAUSAL != 0;
    let scale = f64::from(args_ref.softmax_scale);
    let d = geometry.head_dim;
    let mut scores = Vec::new();
    let mut accum = Vec::new();
    for seq in 0..geometry.num_seqs {
        let start = geometry.cu_seqlens[seq];
        let end = geometry.cu_seqlens[seq + 1];
        let seq_len = end.saturating_sub(start);
        if seq_len == 0 {
            continue;
        }
        scores.clear();
        scores
            .try_reserve(seq_len)
            .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        scores.resize(seq_len, 0.0_f64);
        accum.clear();
        accum
            .try_reserve(d)
            .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        accum.resize(d, 0.0_f64);
        for token in start..end {
            let visible_end = if causal { token + 1 } else { end };
            for head in 0..geometry.num_q_heads {
                let kv_head = head / geometry.group;
                let q_base = (token * geometry.num_q_heads + head) * d;
                let mut max_score = f64::NEG_INFINITY;
                for key in start..visible_end {
                    let kv_base = (key * geometry.num_kv_heads + kv_head) * d;
                    let mut dot = 0.0_f64;
                    for dim in 0..d {
                        dot +=
                            f64::from(q_values[q_base + dim]) * f64::from(k_values[kv_base + dim]);
                    }
                    let score = dot * scale;
                    scores[key - start] = score;
                    if score > max_score {
                        max_score = score;
                    }
                }
                let sum = exponentiate(&mut scores[..visible_end - start], max_score);
                accum.fill(0.0);
                if sum > 0.0 && sum.is_finite() {
                    for key in start..visible_end {
                        let weight = scores[key - start];
                        if weight == 0.0 {
                            continue;
                        }
                        let kv_base = (key * geometry.num_kv_heads + kv_head) * d;
                        for dim in 0..d {
                            accum[dim] += weight * f64::from(v_values[kv_base + dim]);
                        }
                    }
                    for dim in 0..d {
                        out_values[q_base + dim] = round_f32(accum[dim] / sum);
                    }
                } else {
                    for dim in 0..d {
                        out_values[q_base + dim] = 0.0;
                    }
                }
            }
        }
    }
    out.write_f32(&out_values)
}

fn exponentiate(scores: &mut [f64], max_score: f64) -> f64 {
    let mut sum = 0.0;
    for score in scores {
        *score = (*score - max_score).exp();
        sum += *score;
    }
    sum
}

fn sdpa_layout(
    geometry: &SdpaGeometry,
    q_values: &[f32],
    k_values: &[f32],
    v_values: &[f32],
) -> Result<usize, KestrelStatus> {
    let q_width = geometry.num_q_heads * geometry.head_dim;
    let kv_width = geometry.num_kv_heads * geometry.head_dim;
    let total_out = geometry
        .total_tokens
        .checked_mul(q_width)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if q_values.len() != total_out
        || k_values.len() != geometry.total_tokens * kv_width
        || v_values.len() != geometry.total_tokens * kv_width
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(total_out)
}

pub(crate) unsafe extern "C" fn api_vision_varlen_sdpa(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionVarlenSdpaArgs,
) -> KestrelStatus {
    guard_impl(|| varlen_sdpa_impl(context, stream, args))
}
