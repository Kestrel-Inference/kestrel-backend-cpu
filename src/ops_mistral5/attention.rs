use crate::dtype::round_f32;
use crate::dtype::{e4m3_decode, e4m3_encode};
use crate::matrix::dot_f64;
use kestrel_backend_abi::*;
use kestrel_model_mistral5_ext::*;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::util::try_vec_f32;
use crate::view::{parse_required_view, parse_view};

use super::math::{TokenLocations, token_locations, upward_pow2_scale};
use super::{
    check_args_header, expect_view_shape, round_cache_value, to_usize, validate_context_stream,
};

pub(crate) unsafe fn dsa_attention_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5DsaAttentionArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_args_header(
        args,
        args_ref.struct_size,
        args_ref.flags,
        KESTREL_MISTRAL5_DSA_ATTENTION_FLAG_FP8_KV_CACHE,
    )?;
    let fp8_kv = args_ref.flags & KESTREL_MISTRAL5_DSA_ATTENTION_FLAG_FP8_KV_CACHE != 0;
    let q_view = unsafe { parse_required_view(&args_ref.q)? };
    let k_view = unsafe { parse_required_view(&args_ref.k)? };
    let v_view = unsafe { parse_required_view(&args_ref.v)? };
    let k_cache = unsafe { parse_required_view(&args_ref.k_cache)? };
    let v_cache = unsafe { parse_required_view(&args_ref.v_cache)? };
    let positions = unsafe { parse_required_view(&args_ref.positions)? };
    let seq_slots = unsafe { parse_required_view(&args_ref.seq_slots)? };
    let query_lens = unsafe { parse_required_view(&args_ref.query_lens)? };
    let selected = unsafe { parse_view(&args_ref.selected_indices)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };

    let dtype = validate_inputs(
        args_ref,
        [&q_view, &k_view, &v_view, &k_cache, &v_cache, &out],
        selected.as_ref(),
        [&positions, &seq_slots, &query_lens],
        fp8_kv,
    )?;
    let q_heads_u = u64::from(args_ref.num_q_heads);
    let head_dim_u = u64::from(args_ref.head_dim);
    if q_view.rank() != 3 || k_view.rank() != 3 || v_view.rank() != 3 || out.rank() != 3 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if k_cache.rank() != 3 || v_cache.rank() != 3 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens_u = q_view.shape()[0];
    let slots_u = k_cache.shape()[0];
    let max_context_u = k_cache.shape()[1];
    if slots_u == 0 || max_context_u == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    expect_view_shape(&q_view, &[tokens_u, q_heads_u, head_dim_u])?;
    expect_view_shape(&k_view, &[tokens_u, 1, head_dim_u])?;
    expect_view_shape(&v_view, &[tokens_u, 1, head_dim_u])?;
    expect_view_shape(&k_cache, &[slots_u, max_context_u, head_dim_u])?;
    expect_view_shape(&v_cache, &[slots_u, max_context_u, head_dim_u])?;
    expect_view_shape(&out, &[tokens_u, q_heads_u, head_dim_u])?;
    let topk = if let Some(selected_view) = selected.as_ref() {
        if selected_view.rank() != 2 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        if selected_view.shape()[0] != tokens_u || selected_view.shape()[1] == 0 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        to_usize(selected_view.shape()[1])?
    } else {
        0
    };
    for input in [
        &q_view,
        &k_view,
        &v_view,
        &k_cache,
        &v_cache,
        &positions,
        &seq_slots,
        &query_lens,
    ] {
        if out.overlaps(input) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    if selected
        .as_ref()
        .is_some_and(|selected_view| out.overlaps(selected_view))
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens = to_usize(tokens_u)?;
    let slots = to_usize(slots_u)?;
    let max_context = to_usize(max_context_u)?;
    let head_dim = to_usize(head_dim_u)?;
    let q_heads = to_usize(q_heads_u)?;
    let locations = token_locations(
        &seq_slots,
        &query_lens,
        &positions,
        tokens,
        slots,
        max_context,
    )?;
    if tokens == 0 {
        return Ok(());
    }
    let inputs = AttentionInputs {
        q_view,
        k_view,
        v_view,
        k_cache,
        v_cache,
        out,
        selected,
        tokens,
        slots,
        max_context,
        head_dim,
        q_heads,
        topk,
        fp8_kv,
        dtype,
        locations,
    };
    compute_attention(args_ref, inputs)
}

fn validate_inputs(
    args_ref: &KestrelMistral5DsaAttentionArgs,
    [q_view, k_view, v_view, k_cache, v_cache, out]: [&crate::view::ViewRef; 6],
    selected: Option<&crate::view::ViewRef>,
    [positions, seq_slots, query_lens]: [&crate::view::ViewRef; 3],
    fp8_kv: bool,
) -> Result<u32, KestrelStatus> {
    require_float_dtype(q_view)?;
    require_float_dtype(k_view)?;
    require_float_dtype(v_view)?;
    require_float_dtype(k_cache)?;
    require_float_dtype(v_cache)?;
    require_float_dtype(out)?;
    let dtype = q_view.dtype();
    for view in [k_view, v_view, k_cache, v_cache, out] {
        if view.dtype() != dtype {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    if let Some(selected_view) = selected {
        require_dtype(selected_view, KESTREL_DTYPE_INT32)?;
    }
    require_dtype(positions, KESTREL_DTYPE_UINT32)?;
    require_dtype(seq_slots, KESTREL_DTYPE_UINT32)?;
    require_dtype(query_lens, KESTREL_DTYPE_UINT32)?;
    if args_ref.num_q_heads == 0
        || args_ref.num_kv_heads != 1
        || args_ref.head_dim == 0
        || !args_ref.softmax_scale.is_finite()
        || !args_ref.kv_cache_scale_floor.is_finite()
        || args_ref.kv_cache_scale_floor < 0.0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if fp8_kv && !args_ref.head_dim.is_multiple_of(128) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(dtype)
}

struct AttentionInputs {
    q_view: crate::view::ViewRef,
    k_view: crate::view::ViewRef,
    v_view: crate::view::ViewRef,
    k_cache: crate::view::ViewRef,
    v_cache: crate::view::ViewRef,
    out: crate::view::ViewRef,
    selected: Option<crate::view::ViewRef>,
    tokens: usize,
    slots: usize,
    max_context: usize,
    head_dim: usize,
    q_heads: usize,
    topk: usize,
    fp8_kv: bool,
    dtype: u32,
    locations: TokenLocations,
}

fn compute_attention(
    args_ref: &KestrelMistral5DsaAttentionArgs,
    inputs: AttentionInputs,
) -> Result<(), KestrelStatus> {
    let AttentionInputs {
        q_view,
        k_view,
        v_view,
        k_cache,
        v_cache,
        out,
        selected,
        tokens,
        slots,
        max_context,
        head_dim,
        q_heads,
        topk,
        fp8_kv,
        dtype,
        locations,
    } = inputs;
    let TokenLocations {
        positions: token_positions,
        slots: token_slots,
    } = locations;
    let q_values = q_view.read_f32()?;
    let k_values = k_view.read_f32()?;
    let v_values = v_view.read_f32()?;
    let mut k_cache_values = k_cache.read_f32()?;
    let mut v_cache_values = v_cache.read_f32()?;
    let cache_len = slots
        .checked_mul(max_context)
        .and_then(|rows| rows.checked_mul(head_dim))
        .ok_or(KESTREL_ERR_OUT_OF_MEMORY)?;
    if k_cache_values.len() != cache_len || v_cache_values.len() != cache_len {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let selected_values = match selected.as_ref() {
        Some(view) => Some(view.read_i32()?),
        None => None,
    };
    let mut out_values = try_vec_f32(
        tokens
            .checked_mul(q_heads)
            .and_then(|rows| rows.checked_mul(head_dim))
            .ok_or(KESTREL_ERR_OUT_OF_MEMORY)?,
    )?;
    let mut cache_row = try_vec_f32(head_dim)?;
    let mut candidates: Vec<usize> = Vec::new();
    let mut scores: Vec<f32> = Vec::new();

    for token in 0..tokens {
        let slot = token_slots[token];
        let position = token_positions[token];
        let k_start = token.checked_mul(head_dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let cache_row_base = (slot * max_context + position) * head_dim;
        if fp8_kv {
            quantize_fp8_row(
                &k_values[k_start..k_start + head_dim],
                args_ref.kv_cache_scale_floor,
                dtype,
                &mut cache_row,
            )?;
            k_cache_values[cache_row_base..cache_row_base + head_dim].copy_from_slice(&cache_row);
            quantize_fp8_row(
                &v_values[k_start..k_start + head_dim],
                args_ref.kv_cache_scale_floor,
                dtype,
                &mut cache_row,
            )?;
            v_cache_values[cache_row_base..cache_row_base + head_dim].copy_from_slice(&cache_row);
        } else {
            for d in 0..head_dim {
                k_cache_values[cache_row_base + d] =
                    round_cache_value(k_values[k_start + d], dtype);
                v_cache_values[cache_row_base + d] =
                    round_cache_value(v_values[k_start + d], dtype);
            }
        }

        select_candidates(
            &mut candidates,
            selected_values.as_deref(),
            token,
            topk,
            position,
        )?;
        let rows = CachedRows {
            slot,
            max_context,
            head_dim,
            k_cache_values: &k_cache_values,
            v_cache_values: &v_cache_values,
            scale: args_ref.softmax_scale,
        };
        rows.attend(
            &q_values,
            &mut out_values,
            &candidates,
            &mut scores,
            token * q_heads..(token + 1) * q_heads,
        )?;
    }
    out.write_f32(&out_values)?;
    k_cache.write_f32(&k_cache_values)?;
    v_cache.write_f32(&v_cache_values)
}

fn select_candidates(
    candidates: &mut Vec<usize>,
    selected_values: Option<&[i32]>,
    token: usize,
    topk: usize,
    position: usize,
) -> Result<(), KestrelStatus> {
    candidates.clear();
    if let Some(selected_values) = selected_values {
        let selected_base = token.checked_mul(topk).ok_or(KESTREL_ERR_INVALID_ARG)?;
        for offset in 0..topk {
            let index = selected_values[selected_base + offset];
            if index >= 0 {
                let index_usize = index as usize;
                if index_usize <= position {
                    candidates.push(index_usize);
                }
            }
        }
    } else {
        for j in 0..=position {
            candidates.push(j);
        }
    }
    Ok(())
}

struct CachedRows<'a> {
    slot: usize,
    max_context: usize,
    head_dim: usize,
    k_cache_values: &'a [f32],
    v_cache_values: &'a [f32],
    scale: f32,
}

impl CachedRows<'_> {
    fn attend(
        &self,
        q_values: &[f32],
        out_values: &mut [f32],
        candidates: &[usize],
        scores: &mut Vec<f32>,
        heads: std::ops::Range<usize>,
    ) -> Result<(), KestrelStatus> {
        let Self {
            slot,
            max_context,
            head_dim,
            k_cache_values,
            v_cache_values,
            scale,
        } = *self;
        for index in heads {
            let q_base = index * head_dim;
            let q_row = &q_values[q_base..q_base + head_dim];
            let out_base = index * head_dim;
            if candidates.is_empty() {
                for d in 0..head_dim {
                    out_values[out_base + d] = 0.0;
                }
                continue;
            }
            scores.clear();
            let mut max_score = f32::NEG_INFINITY;
            for &candidate in candidates {
                let row_base = (slot * max_context + candidate) * head_dim;
                let k_row = &k_cache_values[row_base..row_base + head_dim];
                let score = round_f32(dot_f64(q_row, k_row)?) * scale;
                scores.push(score);
                if score > max_score {
                    max_score = score;
                }
            }
            let mut weights = try_vec_f32(scores.len())?;
            let mut sum = 0.0f64;
            for (index, &score) in scores.iter().enumerate() {
                let weight = (f64::from(score) - f64::from(max_score)).exp();
                weights[index] = round_f32(weight);
                sum += weight;
            }
            if sum == 0.0 {
                for d in 0..head_dim {
                    out_values[out_base + d] = 0.0;
                }
                continue;
            }
            let mut acc = try_vec_f32(head_dim)?;
            for (index, &candidate) in candidates.iter().enumerate() {
                let probability = f64::from(weights[index]) / sum;
                let row_base = (slot * max_context + candidate) * head_dim;
                let v_row = &v_cache_values[row_base..row_base + head_dim];
                for d in 0..head_dim {
                    acc[d] = round_f32(f64::from(acc[d]) + probability * f64::from(v_row[d]));
                }
            }
            out_values[out_base..out_base + head_dim].copy_from_slice(&acc);
        }
        Ok(())
    }
}

fn quantize_fp8_row(
    input: &[f32],
    scale_floor: f32,
    dtype: u32,
    out: &mut [f32],
) -> Result<(), KestrelStatus> {
    let head_dim = input.len();
    if out.len() != head_dim || !head_dim.is_multiple_of(128) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let amax_floor = 448.0f32 * scale_floor;
    for group_start in (0..head_dim).step_by(128) {
        let group = &input[group_start..group_start + 128];
        let mut amax = amax_floor;
        for &value in group {
            amax = amax.max(value.abs());
        }
        let scale = upward_pow2_scale(amax);
        let quant_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        for index in 0..128 {
            let encoded = e4m3_encode(group[index] * quant_scale);
            out[group_start + index] = round_cache_value(e4m3_decode(encoded) * scale, dtype);
        }
    }
    Ok(())
}

pub(crate) unsafe extern "C" fn api_dsa_attention(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5DsaAttentionArgs,
) -> KestrelStatus {
    super::api_guard(|| unsafe { dsa_attention_impl(context, stream, args) })
}
