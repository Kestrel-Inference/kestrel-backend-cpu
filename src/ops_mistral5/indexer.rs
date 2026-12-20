use kestrel_backend_abi::*;
use kestrel_model_mistral5_ext::*;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::util::try_vec_f32;
use crate::view::parse_required_view;

use super::math::{
    dot_f64, e4m3_decode, e4m3_encode, layer_norm, parse_positions, parse_sequences,
    select_topk_indices, upward_pow2_scale,
};
use super::{
    check_args_header, expect_view_shape, expect_weight_shape, round_cache_value,
    validate_context_stream, weight_ref,
};

pub(crate) unsafe fn dsa_indexer_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5DsaIndexerArgs,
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
        KESTREL_MISTRAL5_DSA_INDEXER_FLAG_FP8_INDEXER,
    )?;
    let fp8_indexer = args_ref.flags & KESTREL_MISTRAL5_DSA_INDEXER_FLAG_FP8_INDEXER != 0;
    let hidden = unsafe { parse_required_view(&args_ref.hidden)? };
    let q_norm_w = unsafe { parse_required_view(&args_ref.q_input_norm_weight)? };
    let q_norm_b = unsafe { parse_required_view(&args_ref.q_input_norm_bias)? };
    let k_norm_w = unsafe { parse_required_view(&args_ref.k_norm_weight)? };
    let k_norm_b = unsafe { parse_required_view(&args_ref.k_norm_bias)? };
    let k_cache = unsafe { parse_required_view(&args_ref.k_cache)? };
    let positions = unsafe { parse_required_view(&args_ref.positions)? };
    let seq_slots = unsafe { parse_required_view(&args_ref.seq_slots)? };
    let query_lens = unsafe { parse_required_view(&args_ref.query_lens)? };
    let selected_out = unsafe { parse_required_view(&args_ref.selected_out)? };

    require_float_dtype(&hidden)?;
    require_float_dtype(&q_norm_w)?;
    require_float_dtype(&q_norm_b)?;
    require_float_dtype(&k_norm_w)?;
    require_float_dtype(&k_norm_b)?;
    require_float_dtype(&k_cache)?;
    require_dtype(&selected_out, KESTREL_DTYPE_INT32)?;
    let dtype = hidden.dtype();
    for view in [&q_norm_w, &q_norm_b, &k_norm_w, &k_norm_b, &k_cache] {
        if view.dtype() != dtype {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    if args_ref.num_heads == 0
        || args_ref.index_head_dim == 0
        || args_ref.topk == 0
        || !args_ref.norm_eps.is_finite()
        || args_ref.norm_eps <= 0.0
        || !args_ref.q_amax_floor.is_finite()
        || args_ref.q_amax_floor < 0.0
        || !args_ref.k_amax_floor.is_finite()
        || args_ref.k_amax_floor < 0.0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let heads_u = u64::from(args_ref.num_heads);
    let head_dim_u = u64::from(args_ref.index_head_dim);
    let topk_u = u64::from(args_ref.topk);
    let q_width = heads_u
        .checked_mul(head_dim_u)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if hidden.rank() != 2 || k_cache.rank() != 3 || selected_out.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens_u = hidden.shape()[0];
    let hidden_u = hidden.shape()[1];
    let slots_u = k_cache.shape()[0];
    let max_context_u = k_cache.shape()[1];
    if hidden_u == 0 || slots_u == 0 || max_context_u == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    expect_view_shape(&hidden, &[tokens_u, hidden_u])?;
    expect_view_shape(&q_norm_w, &[hidden_u])?;
    expect_view_shape(&q_norm_b, &[hidden_u])?;
    expect_view_shape(&k_norm_w, &[head_dim_u])?;
    expect_view_shape(&k_norm_b, &[head_dim_u])?;
    expect_view_shape(&k_cache, &[slots_u, max_context_u, head_dim_u])?;
    expect_view_shape(&selected_out, &[tokens_u, topk_u])?;

    let wq_b = unsafe { weight_ref(args_ref.wq_b_weight)? };
    let wk = unsafe { weight_ref(args_ref.wk_weight)? };
    let weights_proj = unsafe { weight_ref(args_ref.weights_proj_weight)? };
    expect_weight_shape(&wq_b, q_width, hidden_u)?;
    expect_weight_shape(&wk, head_dim_u, hidden_u)?;
    expect_weight_shape(&weights_proj, heads_u, hidden_u)?;

    for input in [
        &hidden,
        &q_norm_w,
        &q_norm_b,
        &k_norm_w,
        &k_norm_b,
        &k_cache,
        &positions,
        &seq_slots,
        &query_lens,
    ] {
        if selected_out.overlaps(input) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let tokens = super::to_usize(tokens_u)?;
    let hidden_size = super::to_usize(hidden_u)?;
    let max_context = super::to_usize(max_context_u)?;
    let head_dim = super::to_usize(head_dim_u)?;
    let heads = super::to_usize(heads_u)?;
    let topk = super::to_usize(topk_u)?;
    let slots = super::to_usize(slots_u)?;
    let sequences = parse_sequences(&seq_slots, &query_lens, tokens, slots)?;
    let token_positions = parse_positions(&positions, tokens, max_context)?;
    let mut token_slots = vec![0usize; tokens];
    for &(slot, start, len) in &sequences {
        let slot_usize = slot as usize;
        let mut previous: Option<usize> = None;
        for token in start..start + len {
            let position = token_positions[token];
            if previous.is_some_and(|prev| position <= prev) {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            previous = Some(position);
            token_slots[token] = slot_usize;
        }
    }
    if tokens == 0 {
        return Ok(());
    }

    let hidden_values = hidden.read_f32()?;
    let q_norm_weight = q_norm_w.read_f32()?;
    let q_norm_bias = q_norm_b.read_f32()?;
    let k_norm_weight = k_norm_w.read_f32()?;
    let k_norm_bias = k_norm_b.read_f32()?;
    let cache_len = slots
        .checked_mul(max_context)
        .and_then(|rows| rows.checked_mul(head_dim))
        .ok_or(KESTREL_ERR_OUT_OF_MEMORY)?;
    let mut cache_values = k_cache.read_f32()?;
    if cache_values.len() != cache_len {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let weights_scale = if fp8_indexer {
        let scale = (head_dim as f64).powf(-0.5) * (heads as f64).powf(-0.5);
        scale as f32
    } else {
        ((head_dim as f64).powf(-0.5) * (heads as f64).powf(-0.5)) as f32
    };
    let mut selected_values =
        vec![-1i32; tokens.checked_mul(topk).ok_or(KESTREL_ERR_OUT_OF_MEMORY)?];
    let mut q_val = try_vec_f32(q_width as usize)?;
    let mut w_out = try_vec_f32(heads)?;
    let mut k_quant_row = try_vec_f32(head_dim)?;
    let mut logits = try_vec_f32(max_context)?;

    for token in 0..tokens {
        let slot = token_slots[token];
        let position = token_positions[token];
        let x_start = token
            .checked_mul(hidden_size)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let x = &hidden_values[x_start..x_start + hidden_size];
        let qn = layer_norm(x, &q_norm_weight, &q_norm_bias, args_ref.norm_eps)?;
        let q_raw = wq_b.matmul_rows(&qn, 1)?;
        let k_raw = wk.matmul_rows(x, 1)?;
        let w_raw = weights_proj.matmul_rows(x, 1)?;
        let k_norm = layer_norm(&k_raw, &k_norm_weight, &k_norm_bias, args_ref.norm_eps)?;

        if fp8_indexer {
            for head in 0..heads {
                let base = head * head_dim;
                let slice = &q_raw[base..base + head_dim];
                let mut amax = args_ref.q_amax_floor;
                for &value in slice {
                    amax = amax.max(value.abs());
                }
                let scale = upward_pow2_scale(amax);
                let quant_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
                for d in 0..head_dim {
                    let encoded = e4m3_encode(slice[d] * quant_scale);
                    q_val[base + d] = e4m3_decode(encoded);
                }
                w_out[head] = w_raw[head] * scale * weights_scale;
            }
            let mut amax = args_ref.k_amax_floor;
            for &value in &k_norm {
                amax = amax.max(value.abs());
            }
            let scale = upward_pow2_scale(amax);
            let quant_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            for d in 0..head_dim {
                let encoded = e4m3_encode(k_norm[d] * quant_scale);
                k_quant_row[d] = round_cache_value(e4m3_decode(encoded) * scale, dtype);
            }
        } else {
            q_val[..q_width as usize].copy_from_slice(&q_raw);
            for head in 0..heads {
                w_out[head] = w_raw[head] * weights_scale;
            }
            for d in 0..head_dim {
                k_quant_row[d] = round_cache_value(k_norm[d], dtype);
            }
        }
        let cache_row_base = (slot * max_context + position) * head_dim;
        cache_values[cache_row_base..cache_row_base + head_dim]
            .copy_from_slice(&k_quant_row[..head_dim]);
        for (j, logit) in logits.iter_mut().take(position + 1).enumerate() {
            let row_base = (slot * max_context + j) * head_dim;
            let row = &cache_values[row_base..row_base + head_dim];
            let mut score = 0.0f64;
            for head in 0..heads {
                let q_head = &q_val[head * head_dim..head * head_dim + head_dim];
                let dot = dot_f64(row, q_head)? as f32;
                let relu = dot.max(0.0);
                score += f64::from(relu) * f64::from(w_out[head]);
            }
            *logit = score as f32;
        }
        let candidates = (position + 1).min(topk);
        let order = select_topk_indices(&logits[..=position], candidates);
        let row_base = token * topk;
        for (rank, &index) in order.iter().enumerate() {
            selected_values[row_base + rank] =
                i32::try_from(index).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        }
    }
    k_cache.write_f32(&cache_values)?;
    selected_out.write_i32(&selected_values)
}

pub(crate) unsafe extern "C" fn api_dsa_indexer(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5DsaIndexerArgs,
) -> KestrelStatus {
    super::api_guard(|| unsafe { dsa_indexer_impl(context, stream, args) })
}
