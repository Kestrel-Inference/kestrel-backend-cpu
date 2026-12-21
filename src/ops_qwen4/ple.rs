use crate::dtype::round_f32;
use crate::matrix::dot_f64;
use core::mem::size_of;

use kestrel_backend_abi::*;
use kestrel_model_qwen4_ext::{KestrelPleEmbeddedArgs, KestrelPleForwardArgs};

use crate::dtype::require_float_dtype;
use crate::util::{guard, try_vec_f32, try_vec_u32};
use crate::view::{ViewRef, parse_required_view};

use super::math::{
    causal_conv_step, grouped_rms_norm, row_slice, row_slice_mut, sigmoid_f32, silu_f32,
};
use super::{
    WeightRef, expect_view_shape, expect_weight_shape, to_usize, validate_context_stream,
    weight_ref,
};

const GATE_EPS: f32 = 1e-6;

fn signed_sqrt_gate(value: f32) -> f32 {
    if value.is_nan() {
        return value;
    }
    let sign = if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        0.0
    };
    sign * value.abs().max(GATE_EPS).sqrt()
}

struct PleGeometry {
    tokens: usize,
    num_slots: usize,
    hc: usize,
    hidden: usize,
    channel: usize,
    embed_dim: usize,
    kernel: usize,
    dilation: usize,
    history: usize,
}

struct PleGeometryDims {
    hc_count: u32,
    hidden_size: u32,
    embed_dim: u64,
    ple_conv_kernel: u32,
    conv_dilation: u32,
    eps: f32,
}

struct PleSeqData {
    slot_values: Vec<u32>,
    lens_values: Vec<u32>,
    num_seqs: usize,
}

struct PleCommonViews<'a> {
    out: &'a ViewRef,
    norm_key: &'a ViewRef,
    norm_query: &'a ViewRef,
    norm_conv: &'a ViewRef,
    conv_weight: &'a ViewRef,
    seq_slots: &'a ViewRef,
    query_lens: &'a ViewRef,
}

struct PleComputeInputs<'a> {
    geometry: &'a PleGeometry,
    seq: &'a PleSeqData,
    eps: f32,
    embeddings: &'a [f32],
    key_weight: &'a WeightRef<'a>,
    value_weight: &'a WeightRef<'a>,
    hyper: &'a ViewRef,
    norm_key: &'a ViewRef,
    norm_query: &'a ViewRef,
    norm_conv: &'a ViewRef,
    conv_weight: &'a ViewRef,
    out: &'a ViewRef,
    conv_state: &'a ViewRef,
}

fn parse_geometry(
    dims: &PleGeometryDims,
    hyper: &ViewRef,
    conv_state: &ViewRef,
    key_weight: &WeightRef<'_>,
    value_weight: &WeightRef<'_>,
) -> Result<PleGeometry, KestrelStatus> {
    if dims.hc_count == 0
        || dims.hidden_size == 0
        || dims.embed_dim == 0
        || dims.ple_conv_kernel == 0
        || dims.conv_dilation == 0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if !dims.eps.is_finite() || dims.eps < 0.0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let hc = dims.hc_count as u64;
    let hidden = dims.hidden_size as u64;
    let channel = hc.checked_mul(hidden).ok_or(KESTREL_ERR_INVALID_ARG)?;
    let kernel = dims.ple_conv_kernel as u64;
    let dilation = dims.conv_dilation as u64;
    let history = (kernel - 1)
        .checked_mul(dilation)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if hyper.rank() != 2 || conv_state.rank() != 3 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens = hyper.shape()[0];
    let num_slots = conv_state.shape()[0];
    expect_view_shape(hyper, &[tokens, channel])?;
    expect_view_shape(conv_state, &[num_slots, channel, history])?;
    expect_weight_shape(key_weight, channel, dims.embed_dim)?;
    expect_weight_shape(value_weight, hidden, dims.embed_dim)?;
    Ok(PleGeometry {
        tokens: to_usize(tokens)?,
        num_slots: to_usize(num_slots)?,
        hc: to_usize(hc)?,
        hidden: to_usize(hidden)?,
        channel: to_usize(channel)?,
        embed_dim: to_usize(dims.embed_dim)?,
        kernel: to_usize(kernel)?,
        dilation: to_usize(dilation)?,
        history: to_usize(history)?,
    })
}

fn validate_float_views(primary: &ViewRef, others: &[&ViewRef]) -> Result<(), KestrelStatus> {
    require_float_dtype(primary)?;
    for view in others {
        require_float_dtype(view)?;
        if view.dtype() != primary.dtype() {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    Ok(())
}

fn validate_common_views(
    geometry: &PleGeometry,
    views: &PleCommonViews<'_>,
) -> Result<PleSeqData, KestrelStatus> {
    let tokens_u64 = geometry.tokens as u64;
    let channel_u64 = geometry.channel as u64;
    let kernel_u64 = geometry.kernel as u64;
    let slots_u64 = geometry.num_slots as u64;
    expect_view_shape(views.out, &[tokens_u64, channel_u64])?;
    expect_view_shape(views.norm_key, &[channel_u64])?;
    expect_view_shape(views.norm_query, &[channel_u64])?;
    expect_view_shape(views.norm_conv, &[channel_u64])?;
    expect_view_shape(views.conv_weight, &[channel_u64, kernel_u64])?;
    if views.seq_slots.rank() != 1 || views.query_lens.rank() != 1 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let num_seqs_u64 = views.seq_slots.shape()[0];
    expect_view_shape(views.query_lens, &[num_seqs_u64])?;
    let slot_values = views.seq_slots.read_u32()?;
    let lens_values = views.query_lens.read_u32()?;
    let num_seqs = to_usize(num_seqs_u64)?;
    if slot_values.len() != num_seqs || lens_values.len() != num_seqs {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    for &slot in &slot_values {
        if (slot as u64) >= slots_u64 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let mut sorted_slots = try_vec_u32(num_seqs)?;
    sorted_slots.copy_from_slice(&slot_values);
    sorted_slots.sort_unstable();
    if sorted_slots
        .iter()
        .zip(sorted_slots.iter().skip(1))
        .any(|(left, right)| left == right)
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut total_tokens = 0u64;
    for &length in &lens_values {
        total_tokens = total_tokens
            .checked_add(length as u64)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
    }
    if total_tokens != tokens_u64 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(PleSeqData {
        slot_values,
        lens_values,
        num_seqs,
    })
}

fn gather_embeddings(
    ngram_values: &[u32],
    table_weight: &WeightRef<'_>,
    geometry: &PleGeometry,
    ngram_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>, KestrelStatus> {
    let embed_len = geometry
        .tokens
        .checked_mul(geometry.embed_dim)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let mut embeddings = try_vec_f32(embed_len)?;
    for token in 0..geometry.tokens {
        for head in 0..ngram_heads {
            let ngram_index = token
                .checked_mul(ngram_heads)
                .and_then(|base| base.checked_add(head))
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let row = to_usize(
                *ngram_values
                    .get(ngram_index)
                    .ok_or(KESTREL_ERR_INVALID_ARG)? as u64,
            )?;
            let head_offset = head.checked_mul(head_dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let dst_start = token
                .checked_mul(geometry.embed_dim)
                .and_then(|base| base.checked_add(head_offset))
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let dst = row_slice_mut(&mut embeddings, dst_start, head_dim)?;
            table_weight.write_row_f32(row, dst)?;
        }
    }
    Ok(embeddings)
}

fn compute_and_write(inputs: &PleComputeInputs<'_>) -> Result<(), KestrelStatus> {
    let geometry = inputs.geometry;
    let seq = inputs.seq;
    let hyper_values = inputs.hyper.read_f32()?;
    let conv_weight_values = inputs.conv_weight.read_f32()?;
    let mut conv_state_values = inputs.conv_state.read_f32()?;
    let (gated, gated_normed) = project_gate(inputs, &hyper_values)?;
    let gated_len = gated_normed.len();
    let mut out_values = try_vec_f32(gated_len)?;
    let mut token_index = 0usize;
    for seq_index in 0..seq.num_seqs {
        let slot = to_usize(seq.slot_values[seq_index] as u64)?;
        let seq_len = to_usize(seq.lens_values[seq_index] as u64)?;
        let conv_slot_base = slot
            .checked_mul(geometry.channel)
            .and_then(|base| base.checked_mul(geometry.history))
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        for _ in 0..seq_len {
            if token_index >= geometry.tokens {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            let token_base = token_index
                .checked_mul(geometry.channel)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let hyper_row = row_slice(&hyper_values, token_base, geometry.channel)?;
            let gated_row = row_slice(&gated, token_base, geometry.channel)?;
            let normed_row = row_slice(&gated_normed, token_base, geometry.channel)?;
            let out_row = row_slice_mut(&mut out_values, token_base, geometry.channel)?;
            for channel in 0..geometry.channel {
                let weight_row = row_slice(
                    &conv_weight_values,
                    channel
                        .checked_mul(geometry.kernel)
                        .ok_or(KESTREL_ERR_INVALID_ARG)?,
                    geometry.kernel,
                )?;
                let hist_start = channel
                    .checked_mul(geometry.history)
                    .and_then(|offset| conv_slot_base.checked_add(offset))
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let history = row_slice_mut(&mut conv_state_values, hist_start, geometry.history)?;
                let current = *normed_row.get(channel).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let conv_value = causal_conv_step(
                    weight_row,
                    history,
                    current,
                    geometry.kernel,
                    geometry.dilation,
                )?;
                let silu_conv = silu_f32(conv_value);
                let hyper_value = *hyper_row.get(channel).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let gated_value = *gated_row.get(channel).ok_or(KESTREL_ERR_INVALID_ARG)?;
                *out_row.get_mut(channel).ok_or(KESTREL_ERR_INVALID_ARG)? =
                    hyper_value + gated_value + silu_conv;
            }
            token_index += 1;
        }
    }
    if token_index != geometry.tokens {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    inputs.out.write_f32(&out_values)?;
    inputs.conv_state.write_f32(&conv_state_values)?;
    Ok(())
}

fn project_gate(
    inputs: &PleComputeInputs<'_>,
    hyper_values: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), KestrelStatus> {
    let geometry = inputs.geometry;
    let embed_len = geometry
        .tokens
        .checked_mul(geometry.embed_dim)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if inputs.embeddings.len() != embed_len {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let norm_key_values = inputs.norm_key.read_f32()?;
    let norm_query_values = inputs.norm_query.read_f32()?;
    let norm_conv_values = inputs.norm_conv.read_f32()?;
    let key = inputs
        .key_weight
        .matmul_rows(inputs.embeddings, geometry.tokens)?;
    let value = inputs
        .value_weight
        .matmul_rows(inputs.embeddings, geometry.tokens)?;
    let k_norm = grouped_rms_norm(
        &key,
        geometry.tokens,
        geometry.hc,
        geometry.hidden,
        &norm_key_values,
        inputs.eps,
    )?;
    let q_norm = grouped_rms_norm(
        hyper_values,
        geometry.tokens,
        geometry.hc,
        geometry.hidden,
        &norm_query_values,
        inputs.eps,
    )?;
    let gated_len = geometry
        .tokens
        .checked_mul(geometry.channel)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let mut gated = try_vec_f32(gated_len)?;
    let inv_sqrt_hidden = 1.0 / (geometry.hidden as f64).sqrt();
    for token in 0..geometry.tokens {
        let token_channel = token
            .checked_mul(geometry.channel)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let token_value = token
            .checked_mul(geometry.hidden)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        for stream in 0..geometry.hc {
            let group_offset = stream
                .checked_mul(geometry.hidden)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let k_row = row_slice(
                &k_norm,
                token_channel
                    .checked_add(group_offset)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?,
                geometry.hidden,
            )?;
            let q_row = row_slice(
                &q_norm,
                token_channel
                    .checked_add(group_offset)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?,
                geometry.hidden,
            )?;
            let gate_raw = round_f32(dot_f64(k_row, q_row)? * inv_sqrt_hidden);
            let gate_sigmoid = sigmoid_f32(signed_sqrt_gate(gate_raw));
            let shared_start = token_channel
                .checked_add(group_offset)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let gated_row = row_slice_mut(&mut gated, shared_start, geometry.hidden)?;
            for dim in 0..geometry.hidden {
                let value_value = *value
                    .get(
                        token_value
                            .checked_add(dim)
                            .ok_or(KESTREL_ERR_INVALID_ARG)?,
                    )
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                *gated_row.get_mut(dim).ok_or(KESTREL_ERR_INVALID_ARG)? =
                    gate_sigmoid * value_value;
            }
        }
    }
    let gated_normed = grouped_rms_norm(
        &gated,
        geometry.tokens,
        geometry.hc,
        geometry.hidden,
        &norm_conv_values,
        inputs.eps,
    )?;
    Ok((gated, gated_normed))
}

pub(crate) unsafe fn ple_forward_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelPleForwardArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelPleForwardArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let hyper = unsafe { parse_required_view(&args_ref.hyper)? };
    let ngram_rows = unsafe { parse_required_view(&args_ref.ngram_rows)? };
    let norm_key = unsafe { parse_required_view(&args_ref.norm_key)? };
    let norm_query = unsafe { parse_required_view(&args_ref.norm_query)? };
    let norm_conv = unsafe { parse_required_view(&args_ref.norm_conv)? };
    let conv_weight = unsafe { parse_required_view(&args_ref.conv_weight)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    let conv_state = unsafe { parse_required_view(&args_ref.conv_state)? };
    let seq_slots = unsafe { parse_required_view(&args_ref.seq_slots)? };
    let query_lens = unsafe { parse_required_view(&args_ref.query_lens)? };
    validate_float_views(
        &hyper,
        &[
            &norm_key,
            &norm_query,
            &norm_conv,
            &conv_weight,
            &out,
            &conv_state,
        ],
    )?;
    if ngram_rows.dtype() != KESTREL_DTYPE_UINT32
        || seq_slots.dtype() != KESTREL_DTYPE_UINT32
        || query_lens.dtype() != KESTREL_DTYPE_UINT32
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let key_weight = unsafe { weight_ref(args_ref.key_weight)? };
    let value_weight = unsafe { weight_ref(args_ref.value_weight)? };
    let table_weight = unsafe { weight_ref(args_ref.table_weight)? };
    let ngram_heads_u64 = args_ref.ngram_heads as u64;
    let head_dim_u64 = args_ref.head_dim_per_ngram as u64;
    let embed_dim_u64 = ngram_heads_u64
        .checked_mul(head_dim_u64)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let geometry = parse_geometry(
        &PleGeometryDims {
            hc_count: args_ref.hc_count,
            hidden_size: args_ref.hidden_size,
            embed_dim: embed_dim_u64,
            ple_conv_kernel: args_ref.ple_conv_kernel,
            conv_dilation: args_ref.conv_dilation,
            eps: args_ref.eps,
        },
        &hyper,
        &conv_state,
        &key_weight,
        &value_weight,
    )?;
    if table_weight.cols != to_usize(head_dim_u64)? {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if ngram_rows.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    expect_view_shape(&ngram_rows, &[geometry.tokens as u64, ngram_heads_u64])?;
    let seq = validate_common_views(
        &geometry,
        &PleCommonViews {
            out: &out,
            norm_key: &norm_key,
            norm_query: &norm_query,
            norm_conv: &norm_conv,
            conv_weight: &conv_weight,
            seq_slots: &seq_slots,
            query_lens: &query_lens,
        },
    )?;
    if geometry.tokens == 0 {
        return Ok(());
    }
    let ngram_values = ngram_rows.read_u32()?;
    let ngram_heads = to_usize(ngram_heads_u64)?;
    let expected_ngram_count = geometry
        .tokens
        .checked_mul(ngram_heads)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if ngram_values.len() != expected_ngram_count {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let table_rows_u64 = table_weight.rows as u64;
    for &row in &ngram_values {
        if (row as u64) >= table_rows_u64 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let head_dim = to_usize(head_dim_u64)?;
    let embeddings = gather_embeddings(
        &ngram_values,
        &table_weight,
        &geometry,
        ngram_heads,
        head_dim,
    )?;
    compute_and_write(&PleComputeInputs {
        geometry: &geometry,
        seq: &seq,
        eps: args_ref.eps,
        embeddings: &embeddings,
        key_weight: &key_weight,
        value_weight: &value_weight,
        hyper: &hyper,
        norm_key: &norm_key,
        norm_query: &norm_query,
        norm_conv: &norm_conv,
        conv_weight: &conv_weight,
        out: &out,
        conv_state: &conv_state,
    })
}

pub(crate) unsafe fn ple_forward_embedded_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelPleEmbeddedArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelPleEmbeddedArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let hyper = unsafe { parse_required_view(&args_ref.hyper)? };
    let embeddings_view = unsafe { parse_required_view(&args_ref.embeddings)? };
    let norm_key = unsafe { parse_required_view(&args_ref.norm_key)? };
    let norm_query = unsafe { parse_required_view(&args_ref.norm_query)? };
    let norm_conv = unsafe { parse_required_view(&args_ref.norm_conv)? };
    let conv_weight = unsafe { parse_required_view(&args_ref.conv_weight)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    let conv_state = unsafe { parse_required_view(&args_ref.conv_state)? };
    let seq_slots = unsafe { parse_required_view(&args_ref.seq_slots)? };
    let query_lens = unsafe { parse_required_view(&args_ref.query_lens)? };
    validate_float_views(
        &hyper,
        &[
            &embeddings_view,
            &norm_key,
            &norm_query,
            &norm_conv,
            &conv_weight,
            &out,
            &conv_state,
        ],
    )?;
    if seq_slots.dtype() != KESTREL_DTYPE_UINT32 || query_lens.dtype() != KESTREL_DTYPE_UINT32 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let key_weight = unsafe { weight_ref(args_ref.key_weight)? };
    let value_weight = unsafe { weight_ref(args_ref.value_weight)? };
    let embed_dim_u64 = u64::from(args_ref.ple_embed_dim);
    let geometry = parse_geometry(
        &PleGeometryDims {
            hc_count: args_ref.hc_count,
            hidden_size: args_ref.hidden_size,
            embed_dim: embed_dim_u64,
            ple_conv_kernel: args_ref.ple_conv_kernel,
            conv_dilation: args_ref.conv_dilation,
            eps: args_ref.eps,
        },
        &hyper,
        &conv_state,
        &key_weight,
        &value_weight,
    )?;
    if embeddings_view.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    expect_view_shape(&embeddings_view, &[geometry.tokens as u64, embed_dim_u64])?;
    let seq = validate_common_views(
        &geometry,
        &PleCommonViews {
            out: &out,
            norm_key: &norm_key,
            norm_query: &norm_query,
            norm_conv: &norm_conv,
            conv_weight: &conv_weight,
            seq_slots: &seq_slots,
            query_lens: &query_lens,
        },
    )?;
    if geometry.tokens == 0 {
        return Ok(());
    }
    let embeddings = embeddings_view.read_f32()?;
    compute_and_write(&PleComputeInputs {
        geometry: &geometry,
        seq: &seq,
        eps: args_ref.eps,
        embeddings: &embeddings,
        key_weight: &key_weight,
        value_weight: &value_weight,
        hyper: &hyper,
        norm_key: &norm_key,
        norm_query: &norm_query,
        norm_conv: &norm_conv,
        conv_weight: &conv_weight,
        out: &out,
        conv_state: &conv_state,
    })
}

pub(crate) unsafe extern "C" fn api_ple_forward(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelPleForwardArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { ple_forward_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}

pub(crate) unsafe extern "C" fn api_ple_forward_embedded(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelPleEmbeddedArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { ple_forward_embedded_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
