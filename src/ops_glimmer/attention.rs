use crate::dtype::round_f32;
use kestrel_backend_abi::*;

use crate::dtype::require_dtype;
use crate::util::try_vec_f32;
use crate::view::{parse_required_view, parse_view};

use super::kv_quant::dequantize_row;
use super::{
    QuantLayout, check_args_header, ensure_no_output_alias, expect_shape,
    require_float_compute_views, require_owned, require_u8_cache, require_u32, to_usize,
    validate_context_stream,
};
use kestrel_model_glimmer_ext::*;

struct AttentionScratch<'a> {
    scratch_k: &'a mut [f32],
    scratch_v: &'a mut [f32],
    scores: &'a mut Vec<f64>,
    accum: &'a mut [f64],
}

fn try_vec_f64(len: usize) -> Result<Vec<f64>, KestrelStatus> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    values.resize(len, 0.0);
    Ok(values)
}

struct AttentionCtx<'a> {
    q: &'a [f32],
    k_cache: &'a [u8],
    v_cache: &'a [u8],
    block_table: &'a [i32],
    layout: &'a QuantLayout,
    max_blocks: usize,
    num_blocks: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    group: usize,
    block_size: usize,
    head_dim: usize,
    scale: f64,
    window: Option<u64>,
}

impl AttentionCtx<'_> {
    fn cache_row<'a>(
        &self,
        cache: &'a [u8],
        seq_row: usize,
        kvh: usize,
        position: u64,
    ) -> Result<&'a [u8], KestrelStatus> {
        let block_size = u64::try_from(self.block_size).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let block_pos =
            usize::try_from(position / block_size).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let offset = usize::try_from(position % block_size).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        if block_pos >= self.max_blocks {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let table_index = seq_row
            .checked_add(block_pos)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let block_id = *self
            .block_table
            .get(table_index)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        if block_id < 0 || block_id as usize >= self.num_blocks {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let (start, end) = self.layout.row_offset(
            block_id as usize,
            offset,
            self.block_size,
            self.num_kv_heads,
            kvh,
        )?;
        cache.get(start..end).ok_or(KESTREL_ERR_INVALID_ARG)
    }

    fn attend_token(
        &self,
        out_values: &mut [f32],
        seq_row: usize,
        token: usize,
        abs_pos: u64,
        scratch: AttentionScratch<'_>,
    ) -> Result<(), KestrelStatus> {
        let AttentionScratch {
            scratch_k,
            scratch_v,
            scores,
            accum,
        } = scratch;

        let lower = match self.window {
            Some(window) => abs_pos.saturating_add(1).saturating_sub(window),
            None => 0,
        };
        let upper = abs_pos.saturating_add(1);
        for head in 0..self.num_q_heads {
            let kvh = head / self.group;
            let q_base = (token * self.num_q_heads + head) * self.head_dim;
            let out_base = (token * self.num_q_heads + head) * self.head_dim;
            if upper <= lower {
                for dim in 0..self.head_dim {
                    out_values[out_base + dim] = 0.0;
                }
                continue;
            }
            let q_row = self
                .q
                .get(q_base..q_base + self.head_dim)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let count = usize::try_from(upper - lower).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
            scores.clear();
            if scores.capacity() < count {
                scores
                    .try_reserve_exact(count)
                    .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
            }
            for position in lower..upper {
                let k_row = self.cache_row(self.k_cache, seq_row, kvh, position)?;
                dequantize_row(k_row, scratch_k, self.layout)?;
                let mut dot = 0.0f64;
                for dim in 0..self.head_dim {
                    dot += f64::from(q_row[dim]) * f64::from(scratch_k[dim]);
                }
                scores.push(dot * self.scale);
            }
            let sum = crate::ops_attention::attention_weights(scores);
            accum.fill(0.0);
            for (offset, &raw_score) in scores.iter().enumerate() {
                let weight = raw_score / sum;
                if weight == 0.0 {
                    continue;
                }
                let position = lower + offset as u64;
                let v_row = self.cache_row(self.v_cache, seq_row, kvh, position)?;
                dequantize_row(v_row, scratch_v, self.layout)?;
                for dim in 0..self.head_dim {
                    accum[dim] += weight * f64::from(scratch_v[dim]);
                }
            }
            for dim in 0..self.head_dim {
                out_values[out_base + dim] = round_f32(accum[dim]);
            }
        }
        Ok(())
    }
}

fn paged_attention_quant_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelGlimmerPagedAttentionQuantArgs,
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
        KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL,
    )?;
    if args_ref.flags != KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let q_view = unsafe { parse_required_view(&args_ref.q)? };
    let k_cache = unsafe { parse_required_view(&args_ref.k_cache)? };
    let v_cache = unsafe { parse_required_view(&args_ref.v_cache)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    let block_table = unsafe { parse_required_view(&args_ref.block_table)? };
    let seq_lens_view = unsafe { parse_required_view(&args_ref.seq_lens)? };
    let query_view = unsafe { parse_view(&args_ref.query_lens)? };
    for view in [
        &q_view,
        &k_cache,
        &v_cache,
        &out,
        &block_table,
        &seq_lens_view,
    ] {
        require_owned(view, context)?;
    }
    if let Some(query) = query_view.as_ref() {
        require_owned(query, context)?;
    }
    require_float_compute_views(&[&q_view, &out])?;
    require_u8_cache(&k_cache)?;
    require_u8_cache(&v_cache)?;
    require_dtype(&block_table, KESTREL_DTYPE_INT32)?;
    require_u32(&seq_lens_view)?;
    if let Some(query) = query_view.as_ref() {
        require_u32(query)?;
    }
    let layout = validate_geometry(
        args_ref,
        [
            &q_view,
            &k_cache,
            &v_cache,
            &out,
            &block_table,
            &seq_lens_view,
        ],
    )?;

    let block_size = u64::from(args_ref.block_size);
    let num_blocks = u64::from(args_ref.num_blocks);
    let tokens_u = q_view.shape()[0];
    if block_table.shape()[1] == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let query_view = query_view.as_ref();
    ensure_no_output_alias(
        &[&out],
        &[&q_view, &k_cache, &v_cache, &block_table, &seq_lens_view],
    )?;
    if let Some(query) = query_view
        && out.overlaps(query)
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if k_cache.overlaps(&v_cache) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let num_tokens = to_usize(tokens_u)?;
    let batch = crate::ops_attention::batch::PagedBatch::read(
        &block_table,
        &seq_lens_view,
        query_view,
        tokens_u,
        block_size,
        num_blocks,
    )?;
    if num_tokens == 0 {
        return Ok(());
    }
    compute_quantized(
        args_ref,
        layout,
        batch,
        [&q_view, &k_cache, &v_cache, &out],
        num_tokens,
    )
}

fn compute_quantized(
    args_ref: &KestrelGlimmerPagedAttentionQuantArgs,
    layout: QuantLayout,
    batch: crate::ops_attention::batch::PagedBatch,
    [q_view, k_cache, v_cache, out]: [&crate::view::ViewRef; 4],
    num_tokens: usize,
) -> Result<(), KestrelStatus> {
    let num_q_heads = u64::from(args_ref.num_q_heads);
    let num_kv_heads = u64::from(args_ref.num_kv_heads);
    let block_size = u64::from(args_ref.block_size);
    let num_blocks = u64::from(args_ref.num_blocks);
    let num_q_heads = to_usize(num_q_heads)?;
    let num_kv_heads = to_usize(num_kv_heads)?;
    let block_size = to_usize(block_size)?;
    let num_blocks = to_usize(num_blocks)?;
    let head_dim = layout.head_dim;
    let group = num_q_heads / num_kv_heads;
    let q_values = q_view.read_f32()?;
    let k_cache_bytes = k_cache.u8_slice()?;
    let v_cache_bytes = v_cache.u8_slice()?;
    let q_len = num_tokens
        .checked_mul(num_q_heads)
        .and_then(|rows| rows.checked_mul(head_dim))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if q_values.len() != q_len {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut out_values = try_vec_f32(q_len)?;
    let mut scratch_k = try_vec_f32(head_dim)?;
    let mut scratch_v = try_vec_f32(head_dim)?;
    let mut scores = Vec::new();
    let mut accum = try_vec_f64(head_dim)?;
    let attention = AttentionCtx {
        q: &q_values,
        k_cache: k_cache_bytes,
        v_cache: v_cache_bytes,
        block_table: &batch.table,
        layout: &layout,
        max_blocks: batch.max_blocks,
        num_blocks,
        num_q_heads,
        num_kv_heads,
        group,
        block_size,
        head_dim,
        scale: f64::from(args_ref.softmax_scale),
        window: if args_ref.sliding_window > 0 {
            Some(args_ref.sliding_window as u64)
        } else {
            None
        },
    };

    batch.for_each_token(|seq_row, token, pos, _| {
        attention.attend_token(
            &mut out_values,
            seq_row,
            token,
            pos,
            AttentionScratch {
                scratch_k: &mut scratch_k,
                scratch_v: &mut scratch_v,
                scores: &mut scores,
                accum: &mut accum,
            },
        )
    })?;
    out.write_f32(&out_values)
}

fn validate_geometry(
    args_ref: &KestrelGlimmerPagedAttentionQuantArgs,
    [q_view, k_cache, v_cache, out, block_table, seq_lens_view]: [&crate::view::ViewRef; 6],
) -> Result<QuantLayout, KestrelStatus> {
    if args_ref.num_q_heads == 0
        || args_ref.num_kv_heads == 0
        || !args_ref.num_q_heads.is_multiple_of(args_ref.num_kv_heads)
        || args_ref.head_dim == 0
        || args_ref.block_size == 0
        || args_ref.num_blocks == 0
        || !args_ref.softmax_scale.is_finite()
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if q_view.rank() != 3
        || out.rank() != 3
        || k_cache.rank() != 1
        || v_cache.rank() != 1
        || block_table.rank() != 2
        || seq_lens_view.rank() != 1
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let layout = QuantLayout::new(u64::from(args_ref.head_dim), args_ref.quant_kind)?;
    let num_q_heads = u64::from(args_ref.num_q_heads);
    let num_kv_heads = u64::from(args_ref.num_kv_heads);
    let head_dim = u64::from(args_ref.head_dim);
    let block_size = u64::from(args_ref.block_size);
    let num_blocks = u64::from(args_ref.num_blocks);
    let tokens_u = q_view.shape()[0];
    expect_shape(q_view, &[tokens_u, num_q_heads, head_dim])?;
    expect_shape(out, &[tokens_u, num_q_heads, head_dim])?;
    let expected_cache_bytes = layout.cache_bytes(num_blocks, block_size, num_kv_heads)?;
    expect_shape(k_cache, &[expected_cache_bytes as u64])?;
    expect_shape(v_cache, &[expected_cache_bytes as u64])?;
    Ok(layout)
}

pub(crate) unsafe extern "C" fn api_paged_attention_quant(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelGlimmerPagedAttentionQuantArgs,
) -> KestrelStatus {
    super::guard_impl(|| paged_attention_quant_impl(context, stream, args))
}
