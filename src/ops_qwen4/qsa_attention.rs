use crate::dtype::round_f32;
use core::mem::size_of;

use kestrel_backend_abi::*;
use kestrel_model_qwen4_ext::KestrelQsaAttentionArgs;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::util::{guard, try_vec_f32};
use crate::view::{ViewRef, parse_required_view};

use super::{to_usize, validate_context_stream};

struct AttentionDims {
    tokens: usize,
    num_seqs: usize,
    num_blocks: usize,
    max_blocks: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    group: usize,
    selected_width: usize,
}

struct AttentionViews {
    q: ViewRef,
    k_cache: ViewRef,
    v_cache: ViewRef,
    out: ViewRef,
    block_table: ViewRef,
    seq_lens: ViewRef,
    query_lens: ViewRef,
    selected: ViewRef,
}

fn validate_attention(
    args: &KestrelQsaAttentionArgs,
    views: &AttentionViews,
) -> Result<AttentionDims, KestrelStatus> {
    let q_heads_u = u64::from(args.num_q_heads);
    let kv_heads_u = u64::from(args.num_kv_heads);
    let head_dim_u = u64::from(args.head_dim);
    let block_size_u = u64::from(args.block_size);
    if q_heads_u == 0
        || kv_heads_u == 0
        || q_heads_u % kv_heads_u != 0
        || head_dim_u == 0
        || block_size_u == 0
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
        || views.k_cache.rank() != 4
        || views.v_cache.rank() != 4
        || views.block_table.rank() != 2
        || views.seq_lens.rank() != 1
        || views.query_lens.rank() != 1
        || views.selected.rank() != 2
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args.q.buffer == args.out.buffer {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    require_dtype(&views.block_table, KESTREL_DTYPE_INT32)?;
    require_dtype(&views.seq_lens, KESTREL_DTYPE_UINT32)?;
    require_dtype(&views.query_lens, KESTREL_DTYPE_UINT32)?;
    require_dtype(&views.selected, KESTREL_DTYPE_INT32)?;
    let tokens_u = views.q.shape()[0];
    let num_seqs_u = views.seq_lens.shape()[0];
    if views.q.shape()[1] != q_heads_u
        || views.q.shape()[2] != head_dim_u
        || views.out.shape()[0] != tokens_u
        || views.out.shape()[1] != q_heads_u
        || views.out.shape()[2] != head_dim_u
        || views.k_cache.shape() != views.v_cache.shape()
        || views.k_cache.shape()[1] != block_size_u
        || views.k_cache.shape()[2] != kv_heads_u
        || views.k_cache.shape()[3] != head_dim_u
        || views.block_table.shape()[0] != num_seqs_u
        || views.query_lens.shape()[0] != num_seqs_u
        || views.selected.shape()[0] != tokens_u
        || views.selected.shape()[1] == 0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let dims = AttentionDims {
        tokens: to_usize(tokens_u)?,
        num_seqs: to_usize(num_seqs_u)?,
        num_blocks: to_usize(views.k_cache.shape()[0])?,
        max_blocks: to_usize(views.block_table.shape()[1])?,
        q_heads: to_usize(q_heads_u)?,
        kv_heads: to_usize(kv_heads_u)?,
        head_dim: to_usize(head_dim_u)?,
        block_size: to_usize(block_size_u)?,
        group: to_usize(q_heads_u / kv_heads_u)?,
        selected_width: to_usize(views.selected.shape()[1])?,
    };
    Ok(dims)
}

fn validate_attention_metadata(
    dims: &AttentionDims,
    seq_lens: &[u32],
    query_lens: &[u32],
    block_table: &[i32],
) -> Result<(), KestrelStatus> {
    if seq_lens.len() != dims.num_seqs
        || query_lens.len() != dims.num_seqs
        || block_table.len() != dims.num_seqs * dims.max_blocks
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let max_kv = dims
        .max_blocks
        .checked_mul(dims.block_size)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let mut total_queries = 0_usize;
    for seq in 0..dims.num_seqs {
        let seq_len = to_usize(u64::from(seq_lens[seq]))?;
        let query_len = to_usize(u64::from(query_lens[seq]))?;
        if query_len > seq_len || seq_len > max_kv {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        total_queries = total_queries
            .checked_add(query_len)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let needed = seq_len.div_ceil(dims.block_size);
        let row = seq
            .checked_mul(dims.max_blocks)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        for block in 0..needed {
            let block_id = *block_table
                .get(row + block)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            if block_id < 0
                || to_usize(block_id as u64).map_err(|_| KESTREL_ERR_INVALID_ARG)?
                    >= dims.num_blocks
            {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
        }
    }
    if total_queries != dims.tokens {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(())
}

struct AttentionCtx<'a> {
    dims: &'a AttentionDims,
    scale: f64,
    block_table: &'a [i32],
    q: &'a [f32],
    k_cache: &'a [f32],
    v_cache: &'a [f32],
    selected: &'a [i32],
}

impl AttentionCtx<'_> {
    fn kv_index(
        &self,
        seq_row: usize,
        kvh: usize,
        position: usize,
    ) -> Result<usize, KestrelStatus> {
        let block_pos = position / self.dims.block_size;
        let offset = position % self.dims.block_size;
        let block_id = *self
            .block_table
            .get(seq_row + block_pos)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let block_id_usize = to_usize(block_id as u64)?;
        if block_id < 0 || block_id_usize >= self.dims.num_blocks {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let slot = block_id_usize
            .checked_mul(self.dims.block_size)
            .and_then(|value| value.checked_add(offset))
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        slot.checked_mul(self.dims.kv_heads)
            .and_then(|value| value.checked_add(kvh))
            .and_then(|value| value.checked_mul(self.dims.head_dim))
            .ok_or(KESTREL_ERR_INVALID_ARG)
    }

    fn attend_row(
        &self,
        out_values: &mut [f32],
        token: usize,
        seq_row: usize,
        seq_len: usize,
    ) -> Result<(), KestrelStatus> {
        let dims = self.dims;
        let positions = self.selected_positions(token, seq_len)?;
        let hd = dims.head_dim;
        let out_token_base = token
            .checked_mul(dims.q_heads)
            .and_then(|value| value.checked_mul(hd))
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        if positions.is_empty() {
            let end = out_token_base
                .checked_add(dims.q_heads * hd)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            out_values
                .get_mut(out_token_base..end)
                .ok_or(KESTREL_ERR_INVALID_ARG)?
                .fill(0.0);
            return Ok(());
        }
        for head in 0..dims.q_heads {
            let kvh = head / dims.group;
            let q_base = out_token_base + head * hd;
            let mut scores = Vec::new();
            scores
                .try_reserve_exact(positions.len())
                .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
            for &position in &positions {
                let k_base = self.kv_index(seq_row, kvh, position)?;
                let mut dot = 0.0_f64;
                for dim in 0..hd {
                    let qv = *self.q.get(q_base + dim).ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
                    let kv = *self
                        .k_cache
                        .get(k_base + dim)
                        .ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
                    dot += qv * kv;
                }
                scores.push(dot * self.scale);
            }
            let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut weights = try_vec_f32(scores.len())?;
            let mut sum = 0.0_f64;
            if max_score == f64::INFINITY {
                let mut infinite_count = 0_u64;
                for (index, &score) in scores.iter().enumerate() {
                    if score == f64::INFINITY {
                        weights[index] = 1.0;
                        infinite_count += 1;
                    }
                }
                sum = infinite_count as f64;
            } else if max_score == f64::NEG_INFINITY {
                weights.fill(1.0);
                sum = scores.len() as f64;
            } else {
                for (index, &score) in scores.iter().enumerate() {
                    let weight = (score - max_score).exp();
                    weights[index] = round_f32(weight);
                    sum += weight;
                }
                if !(sum > 0.0 && sum.is_finite()) {
                    weights.fill(1.0);
                    sum = scores.len() as f64;
                }
            }
            let mut accum = vec![0.0_f64; hd];
            for (index, &position) in positions.iter().enumerate() {
                let weight = f64::from(weights[index]) / sum;
                if weight == 0.0 {
                    continue;
                }
                let v_base = self.kv_index(seq_row, kvh, position)?;
                for (dim, value) in accum.iter_mut().enumerate() {
                    let vv = *self
                        .v_cache
                        .get(v_base + dim)
                        .ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
                    *value += weight * vv;
                }
            }
            for dim in 0..hd {
                out_values[q_base + dim] = round_f32(accum[dim]);
            }
        }
        Ok(())
    }

    fn selected_positions(
        &self,
        token: usize,
        seq_len: usize,
    ) -> Result<Vec<usize>, KestrelStatus> {
        let dims = self.dims;
        let row = token
            .checked_mul(dims.selected_width)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let entries = self
            .selected
            .get(row..row + dims.selected_width)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let mut positions = Vec::new();
        positions
            .try_reserve_exact(entries.len())
            .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        for &entry in entries {
            if entry < 0 {
                continue;
            }
            let position = to_usize(entry as u64)?;
            if position < seq_len {
                positions.push(position);
            }
        }
        Ok(positions)
    }
}

pub(crate) unsafe fn qsa_attention_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelQsaAttentionArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelQsaAttentionArgs>() {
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
        block_table: unsafe { parse_required_view(&args_ref.block_table)? },
        seq_lens: unsafe { parse_required_view(&args_ref.seq_lens)? },
        query_lens: unsafe { parse_required_view(&args_ref.query_lens)? },
        selected: unsafe { parse_required_view(&args_ref.selected_indices)? },
    };
    let dims = validate_attention(args_ref, &views)?;
    let seq_lens = views.seq_lens.read_u32()?;
    let query_lens = views.query_lens.read_u32()?;
    let block_table = views.block_table.read_i32()?;
    validate_attention_metadata(&dims, &seq_lens, &query_lens, &block_table)?;
    if dims.tokens == 0 {
        return Ok(());
    }
    let q_values = views.q.read_f32()?;
    let k_values = views.k_cache.read_f32()?;
    let v_values = views.v_cache.read_f32()?;
    let selected = views.selected.read_i32()?;
    let cache_len = dims
        .num_blocks
        .checked_mul(dims.block_size)
        .and_then(|value| value.checked_mul(dims.kv_heads))
        .and_then(|value| value.checked_mul(dims.head_dim))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let q_len = dims
        .tokens
        .checked_mul(dims.q_heads)
        .and_then(|value| value.checked_mul(dims.head_dim))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if q_values.len() != q_len
        || k_values.len() != cache_len
        || v_values.len() != cache_len
        || selected.len() != dims.tokens * dims.selected_width
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let ctx = AttentionCtx {
        dims: &dims,
        scale: f64::from(args_ref.softmax_scale),
        block_table: &block_table,
        q: &q_values,
        k_cache: &k_values,
        v_cache: &v_values,
        selected: &selected,
    };
    let mut out_values = try_vec_f32(q_len)?;
    let mut token = 0_usize;
    for seq in 0..dims.num_seqs {
        let seq_len = to_usize(u64::from(seq_lens[seq]))?;
        let query_len = to_usize(u64::from(query_lens[seq]))?;
        let seq_row = seq
            .checked_mul(dims.max_blocks)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        for _ in 0..query_len {
            ctx.attend_row(&mut out_values, token, seq_row, seq_len)?;
            token += 1;
        }
    }
    if token != dims.tokens {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    views.out.write_f32(&out_values)
}

pub(crate) unsafe extern "C" fn api_qsa_attention(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelQsaAttentionArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { qsa_attention_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
