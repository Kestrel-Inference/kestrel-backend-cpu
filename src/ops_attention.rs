use core::mem::size_of;

use kestrel_backend_abi::*;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::handles::{MAGIC_CONTEXT, MAGIC_STREAM, RefContext, RefStream, validate_magic};
use crate::util::{guard, try_vec_f32};
use crate::view::parse_required_view;

pub(crate) unsafe fn kv_cache_write_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelKvWriteArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelKvWriteArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let k_cache = unsafe { parse_required_view(&args_ref.k_cache)? };
    let v_cache = unsafe { parse_required_view(&args_ref.v_cache)? };
    let k = unsafe { parse_required_view(&args_ref.k)? };
    let v = unsafe { parse_required_view(&args_ref.v)? };
    let slot_mapping = unsafe { parse_required_view(&args_ref.slot_mapping)? };
    require_float_dtype(&k_cache)?;
    require_float_dtype(&v_cache)?;
    require_float_dtype(&k)?;
    require_float_dtype(&v)?;
    if k_cache.dtype() != k.dtype() || v_cache.dtype() != k.dtype() || v.dtype() != k.dtype() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if k_cache.rank() != 4
        || v_cache.rank() != 4
        || k.rank() != 3
        || v.rank() != 3
        || slot_mapping.rank() != 1
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if k_cache.shape() != v_cache.shape() || k.shape() != v.shape() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    require_dtype(&slot_mapping, KESTREL_DTYPE_INT32)?;
    let num_blocks = k_cache.shape()[0];
    let block_size = k_cache.shape()[1];
    let num_kv_heads = k_cache.shape()[2];
    let head_dim = k_cache.shape()[3];
    if num_blocks == 0 || block_size == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let num_tokens_u = slot_mapping.shape()[0];
    if k.shape()[0] != num_tokens_u || k.shape()[1] != num_kv_heads || k.shape()[2] != head_dim {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if num_tokens_u == 0 {
        return Ok(());
    }
    let total_slots = num_blocks
        .checked_mul(block_size)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let num_blocks_usize = usize::try_from(num_blocks).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let block_size_usize = usize::try_from(block_size).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let num_kv_heads_usize = usize::try_from(num_kv_heads).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let head_dim_usize = usize::try_from(head_dim).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let num_tokens = usize::try_from(num_tokens_u).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let cache_len = num_blocks_usize
        .checked_mul(block_size_usize)
        .and_then(|value| value.checked_mul(num_kv_heads_usize))
        .and_then(|value| value.checked_mul(head_dim_usize))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let token_len = num_tokens
        .checked_mul(num_kv_heads_usize)
        .and_then(|value| value.checked_mul(head_dim_usize))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let slots = slot_mapping.read_i32()?;
    if slots.len() != num_tokens {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut k_cache_values = k_cache.read_f32()?;
    let mut v_cache_values = v_cache.read_f32()?;
    let k_values = k.read_f32()?;
    let v_values = v.read_f32()?;
    if k_cache_values.len() != cache_len
        || v_cache_values.len() != cache_len
        || k_values.len() != token_len
        || v_values.len() != token_len
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    for (token, &slot) in slots.iter().enumerate() {
        if slot < 0 {
            continue;
        }
        let slot_u64 = slot as u64;
        if slot_u64 >= total_slots {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let block = slot_u64 / block_size;
        let offset = slot_u64 % block_size;
        let block_usize = usize::try_from(block).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let offset_usize = usize::try_from(offset).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let cache_slot = block_usize
            .checked_mul(block_size_usize)
            .and_then(|value| value.checked_add(offset_usize))
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let token_base = token
            .checked_mul(num_kv_heads_usize)
            .and_then(|value| value.checked_mul(head_dim_usize))
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        for head in 0..num_kv_heads_usize {
            let cache_base = cache_slot
                .checked_mul(num_kv_heads_usize)
                .and_then(|value| value.checked_add(head))
                .and_then(|value| value.checked_mul(head_dim_usize))
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let token_head = token_base
                .checked_add(
                    head.checked_mul(head_dim_usize)
                        .ok_or(KESTREL_ERR_INVALID_ARG)?,
                )
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            for dim in 0..head_dim_usize {
                let src = token_head.checked_add(dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let dst = cache_base.checked_add(dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let k_value = *k_values.get(src).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let v_value = *v_values.get(src).ok_or(KESTREL_ERR_INVALID_ARG)?;
                *k_cache_values.get_mut(dst).ok_or(KESTREL_ERR_INVALID_ARG)? = k_value;
                *v_cache_values.get_mut(dst).ok_or(KESTREL_ERR_INVALID_ARG)? = v_value;
            }
        }
    }
    k_cache.write_f32(&k_cache_values)?;
    v_cache.write_f32(&v_cache_values)
}

struct AttentionCtx<'a> {
    causal: bool,
    window: Option<u64>,
    nq: usize,
    group: usize,
    hd: usize,
    num_blocks: u64,
    block_size: u64,
    slot_stride: usize,
    block_stride: usize,
    scale: f64,
    block_table: &'a [i32],
    q: &'a [f32],
    k_cache: &'a [f32],
    v_cache: &'a [f32],
}

impl AttentionCtx<'_> {
    fn kv_index(&self, seq_row: usize, kvh: usize, position: u64) -> Result<usize, KestrelStatus> {
        let block_position = position / self.block_size;
        let offset = position % self.block_size;
        let block_position_usize =
            usize::try_from(block_position).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let table_index = seq_row
            .checked_add(block_position_usize)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let block_id = *self
            .block_table
            .get(table_index)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        if block_id < 0 || block_id as u64 >= self.num_blocks {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let offset_usize = usize::try_from(offset).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let block_id_usize = usize::try_from(block_id).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let offset_base = offset_usize
            .checked_mul(self.slot_stride)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let head_base = kvh.checked_mul(self.hd).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let base = block_id_usize
            .checked_mul(self.block_stride)
            .and_then(|value| value.checked_add(offset_base))
            .and_then(|value| value.checked_add(head_base))
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        Ok(base)
    }

    fn attend_token(
        &self,
        out_values: &mut [f32],
        seq_row: usize,
        token: usize,
        abs_pos: u64,
        seq_len: u64,
    ) -> Result<(), KestrelStatus> {
        // Sliding-window lower bound is anchored to the query's absolute position.
        let lower = match self.window {
            Some(window) => abs_pos.saturating_add(1).saturating_sub(window),
            None => 0,
        };
        let upper = if self.causal {
            abs_pos.saturating_add(1)
        } else {
            seq_len
        };
        if upper <= lower {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let count = usize::try_from(upper - lower).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        for head in 0..self.nq {
            let kvh = head / self.group;
            let q_base = token
                .checked_mul(self.nq)
                .and_then(|value| value.checked_add(head))
                .and_then(|value| value.checked_mul(self.hd))
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let mut scores = Vec::new();
            scores
                .try_reserve_exact(count)
                .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
            for position in lower..upper {
                let k_base = self.kv_index(seq_row, kvh, position)?;
                let mut dot = 0.0f64;
                for dim in 0..self.hd {
                    let q_value = *self.q.get(q_base + dim).ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
                    let k_value = *self
                        .k_cache
                        .get(k_base + dim)
                        .ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
                    dot += q_value * k_value;
                }
                scores.push(dot * self.scale);
            }
            let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0f64;
            if max_score == f64::INFINITY {
                let mut infinite_count = 0usize;
                for score in &mut scores {
                    if *score == f64::INFINITY {
                        *score = 1.0;
                        infinite_count += 1;
                    } else {
                        *score = 0.0;
                    }
                }
                sum = infinite_count as f64;
            } else if max_score == f64::NEG_INFINITY {
                scores.fill(1.0);
                sum = count as f64;
            } else {
                for score in &mut scores {
                    let weight = (*score - max_score).exp();
                    *score = weight;
                    sum += weight;
                }
                if !(sum > 0.0 && sum.is_finite()) {
                    scores.fill(1.0);
                    sum = count as f64;
                }
            }
            let mut accum = Vec::new();
            accum
                .try_reserve_exact(self.hd)
                .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
            accum.resize(self.hd, 0.0f64);
            for (offset, score) in scores.iter().enumerate() {
                let weight = *score / sum;
                if weight == 0.0 {
                    continue;
                }
                let position = lower + offset as u64;
                let v_base = self.kv_index(seq_row, kvh, position)?;
                for (dim, accum_value) in accum.iter_mut().enumerate() {
                    let v_value = *self
                        .v_cache
                        .get(v_base + dim)
                        .ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
                    *accum_value += weight * v_value;
                }
            }
            let out_end = q_base.checked_add(self.hd).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let out_slice = out_values
                .get_mut(q_base..out_end)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            for dim in 0..self.hd {
                out_slice[dim] = accum[dim] as f32;
            }
        }
        Ok(())
    }
}

pub(crate) unsafe fn attention_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelAttentionArgs,
    decode: bool,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelAttentionArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags & !KESTREL_ATTENTION_FLAG_CAUSAL != 0 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let causal = args_ref.flags & KESTREL_ATTENTION_FLAG_CAUSAL != 0;
    let q = unsafe { parse_required_view(&args_ref.q)? };
    let k_cache = unsafe { parse_required_view(&args_ref.k_cache)? };
    let v_cache = unsafe { parse_required_view(&args_ref.v_cache)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    let block_table = unsafe { parse_required_view(&args_ref.block_table)? };
    let seq_lens_view = unsafe { parse_required_view(&args_ref.seq_lens)? };
    if args_ref.q.buffer == args_ref.out.buffer {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    require_float_dtype(&q)?;
    require_float_dtype(&k_cache)?;
    require_float_dtype(&v_cache)?;
    require_float_dtype(&out)?;
    if out.dtype() != q.dtype() || k_cache.dtype() != q.dtype() || v_cache.dtype() != q.dtype() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if q.rank() != 3
        || out.rank() != 3
        || k_cache.rank() != 4
        || v_cache.rank() != 4
        || block_table.rank() != 2
        || seq_lens_view.rank() != 1
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if q.shape() != out.shape() || k_cache.shape() != v_cache.shape() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    require_dtype(&block_table, KESTREL_DTYPE_INT32)?;
    require_dtype(&seq_lens_view, KESTREL_DTYPE_UINT32)?;
    let nq_u = args_ref.num_q_heads;
    let nkv_u = args_ref.num_kv_heads;
    let hd_u = args_ref.head_dim;
    let block_size_u = args_ref.block_size;
    if nq_u == 0 || nkv_u == 0 || nq_u % nkv_u != 0 || hd_u == 0 || block_size_u == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if !args_ref.softmax_scale.is_finite() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let nq = nq_u as u64;
    let nkv = nkv_u as u64;
    let hd_u64 = hd_u as u64;
    let block_size = block_size_u as u64;
    if q.shape()[1] != nq
        || q.shape()[2] != hd_u64
        || k_cache.shape()[1] != block_size
        || k_cache.shape()[2] != nkv
        || k_cache.shape()[3] != hd_u64
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let num_tokens_u = q.shape()[0];
    let num_seqs_u = seq_lens_view.shape()[0];
    if block_table.shape()[0] != num_seqs_u {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let max_blocks_u = block_table.shape()[1];
    let num_blocks = k_cache.shape()[0];
    let seq_lens = seq_lens_view.read_u32()?;
    let num_seqs = usize::try_from(num_seqs_u).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let num_tokens = usize::try_from(num_tokens_u).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let max_blocks = usize::try_from(max_blocks_u).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    if seq_lens.len() != num_seqs {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let query_lens = if decode {
        None
    } else {
        let query_lens_view = unsafe { parse_required_view(&args_ref.query_lens)? };
        require_dtype(&query_lens_view, KESTREL_DTYPE_UINT32)?;
        if query_lens_view.rank() != 1 || query_lens_view.shape()[0] != num_seqs_u {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        Some(query_lens_view.read_u32()?)
    };
    let block_table_values = block_table.read_i32()?;
    let table_len = num_seqs
        .checked_mul(max_blocks)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if block_table_values.len() != table_len {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let max_kv = max_blocks_u
        .checked_mul(block_size)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if let Some(ref query_lens_values) = query_lens {
        if query_lens_values.len() != num_seqs {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let mut total_query = 0u64;
        for seq in 0..num_seqs {
            let seq_len = *seq_lens.get(seq).ok_or(KESTREL_ERR_INVALID_ARG)? as u64;
            let query_len = *query_lens_values.get(seq).ok_or(KESTREL_ERR_INVALID_ARG)? as u64;
            if seq_len < query_len || seq_len > max_kv {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            total_query = total_query
                .checked_add(query_len)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
        }
        if total_query != num_tokens_u {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    } else {
        if num_tokens_u != num_seqs_u {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        for seq in 0..num_seqs {
            let seq_len = *seq_lens.get(seq).ok_or(KESTREL_ERR_INVALID_ARG)? as u64;
            if seq_len == 0 || seq_len > max_kv {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
        }
    }
    for seq in 0..num_seqs {
        let seq_len = *seq_lens.get(seq).ok_or(KESTREL_ERR_INVALID_ARG)? as u64;
        let needed =
            usize::try_from(seq_len.div_ceil(block_size)).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let row = seq.checked_mul(max_blocks).ok_or(KESTREL_ERR_INVALID_ARG)?;
        for block in 0..needed {
            let index = row.checked_add(block).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let block_id = *block_table_values
                .get(index)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            if block_id < 0 || block_id as u64 >= num_blocks {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
        }
    }
    if num_tokens == 0 {
        return Ok(());
    }
    let nq_usize = usize::try_from(nq).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let nkv_usize = usize::try_from(nkv).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let hd = usize::try_from(hd_u64).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let block_size_usize = usize::try_from(block_size).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let num_blocks_usize = usize::try_from(num_blocks).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let group = (nq_u / nkv_u) as usize;
    let slot_stride = nkv_usize.checked_mul(hd).ok_or(KESTREL_ERR_INVALID_ARG)?;
    let block_stride = block_size_usize
        .checked_mul(slot_stride)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let cache_len = num_blocks_usize
        .checked_mul(block_stride)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let q_len = num_tokens
        .checked_mul(nq_usize)
        .and_then(|value| value.checked_mul(hd))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let q_values = q.read_f32()?;
    let k_cache_values = k_cache.read_f32()?;
    let v_cache_values = v_cache.read_f32()?;
    if q_values.len() != q_len
        || k_cache_values.len() != cache_len
        || v_cache_values.len() != cache_len
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut out_values = try_vec_f32(q_len)?;
    let attention = AttentionCtx {
        causal,
        window: if args_ref.sliding_window > 0 {
            Some(args_ref.sliding_window as u64)
        } else {
            None
        },
        nq: nq_usize,
        group,
        hd,
        num_blocks,
        block_size,
        slot_stride,
        block_stride,
        scale: args_ref.softmax_scale as f64,
        block_table: &block_table_values,
        q: &q_values,
        k_cache: &k_cache_values,
        v_cache: &v_cache_values,
    };
    if decode {
        for seq in 0..num_seqs {
            let seq_len = *seq_lens.get(seq).ok_or(KESTREL_ERR_INVALID_ARG)? as u64;
            let abs_pos = seq_len - 1;
            let seq_row = seq.checked_mul(max_blocks).ok_or(KESTREL_ERR_INVALID_ARG)?;
            attention.attend_token(&mut out_values, seq_row, seq, abs_pos, seq_len)?;
        }
    } else {
        let query_lens_values = query_lens.as_ref().ok_or(KESTREL_ERR_INVALID_ARG)?;
        let mut token_cursor = 0usize;
        for seq in 0..num_seqs {
            let seq_len = *seq_lens.get(seq).ok_or(KESTREL_ERR_INVALID_ARG)? as u64;
            let query_len = *query_lens_values.get(seq).ok_or(KESTREL_ERR_INVALID_ARG)? as u64;
            let seq_row = seq.checked_mul(max_blocks).ok_or(KESTREL_ERR_INVALID_ARG)?;
            for offset in 0..query_len {
                let token = token_cursor;
                token_cursor = token_cursor.checked_add(1).ok_or(KESTREL_ERR_INVALID_ARG)?;
                if token >= num_tokens {
                    return Err(KESTREL_ERR_INVALID_ARG);
                }
                let abs_pos = seq_len
                    .checked_sub(query_len)
                    .and_then(|value| value.checked_add(offset))
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                attention.attend_token(&mut out_values, seq_row, token, abs_pos, seq_len)?;
            }
        }
    }
    out.write_f32(&out_values)
}

pub(crate) unsafe extern "C" fn api_kv_cache_write(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelKvWriteArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { kv_cache_write_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}

pub(crate) unsafe extern "C" fn api_paged_attention_prefill(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelAttentionArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { attention_impl(context, stream, args, false) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}

pub(crate) unsafe extern "C" fn api_paged_attention_decode(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelAttentionArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { attention_impl(context, stream, args, true) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
