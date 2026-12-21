use crate::dtype::round_f32;
use core::mem::size_of;

use kestrel_backend_abi::*;
use kestrel_model_qwen4_ext::{KESTREL_QSA_INDEXER_FLAG_INTERLEAVED, KestrelQsaIndexerArgs};

use crate::dtype::{require_dtype, require_float_dtype, round_to_dtype};
use crate::util::{guard, try_vec_f32};
use crate::view::{ViewRef, parse_required_view};

use super::{to_usize, validate_context_stream};

struct SequenceMetadata<'a> {
    seq_slots: &'a [u32],
    seq_lens: &'a [u32],
    query_lens: &'a [u32],
}

struct SequenceSpan {
    slot: usize,
    token_start: usize,
    prior_total: usize,
    query_len: usize,
}

struct IndexerInput<'a> {
    positions: &'a [u32],
    q_values: &'a [f32],
    k_raw_values: &'a [f32],
}

struct IndexerCache<'a> {
    pooled_state: &'a mut [f32],
    tail_state: &'a mut [f32],
    tail_pos: &'a mut [u32],
}

const QSA_INDEXER_FLAG_MASK: u32 = KESTREL_QSA_INDEXER_FLAG_INTERLEAVED;

struct IndexerDims {
    tokens: usize,
    num_seqs: usize,
    num_slots: usize,
    max_groups: usize,
    num_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    compress_ratio: usize,
    budget: usize,
    selected_width: usize,
    rotary_dim: usize,
    interleaved: bool,
    dtype: u32,
}

struct PoolConfig<'a> {
    dims: &'a IndexerDims,
    eps: f64,
    cache: &'a [f32],
    k_norm: &'a [f32],
    max_positions: usize,
}

struct IndexerViews {
    q: ViewRef,
    k_raw: ViewRef,
    k_norm: ViewRef,
    positions: ViewRef,
    cache: ViewRef,
    seq_slots: ViewRef,
    seq_lens: ViewRef,
    query_lens: ViewRef,
    pooled: ViewRef,
    tail: ViewRef,
    tail_pos: ViewRef,
    selected: ViewRef,
}

fn parse_indexer_views(args: &KestrelQsaIndexerArgs) -> Result<IndexerViews, KestrelStatus> {
    Ok(IndexerViews {
        q: unsafe { parse_required_view(&args.q)? },
        k_raw: unsafe { parse_required_view(&args.k_raw)? },
        k_norm: unsafe { parse_required_view(&args.k_norm)? },
        positions: unsafe { parse_required_view(&args.positions)? },
        cache: unsafe { parse_required_view(&args.cos_sin_cache)? },
        seq_slots: unsafe { parse_required_view(&args.seq_slots)? },
        seq_lens: unsafe { parse_required_view(&args.seq_lens)? },
        query_lens: unsafe { parse_required_view(&args.query_lens)? },
        pooled: unsafe { parse_required_view(&args.pooled_keys)? },
        tail: unsafe { parse_required_view(&args.tail_keys)? },
        tail_pos: unsafe { parse_required_view(&args.tail_group_start_pos)? },
        selected: unsafe { parse_required_view(&args.selected_out)? },
    })
}

fn validate_indexer_dims(
    args: &KestrelQsaIndexerArgs,
    views: &IndexerViews,
) -> Result<IndexerDims, KestrelStatus> {
    let num_heads_u = u64::from(args.num_heads);
    let kv_heads_u = u64::from(args.kv_heads);
    let head_dim_u = u64::from(args.head_dim);
    let ratio_u = u64::from(args.compress_ratio);
    let budget_u = u64::from(args.budget);
    let rotary_u = u64::from(args.rotary_dim);
    if num_heads_u == 0
        || kv_heads_u == 0
        || head_dim_u == 0
        || ratio_u == 0
        || budget_u == 0
        || num_heads_u % kv_heads_u != 0
        || rotary_u == 0
        || !rotary_u.is_multiple_of(2)
        || rotary_u > head_dim_u
        || !args.eps.is_finite()
        || args.eps < 0.0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let selected_width_u = budget_u
        .checked_add(ratio_u - 1)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let selected_width = to_usize(selected_width_u)?;
    if views.q.rank() != 3
        || views.k_raw.rank() != 3
        || views.k_norm.rank() != 1
        || views.positions.rank() != 1
        || views.cache.rank() != 2
        || views.seq_slots.rank() != 1
        || views.seq_lens.rank() != 1
        || views.query_lens.rank() != 1
        || views.pooled.rank() != 4
        || views.tail.rank() != 4
        || views.tail_pos.rank() != 1
        || views.selected.rank() != 2
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens_u = views.q.shape()[0];
    let num_seqs_u = views.seq_slots.shape()[0];
    if views.q.shape()[1] != num_heads_u
        || views.q.shape()[2] != head_dim_u
        || views.k_raw.shape()[0] != tokens_u
        || views.k_raw.shape()[1] != kv_heads_u
        || views.k_raw.shape()[2] != head_dim_u
        || views.k_norm.shape()[0] != head_dim_u
        || views.positions.shape()[0] != tokens_u
        || views.cache.shape()[1] != rotary_u
        || views.seq_lens.shape()[0] != num_seqs_u
        || views.query_lens.shape()[0] != num_seqs_u
        || views.tail_pos.shape()[0] != views.pooled.shape()[0]
        || views.tail.shape()[0] != views.pooled.shape()[0]
        || views.tail.shape()[2] != kv_heads_u
        || views.tail.shape()[3] != head_dim_u
        || views.tail.shape()[1] != ratio_u
        || views.pooled.shape()[2] != kv_heads_u
        || views.pooled.shape()[3] != head_dim_u
        || views.selected.shape()[0] != tokens_u
        || views.selected.shape()[1] != selected_width_u
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let dtype = views.q.dtype();
    for view in [&views.k_raw, &views.k_norm, &views.pooled, &views.tail] {
        require_float_dtype(view)?;
        if view.dtype() != dtype {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    require_float_dtype(&views.q)?;
    require_dtype(&views.positions, KESTREL_DTYPE_UINT32)?;
    require_dtype(&views.cache, KESTREL_DTYPE_F32)?;
    require_dtype(&views.seq_slots, KESTREL_DTYPE_UINT32)?;
    require_dtype(&views.seq_lens, KESTREL_DTYPE_UINT32)?;
    require_dtype(&views.query_lens, KESTREL_DTYPE_UINT32)?;
    require_dtype(&views.tail_pos, KESTREL_DTYPE_UINT32)?;
    require_dtype(&views.selected, KESTREL_DTYPE_INT32)?;
    let dims = IndexerDims {
        tokens: to_usize(tokens_u)?,
        num_seqs: to_usize(num_seqs_u)?,
        num_slots: to_usize(views.pooled.shape()[0])?,
        max_groups: to_usize(views.pooled.shape()[1])?,
        num_heads: to_usize(num_heads_u)?,
        kv_heads: to_usize(kv_heads_u)?,
        head_dim: to_usize(head_dim_u)?,
        compress_ratio: to_usize(ratio_u)?,
        budget: to_usize(budget_u)?,
        selected_width,
        rotary_dim: to_usize(rotary_u)?,
        interleaved: args.flags & KESTREL_QSA_INDEXER_FLAG_INTERLEAVED != 0,
        dtype,
    };
    Ok(dims)
}

fn validate_indexer_metadata(
    dims: &IndexerDims,
    positions: &[u32],
    sequences: SequenceMetadata<'_>,
    max_positions: usize,
    tail_pos: &[u32],
    tail_len: usize,
) -> Result<(), KestrelStatus> {
    let SequenceMetadata {
        seq_slots,
        seq_lens,
        query_lens,
    } = sequences;

    if positions.len() != dims.tokens
        || seq_slots.len() != dims.num_seqs
        || seq_lens.len() != dims.num_seqs
        || query_lens.len() != dims.num_seqs
        || tail_pos.len() != dims.num_slots
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    for &position in positions {
        if position as usize >= max_positions {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let mut seen_slots = vec![false; dims.num_slots];
    let mut total_queries = 0_usize;
    for seq in 0..dims.num_seqs {
        let slot = to_usize(u64::from(seq_slots[seq]))?;
        if slot >= dims.num_slots || seen_slots[slot] {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        seen_slots[slot] = true;
        let seq_len = to_usize(u64::from(seq_lens[seq]))?;
        let query_len = to_usize(u64::from(query_lens[seq]))?;
        if query_len > seq_len {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        if seq_len / dims.compress_ratio > dims.max_groups {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let prior_total = seq_len - query_len;
        if prior_total % dims.compress_ratio > tail_len {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        if prior_total % dims.compress_ratio > 0 && tail_pos[slot] as usize >= max_positions {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        total_queries = total_queries
            .checked_add(query_len)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
    }
    if total_queries != dims.tokens {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(())
}

fn compute_pooled_key(
    raw: &[f32],
    config: &PoolConfig<'_>,
    first_pos: usize,
) -> Result<Vec<f32>, KestrelStatus> {
    let dims = config.dims;
    let d = dims.head_dim;
    let r = dims.compress_ratio;
    let mut out = try_vec_f32(dims.kv_heads * d)?;
    let half = dims.rotary_dim / 2;
    let cache_row = first_pos
        .checked_mul(dims.rotary_dim)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    for kvh in 0..dims.kv_heads {
        let mut mean = Vec::new();
        mean.try_reserve_exact(d)
            .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        let mut sum_squares = 0.0_f64;
        for dim in 0..d {
            let mut sum = 0.0_f64;
            for member in 0..r {
                let index = (member * dims.kv_heads + kvh) * d + dim;
                let value = *raw.get(index).ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
                sum += value;
            }
            let rounded = round_to_dtype(round_f32(sum / r as f64), dims.dtype);
            let value = rounded as f64;
            sum_squares += value * value;
            mean.push(rounded);
        }
        let eps = config.eps;
        let variance = sum_squares / d as f64 + eps;
        let inv_scale = 1.0 / variance.sqrt();
        let mut normed = try_vec_f32(d)?;
        for dim in 0..d {
            let gamma = *config.k_norm.get(dim).ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
            let value = mean[dim] as f64 * inv_scale * gamma;
            normed[dim] = round_to_dtype(round_f32(value), dims.dtype);
        }
        let head_base = kvh * d;
        out[head_base..head_base + d].copy_from_slice(&normed[..d]);
        for pair in 0..half {
            let (first, second) = if dims.interleaved {
                (pair * 2, pair * 2 + 1)
            } else {
                (pair, pair + half)
            };
            let cos = *config
                .cache
                .get(cache_row + pair)
                .ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
            let sin = *config
                .cache
                .get(cache_row + half + pair)
                .ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
            let x1 = normed[first] as f64;
            let x2 = normed[second] as f64;
            let y1 = round_to_dtype(round_f32(x1 * cos - x2 * sin), dims.dtype);
            let y2 = round_to_dtype(round_f32(x2 * cos + x1 * sin), dims.dtype);
            out[head_base + first] = y1;
            out[head_base + second] = y2;
        }
    }
    Ok(out)
}

fn select_top_groups(scores: &[f64], limit: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&left, &right| {
        scores[right]
            .total_cmp(&scores[left])
            .then_with(|| left.cmp(&right))
    });
    order.truncate(limit);
    order
}

fn indexer_sequence(
    dims: &IndexerDims,
    config: &PoolConfig<'_>,
    span: SequenceSpan,
    input: IndexerInput<'_>,
    cache: IndexerCache<'_>,
    selected: &mut [i32],
) -> Result<(), KestrelStatus> {
    let SequenceSpan {
        slot,
        token_start,
        prior_total,
        query_len,
    } = span;
    let IndexerInput {
        positions,
        q_values,
        k_raw_values,
    } = input;
    let IndexerCache {
        pooled_state,
        tail_state,
        tail_pos,
    } = cache;

    let d = dims.head_dim;
    let nkv = dims.kv_heads;
    let r = dims.compress_ratio;
    let prev_tail = prior_total % r;
    let mut tail_count = prev_tail;
    let mut work_tail = try_vec_f32(r * nkv * d)?;
    let used = prev_tail * nkv * d;
    let start = slot * r * nkv * d;
    work_tail[..used].copy_from_slice(
        tail_state
            .get(start..start + used)
            .ok_or(KESTREL_ERR_INVALID_ARG)?,
    );
    let mut group_start_pos = if prev_tail > 0 {
        to_usize(u64::from(
            *tail_pos.get(slot).ok_or(KESTREL_ERR_INVALID_ARG)?,
        ))?
    } else {
        0
    };
    let k_width = nkv * d;
    for offset in 0..query_len {
        let token = token_start + offset;
        let rank = prior_total + offset;
        if tail_count == 0 {
            group_start_pos = to_usize(u64::from(
                *positions.get(token).ok_or(KESTREL_ERR_INVALID_ARG)?,
            ))?;
        }
        let k_base = token.checked_mul(k_width).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let k_end = k_base.checked_add(k_width).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let dst = tail_count * k_width;
        work_tail[dst..dst + k_width].copy_from_slice(
            k_raw_values
                .get(k_base..k_end)
                .ok_or(KESTREL_ERR_INVALID_ARG)?,
        );
        tail_count += 1;
        if tail_count == r {
            if group_start_pos >= config.max_positions {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            let group = (rank + 1) / r - 1;
            if group >= dims.max_groups {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            let pooled_key = compute_pooled_key(&work_tail, config, group_start_pos)?;
            let pooled_base = ((slot * dims.max_groups + group) * nkv) * d;
            pooled_state[pooled_base..pooled_base + nkv * d]
                .copy_from_slice(&pooled_key[..nkv * d]);
            tail_count = 0;
        }
        let complete_groups = (rank + 1) / r;
        let picks = rank_groups(dims, slot, token, complete_groups, q_values, pooled_state)?;
        let row = token
            .checked_mul(dims.selected_width)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let row_slice = selected
            .get_mut(row..row + dims.selected_width)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        row_slice.fill(-1);
        let mut position = 0_usize;
        for group in picks {
            let start = group.checked_mul(r).ok_or(KESTREL_ERR_INVALID_ARG)?;
            for member in 0..r {
                if position < dims.budget {
                    row_slice[position] =
                        i32::try_from(start + member).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
                }
                position += 1;
            }
        }
        let tail_base = complete_groups
            .checked_mul(r)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let current_count = rank + 1;
        for offset in 0..(r - 1) {
            let target = dims.budget + offset;
            if target < row_slice.len() {
                let rank_tail = tail_base + offset;
                if rank_tail < current_count {
                    row_slice[target] =
                        i32::try_from(rank_tail).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
                }
            }
        }
    }

    if query_len > 0 {
        let start = slot * r * k_width;
        let used = tail_count * k_width;
        tail_state[start..start + used].copy_from_slice(&work_tail[..used]);
        tail_state[start + used..start + r * k_width].fill(0.0);
        if let Some(entry) = tail_pos.get_mut(slot) {
            *entry = if tail_count > 0 {
                u32::try_from(group_start_pos).map_err(|_| KESTREL_ERR_INVALID_ARG)?
            } else {
                0
            };
        } else {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    Ok(())
}

fn rank_groups(
    dims: &IndexerDims,
    slot: usize,
    token: usize,
    complete_groups: usize,
    q_values: &[f32],
    pooled_state: &[f32],
) -> Result<Vec<usize>, KestrelStatus> {
    let d = dims.head_dim;
    let nkv = dims.kv_heads;
    let nh = dims.num_heads;
    let r = dims.compress_ratio;
    let group_size = nh / nkv;
    let group_budget = dims.budget / r;
    let q_width = nh * d;
    let mut scores = Vec::new();
    scores
        .try_reserve_exact(complete_groups)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();
    let q_token_base = token.checked_mul(q_width).ok_or(KESTREL_ERR_INVALID_ARG)?;
    for group in 0..complete_groups {
        let mut rectified_sum = 0.0_f64;
        let pooled_group_base = ((slot * dims.max_groups + group) * nkv) * d;
        for head in 0..nh {
            let kvh = head / group_size;
            let q_head_base = q_token_base + head * d;
            let pooled_head_base = pooled_group_base + kvh * d;
            let mut dot = 0.0_f64;
            for dim in 0..d {
                let qv = *q_values
                    .get(q_head_base + dim)
                    .ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
                let kv = *pooled_state
                    .get(pooled_head_base + dim)
                    .ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
                dot += qv * kv;
            }
            if dot > 0.0 {
                rectified_sum += dot;
            }
        }
        scores.push(rectified_sum * inv_sqrt_d);
    }
    let groups_used = group_budget.min(complete_groups);
    let picks = select_top_groups(&scores, groups_used);
    Ok(picks)
}

pub(crate) unsafe fn qsa_indexer_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelQsaIndexerArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelQsaIndexerArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags & !QSA_INDEXER_FLAG_MASK != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let views = parse_indexer_views(args_ref)?;
    let dims = validate_indexer_dims(args_ref, &views)?;
    let positions = views.positions.read_u32()?;
    let seq_slots = views.seq_slots.read_u32()?;
    let seq_lens = views.seq_lens.read_u32()?;
    let query_lens = views.query_lens.read_u32()?;
    let tail_pos_values = views.tail_pos.read_u32()?;
    let max_positions = to_usize(views.cache.shape()[0])?;
    validate_indexer_metadata(
        &dims,
        &positions,
        SequenceMetadata {
            seq_slots: &seq_slots,
            seq_lens: &seq_lens,
            query_lens: &query_lens,
        },
        max_positions,
        &tail_pos_values,
        to_usize(views.tail.shape()[1])?,
    )?;
    let q_values = views.q.read_f32()?;
    let k_raw_values = views.k_raw.read_f32()?;
    let k_norm_values = views.k_norm.read_f32()?;
    let cache_values = views.cache.read_f32()?;
    if q_values.len() != dims.tokens * dims.num_heads * dims.head_dim
        || k_raw_values.len() != dims.tokens * dims.kv_heads * dims.head_dim
        || k_norm_values.len() != dims.head_dim
        || cache_values.len() != max_positions * dims.rotary_dim
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut pooled_state = views.pooled.read_f32()?;
    let mut tail_state = views.tail.read_f32()?;
    let mut tail_pos = tail_pos_values;
    let mut selected = vec![-1_i32; dims.tokens * dims.selected_width];
    let config = PoolConfig {
        dims: &dims,
        eps: f64::from(args_ref.eps),
        cache: &cache_values,
        k_norm: &k_norm_values,
        max_positions,
    };
    let mut token_start = 0_usize;
    for seq in 0..dims.num_seqs {
        let slot = to_usize(u64::from(seq_slots[seq]))?;
        let seq_len = to_usize(u64::from(seq_lens[seq]))?;
        let query_len = to_usize(u64::from(query_lens[seq]))?;
        let prior_total = seq_len - query_len;
        indexer_sequence(
            &dims,
            &config,
            SequenceSpan {
                slot,
                token_start,
                prior_total,
                query_len,
            },
            IndexerInput {
                positions: &positions,
                q_values: &q_values,
                k_raw_values: &k_raw_values,
            },
            IndexerCache {
                pooled_state: &mut pooled_state,
                tail_state: &mut tail_state,
                tail_pos: &mut tail_pos,
            },
            &mut selected,
        )?;
        token_start += query_len;
    }
    if token_start != dims.tokens {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    views.pooled.write_f32(&pooled_state)?;
    views.tail.write_f32(&tail_state)?;
    views.tail_pos.write_u32(&tail_pos)?;
    views.selected.write_i32(&selected)
}

pub(crate) unsafe extern "C" fn api_qsa_indexer(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelQsaIndexerArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { qsa_indexer_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
