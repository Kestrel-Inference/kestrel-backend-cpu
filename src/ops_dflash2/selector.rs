use core::mem::size_of;

use kestrel_backend_abi::*;
use kestrel_model_dflash2_ext::KestrelDflash2SelectorArgs;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::util::{guard, try_vec_f32, try_vec_u32};
use crate::view::{ViewRef, parse_required_view, parse_view};

use crate::handles::validate_context_stream_owned as validate_context_stream;
use crate::matrix::{WeightRef, expect_weight_shape, weight_ref};
use crate::util::to_usize;

struct SelectorRow<'a> {
    hidden_row: &'a [f32],
    unary_row: &'a [f32],
    candidate_row: &'a [u32],
    uniforms_row: Option<f32>,
}

struct SelectorDims {
    rows: usize,
    topk: usize,
    rank: usize,
    vocab: usize,
    anchor_id: usize,
    temperature: f32,
}

struct SelectorViews {
    hidden_proj: ViewRef,
    candidate_ids: ViewRef,
    unary_logits: ViewRef,
    out_proposals: ViewRef,
    out_q: Option<ViewRef>,
    uniforms: Option<ViewRef>,
}

fn validate_selector(
    args: &KestrelDflash2SelectorArgs,
    views: &SelectorViews,
) -> Result<SelectorDims, KestrelStatus> {
    let rows = u64::from(args.rows);
    let topk = u64::from(args.topk);
    let rank = u64::from(args.rank);
    let vocab = u64::from(args.vocab);
    if rows == 0 || topk == 0 || rank == 0 || vocab == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if !args.temperature.is_finite() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let anchor = u64::from(args.anchor_id);
    if anchor >= vocab {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args.temperature > 0.0 && views.uniforms.is_none() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    require_float_dtype(&views.hidden_proj)?;
    require_dtype(&views.candidate_ids, KESTREL_DTYPE_UINT32)?;
    require_dtype(&views.unary_logits, KESTREL_DTYPE_F32)?;
    require_dtype(&views.out_proposals, KESTREL_DTYPE_UINT32)?;
    if views.hidden_proj.rank() != 2
        || views.candidate_ids.rank() != 2
        || views.unary_logits.rank() != 2
        || views.out_proposals.rank() != 1
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if views.hidden_proj.shape() != [rows, rank]
        || views.candidate_ids.shape() != [rows, topk]
        || views.unary_logits.shape() != [rows, topk]
        || views.out_proposals.shape() != [rows]
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if let Some(out_q) = views.out_q.as_ref() {
        require_dtype(out_q, KESTREL_DTYPE_F32)?;
        if out_q.rank() != 2 || out_q.shape() != [rows, topk] {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    if let Some(uniforms) = views.uniforms.as_ref() {
        require_dtype(uniforms, KESTREL_DTYPE_F32)?;
        if uniforms.rank() != 1 || uniforms.shape() != [rows] {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let mut outputs_overlap = views.out_proposals.overlaps(&views.hidden_proj)
        || views.out_proposals.overlaps(&views.candidate_ids)
        || views.out_proposals.overlaps(&views.unary_logits);
    if let Some(uniforms) = views.uniforms.as_ref() {
        outputs_overlap = outputs_overlap || views.out_proposals.overlaps(uniforms);
    }
    if let Some(out_q) = views.out_q.as_ref() {
        outputs_overlap = outputs_overlap
            || out_q.overlaps(&views.hidden_proj)
            || out_q.overlaps(&views.candidate_ids)
            || out_q.overlaps(&views.unary_logits)
            || out_q.overlaps(&views.out_proposals);
        if let Some(uniforms) = views.uniforms.as_ref() {
            outputs_overlap = outputs_overlap || out_q.overlaps(uniforms);
        }
    }
    if outputs_overlap {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(SelectorDims {
        rows: to_usize(rows)?,
        topk: to_usize(topk)?,
        rank: to_usize(rank)?,
        vocab: to_usize(vocab)?,
        anchor_id: to_usize(anchor)?,
        temperature: args.temperature,
    })
}

fn select_row(
    dims: &SelectorDims,
    row: SelectorRow<'_>,
    predecessor: &WeightRef<'_>,
    predecessor_id: usize,
    successor: &WeightRef<'_>,
) -> Result<(usize, Vec<f32>), KestrelStatus> {
    let SelectorRow {
        hidden_row,
        unary_row,
        candidate_row,
        uniforms_row,
    } = row;

    let rank = dims.rank;
    let topk = dims.topk;
    let mut pred_row = try_vec_f32(rank)?;
    predecessor.write_row_f32(predecessor_id, &mut pred_row)?;
    let mut scores = try_vec_f32(topk)?;
    let mut succ_row = try_vec_f32(rank)?;
    for (slot, score) in scores.iter_mut().enumerate() {
        let candidate_id = candidate_row[slot] as usize;
        successor.write_row_f32(candidate_id, &mut succ_row)?;
        let mut transition = 0.0_f32;
        for r in 0..rank {
            transition += (pred_row[r] * hidden_row[r]) * succ_row[r];
        }
        *score = unary_row[slot] + transition;
    }
    let mut q_row = try_vec_f32(topk)?;
    let chosen = if dims.temperature <= 0.0 {
        let mut best = 0usize;
        for c in 1..topk {
            if scores[c] > scores[best] {
                best = c;
            }
        }
        q_row[best] = 1.0;
        best
    } else {
        let temperature = dims.temperature;
        let first_scaled = scores[0] / temperature;
        let mut max_scaled = first_scaled;
        for &score in &scores {
            let scaled = score / temperature;
            if scaled > max_scaled {
                max_scaled = scaled;
            }
        }
        let mut sum = 0.0_f32;
        for (slot, &score) in scores.iter().enumerate() {
            let weight = (score / temperature - max_scaled).exp();
            q_row[slot] = weight;
            sum += weight;
        }
        if sum > 0.0 && sum.is_finite() {
            let inv_sum = 1.0 / sum;
            for value in &mut q_row {
                *value *= inv_sum;
            }
        } else {
            let inv = 1.0 / topk as f32;
            q_row.fill(inv);
        }
        let uniform = uniforms_row.unwrap_or(0.0);
        let mut cumulative = 0.0_f32;
        let mut chosen = topk - 1;
        for (c, &probability) in q_row.iter().enumerate() {
            cumulative += probability;
            if uniform < cumulative {
                chosen = c;
                break;
            }
        }
        chosen
    };
    Ok((chosen, q_row))
}

pub(crate) unsafe fn dflash2_selector_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelDflash2SelectorArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelDflash2SelectorArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let views = SelectorViews {
        hidden_proj: unsafe { parse_required_view(&args_ref.hidden_proj)? },
        candidate_ids: unsafe { parse_required_view(&args_ref.candidate_ids)? },
        unary_logits: unsafe { parse_required_view(&args_ref.unary_logits)? },
        out_proposals: unsafe { parse_required_view(&args_ref.out_proposals)? },
        out_q: unsafe { parse_view(&args_ref.out_q)? },
        uniforms: unsafe { parse_view(&args_ref.uniforms)? },
    };
    let dims = validate_selector(args_ref, &views)?;
    let predecessor = unsafe { weight_ref(args_ref.predecessor_codebook)? };
    let successor = unsafe { weight_ref(args_ref.successor_codebook)? };
    expect_weight_shape(&predecessor, args_ref.vocab as u64, args_ref.rank as u64)?;
    expect_weight_shape(&successor, args_ref.vocab as u64, args_ref.rank as u64)?;
    let candidate_ids = views.candidate_ids.read_u32()?;
    if candidate_ids.len() != dims.rows * dims.topk {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    for &candidate in &candidate_ids {
        if u64::from(candidate) >= dims.vocab as u64 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let uniforms = match views.uniforms.as_ref() {
        Some(view) => {
            let values = view.read_f32()?;
            if values.len() != dims.rows {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            if dims.temperature > 0.0 {
                for &value in &values {
                    if !value.is_finite() || value < 0.0 || value >= 1.0 {
                        return Err(KESTREL_ERR_INVALID_ARG);
                    }
                }
            }
            Some(values)
        }
        None => None,
    };
    let hidden = views.hidden_proj.read_f32()?;
    let unary = views.unary_logits.read_f32()?;
    if hidden.len() != dims.rows * dims.rank || unary.len() != dims.rows * dims.topk {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut proposals = try_vec_u32(dims.rows)?;
    let mut q_values = try_vec_f32(dims.rows * dims.topk)?;
    let mut previous = 0usize;
    for row in 0..dims.rows {
        let predecessor_id = if row == 0 {
            dims.anchor_id
        } else {
            candidate_ids[(row - 1) * dims.topk + previous] as usize
        };
        let hidden_row = &hidden[row * dims.rank..(row + 1) * dims.rank];
        let unary_row = &unary[row * dims.topk..(row + 1) * dims.topk];
        let candidate_row = &candidate_ids[row * dims.topk..(row + 1) * dims.topk];
        let uniform = uniforms.as_ref().map(|values| values[row]);
        let (chosen, q_row) = select_row(
            &dims,
            SelectorRow {
                hidden_row,
                unary_row,
                candidate_row,
                uniforms_row: uniform,
            },
            &predecessor,
            predecessor_id,
            &successor,
        )?;
        proposals[row] = candidate_row[chosen];
        q_values[row * dims.topk..(row + 1) * dims.topk].copy_from_slice(&q_row);
        previous = chosen;
    }
    views.out_proposals.write_u32(&proposals)?;
    if let Some(out_q) = views.out_q.as_ref() {
        out_q.write_f32(&q_values)?;
    }
    Ok(())
}

pub(crate) unsafe extern "C" fn api_dflash2_selector(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelDflash2SelectorArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { dflash2_selector_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
