use core::mem::size_of;

use kestrel_backend_abi::*;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::util::{guard, try_vec_f32, try_vec_u32};
use crate::view::{parse_required_view, parse_view};

use crate::ops_qwen4::{to_usize, validate_context_stream};

struct TopkDims {
    rows: usize,
    vocab: usize,
    k: usize,
}

fn normalize_logit(value: f32) -> f32 {
    if value.is_nan() {
        f32::NEG_INFINITY
    } else {
        value
    }
}

fn select_row(logits: &[f32], vocab: usize, k: usize, indices: &mut [u32], values: &mut [f32]) {
    let mut top: Vec<(f32, u32)> = Vec::new();
    if k <= 64 {
        top.reserve(k);
        for (index, &raw) in logits.iter().take(vocab).enumerate() {
            let value = normalize_logit(raw);
            if top.len() == k && value <= top[k - 1].0 {
                continue;
            }
            let position = top
                .iter()
                .position(|&(existing, _)| value > existing)
                .unwrap_or(top.len());
            if position < k {
                top.insert(position, (value, index as u32));
                if top.len() > k {
                    top.pop();
                }
            }
        }
    } else {
        let mut all: Vec<(f32, u32)> = Vec::with_capacity(vocab);
        all.extend(
            logits
                .iter()
                .take(vocab)
                .enumerate()
                .map(|(index, &value)| (normalize_logit(value), index as u32)),
        );
        all.sort_unstable_by(|left, right| {
            right
                .0
                .partial_cmp(&left.0)
                .unwrap_or(core::cmp::Ordering::Equal)
                .then_with(|| left.1.cmp(&right.1))
        });
        all.truncate(k);
        top = all;
    }
    for (slot, &(value, index)) in top.iter().enumerate() {
        indices[slot] = index;
        values[slot] = value;
    }
}

pub(crate) unsafe fn topk_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelTopkArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelTopkArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let logits = unsafe { parse_required_view(&args_ref.logits)? };
    let out_indices = unsafe { parse_required_view(&args_ref.out_indices)? };
    let out_values = unsafe { parse_view(&args_ref.out_values)? };
    require_float_dtype(&logits)?;
    if logits.rank() != 2 || out_indices.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    require_dtype(&out_indices, KESTREL_DTYPE_UINT32)?;
    let rows = u64::from(args_ref.rows);
    let vocab = u64::from(args_ref.vocab);
    let k = u64::from(args_ref.k);
    if vocab == 0 || k == 0 || k > vocab {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if logits.shape() != [rows, vocab] || out_indices.shape() != [rows, k] {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if out_indices.overlaps(&logits) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if let Some(values) = out_values.as_ref() {
        require_dtype(values, KESTREL_DTYPE_F32)?;
        if values.rank() != 2 || values.shape() != [rows, k] {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        if values.overlaps(&logits) || values.overlaps(&out_indices) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let dims = TopkDims {
        rows: to_usize(rows)?,
        vocab: to_usize(vocab)?,
        k: to_usize(k)?,
    };
    if dims.rows == 0 {
        return Ok(());
    }
    let logit_values = logits.read_f32()?;
    let planned = dims
        .rows
        .checked_mul(dims.vocab)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if logit_values.len() != planned {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let output_count = dims
        .rows
        .checked_mul(dims.k)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let mut indices = try_vec_u32(output_count)?;
    let mut values = try_vec_f32(output_count)?;
    for row in 0..dims.rows {
        let input_row = &logit_values[row * dims.vocab..(row + 1) * dims.vocab];
        let output_row = row * dims.k;
        select_row(
            input_row,
            dims.vocab,
            dims.k,
            &mut indices[output_row..output_row + dims.k],
            &mut values[output_row..output_row + dims.k],
        );
    }
    out_indices.write_u32(&indices)?;
    if let Some(values_view) = out_values.as_ref() {
        values_view.write_f32(&values)?;
    }
    Ok(())
}

pub(crate) unsafe extern "C" fn api_topk(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelTopkArgs,
) -> KestrelStatus {
    guard(|| match unsafe { topk_impl(context, stream, args) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}
