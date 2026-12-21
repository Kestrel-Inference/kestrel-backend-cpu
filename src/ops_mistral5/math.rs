pub(super) use crate::activation::{sigmoid_f32, silu_f32};
use crate::dtype::round_f32;
use std::cmp::Ordering;

use kestrel_backend_abi::{KESTREL_ERR_INVALID_ARG, KESTREL_ERR_OUT_OF_MEMORY, KestrelStatus};

use crate::util::try_vec_f32;
use crate::view::ViewRef;

pub(super) fn softplus_f32(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else {
        crate::activation::softplus_f32(value)
    }
}

pub(super) fn clamped_relu2_f32(value: f32, clamp_scale: f32) -> f32 {
    let clamped = clamp_scale * (value / clamp_scale).tanh();
    let relu = clamped.max(0.0);
    relu * relu
}

pub(super) fn upward_pow2_scale(amax: f32) -> f32 {
    if amax <= 0.0 {
        return 0.0;
    }
    let raw = amax / 448.0;
    let bits = raw.to_bits();
    let rounded = bits.wrapping_add(0x007F_FFFF) & 0x7F80_0000;
    f32::from_bits(rounded)
}

pub(super) fn layer_norm(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Result<Vec<f32>, KestrelStatus> {
    let width = input.len();
    if width == 0 || weight.len() != width || bias.len() != width {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let inv_n = 1.0 / width as f64;
    let mut mean = 0.0f64;
    for &value in input {
        mean += f64::from(value);
    }
    mean *= inv_n;
    let mut variance = 0.0f64;
    for &value in input {
        let diff = f64::from(value) - mean;
        variance += diff * diff;
    }
    variance *= inv_n;
    let rstd = 1.0 / (variance + f64::from(eps)).sqrt();
    let mut out = try_vec_f32(width)?;
    for index in 0..width {
        let normed = (f64::from(input[index]) - mean) * rstd;
        let value = normed * f64::from(weight[index]) + f64::from(bias[index]);
        out[index] = round_f32(value);
    }
    Ok(out)
}

pub(super) fn parse_sequences(
    seq_slots: &ViewRef,
    query_lens: &ViewRef,
    tokens: usize,
    slots: usize,
) -> Result<Vec<(u32, usize, usize)>, KestrelStatus> {
    if seq_slots.rank() != 1 || query_lens.rank() != 1 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let num_seqs_u64 = seq_slots.shape()[0];
    if query_lens.shape()[0] != num_seqs_u64 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let num_seqs = usize::try_from(num_seqs_u64).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let slot_values = seq_slots.read_u32()?;
    let lens = query_lens.read_u32()?;
    let mut seen = Vec::new();
    seen.try_reserve_exact(slots.max(1))
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    seen.resize(slots, false);
    let mut out = Vec::with_capacity(num_seqs);
    let mut offset = 0usize;
    for index in 0..num_seqs {
        let slot = slot_values[index];
        let slot_usize = usize::try_from(slot).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        if slot_usize >= slots || seen[slot_usize] {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        seen[slot_usize] = true;
        let len = usize::try_from(lens[index]).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let end = offset.checked_add(len).ok_or(KESTREL_ERR_INVALID_ARG)?;
        if end > tokens {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        out.push((slot, offset, len));
        offset = end;
    }
    if offset != tokens {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(out)
}

pub(super) fn parse_positions(
    positions: &ViewRef,
    tokens: usize,
    max_context: usize,
) -> Result<Vec<usize>, KestrelStatus> {
    if positions.rank() != 1 || positions.shape()[0] != tokens as u64 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let raw = positions.read_u32()?;
    let out = try_vec_u32_to_usize(&raw)?;
    for &position in &out {
        if position >= max_context {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    Ok(out)
}

fn try_vec_u32_to_usize(values: &[u32]) -> Result<Vec<usize>, KestrelStatus> {
    let mut out = Vec::new();
    out.try_reserve_exact(values.len())
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    for &value in values {
        out.push(usize::try_from(value).map_err(|_| KESTREL_ERR_INVALID_ARG)?);
    }
    Ok(out)
}

pub(super) fn select_topk_indices(keys: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|&left, &right| {
        let left_key = if keys[left].is_nan() {
            f32::NEG_INFINITY
        } else {
            keys[left]
        };
        let right_key = if keys[right].is_nan() {
            f32::NEG_INFINITY
        } else {
            keys[right]
        };
        match right_key.partial_cmp(&left_key) {
            Some(Ordering::Equal) | None => left.cmp(&right),
            Some(order) => order,
        }
    });
    order.truncate(k);
    order
}

pub(super) struct TokenLocations {
    pub(super) positions: Vec<usize>,
    pub(super) slots: Vec<usize>,
}

pub(super) fn token_locations(
    seq_slots: &ViewRef,
    query_lens: &ViewRef,
    positions: &ViewRef,
    tokens: usize,
    slots: usize,
    max_context: usize,
) -> Result<TokenLocations, KestrelStatus> {
    let sequences = parse_sequences(seq_slots, query_lens, tokens, slots)?;
    let token_positions = parse_positions(positions, tokens, max_context)?;
    let mut token_slots = vec![0usize; tokens];
    for &(slot, start, len) in &sequences {
        let slot_usize = super::to_usize(u64::from(slot))?;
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
    Ok(TokenLocations {
        positions: token_positions,
        slots: token_slots,
    })
}
