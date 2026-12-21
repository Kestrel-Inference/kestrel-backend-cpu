use core::mem::size_of;

use kestrel_backend_abi::*;

use crate::dtype::require_float_dtype;
use crate::handles::{MAGIC_CONTEXT, MAGIC_STREAM, RefContext, RefStream, validate_magic};
use crate::util::{guard, read_host_slice, try_vec_f32, try_vec_u32};
use crate::view::{parse_required_view, parse_view};

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_MUL_A: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_MUL_B: u64 = 0x94D0_49BB_1331_11EB;
const TWO_POW_53: f64 = 9_007_199_254_740_992.0;

fn token_id(index: usize) -> Result<u32, KestrelStatus> {
    u32::try_from(index).map_err(|_| KESTREL_ERR_INVALID_ARG)
}

fn argmax_row(row: &[f32]) -> (usize, f32) {
    let mut best_index = 0;
    let mut best_value = f32::NEG_INFINITY;
    let mut found = false;
    for (index, &value) in row.iter().enumerate() {
        if value.is_nan() {
            continue;
        }
        if !found || value > best_value {
            best_value = value;
            best_index = index;
            found = true;
        }
    }
    if found {
        (best_index, best_value)
    } else {
        (0, f32::NAN)
    }
}

fn splitmix64(seed: u64) -> u64 {
    let mut value = seed.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_MUL_A);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_MUL_B);
    value ^ (value >> 31)
}

fn sample_row(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: u32,
    min_p: f32,
    seed: u64,
) -> Result<u32, KestrelStatus> {
    if temperature == 0.0 {
        return token_id(argmax_row(logits).0);
    }
    let vocab = logits.len();
    let temperature_f64 = temperature as f64;
    let min_p_f64 = min_p as f64;
    let mut max_logit = f64::NEG_INFINITY;
    let mut any_valid = false;
    for &logit in logits {
        if logit.is_nan() {
            continue;
        }
        any_valid = true;
        let value = logit as f64;
        if value > max_logit {
            max_logit = value;
        }
    }
    if !any_valid {
        return Ok(0);
    }
    let mut probabilities = Vec::new();
    probabilities
        .try_reserve_exact(vocab)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    probabilities.resize(vocab, 0.0f64);
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(vocab)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let mut sum = 0.0f64;
    for (index, &logit) in logits.iter().enumerate() {
        if logit.is_nan() {
            continue;
        }
        let value = logit as f64;
        let is_max = value >= max_logit;
        let weight = if is_max {
            1.0
        } else if max_logit == f64::INFINITY {
            0.0
        } else {
            ((value - max_logit) / temperature_f64).exp()
        };
        if is_max || weight >= min_p_f64 {
            probabilities[index] = weight;
            sum += weight;
            indices.push(index);
        }
    }
    if indices.is_empty() || !(sum > 0.0 && sum.is_finite()) {
        return Ok(0);
    }
    for index in &indices {
        probabilities[*index] /= sum;
    }
    indices.sort_unstable_by(|&left, &right| {
        probabilities[right]
            .total_cmp(&probabilities[left])
            .then_with(|| left.cmp(&right))
    });
    let limit = if top_k == 0 {
        indices.len()
    } else {
        (top_k as usize).min(indices.len())
    };
    indices.truncate(limit);
    draw_nucleus(&mut indices, &probabilities, top_p, seed)
}

fn draw_nucleus(
    indices: &mut [usize],
    probabilities: &[f64],
    top_p: f32,
    seed: u64,
) -> Result<u32, KestrelStatus> {
    let kept_sum: f64 = indices.iter().map(|&index| probabilities[index]).sum();
    if !kept_sum.is_finite() || kept_sum <= 0.0 {
        return token_id(indices[0]);
    }
    let mut keep_count = indices.len();
    let mut cumulative = 0.0f64;
    if top_p < 1.0 {
        let mut boundary = None;
        for (position, &index) in indices.iter().enumerate() {
            cumulative += probabilities[index] / kept_sum;
            if cumulative >= top_p as f64 {
                boundary = Some(probabilities[index]);
                keep_count = position + 1;
                break;
            }
        }
        if let Some(boundary_probability) = boundary {
            while keep_count < indices.len()
                && probabilities[indices[keep_count]] >= boundary_probability
            {
                keep_count += 1;
            }
        } else {
            keep_count = indices.len();
        }
    } else {
        for &index in indices.iter() {
            cumulative += probabilities[index] / kept_sum;
        }
    }
    if !cumulative.is_finite() || cumulative <= 0.0 {
        return token_id(indices[0]);
    }
    let total_kept: f64 = indices[..keep_count]
        .iter()
        .map(|&index| probabilities[index])
        .sum();
    if !total_kept.is_finite() || total_kept <= 0.0 {
        return token_id(indices[0]);
    }
    let kept = &mut indices[..keep_count];
    kept.sort_unstable();
    let random_bits = splitmix64(seed);
    let uniform = ((random_bits >> 11) as f64) / TWO_POW_53;
    let threshold = uniform * total_kept;
    let mut prefix = 0.0f64;
    let mut chosen = kept[kept.len() - 1];
    for &index in kept.iter() {
        prefix += probabilities[index];
        if prefix > threshold {
            chosen = index;
            break;
        }
    }
    token_id(chosen)
}

pub(crate) unsafe fn argmax_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelArgmaxArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelArgmaxArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let logits = unsafe { parse_required_view(&args_ref.logits)? };
    let out_indices = unsafe { parse_required_view(&args_ref.out_indices)? };
    let out_values = unsafe { parse_view(&args_ref.out_values)? };
    require_float_dtype(&logits)?;
    if logits.rank() != 2 || out_indices.rank() != 1 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if out_indices.dtype() != KESTREL_DTYPE_UINT32 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rows_u = logits.shape()[0];
    let vocab_u = logits.shape()[1];
    if vocab_u == 0 || vocab_u > u32::MAX as u64 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if out_indices.shape()[0] != rows_u {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if let Some(ref values_view) = out_values
        && (values_view.dtype() != KESTREL_DTYPE_F32
            || values_view.rank() != 1
            || values_view.shape()[0] != rows_u)
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if rows_u == 0 {
        return Ok(());
    }
    let rows = usize::try_from(rows_u).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let vocab = usize::try_from(vocab_u).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let logits_values = logits.read_f32()?;
    let expected = rows.checked_mul(vocab).ok_or(KESTREL_ERR_INVALID_ARG)?;
    if logits_values.len() != expected {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut indices = try_vec_u32(rows)?;
    let mut values = match out_values {
        Some(_) => Some(try_vec_f32(rows)?),
        None => None,
    };
    for row in 0..rows {
        let start = row.checked_mul(vocab).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let end = start.checked_add(vocab).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let row_values = logits_values
            .get(start..end)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let (index, value) = argmax_row(row_values);
        *indices.get_mut(row).ok_or(KESTREL_ERR_INVALID_ARG)? = token_id(index)?;
        if let Some(ref mut value_list) = values {
            *value_list.get_mut(row).ok_or(KESTREL_ERR_INVALID_ARG)? = value;
        }
    }
    out_indices.write_u32(&indices)?;
    if let (Some(values_view), Some(value_list)) = (out_values, values.as_deref()) {
        values_view.write_f32(value_list)?;
    }
    Ok(())
}

pub(crate) unsafe fn sample_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelSampleArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelSampleArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let logits = unsafe { parse_required_view(&args_ref.logits)? };
    let out_tokens = unsafe { parse_required_view(&args_ref.out_tokens)? };
    require_float_dtype(&logits)?;
    if logits.rank() != 2 || out_tokens.rank() != 1 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if out_tokens.dtype() != KESTREL_DTYPE_UINT32 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rows_u = logits.shape()[0];
    let vocab_u = logits.shape()[1];
    if vocab_u == 0 || vocab_u > u32::MAX as u64 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if out_tokens.shape()[0] != rows_u {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.num_rows as u64 != rows_u {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.temperatures.is_null()
        || args_ref.top_p.is_null()
        || args_ref.top_k.is_null()
        || args_ref.seeds.is_null()
        || args_ref.min_p.is_null()
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if rows_u == 0 {
        return Ok(());
    }
    let rows = usize::try_from(rows_u).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let vocab = usize::try_from(vocab_u).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let temperatures = unsafe { read_host_slice(args_ref.temperatures, rows)? };
    let top_ps = unsafe { read_host_slice(args_ref.top_p, rows)? };
    let top_ks = unsafe { read_host_slice(args_ref.top_k, rows)? };
    let seeds = unsafe { read_host_slice(args_ref.seeds, rows)? };
    let min_ps = unsafe { read_host_slice(args_ref.min_p, rows)? };
    for row in 0..rows {
        let temperature = *temperatures.get(row).ok_or(KESTREL_ERR_INVALID_ARG)?;
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let top_p = *top_ps.get(row).ok_or(KESTREL_ERR_INVALID_ARG)?;
        if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let min_p = *min_ps.get(row).ok_or(KESTREL_ERR_INVALID_ARG)?;
        if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let logits_values = logits.read_f32()?;
    let expected = rows.checked_mul(vocab).ok_or(KESTREL_ERR_INVALID_ARG)?;
    if logits_values.len() != expected {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut tokens = try_vec_u32(rows)?;
    for row in 0..rows {
        let start = row.checked_mul(vocab).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let end = start.checked_add(vocab).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let row_values = logits_values
            .get(start..end)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let token = sample_row(
            row_values,
            *temperatures.get(row).ok_or(KESTREL_ERR_INVALID_ARG)?,
            *top_ps.get(row).ok_or(KESTREL_ERR_INVALID_ARG)?,
            *top_ks.get(row).ok_or(KESTREL_ERR_INVALID_ARG)?,
            *min_ps.get(row).ok_or(KESTREL_ERR_INVALID_ARG)?,
            *seeds.get(row).ok_or(KESTREL_ERR_INVALID_ARG)?,
        )?;
        *tokens.get_mut(row).ok_or(KESTREL_ERR_INVALID_ARG)? = token;
    }
    out_tokens.write_u32(&tokens)
}

pub(crate) unsafe extern "C" fn api_argmax(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelArgmaxArgs,
) -> KestrelStatus {
    guard(|| match unsafe { argmax_impl(context, stream, args) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_sample(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelSampleArgs,
) -> KestrelStatus {
    guard(|| match unsafe { sample_impl(context, stream, args) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}
