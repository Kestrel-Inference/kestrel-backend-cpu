use kestrel_backend_abi::*;

use crate::dtype::{f16_bits_to_f32, f32_to_f16_bits, require_dtype};
use crate::ops_mistral5::math::{e4m3_decode, e4m3_encode};
use crate::view::parse_required_view;

use super::{
    QuantLayout, check_args_header, ensure_no_output_alias, expect_shape,
    require_float_compute_views, require_owned, require_u8_cache, to_usize,
    validate_context_stream,
};
use kestrel_model_glimmer_ext::*;

fn qmax(quant_kind: u32) -> Result<f32, KestrelStatus> {
    match quant_kind {
        KESTREL_GLIMMER_KV_QUANT_INT8 => Ok(127.0),
        KESTREL_GLIMMER_KV_QUANT_FP8 => Ok(448.0),
        KESTREL_GLIMMER_KV_QUANT_W4 => Ok(7.0),
        _ => Err(KESTREL_ERR_INVALID_ARG),
    }
}

fn int8_code(value: f32, scale: f32) -> u8 {
    if scale == 0.0 || value.is_nan() {
        return 0;
    }
    let q = (value / scale).round_ties_even();
    if q.is_nan() {
        0
    } else {
        (q.clamp(-127.0, 127.0) as i8) as u8
    }
}

fn w4_code(value: f32, scale: f32) -> u8 {
    if scale == 0.0 || value.is_nan() {
        return 0;
    }
    let q = (value / scale).round_ties_even();
    if q.is_nan() {
        0
    } else {
        ((q.clamp(-8.0, 7.0) as i32 as i8) as u8) & 0x0F
    }
}

/// Quantizes one `head_dim`-element row into the canonical block layout.
pub(super) fn quantize_row(
    input: &[f32],
    output: &mut [u8],
    layout: &QuantLayout,
) -> Result<(), KestrelStatus> {
    if input.len() != layout.head_dim || output.len() != layout.row_bytes {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let qmax = qmax(layout.quant_kind)?;
    let data_start = layout.groups * 2;
    for group in 0..layout.groups {
        let start = group * 32;
        let values = &input[start..start + 32];
        let mut amax = 0f32;
        for &value in values {
            let magnitude = value.abs();
            if magnitude > amax {
                amax = magnitude;
            }
        }
        let bits = if amax == 0.0 {
            0u16
        } else {
            f32_to_f16_bits(amax / qmax)
        };
        let scale = f16_bits_to_f32(bits);
        output[group * 2] = (bits & 0xFF) as u8;
        output[group * 2 + 1] = (bits >> 8) as u8;
        match layout.quant_kind {
            KESTREL_GLIMMER_KV_QUANT_INT8 => {
                let data = &mut output[data_start + group * 32..data_start + group * 32 + 32];
                for (slot, &value) in data.iter_mut().zip(values.iter()) {
                    *slot = int8_code(value, scale);
                }
            }
            KESTREL_GLIMMER_KV_QUANT_FP8 => {
                let data = &mut output[data_start + group * 32..data_start + group * 32 + 32];
                for (slot, &value) in data.iter_mut().zip(values.iter()) {
                    *slot = if scale == 0.0 {
                        0
                    } else {
                        e4m3_encode(value / scale)
                    };
                }
            }
            KESTREL_GLIMMER_KV_QUANT_W4 => {
                let data = &mut output[data_start + group * 16..data_start + group * 16 + 16];
                for (pair, slot) in data.iter_mut().enumerate() {
                    let low = w4_code(values[pair * 2], scale);
                    let high = w4_code(values[pair * 2 + 1], scale);
                    *slot = (low & 0x0F) | ((high & 0x0F) << 4);
                }
            }
            _ => return Err(KESTREL_ERR_INVALID_ARG),
        }
    }
    Ok(())
}

/// Dequantizes one canonical row back to FP32 values (multiply in FP32).
pub(super) fn dequantize_row(
    row: &[u8],
    output: &mut [f32],
    layout: &QuantLayout,
) -> Result<(), KestrelStatus> {
    if row.len() != layout.row_bytes || output.len() != layout.head_dim {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let data_start = layout.groups * 2;
    for group in 0..layout.groups {
        let bits = u16::from_le_bytes([row[group * 2], row[group * 2 + 1]]);
        let scale = f16_bits_to_f32(bits);
        let out_group = &mut output[group * 32..group * 32 + 32];
        match layout.quant_kind {
            KESTREL_GLIMMER_KV_QUANT_INT8 => {
                let data = &row[data_start + group * 32..data_start + group * 32 + 32];
                for (value, &byte) in out_group.iter_mut().zip(data.iter()) {
                    *value = (byte as i8) as f32 * scale;
                }
            }
            KESTREL_GLIMMER_KV_QUANT_FP8 => {
                let data = &row[data_start + group * 32..data_start + group * 32 + 32];
                for (value, &byte) in out_group.iter_mut().zip(data.iter()) {
                    *value = e4m3_decode(byte) * scale;
                }
            }
            KESTREL_GLIMMER_KV_QUANT_W4 => {
                let data = &row[data_start + group * 16..data_start + group * 16 + 16];
                for (pair, &byte) in data.iter().enumerate() {
                    let low = (byte & 0x0F) as i32;
                    let high = ((byte >> 4) & 0x0F) as i32;
                    let low_value = ((low ^ 8) - 8) as f32 * scale;
                    let high_value = ((high ^ 8) - 8) as f32 * scale;
                    out_group[pair * 2] = low_value;
                    out_group[pair * 2 + 1] = high_value;
                }
            }
            _ => return Err(KESTREL_ERR_INVALID_ARG),
        }
    }
    Ok(())
}

fn validate_and_quantize_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelGlimmerKvWriteQuantArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_args_header(args, args_ref.struct_size, args_ref.flags, 0)?;
    let k_view = unsafe { parse_required_view(&args_ref.k)? };
    let v_view = unsafe { parse_required_view(&args_ref.v)? };
    let mut k_cache = unsafe { parse_required_view(&args_ref.k_cache)? };
    let mut v_cache = unsafe { parse_required_view(&args_ref.v_cache)? };
    let slots_view = unsafe { parse_required_view(&args_ref.slot_mapping)? };
    for view in [&k_view, &v_view, &k_cache, &v_cache, &slots_view] {
        require_owned(view, context)?;
    }
    require_float_compute_views(&[&k_view, &v_view])?;
    require_u8_cache(&k_cache)?;
    require_u8_cache(&v_cache)?;
    require_dtype(&slots_view, KESTREL_DTYPE_INT32)?;
    if k_view.rank() != 3
        || v_view.rank() != 3
        || k_cache.rank() != 1
        || v_cache.rank() != 1
        || slots_view.rank() != 1
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.num_blocks == 0
        || args_ref.block_size == 0
        || args_ref.num_kv_heads == 0
        || args_ref.head_dim == 0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let layout = QuantLayout::new(u64::from(args_ref.head_dim), args_ref.quant_kind)?;
    let num_blocks = u64::from(args_ref.num_blocks);
    let block_size = u64::from(args_ref.block_size);
    let num_kv_heads = u64::from(args_ref.num_kv_heads);
    let head_dim = u64::from(args_ref.head_dim);
    let tokens_u = k_view.shape()[0];
    expect_shape(&k_view, &[tokens_u, num_kv_heads, head_dim])?;
    expect_shape(&v_view, &[tokens_u, num_kv_heads, head_dim])?;
    expect_shape(&slots_view, &[tokens_u])?;
    if tokens_u != u64::from(args_ref.num_tokens) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let expected_cache_bytes = layout.cache_bytes(num_blocks, block_size, num_kv_heads)?;
    expect_shape(&k_cache, &[expected_cache_bytes as u64])?;
    expect_shape(&v_cache, &[expected_cache_bytes as u64])?;
    ensure_no_output_alias(&[&k_cache, &v_cache], &[&k_view, &v_view, &slots_view])?;
    let total_slots = num_blocks
        .checked_mul(block_size)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let slot_values = slots_view.read_i32()?;
    let tokens = to_usize(tokens_u)?;
    if slot_values.len() != tokens {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    for &slot in &slot_values {
        if slot < 0 || u64::from(slot as u32) >= total_slots {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    if tokens == 0 {
        return Ok(());
    }
    let k_values = k_view.read_f32()?;
    let v_values = v_view.read_f32()?;
    let expected_token_len = tokens
        .checked_mul(to_usize(num_kv_heads)?)
        .and_then(|rows| rows.checked_mul(layout.head_dim))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if k_values.len() != expected_token_len || v_values.len() != expected_token_len {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let num_kv_heads_usize = to_usize(num_kv_heads)?;
    let block_size_usize = to_usize(block_size)?;
    let k_cache_bytes = k_cache.u8_slice_mut()?;
    let v_cache_bytes = v_cache.u8_slice_mut()?;
    for (token, &slot) in slot_values.iter().enumerate() {
        let slot_usize = slot as usize;
        let block_id = slot_usize / block_size_usize;
        let offset_in_block = slot_usize % block_size_usize;
        for head in 0..num_kv_heads_usize {
            let token_head_base = (token * num_kv_heads_usize + head) * layout.head_dim;
            let source = &k_values[token_head_base..token_head_base + layout.head_dim];
            let (start, end) = layout.row_offset(
                block_id,
                offset_in_block,
                block_size_usize,
                num_kv_heads_usize,
                head,
            )?;
            if end > k_cache_bytes.len() {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            quantize_row(source, &mut k_cache_bytes[start..end], &layout)?;
            let source = &v_values[token_head_base..token_head_base + layout.head_dim];
            if end > v_cache_bytes.len() {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            quantize_row(source, &mut v_cache_bytes[start..end], &layout)?;
        }
    }
    Ok(())
}

pub(crate) unsafe extern "C" fn api_kv_write_quant(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelGlimmerKvWriteQuantArgs,
) -> KestrelStatus {
    super::guard_impl(|| validate_and_quantize_impl(context, stream, args))
}
