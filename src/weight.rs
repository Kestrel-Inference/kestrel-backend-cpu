use core::mem::size_of;

use kestrel_backend_abi::*;

use crate::dtype::{
    bf16_bits_to_f32, dtype_size, f16_bits_to_f32, is_float_dtype, require_float_dtype,
};
use crate::handles::{
    MAGIC_BUFFER, MAGIC_CONTEXT, MAGIC_STREAM, MAGIC_WEIGHT, RefBuffer, RefContext,
    RefPreparedWeight, RefStream, validate_magic,
};
use crate::native::{NativeFormat, NativeMatrix};
use crate::nvfp4::Nvfp4Matrix;
use crate::util::{guard, try_vec_f32};
use crate::view::parse_required_view;

const INT4_GROUP_SIZE: u32 = 32;
const INT4_GROUP_ELEMENTS: u64 = 32;
const INT4_GROUP_PAIRS: usize = 16;

fn decode_f32_values(ptr: *const u8, dtype: u32, len: usize) -> Result<Vec<f32>, KestrelStatus> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    match dtype {
        KESTREL_DTYPE_F32 => {
            for index in 0..len {
                let value = unsafe { ptr.add(index * 4).cast::<f32>().read_unaligned() };
                values.push(value);
            }
        }
        KESTREL_DTYPE_F16 => {
            for index in 0..len {
                let bits = unsafe { ptr.add(index * 2).cast::<u16>().read_unaligned() };
                values.push(f16_bits_to_f32(bits));
            }
        }
        KESTREL_DTYPE_BF16 => {
            for index in 0..len {
                let bits = unsafe { ptr.add(index * 2).cast::<u16>().read_unaligned() };
                values.push(bf16_bits_to_f32(bits));
            }
        }
        _ => return Err(KESTREL_ERR_UNSUPPORTED),
    }
    Ok(values)
}

unsafe fn resolve_source(
    source: &KestrelDataSource,
    expected_bytes: u64,
) -> Result<*const u8, KestrelStatus> {
    if (source.struct_size as usize) < size_of::<KestrelDataSource>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    match source.kind {
        KESTREL_SOURCE_HOST => {
            if expected_bytes > 0 && source.host_data.is_null() {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            if source.host_bytes != expected_bytes {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            Ok(source.host_data.cast::<u8>())
        }
        KESTREL_SOURCE_DEVICE => {
            let buffer = source.buffer;
            if buffer.is_null() {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            let buffer_ptr = buffer.cast::<RefBuffer>();
            unsafe { validate_magic(buffer_ptr, MAGIC_BUFFER)? };
            if source.byte_length != expected_bytes {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            let buffer_state = unsafe { &*buffer_ptr };
            let buffer_size = buffer_state.data.len() as u64;
            let end = source
                .byte_offset
                .checked_add(source.byte_length)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            if end > buffer_size {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            let offset =
                usize::try_from(source.byte_offset).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
            Ok(unsafe { buffer_state.data.as_ptr().add(offset) })
        }
        KESTREL_SOURCE_NONE => Err(KESTREL_ERR_INVALID_ARG),
        _ => Err(KESTREL_ERR_UNSUPPORTED),
    }
}

fn prepare_plain_weight(
    view: &KestrelWeightView,
    out: *mut *mut KestrelPreparedWeight,
) -> Result<(), KestrelStatus> {
    if view.flags != 0 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let element_size = dtype_size(view.dtype).ok_or(KESTREL_ERR_UNSUPPORTED)?;
    if !is_float_dtype(view.dtype) {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    if view.rank != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rows = view.shape[0];
    let cols = view.shape[1];
    if view.strides[0] != cols || view.strides[1] != 1 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let numel = rows.checked_mul(cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
    let byte_len = numel
        .checked_mul(element_size)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let src_ptr = unsafe { resolve_source(&view.data, byte_len)? };
    if view.scales.kind != KESTREL_SOURCE_NONE || view.zero_points.kind != KESTREL_SOURCE_NONE {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let len = usize::try_from(numel).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    usize::try_from(byte_len).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let values = decode_f32_values(src_ptr, view.dtype, len)?;
    let prepared = Box::into_raw(Box::new(RefPreparedWeight {
        magic: MAGIC_WEIGHT,
        dtype: view.dtype,
        quantized: false,
        shape: [rows, cols],
        values,
        native: None,
        nvfp4: None,
    }));
    unsafe {
        *out = prepared.cast::<KestrelPreparedWeight>();
    }
    Ok(())
}

fn quant_layout(kind: u32) -> Option<(u32, u32)> {
    match kind {
        KESTREL_QUANT_BLOCK_SCALED => Some((KESTREL_DTYPE_INT4, INT4_GROUP_SIZE)),
        KESTREL_QUANT_PER_CHANNEL => Some((KESTREL_DTYPE_INT8, 0)),
        _ => None,
    }
}

fn sign_extend_int4(nibble: u8) -> i32 {
    let nibble = nibble & 0x0F;
    if nibble >= 8 {
        i32::from(nibble) - 16
    } else {
        i32::from(nibble)
    }
}

fn dequantize(quantized: i32, scale: f32) -> f32 {
    if scale == 0.0 {
        0.0
    } else {
        (quantized as f32) * scale
    }
}

fn read_f16_le(ptr: *const u8, offset: usize) -> u16 {
    let bytes = unsafe { [*ptr.add(offset), *ptr.add(offset + 1)] };
    u16::from_le_bytes(bytes)
}

unsafe fn decode_quantized_values(
    kind: u32,
    rows: usize,
    cols: usize,
    data: *const u8,
    scales: *const u8,
) -> Result<Vec<f32>, KestrelStatus> {
    let len = rows.checked_mul(cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
    let mut values = try_vec_f32(len)?;
    if kind == KESTREL_QUANT_BLOCK_SCALED {
        let groups_per_row = cols / INT4_GROUP_SIZE as usize;
        let scale_count = rows
            .checked_mul(groups_per_row)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let mut scale_values = try_vec_f32(scale_count)?;
        for (index, scale_value) in scale_values.iter_mut().enumerate() {
            let offset = index.checked_mul(2).ok_or(KESTREL_ERR_INVALID_ARG)?;
            *scale_value = f16_bits_to_f32(read_f16_le(scales, offset));
        }
        for row in 0..rows {
            let row_values = row.checked_mul(cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let row_data = row.checked_mul(cols / 2).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let row_scales = row
                .checked_mul(groups_per_row)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            for pair in 0..(cols / 2) {
                let data_index = row_data.checked_add(pair).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let byte = unsafe { *data.add(data_index) };
                let group = pair / INT4_GROUP_PAIRS;
                let scale = *scale_values
                    .get(
                        row_scales
                            .checked_add(group)
                            .ok_or(KESTREL_ERR_INVALID_ARG)?,
                    )
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let low = sign_extend_int4(byte & 0x0F);
                let high = sign_extend_int4(byte >> 4);
                let value_index = row_values
                    .checked_add(pair.checked_mul(2).ok_or(KESTREL_ERR_INVALID_ARG)?)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                *values.get_mut(value_index).ok_or(KESTREL_ERR_INVALID_ARG)? =
                    dequantize(low, scale);
                *values
                    .get_mut(value_index.checked_add(1).ok_or(KESTREL_ERR_INVALID_ARG)?)
                    .ok_or(KESTREL_ERR_INVALID_ARG)? = dequantize(high, scale);
            }
        }
    } else {
        for row in 0..rows {
            let scale_offset = row.checked_mul(2).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let scale = f16_bits_to_f32(read_f16_le(scales, scale_offset));
            let row_values = row.checked_mul(cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
            for col in 0..cols {
                let data_index = row_values.checked_add(col).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let byte = unsafe { *data.add(data_index) };
                let value = dequantize(i32::from(byte as i8), scale);
                *values.get_mut(data_index).ok_or(KESTREL_ERR_INVALID_ARG)? = value;
            }
        }
    }
    Ok(values)
}

fn prepare_quantized_weight(
    view: &KestrelWeightView,
    out: *mut *mut KestrelPreparedWeight,
) -> Result<(), KestrelStatus> {
    let (storage_dtype, expected_group_size) =
        quant_layout(view.quant.kind).ok_or(KESTREL_ERR_UNSUPPORTED)?;
    if view.flags != 0
        || view.quant.storage_dtype != storage_dtype
        || view.quant.scale_dtype != KESTREL_DTYPE_F16
        || view.quant.zero_point_dtype != KESTREL_DTYPE_UNKNOWN
        || view.quant.group_size != expected_group_size
        || view.quant.flags != 0
        || view.quant.reserved0 != 0
        || view.dtype != storage_dtype
    {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    if view.zero_points.kind != KESTREL_SOURCE_NONE {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    if view.rank != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rows = view.shape[0];
    let cols = view.shape[1];
    if rows == 0 || cols == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if view.strides[0] != cols || view.strides[1] != 1 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let numel = rows.checked_mul(cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
    let (data_bytes, scale_bytes) = if view.quant.kind == KESTREL_QUANT_BLOCK_SCALED {
        if !cols.is_multiple_of(INT4_GROUP_ELEMENTS) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let groups_per_row = cols / INT4_GROUP_ELEMENTS;
        let scale_count = rows
            .checked_mul(groups_per_row)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let scale_bytes = scale_count.checked_mul(2).ok_or(KESTREL_ERR_INVALID_ARG)?;
        (numel / 2, scale_bytes)
    } else {
        let scale_bytes = rows.checked_mul(2).ok_or(KESTREL_ERR_INVALID_ARG)?;
        (numel, scale_bytes)
    };
    let data_ptr = unsafe { resolve_source(&view.data, data_bytes)? };
    let scale_ptr = unsafe { resolve_source(&view.scales, scale_bytes)? };
    let len = usize::try_from(numel).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    usize::try_from(data_bytes).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    usize::try_from(scale_bytes).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let rows_usize = usize::try_from(rows).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let cols_usize = usize::try_from(cols).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let values = unsafe {
        decode_quantized_values(view.quant.kind, rows_usize, cols_usize, data_ptr, scale_ptr)?
    };
    if values.len() != len {
        return Err(KESTREL_ERR_INTERNAL);
    }
    let prepared = Box::into_raw(Box::new(RefPreparedWeight {
        magic: MAGIC_WEIGHT,
        dtype: KESTREL_DTYPE_F32,
        quantized: true,
        shape: [rows, cols],
        values,
        native: None,
        nvfp4: None,
    }));
    unsafe {
        *out = prepared.cast::<KestrelPreparedWeight>();
    }
    Ok(())
}

fn prepare_nvfp4_weight(
    view: &KestrelWeightView,
    out: *mut *mut KestrelPreparedWeight,
) -> Result<(), KestrelStatus> {
    if view.flags != 0
        || view.quant.storage_dtype != KESTREL_DTYPE_UINT8
        || view.quant.scale_dtype != KESTREL_DTYPE_UINT8
        || view.quant.zero_point_dtype != KESTREL_DTYPE_UNKNOWN
        || view.quant.group_size != 16
        || view.quant.flags != 0
        || view.quant.reserved0 != 0
        || view.dtype != KESTREL_DTYPE_UINT8
    {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    if view.zero_points.kind != KESTREL_SOURCE_NONE {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    if view.rank != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rows = view.shape[0];
    let cols = view.shape[1];
    if rows == 0 || cols == 0 || !cols.is_multiple_of(16) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if view.strides[0] != cols || view.strides[1] != 1 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let code_bytes = rows.checked_mul(cols / 2).ok_or(KESTREL_ERR_INVALID_ARG)?;
    let scale_bytes = rows
        .checked_mul(cols / 16)
        .and_then(|groups| groups.checked_add(4))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let data_ptr = unsafe { resolve_source(&view.data, code_bytes)? };
    let scale_ptr = unsafe { resolve_source(&view.scales, scale_bytes)? };
    let rows_usize = usize::try_from(rows).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let cols_usize = usize::try_from(cols).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let code_len = usize::try_from(code_bytes).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let scale_len = usize::try_from(scale_bytes).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let codes: &[u8] = if code_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(data_ptr, code_len) }
    };
    let scales: &[u8] = if scale_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(scale_ptr, scale_len) }
    };
    let matrix = Nvfp4Matrix::from_slices(rows_usize, cols_usize, codes, scales)?;
    let prepared = Box::into_raw(Box::new(RefPreparedWeight {
        magic: MAGIC_WEIGHT,
        dtype: KESTREL_DTYPE_F32,
        quantized: true,
        shape: [rows, cols],
        values: Vec::new(),
        native: None,
        nvfp4: Some(matrix),
    }));
    unsafe {
        *out = prepared.cast::<KestrelPreparedWeight>();
    }
    Ok(())
}

fn prepare_native_weight(
    view: &KestrelWeightView,
    format: NativeFormat,
    out: *mut *mut KestrelPreparedWeight,
) -> Result<(), KestrelStatus> {
    if view.flags != 0
        || view.quant.storage_dtype != KESTREL_DTYPE_UINT8
        || view.quant.scale_dtype != KESTREL_DTYPE_UNKNOWN
        || view.quant.zero_point_dtype != KESTREL_DTYPE_UNKNOWN
        || view.quant.group_size as usize != format.block_elements()
        || view.quant.flags != 0
        || view.quant.reserved0 != 0
        || view.dtype != KESTREL_DTYPE_UINT8
    {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    if view.scales.kind != KESTREL_SOURCE_NONE || view.zero_points.kind != KESTREL_SOURCE_NONE {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    if view.rank != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rows = view.shape[0];
    let cols = view.shape[1];
    if rows == 0 || cols == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if view.strides[0] != cols || view.strides[1] != 1 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let data_bytes = format.matrix_bytes(rows, cols)?;
    // SAFETY: view.data was validated by the ABI caller and resolve_source
    // checks its exact byte count, source kind, buffer bounds and handle magic.
    let data_ptr = unsafe { resolve_source(&view.data, data_bytes)? };
    let rows_usize = usize::try_from(rows).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let cols_usize = usize::try_from(cols).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let data_len = usize::try_from(data_bytes).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let data: &[u8] = if data_len == 0 {
        &[]
    } else {
        // SAFETY: resolve_source returned a non-null pointer valid for
        // data_len bytes for the duration of this call; NativeMatrix copies it.
        unsafe { core::slice::from_raw_parts(data_ptr, data_len) }
    };
    let matrix = NativeMatrix::from_slice(format, rows_usize, cols_usize, data)?;
    let prepared = Box::into_raw(Box::new(RefPreparedWeight {
        magic: MAGIC_WEIGHT,
        dtype: KESTREL_DTYPE_F32,
        quantized: true,
        shape: [rows, cols],
        values: Vec::new(),
        native: Some(matrix),
        nvfp4: None,
    }));
    // SAFETY: out was checked non-null by prepare_weight_impl and points to a
    // caller-provided out slot; prepared is a fresh plugin-owned allocation.
    unsafe {
        *out = prepared.cast::<KestrelPreparedWeight>();
    }
    Ok(())
}

pub(crate) unsafe fn prepare_weight_impl(
    context: *mut KestrelContext,
    weight: *const KestrelWeightView,
    out: *mut *mut KestrelPreparedWeight,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    if weight.is_null() || out.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let view = unsafe { &*weight };
    if (view.struct_size as usize) < size_of::<KestrelWeightView>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if (view.quant.struct_size as usize) < size_of::<KestrelQuantSchema>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if view.quant.kind == KESTREL_QUANT_NVFP4 {
        prepare_nvfp4_weight(view, out)
    } else if let Some(format) = NativeFormat::from_quant_kind(view.quant.kind) {
        prepare_native_weight(view, format, out)
    } else if view.quant.kind == KESTREL_QUANT_NONE {
        prepare_plain_weight(view, out)
    } else {
        prepare_quantized_weight(view, out)
    }
}

pub(crate) unsafe fn prepared_weight_destroy_impl(
    weight: *mut KestrelPreparedWeight,
) -> Result<(), KestrelStatus> {
    let ptr = weight.cast::<RefPreparedWeight>();
    unsafe { validate_magic(ptr, MAGIC_WEIGHT)? };
    unsafe {
        drop(Box::from_raw(ptr));
    }
    Ok(())
}

pub(crate) unsafe fn embedding_lookup_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelEmbeddingArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelEmbeddingArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    if args_ref.weight.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let weight_ptr = args_ref.weight.cast::<RefPreparedWeight>();
    unsafe { validate_magic(weight_ptr, MAGIC_WEIGHT)? };
    let weight = unsafe { &*weight_ptr };
    let token_ids = unsafe { parse_required_view(&args_ref.token_ids)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    if token_ids.dtype() != KESTREL_DTYPE_UINT32 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if token_ids.rank() != 1 || out.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if weight.quantized {
        require_float_dtype(&out)?;
    } else if out.dtype() != weight.dtype {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens_count = token_ids.shape()[0];
    let vocab = weight.shape[0];
    let hidden = weight.shape[1];
    if out.shape()[0] != tokens_count || out.shape()[1] != hidden {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if tokens_count == 0 {
        return Ok(());
    }
    let hidden_usize = usize::try_from(hidden).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let tokens = usize::try_from(tokens_count).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let vocab_usize = usize::try_from(vocab).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    weight.validate_storage(vocab_usize, hidden_usize)?;
    let token_values = token_ids.read_u32()?;
    if token_values.len() != tokens {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let total = tokens
        .checked_mul(hidden_usize)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let mut out_values = try_vec_f32(total)?;
    for (row, &token) in token_values.iter().enumerate() {
        let token_u64 = token as u64;
        if token_u64 >= vocab {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let token_usize = usize::try_from(token_u64).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let dst_start = row
            .checked_mul(hidden_usize)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let dst_end = dst_start
            .checked_add(hidden_usize)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let dst = out_values
            .get_mut(dst_start..dst_end)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        if weight.native_matrix().is_some() || weight.nvfp4_matrix().is_some() {
            weight.write_row_f32(token_usize, dst)?;
        } else {
            let src_start = token_usize
                .checked_mul(hidden_usize)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let src_end = src_start
                .checked_add(hidden_usize)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let src = weight
                .values
                .get(src_start..src_end)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            dst.copy_from_slice(src);
        }
    }
    out.write_f32(&out_values)
}

pub(crate) unsafe extern "C" fn api_prepare_weight(
    context: *mut KestrelContext,
    weight: *const KestrelWeightView,
    out: *mut *mut KestrelPreparedWeight,
) -> KestrelStatus {
    guard(
        || match unsafe { prepare_weight_impl(context, weight, out) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}

pub(crate) unsafe extern "C" fn api_prepared_weight_destroy(
    weight: *mut KestrelPreparedWeight,
) -> KestrelStatus {
    guard(|| match unsafe { prepared_weight_destroy_impl(weight) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_embedding_lookup(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelEmbeddingArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { embedding_lookup_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
