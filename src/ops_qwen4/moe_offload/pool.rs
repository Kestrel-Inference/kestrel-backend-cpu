// SPDX-License-Identifier: Apache-2.0

use crate::handles::{
    MAGIC_CONTEXT, MAGIC_EXPERT_POOL, RefContext, validate_context_stream_owned, validate_magic,
};
use crate::native::{NativeFormat, NativeMatrix, StoredMatrix};
use crate::nvfp4::Nvfp4Matrix;
use crate::util::guard;
use core::mem::{align_of, size_of};
use kestrel_backend_abi::*;

const W4_GROUP_SIZE: u32 = 32;

pub(crate) struct PoolSlot {
    pub(crate) gate_up: StoredMatrix,
    pub(crate) down: StoredMatrix,
}

#[repr(C)]
pub(crate) struct RefExpertPool {
    pub(crate) magic: u64,
    pub(crate) context: *mut KestrelContext,
    pub(crate) max_slots: u32,
    pub(crate) gate_up_rows: u32,
    pub(crate) gate_up_cols: u32,
    pub(crate) down_rows: u32,
    pub(crate) down_cols: u32,
    pub(crate) quant_kind: u32,
    pub(crate) group_size: u32,
    pub(crate) slots: Vec<Option<PoolSlot>>,
}

impl RefExpertPool {
    /// An unrouted or host-resident expert contributes through the caller's fallback.
    pub(super) fn resolve_slot(
        &self,
        slots: &[u32],
        expert: u32,
    ) -> Result<Option<&PoolSlot>, KestrelStatus> {
        let Some(&slot) = slots.get(expert as usize) else {
            return Ok(None);
        };
        if slot == u32::MAX {
            return Ok(None);
        }
        self.slots
            .get(slot as usize)
            .and_then(Option::as_ref)
            .map(Some)
            .ok_or(KESTREL_ERR_INVALID_ARG)
    }
}

fn expected_group_size(quant_kind: u32) -> Option<u32> {
    match quant_kind {
        KESTREL_QUANT_BLOCK_SCALED => Some(W4_GROUP_SIZE),
        KESTREL_QUANT_PER_CHANNEL => Some(0),
        KESTREL_QUANT_NVFP4 => Some(16),
        _ => NativeFormat::from_quant_kind(quant_kind)
            .and_then(|format| u32::try_from(format.block_elements()).ok()),
    }
}

fn expected_quant_bytes(
    quant_kind: u32,
    rows: u64,
    cols: u64,
) -> Result<(u64, u64), KestrelStatus> {
    if let Some(format) = NativeFormat::from_quant_kind(quant_kind) {
        return format.matrix_bytes(rows, cols).map(|bytes| (bytes, 0));
    }
    match quant_kind {
        KESTREL_QUANT_BLOCK_SCALED => {
            if cols == 0 || !cols.is_multiple_of(u64::from(W4_GROUP_SIZE)) {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            let numel = rows.checked_mul(cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let data_bytes = numel / 2;
            let groups_per_row = cols / u64::from(W4_GROUP_SIZE);
            let scale_bytes = rows
                .checked_mul(groups_per_row)
                .and_then(|count| count.checked_mul(2))
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            Ok((data_bytes, scale_bytes))
        }
        KESTREL_QUANT_PER_CHANNEL => {
            let data_bytes = rows.checked_mul(cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let scale_bytes = rows.checked_mul(2).ok_or(KESTREL_ERR_INVALID_ARG)?;
            Ok((data_bytes, scale_bytes))
        }
        KESTREL_QUANT_NVFP4 => {
            if rows == 0 || cols == 0 || !cols.is_multiple_of(16) {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            let data_bytes = rows
                .checked_mul(cols)
                .and_then(|numel| numel.checked_div(2))
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let scale_bytes = rows
                .checked_mul(cols / 16)
                .and_then(|groups| groups.checked_add(4))
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            Ok((data_bytes, scale_bytes))
        }
        _ => Err(KESTREL_ERR_UNSUPPORTED),
    }
}

unsafe fn load_host_matrix(
    descriptor: *const KestrelHostQuantMatrix,
    pool: &RefExpertPool,
    expected_rows: u32,
    expected_cols: u32,
) -> Result<StoredMatrix, KestrelStatus> {
    if descriptor.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let matrix = unsafe { &*descriptor };
    if (matrix.struct_size as usize) < size_of::<KestrelHostQuantMatrix>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if matrix.reserved0 != 0
        || matrix.quant_kind != pool.quant_kind
        || matrix.group_size != pool.group_size
        || matrix.rows != expected_rows
        || matrix.cols != expected_cols
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rows = u64::from(matrix.rows);
    let cols = u64::from(matrix.cols);
    let (expected_data_bytes, expected_scale_bytes) =
        expected_quant_bytes(matrix.quant_kind, rows, cols)?;
    if matrix.data_bytes != expected_data_bytes || matrix.scales_bytes != expected_scale_bytes {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if expected_data_bytes > 0 && matrix.data.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if expected_scale_bytes > 0 && matrix.scales.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let data_len = usize::try_from(expected_data_bytes).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let scale_len = usize::try_from(expected_scale_bytes).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let data: &[u8] = if data_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(matrix.data.cast::<u8>(), data_len) }
    };
    let scales: &[u8] = if scale_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(matrix.scales.cast::<u8>(), scale_len) }
    };
    let rows_usize = usize::try_from(matrix.rows).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let cols_usize = usize::try_from(matrix.cols).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    match matrix.quant_kind {
        KESTREL_QUANT_BLOCK_SCALED => {
            let values = kestrel_weights::dequantize_w4_group32(data, scales, rows, cols)
                .map_err(|_| KESTREL_ERR_INVALID_ARG)?;
            StoredMatrix::dense(rows_usize, cols_usize, values)
        }
        KESTREL_QUANT_PER_CHANNEL => {
            let values = kestrel_weights::dequantize_w8_per_channel(data, scales, rows, cols)
                .map_err(|_| KESTREL_ERR_INVALID_ARG)?;
            StoredMatrix::dense(rows_usize, cols_usize, values)
        }
        KESTREL_QUANT_NVFP4 => {
            let matrix = Nvfp4Matrix::from_slices(rows_usize, cols_usize, data, scales)?;
            Ok(StoredMatrix::nvfp4(matrix))
        }
        _ => {
            let format =
                NativeFormat::from_quant_kind(matrix.quant_kind).ok_or(KESTREL_ERR_UNSUPPORTED)?;
            let native = NativeMatrix::from_slice(format, rows_usize, cols_usize, data)?;
            Ok(StoredMatrix::native(native))
        }
    }
}

pub(crate) unsafe fn pool_ref<'a>(
    pool: *mut KestrelExpertPool,
) -> Result<&'a RefExpertPool, KestrelStatus> {
    if pool.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let pool_ptr = pool.cast::<RefExpertPool>();
    unsafe { validate_magic(pool_ptr, MAGIC_EXPERT_POOL)? };
    Ok(unsafe { &*pool_ptr })
}

struct PoolLayout {
    max_slots: u32,
    gate_up_rows: u32,
    gate_up_cols: u32,
    down_rows: u32,
    down_cols: u32,
    quant_kind: u32,
    group_size: u32,
}

unsafe fn expert_pool_create_impl(
    context: *mut KestrelContext,
    layout: PoolLayout,
    out: *mut *mut KestrelExpertPool,
) -> Result<(), KestrelStatus> {
    let PoolLayout {
        max_slots,
        gate_up_rows,
        gate_up_cols,
        down_rows,
        down_cols,
        quant_kind,
        group_size,
    } = layout;
    if out.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    unsafe {
        *out = core::ptr::null_mut();
    }
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    let Some(expected_group) = expected_group_size(quant_kind) else {
        return Err(KESTREL_ERR_INVALID_ARG);
    };
    if group_size != expected_group {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if gate_up_rows == 0 || gate_up_cols == 0 || down_rows == 0 || down_cols == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    expected_quant_bytes(quant_kind, u64::from(gate_up_rows), u64::from(gate_up_cols))?;
    expected_quant_bytes(quant_kind, u64::from(down_rows), u64::from(down_cols))?;
    let slot_count = usize::try_from(max_slots).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let mut slots = Vec::new();
    slots
        .try_reserve_exact(slot_count)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    slots.resize_with(slot_count, || None);
    let pool = Box::into_raw(Box::new(RefExpertPool {
        magic: MAGIC_EXPERT_POOL,
        context,
        max_slots,
        gate_up_rows,
        gate_up_cols,
        down_rows,
        down_cols,
        quant_kind,
        group_size,
        slots,
    }));
    unsafe {
        *out = pool.cast::<KestrelExpertPool>();
    }
    Ok(())
}

unsafe fn expert_pool_destroy_impl(pool: *mut KestrelExpertPool) -> Result<(), KestrelStatus> {
    let pool_ptr = pool.cast::<RefExpertPool>();
    unsafe { validate_magic(pool_ptr, MAGIC_EXPERT_POOL)? };
    unsafe {
        drop(Box::from_raw(pool_ptr));
    }
    Ok(())
}

unsafe fn expert_pool_upload_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    pool: *mut KestrelExpertPool,
    slot: u32,
    gate_up: *const KestrelHostQuantMatrix,
    down: *const KestrelHostQuantMatrix,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream_owned(context, stream)? };
    let pool_ref = unsafe { pool_ref(pool)? };
    if pool_ref.context != context {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let slot_index = usize::try_from(slot).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    if slot_index >= pool_ref.slots.len() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let gate_up_values = unsafe {
        load_host_matrix(
            gate_up,
            pool_ref,
            pool_ref.gate_up_rows,
            pool_ref.gate_up_cols,
        )?
    };
    let down_values =
        unsafe { load_host_matrix(down, pool_ref, pool_ref.down_rows, pool_ref.down_cols)? };
    let pool_mut = unsafe { &mut *pool.cast::<RefExpertPool>() };
    if let Some(slot_entry) = pool_mut.slots.get_mut(slot_index) {
        *slot_entry = Some(PoolSlot {
            gate_up: gate_up_values,
            down: down_values,
        });
    } else {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(())
}

unsafe fn expert_pool_upload_batch_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    pool: *mut KestrelExpertPool,
    uploads: *const KestrelExpertUpload,
    count: u64,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream_owned(context, stream)? };
    let pool_ref = unsafe { pool_ref(pool)? };
    if pool_ref.context != context {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if count == 0 {
        return Ok(());
    }
    if uploads.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let count_usize = usize::try_from(count).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    count_usize
        .checked_mul(size_of::<KestrelExpertUpload>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if !(uploads as usize).is_multiple_of(align_of::<KestrelExpertUpload>()) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let entries = unsafe { core::slice::from_raw_parts(uploads, count_usize) };
    let mut prepared: Vec<(usize, StoredMatrix, StoredMatrix)> = Vec::new();
    prepared
        .try_reserve_exact(count_usize)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    for entry in entries {
        if (entry.struct_size as usize) < size_of::<KestrelExpertUpload>() {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let slot_index = usize::try_from(entry.slot).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        if slot_index >= pool_ref.slots.len() {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        if prepared
            .iter()
            .any(|(existing, _, _)| *existing == slot_index)
        {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let gate_up_values = unsafe {
            load_host_matrix(
                &entry.gate_up,
                pool_ref,
                pool_ref.gate_up_rows,
                pool_ref.gate_up_cols,
            )?
        };
        let down_values = unsafe {
            load_host_matrix(
                &entry.down,
                pool_ref,
                pool_ref.down_rows,
                pool_ref.down_cols,
            )?
        };
        prepared.push((slot_index, gate_up_values, down_values));
    }
    let pool_mut = unsafe { &mut *pool.cast::<RefExpertPool>() };
    for (slot_index, gate_up, down) in prepared {
        let slot_entry = pool_mut
            .slots
            .get_mut(slot_index)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        *slot_entry = Some(PoolSlot { gate_up, down });
    }
    Ok(())
}

pub(crate) unsafe extern "C" fn api_expert_pool_create(
    context: *mut KestrelContext,
    max_slots: u32,
    gate_up_rows: u32,
    gate_up_cols: u32,
    down_rows: u32,
    down_cols: u32,
    quant_kind: u32,
    group_size: u32,
    out: *mut *mut KestrelExpertPool,
) -> KestrelStatus {
    guard(|| {
        match unsafe {
            expert_pool_create_impl(
                context,
                PoolLayout {
                    max_slots,
                    gate_up_rows,
                    gate_up_cols,
                    down_rows,
                    down_cols,
                    quant_kind,
                    group_size,
                },
                out,
            )
        } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        }
    })
}

pub(crate) unsafe extern "C" fn api_expert_pool_destroy(
    pool: *mut KestrelExpertPool,
) -> KestrelStatus {
    guard(|| match unsafe { expert_pool_destroy_impl(pool) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_expert_pool_upload(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    pool: *mut KestrelExpertPool,
    slot: u32,
    gate_up: *const KestrelHostQuantMatrix,
    down: *const KestrelHostQuantMatrix,
) -> KestrelStatus {
    guard(
        || match unsafe { expert_pool_upload_impl(context, stream, pool, slot, gate_up, down) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}

pub(crate) unsafe extern "C" fn api_expert_pool_upload_batch(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    pool: *mut KestrelExpertPool,
    uploads: *const KestrelExpertUpload,
    count: u64,
) -> KestrelStatus {
    guard(|| {
        match unsafe { expert_pool_upload_batch_impl(context, stream, pool, uploads, count) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        }
    })
}
