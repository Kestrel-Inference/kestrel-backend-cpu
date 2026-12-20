use core::mem::{align_of, size_of};

use kestrel_backend_abi::*;

use crate::dtype::require_float_dtype;
use crate::handles::{
    MAGIC_CONTEXT, MAGIC_EXPERT_POOL, RefContext, validate_context_stream_owned, validate_magic,
};
use crate::native::{NativeFormat, NativeMatrix, StoredMatrix};
use crate::nvfp4::Nvfp4Matrix;
use crate::util::{guard, try_vec_f32, try_vec_u32};
use crate::view::{ViewRef, parse_required_view};

use super::math::{row_slice, row_slice_mut, sigmoid_f32, silu_f32};
use super::router::RouterWorkspace;
use super::{expect_view_shape, expect_weight_shape, to_usize, weight_ref};

mod support;
#[cfg(test)]
pub(crate) use support::expert_pool_slot_snapshot;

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

fn expected_group_size(quant_kind: u32) -> Option<u32> {
    match quant_kind {
        KESTREL_QUANT_BLOCK_SCALED => Some(W4_GROUP_SIZE),
        KESTREL_QUANT_PER_CHANNEL => Some(0),
        KESTREL_QUANT_NVFP4 => Some(16),
        _ => NativeFormat::from_quant_kind(quant_kind).map(|format| format.block_elements() as u32),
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

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
unsafe fn expert_pool_create_impl(
    context: *mut KestrelContext,
    max_slots: u32,
    gate_up_rows: u32,
    gate_up_cols: u32,
    down_rows: u32,
    down_cols: u32,
    quant_kind: u32,
    group_size: u32,
    out: *mut *mut KestrelExpertPool,
) -> Result<(), KestrelStatus> {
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

fn reject_overlaps(views: &[&ViewRef]) -> Result<(), KestrelStatus> {
    for (index, left) in views.iter().enumerate() {
        for right in &views[index + 1..] {
            if left.overlaps(right) {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
        }
    }
    Ok(())
}

fn require_views_context(
    context: *mut KestrelContext,
    views: &[&ViewRef],
) -> Result<(), KestrelStatus> {
    for view in views {
        if !view.belongs_to(context) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    Ok(())
}

unsafe fn moe_route_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMoeRouteArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream_owned(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelMoeRouteArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags & !KESTREL_MOE_FLAG_NORM_TOPK_PROB != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.num_experts == 0
        || args_ref.top_k == 0
        || args_ref.top_k > args_ref.num_experts
        || args_ref.hidden_size == 0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let norm_topk = args_ref.flags & KESTREL_MOE_FLAG_NORM_TOPK_PROB != 0;
    let hidden = unsafe { parse_required_view(&args_ref.hidden)? };
    let selected_idx = unsafe { parse_required_view(&args_ref.selected_idx)? };
    let selected_prob = unsafe { parse_required_view(&args_ref.selected_prob)? };
    require_float_dtype(&hidden)?;
    if selected_idx.dtype() != KESTREL_DTYPE_UINT32 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if selected_prob.dtype() != KESTREL_DTYPE_F32 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if hidden.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens_u64 = hidden.shape()[0];
    let hidden_u64 = u64::from(args_ref.hidden_size);
    let top_k_u64 = u64::from(args_ref.top_k);
    expect_view_shape(&hidden, &[tokens_u64, hidden_u64])?;
    expect_view_shape(&selected_idx, &[tokens_u64, top_k_u64])?;
    expect_view_shape(&selected_prob, &[tokens_u64, top_k_u64])?;
    require_views_context(context, &[&hidden, &selected_idx, &selected_prob])?;
    reject_overlaps(&[&hidden, &selected_idx, &selected_prob])?;

    let router = unsafe { weight_ref(args_ref.router_weight)? };
    expect_weight_shape(&router, u64::from(args_ref.num_experts), hidden_u64)?;
    let tokens = to_usize(tokens_u64)?;
    if tokens == 0 {
        return Ok(());
    }
    let hidden_usize = to_usize(hidden_u64)?;
    let experts = to_usize(u64::from(args_ref.num_experts))?;
    let top_k = to_usize(top_k_u64)?;
    let hidden_values = hidden.read_f32()?;
    let mut selected_idx_values = try_vec_u32(tokens * top_k)?;
    let mut selected_prob_values = try_vec_f32(tokens * top_k)?;
    let mut workspace = RouterWorkspace::new(experts, top_k)?;
    for token in 0..tokens {
        let input_row = row_slice(
            &hidden_values,
            token
                .checked_mul(hidden_usize)
                .ok_or(KESTREL_ERR_INVALID_ARG)?,
            hidden_usize,
        )?;
        let selected = workspace.select_weight(&router, input_row, norm_topk)?;
        let base = token.checked_mul(top_k).ok_or(KESTREL_ERR_INVALID_ARG)?;
        for (rank, &(expert, probability)) in selected.iter().enumerate() {
            let offset = base.checked_add(rank).ok_or(KESTREL_ERR_INVALID_ARG)?;
            *selected_idx_values
                .get_mut(offset)
                .ok_or(KESTREL_ERR_INVALID_ARG)? =
                u32::try_from(expert).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
            *selected_prob_values
                .get_mut(offset)
                .ok_or(KESTREL_ERR_INVALID_ARG)? = probability;
        }
    }
    selected_idx.write_u32(&selected_idx_values)?;
    selected_prob.write_f32(&selected_prob_values)
}

unsafe fn moe_forward_cached_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMoeForwardCachedArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream_owned(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelMoeForwardCachedArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags != 0 || args_ref.reserved0 != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.num_experts == 0
        || args_ref.top_k == 0
        || args_ref.top_k > args_ref.num_experts
        || args_ref.moe_intermediate_size == 0
        || args_ref.hidden_size == 0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let hidden = unsafe { parse_required_view(&args_ref.hidden)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    let selected_idx = unsafe { parse_required_view(&args_ref.selected_idx)? };
    let selected_prob = unsafe { parse_required_view(&args_ref.selected_prob)? };
    let expert_slots = unsafe { parse_required_view(&args_ref.expert_slots)? };
    require_float_dtype(&hidden)?;
    require_float_dtype(&out)?;
    if out.dtype() != hidden.dtype() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if selected_idx.dtype() != KESTREL_DTYPE_UINT32
        || selected_prob.dtype() != KESTREL_DTYPE_F32
        || expert_slots.dtype() != KESTREL_DTYPE_UINT32
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if hidden.rank() != 2 || out.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens_u64 = hidden.shape()[0];
    let hidden_u64 = u64::from(args_ref.hidden_size);
    let top_k_u64 = u64::from(args_ref.top_k);
    let experts_u64 = u64::from(args_ref.num_experts);
    expect_view_shape(&hidden, &[tokens_u64, hidden_u64])?;
    expect_view_shape(&out, &[tokens_u64, hidden_u64])?;
    expect_view_shape(&selected_idx, &[tokens_u64, top_k_u64])?;
    expect_view_shape(&selected_prob, &[tokens_u64, top_k_u64])?;
    expect_view_shape(&expert_slots, &[experts_u64])?;
    require_views_context(
        context,
        &[&hidden, &out, &selected_idx, &selected_prob, &expert_slots],
    )?;
    reject_overlaps(&[&hidden, &out, &selected_idx, &selected_prob, &expert_slots])?;

    let shared_present = !args_ref.shared_gate_up.is_null() || !args_ref.shared_down.is_null();
    if (!args_ref.shared_gate_up.is_null()) != (!args_ref.shared_down.is_null()) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if !args_ref.shared_gate_weight.is_null() && !shared_present {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut shared_gate_up = None;
    let mut shared_down = None;
    let mut shared_gate_weight = None;
    let shared_intermediate_u64 = u64::from(args_ref.shared_intermediate_size);
    if shared_present {
        if args_ref.shared_intermediate_size == 0 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let gate_up_weight = unsafe { weight_ref(args_ref.shared_gate_up)? };
        let two_shared = shared_intermediate_u64
            .checked_mul(2)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        expect_weight_shape(&gate_up_weight, two_shared, hidden_u64)?;
        let down_weight = unsafe { weight_ref(args_ref.shared_down)? };
        expect_weight_shape(&down_weight, hidden_u64, shared_intermediate_u64)?;
        shared_gate_up = Some(gate_up_weight);
        shared_down = Some(down_weight);
        if !args_ref.shared_gate_weight.is_null() {
            let gate_weight = unsafe { weight_ref(args_ref.shared_gate_weight)? };
            expect_weight_shape(&gate_weight, 1, hidden_u64)?;
            shared_gate_weight = Some(gate_weight);
        }
    }

    let pool = unsafe { pool_ref(args_ref.pool)? };
    if pool.context != context {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let intermediate_u64 = u64::from(args_ref.moe_intermediate_size);
    let expected_gate_up_rows = intermediate_u64
        .checked_mul(2)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if u64::from(pool.gate_up_rows) != expected_gate_up_rows
        || u64::from(pool.gate_up_cols) != hidden_u64
        || u64::from(pool.down_rows) != hidden_u64
        || u64::from(pool.down_cols) != intermediate_u64
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens = to_usize(tokens_u64)?;
    if tokens == 0 {
        return Ok(());
    }
    let hidden_usize = to_usize(hidden_u64)?;
    let intermediate = to_usize(intermediate_u64)?;
    let shared_intermediate = if shared_present {
        to_usize(shared_intermediate_u64)?
    } else {
        0
    };
    let experts = to_usize(experts_u64)?;
    let top_k = to_usize(top_k_u64)?;

    let hidden_values = hidden.read_f32()?;
    let selected_idx_values = selected_idx.read_u32()?;
    let selected_prob_values = selected_prob.read_f32()?;
    let expert_slots_values = expert_slots.read_u32()?;
    if selected_idx_values.len() != tokens * top_k
        || selected_prob_values.len() != tokens * top_k
        || expert_slots_values.len() != experts
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let out_len = tokens
        .checked_mul(hidden_usize)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let mut out_values = try_vec_f32(out_len)?;
    let max_intermediate = intermediate.max(shared_intermediate);
    let mut mid = try_vec_f32(max_intermediate)?;

    for token in 0..tokens {
        let input_row = row_slice(
            &hidden_values,
            token
                .checked_mul(hidden_usize)
                .ok_or(KESTREL_ERR_INVALID_ARG)?,
            hidden_usize,
        )?;
        let token_out = row_slice_mut(
            &mut out_values,
            token
                .checked_mul(hidden_usize)
                .ok_or(KESTREL_ERR_INVALID_ARG)?,
            hidden_usize,
        )?;
        let rank_base = token.checked_mul(top_k).ok_or(KESTREL_ERR_INVALID_ARG)?;
        for rank in 0..top_k {
            let rank_index = rank_base.checked_add(rank).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let expert_id = *selected_idx_values
                .get(rank_index)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            if expert_id >= args_ref.num_experts {
                continue;
            }
            let expert_index = usize::try_from(expert_id).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
            let slot_value = *expert_slots_values
                .get(expert_index)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            if slot_value == u32::MAX {
                continue;
            }
            if slot_value >= pool.max_slots {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            let slot_index = usize::try_from(slot_value).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
            let slot = pool
                .slots
                .get(slot_index)
                .and_then(|entry| entry.as_ref())
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let probability = *selected_prob_values
                .get(rank_index)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            for intermediate_index in 0..intermediate {
                let gate = slot.gate_up.dot_row_f64(intermediate_index, input_row)? as f32;
                let up_index = intermediate_index
                    .checked_add(intermediate)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let up = slot.gate_up.dot_row_f64(up_index, input_row)? as f32;
                *mid.get_mut(intermediate_index)
                    .ok_or(KESTREL_ERR_INVALID_ARG)? = silu_f32(gate) * up;
            }
            let mid_slice = row_slice(&mid, 0, intermediate)?;
            for output_index in 0..hidden_usize {
                let expert_out = slot.down.dot_row_f64(output_index, mid_slice)? as f32;
                let output_value = token_out
                    .get_mut(output_index)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                *output_value += probability * expert_out;
            }
        }
        if let (Some(gate_up_weight), Some(down_weight)) = (&shared_gate_up, &shared_down) {
            for intermediate_index in 0..shared_intermediate {
                let gate = gate_up_weight.dot_row_f64(intermediate_index, input_row)? as f32;
                let up_index = intermediate_index
                    .checked_add(shared_intermediate)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let up = gate_up_weight.dot_row_f64(up_index, input_row)? as f32;
                *mid.get_mut(intermediate_index)
                    .ok_or(KESTREL_ERR_INVALID_ARG)? = silu_f32(gate) * up;
            }
            let shared_mid = row_slice(&mid, 0, shared_intermediate)?;
            let gate_scale = if let Some(gate_weight) = &shared_gate_weight {
                sigmoid_f32(gate_weight.dot_row_f64(0, input_row)? as f32)
            } else {
                1.0f32
            };
            for output_index in 0..hidden_usize {
                let shared_out =
                    down_weight.dot_row_f64(output_index, shared_mid)? as f32 * gate_scale;
                let output_value = token_out
                    .get_mut(output_index)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                *output_value += shared_out;
            }
        }
    }
    out.write_f32(&out_values)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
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
                max_slots,
                gate_up_rows,
                gate_up_cols,
                down_rows,
                down_cols,
                quant_kind,
                group_size,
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

pub(crate) unsafe extern "C" fn api_moe_route(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMoeRouteArgs,
) -> KestrelStatus {
    guard(|| match unsafe { moe_route_impl(context, stream, args) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_moe_forward_cached(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMoeForwardCachedArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { moe_forward_cached_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
