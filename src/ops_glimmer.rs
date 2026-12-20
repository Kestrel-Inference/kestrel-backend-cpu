use core::mem::size_of;

use kestrel_backend_abi::{
    KESTREL_DTYPE_UINT8, KESTREL_DTYPE_UINT32, KESTREL_ERR_INVALID_ARG, KESTREL_ERR_OUT_OF_MEMORY,
    KESTREL_OK, KestrelContext, KestrelStatus, KestrelStream,
};
use kestrel_model_glimmer_ext::*;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::util::guard;
use crate::view::ViewRef;

mod attention;
mod kv_quant;
mod softcap;

pub(crate) use attention::api_paged_attention_quant;
pub(crate) use kv_quant::api_kv_write_quant;
pub(crate) use softcap::api_logit_softcap;

pub(super) unsafe fn validate_context_stream(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
) -> Result<(), KestrelStatus> {
    unsafe { crate::ops_qwen4::validate_context_stream(context, stream) }
}

pub(super) fn check_args_header<T>(
    args: *const T,
    struct_size: u32,
    flags: u32,
    allowed_flags: u32,
) -> Result<(), KestrelStatus> {
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if (struct_size as usize) < size_of::<T>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if flags & !allowed_flags != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(())
}

pub(super) fn require_owned(
    view: &ViewRef,
    context: *mut KestrelContext,
) -> Result<(), KestrelStatus> {
    if view.belongs_to(context) {
        Ok(())
    } else {
        Err(KESTREL_ERR_INVALID_ARG)
    }
}

pub(super) fn expect_shape(view: &ViewRef, expected: &[u64]) -> Result<(), KestrelStatus> {
    crate::ops_qwen4::expect_view_shape(view, expected)
}

pub(super) fn to_usize(value: u64) -> Result<usize, KestrelStatus> {
    crate::ops_qwen4::to_usize(value)
}

pub(super) fn require_u8_cache(view: &ViewRef) -> Result<(), KestrelStatus> {
    require_dtype(view, KESTREL_DTYPE_UINT8).map_err(|_| KESTREL_ERR_INVALID_ARG)
}

pub(super) fn require_u32(view: &ViewRef) -> Result<(), KestrelStatus> {
    require_dtype(view, KESTREL_DTYPE_UINT32)
}

/// Validated canonical quantized-KV row geometry shared by both extension ops.
#[derive(Debug, Clone, Copy)]
pub(super) struct QuantLayout {
    pub(super) quant_kind: u32,
    pub(super) head_dim: usize,
    pub(super) groups: usize,
    pub(super) row_bytes: usize,
}

impl QuantLayout {
    pub(super) fn new(head_dim: u64, quant_kind: u32) -> Result<Self, KestrelStatus> {
        if head_dim == 0 || !head_dim.is_multiple_of(32) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let data_bytes_per_group = match quant_kind {
            KESTREL_GLIMMER_KV_QUANT_INT8 | KESTREL_GLIMMER_KV_QUANT_FP8 => 32usize,
            KESTREL_GLIMMER_KV_QUANT_W4 => 16usize,
            _ => return Err(KESTREL_ERR_INVALID_ARG),
        };
        let head_dim = to_usize(head_dim)?;
        let groups = head_dim / 32;
        let data_bytes = groups
            .checked_mul(data_bytes_per_group)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let scale_bytes = groups.checked_mul(2).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let row_bytes = scale_bytes
            .checked_add(data_bytes)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        Ok(Self {
            quant_kind,
            head_dim,
            groups,
            row_bytes,
        })
    }

    pub(super) fn cache_bytes(
        &self,
        num_blocks: u64,
        block_size: u64,
        num_kv_heads: u64,
    ) -> Result<usize, KestrelStatus> {
        let row_bytes = u64::try_from(self.row_bytes).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        num_blocks
            .checked_mul(block_size)
            .and_then(|slots| slots.checked_mul(num_kv_heads))
            .and_then(|rows| rows.checked_mul(row_bytes))
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or(KESTREL_ERR_OUT_OF_MEMORY)
    }

    pub(super) fn row_offset(
        &self,
        block_id: usize,
        offset_in_block: usize,
        block_size: usize,
        num_kv_heads: usize,
        kv_head: usize,
    ) -> Result<(usize, usize), KestrelStatus> {
        let slot = block_id
            .checked_mul(block_size)
            .and_then(|base| base.checked_add(offset_in_block))
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let row_index = slot
            .checked_mul(num_kv_heads)
            .and_then(|base| base.checked_add(kv_head))
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let start = row_index
            .checked_mul(self.row_bytes)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let end = start
            .checked_add(self.row_bytes)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        Ok((start, end))
    }
}

pub(super) fn require_float_compute_views(views: &[&ViewRef]) -> Result<u32, KestrelStatus> {
    require_float_dtype(views[0])?;
    let dtype = views[0].dtype();
    for &view in &views[1..] {
        require_float_dtype(view)?;
        if view.dtype() != dtype {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    Ok(dtype)
}

pub(super) fn guard_impl<F>(body: F) -> KestrelStatus
where
    F: FnOnce() -> Result<(), KestrelStatus>,
{
    guard(|| match body() {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(super) fn ensure_no_output_alias(
    outputs: &[&ViewRef],
    inputs: &[&ViewRef],
) -> Result<(), KestrelStatus> {
    for (index, &output) in outputs.iter().enumerate() {
        for &input in inputs {
            if output.overlaps(input) {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
        }
        for &other_output in &outputs[index + 1..] {
            if output.overlaps(other_output) {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
        }
    }
    Ok(())
}
