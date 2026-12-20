// SPDX-License-Identifier: Apache-2.0

use core::mem::size_of;

use kestrel_backend_abi::{
    KESTREL_MAX_TENSOR_RANK, KestrelContext, KestrelStatus, KestrelStream, KestrelTensorView,
};

use crate::dtype::require_float_dtype;
use crate::handles::validate_context_stream_owned;
use crate::util::guard;
use crate::view::ViewRef;

mod attention;
mod basic;
mod merge;

pub(crate) use attention::api_vision_varlen_sdpa;
pub(crate) use basic::{
    api_vision_gelu, api_vision_layernorm, api_vision_normalize_patchify, api_vision_rope_2d,
};
pub(crate) use merge::{api_vision_row_gather, api_vision_scatter_embed, api_vision_spatial_merge};

pub(super) fn validate_session(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream_owned(context, stream) }
}

pub(super) fn check_header<T>(
    struct_size: u32,
    flags: u32,
    allowed_flags: u32,
) -> Result<(), KestrelStatus> {
    if (struct_size as usize) < size_of::<T>() || flags & !allowed_flags != 0 {
        return Err(kestrel_backend_abi::KESTREL_ERR_INVALID_ARG);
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
        Err(kestrel_backend_abi::KESTREL_ERR_INVALID_ARG)
    }
}

pub(super) fn expect_shape(view: &ViewRef, expected: &[u64]) -> Result<(), KestrelStatus> {
    if view.rank() != expected.len()
        || view
            .shape()
            .iter()
            .zip(expected.iter())
            .any(|(actual, wanted)| actual != wanted)
    {
        return Err(kestrel_backend_abi::KESTREL_ERR_INVALID_ARG);
    }
    Ok(())
}

pub(super) fn require_float_compute_views(views: &[&ViewRef]) -> Result<u32, KestrelStatus> {
    let first = views
        .first()
        .ok_or(kestrel_backend_abi::KESTREL_ERR_INVALID_ARG)?;
    require_float_dtype(first)?;
    let dtype = first.dtype();
    for &view in &views[1..] {
        require_float_dtype(view)?;
        if view.dtype() != dtype {
            return Err(kestrel_backend_abi::KESTREL_ERR_INVALID_ARG);
        }
    }
    Ok(dtype)
}

pub(super) fn to_usize(value: u64) -> Result<usize, KestrelStatus> {
    usize::try_from(value).map_err(|_| kestrel_backend_abi::KESTREL_ERR_INVALID_ARG)
}

pub(super) fn exact_view_alias(a: &KestrelTensorView, b: &KestrelTensorView) -> bool {
    if a.buffer.is_null() || b.buffer.is_null() {
        return false;
    }
    if a.buffer != b.buffer
        || a.byte_offset != b.byte_offset
        || a.dtype != b.dtype
        || a.rank != b.rank
    {
        return false;
    }
    let rank = a.rank as usize;
    if rank == 0 || rank > KESTREL_MAX_TENSOR_RANK as usize {
        return false;
    }
    a.shape[..rank] == b.shape[..rank] && a.strides[..rank] == b.strides[..rank]
}

pub(super) fn guard_impl<F>(body: F) -> KestrelStatus
where
    F: FnOnce() -> Result<(), KestrelStatus>,
{
    guard(|| match body() {
        Ok(()) => kestrel_backend_abi::KESTREL_OK,
        Err(status) => status,
    })
}

pub(super) fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x > 0.0 { 1.0 } else { -1.0 };
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erfc = poly * (-ax * ax).exp();
    sign * (1.0 - erfc)
}
