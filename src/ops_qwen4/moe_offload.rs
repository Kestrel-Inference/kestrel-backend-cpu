// SPDX-License-Identifier: Apache-2.0

use super::math::row_slice;
use super::router::RouterWorkspace;
use super::{expect_view_shape, expect_weight_shape, to_usize, weight_ref};
use crate::dtype::require_float_dtype;
use crate::handles::validate_context_stream_owned;
use crate::util::{guard, try_vec_f32, try_vec_u32};
use crate::view::{ViewRef, parse_required_view};
use core::mem::size_of;
use kestrel_backend_abi::*;

mod cached;
mod pool;
#[cfg(test)]
mod support;

pub(crate) use cached::api_moe_forward_cached;
pub(crate) use pool::{
    RefExpertPool, api_expert_pool_create, api_expert_pool_destroy, api_expert_pool_upload,
    api_expert_pool_upload_batch, pool_ref,
};
#[cfg(test)]
pub(crate) use support::expert_pool_slot_snapshot;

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
    let selections = tokens.checked_mul(top_k).ok_or(KESTREL_ERR_INVALID_ARG)?;
    let mut selected_idx_values = try_vec_u32(selections)?;
    let mut selected_prob_values = try_vec_f32(selections)?;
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
