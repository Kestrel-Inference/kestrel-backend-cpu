// SPDX-License-Identifier: Apache-2.0

//! Validate ABI views and weights before executing the cached expert path.

use super::{pool_ref, reject_overlaps, require_views_context};
use crate::dtype::require_float_dtype;
use crate::handles::validate_context_stream_owned;
use crate::ops_qwen4::expert::{SharedExpert, accumulate};
use crate::ops_qwen4::math::{row_slice, row_slice_mut};
use crate::ops_qwen4::{expect_view_shape, to_usize};
use crate::util::{guard, try_vec_f32};
use crate::view::{ViewRef, parse_required_view};
use core::mem::size_of;
use kestrel_backend_abi::*;

struct CachedViews {
    hidden: ViewRef,
    out: ViewRef,
    selected_idx: ViewRef,
    selected_prob: ViewRef,
    expert_slots: ViewRef,
}

impl CachedViews {
    unsafe fn parse(
        context: *mut KestrelContext,
        args_ref: &KestrelMoeForwardCachedArgs,
    ) -> Result<Self, KestrelStatus> {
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

        Ok(Self {
            hidden,
            out,
            selected_idx,
            selected_prob,
            expert_slots,
        })
    }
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
    let CachedViews {
        hidden,
        out,
        selected_idx,
        selected_prob,
        expert_slots,
    } = unsafe { CachedViews::parse(context, args_ref)? };
    let shared = unsafe {
        SharedExpert::parse(
            args_ref.shared_gate_up,
            args_ref.shared_down,
            args_ref.shared_gate_weight,
            args_ref.hidden_size,
            args_ref.shared_intermediate_size,
        )?
    };
    let hidden_u64 = u64::from(args_ref.hidden_size);
    let tokens_u64 = hidden.shape()[0];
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
    let shared_intermediate = shared.as_ref().map_or(0, SharedExpert::width);
    let experts = args_ref.num_experts as usize;
    let top_k = args_ref.top_k as usize;
    let selections = tokens.checked_mul(top_k).ok_or(KESTREL_ERR_INVALID_ARG)?;

    let hidden_values = hidden.read_f32()?;
    let selected_idx_values = selected_idx.read_u32()?;
    let selected_prob_values = selected_prob.read_f32()?;
    let expert_slots_values = expert_slots.read_u32()?;
    if selected_idx_values.len() != selections
        || selected_prob_values.len() != selections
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
        for rank_index in rank_base..rank_base + top_k {
            if let Some(slot) =
                pool.resolve_slot(&expert_slots_values, selected_idx_values[rank_index])?
            {
                accumulate(
                    &slot.gate_up,
                    &slot.down,
                    input_row,
                    &mut mid[..intermediate],
                    token_out,
                    selected_prob_values[rank_index],
                )?;
            }
        }
        if let Some(expert) = &shared {
            expert.accumulate(input_row, &mut mid, token_out)?;
        }
    }
    out.write_f32(&out_values)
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
