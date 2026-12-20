use core::mem::size_of;

use kestrel_backend_abi::*;

use crate::dtype::require_float_dtype;
use crate::util::{guard, read_host_slice, try_vec_f32};
use crate::view::parse_required_view;

use super::math::{row_slice, row_slice_mut, sigmoid_f32, silu_f32};
use super::router::RouterWorkspace;
use super::{
    expect_view_shape, expect_weight_shape, to_usize, validate_context_stream, weight_ref,
};

struct MoeGeometry {
    tokens: usize,
    experts: usize,
    top_k: usize,
    intermediate: usize,
    shared_intermediate: usize,
    hidden: usize,
}

fn parse_geometry(
    args: &KestrelMoeForwardArgs,
    hidden: &crate::view::ViewRef,
    out: &crate::view::ViewRef,
) -> Result<MoeGeometry, KestrelStatus> {
    if args.num_experts == 0
        || args.top_k == 0
        || args.top_k > args.num_experts
        || args.moe_intermediate_size == 0
        || args.hidden_size == 0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if hidden.rank() != 2 || out.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens = hidden.shape()[0];
    let hidden_u64 = args.hidden_size as u64;
    expect_view_shape(hidden, &[tokens, hidden_u64])?;
    expect_view_shape(out, &[tokens, hidden_u64])?;
    Ok(MoeGeometry {
        tokens: to_usize(tokens)?,
        experts: to_usize(args.num_experts as u64)?,
        top_k: to_usize(args.top_k as u64)?,
        intermediate: to_usize(args.moe_intermediate_size as u64)?,
        shared_intermediate: to_usize(args.shared_intermediate_size as u64)?,
        hidden: to_usize(hidden_u64)?,
    })
}

pub(crate) unsafe fn moe_forward_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMoeForwardArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelMoeForwardArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags & !KESTREL_MOE_FLAG_NORM_TOPK_PROB != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let norm_topk = args_ref.flags & KESTREL_MOE_FLAG_NORM_TOPK_PROB != 0;
    let hidden = unsafe { parse_required_view(&args_ref.hidden)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    require_float_dtype(&hidden)?;
    require_float_dtype(&out)?;
    if out.dtype() != hidden.dtype() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let geometry = parse_geometry(args_ref, &hidden, &out)?;
    if out.overlaps(&hidden) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }

    let router = unsafe { weight_ref(args_ref.router_weight)? };
    let hidden_u64 = args_ref.hidden_size as u64;
    let experts_u64 = args_ref.num_experts as u64;
    expect_weight_shape(&router, experts_u64, hidden_u64)?;
    if args_ref.expert_gate_up.is_null() || args_ref.expert_down.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let gate_up_pointers = unsafe {
        read_host_slice::<*mut KestrelPreparedWeight>(args_ref.expert_gate_up, geometry.experts)?
    };
    let down_pointers = unsafe {
        read_host_slice::<*mut KestrelPreparedWeight>(args_ref.expert_down, geometry.experts)?
    };
    let intermediate_u64 = args_ref.moe_intermediate_size as u64;
    let two_intermediate_u64 = intermediate_u64
        .checked_mul(2)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let mut gate_up_weights = Vec::new();
    gate_up_weights
        .try_reserve_exact(geometry.experts)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let mut down_weights = Vec::new();
    down_weights
        .try_reserve_exact(geometry.experts)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    for &pointer in &gate_up_pointers {
        let weight = unsafe { weight_ref(pointer)? };
        expect_weight_shape(&weight, two_intermediate_u64, hidden_u64)?;
        gate_up_weights.push(weight);
    }
    for &pointer in &down_pointers {
        let weight = unsafe { weight_ref(pointer)? };
        expect_weight_shape(&weight, hidden_u64, intermediate_u64)?;
        down_weights.push(weight);
    }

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
    if shared_present {
        if args_ref.shared_intermediate_size == 0 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let shared_gate_up_weight = unsafe { weight_ref(args_ref.shared_gate_up)? };
        let shared_intermediate_u64 = args_ref.shared_intermediate_size as u64;
        let two_shared_u64 = shared_intermediate_u64
            .checked_mul(2)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        expect_weight_shape(&shared_gate_up_weight, two_shared_u64, hidden_u64)?;
        let shared_down_weight = unsafe { weight_ref(args_ref.shared_down)? };
        expect_weight_shape(&shared_down_weight, hidden_u64, shared_intermediate_u64)?;
        shared_gate_up = Some(shared_gate_up_weight);
        shared_down = Some(shared_down_weight);
        if !args_ref.shared_gate_weight.is_null() {
            let gate_weight = unsafe { weight_ref(args_ref.shared_gate_weight)? };
            expect_weight_shape(&gate_weight, 1, hidden_u64)?;
            shared_gate_weight = Some(gate_weight);
        }
    }
    if geometry.tokens == 0 {
        return Ok(());
    }

    let hidden_values = hidden.read_f32()?;
    let out_len = geometry
        .tokens
        .checked_mul(geometry.hidden)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let mut out_values = try_vec_f32(out_len)?;
    let mut router_workspace = RouterWorkspace::new(geometry.experts, geometry.top_k)?;
    let max_intermediate = if shared_present {
        geometry.intermediate.max(geometry.shared_intermediate)
    } else {
        geometry.intermediate
    };
    let mut mid = try_vec_f32(max_intermediate)?;

    for token in 0..geometry.tokens {
        let input_row = row_slice(
            &hidden_values,
            token
                .checked_mul(geometry.hidden)
                .ok_or(KESTREL_ERR_INVALID_ARG)?,
            geometry.hidden,
        )?;
        let selected = router_workspace.select_weight(&router, input_row, norm_topk)?;
        let token_out = row_slice_mut(
            &mut out_values,
            token
                .checked_mul(geometry.hidden)
                .ok_or(KESTREL_ERR_INVALID_ARG)?,
            geometry.hidden,
        )?;
        for value in token_out.iter_mut() {
            *value = 0.0;
        }
        for &(expert, probability) in selected {
            let gate_up = gate_up_weights.get(expert).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let down = down_weights.get(expert).ok_or(KESTREL_ERR_INVALID_ARG)?;
            for intermediate_index in 0..geometry.intermediate {
                let gate = gate_up.dot_row_f64(intermediate_index, input_row)? as f32;
                let up_index = intermediate_index
                    .checked_add(geometry.intermediate)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let up = gate_up.dot_row_f64(up_index, input_row)? as f32;
                *mid.get_mut(intermediate_index)
                    .ok_or(KESTREL_ERR_INVALID_ARG)? = silu_f32(gate) * up;
            }
            let mid_slice = row_slice(&mid, 0, geometry.intermediate)?;
            for output_index in 0..geometry.hidden {
                let expert_out = down.dot_row_f64(output_index, mid_slice)? as f32;
                let output_value = token_out
                    .get_mut(output_index)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                *output_value += probability * expert_out;
            }
        }
        if let (Some(shared_gate_up_weight), Some(shared_down_weight)) =
            (&shared_gate_up, &shared_down)
        {
            for intermediate_index in 0..geometry.shared_intermediate {
                let gate = shared_gate_up_weight.dot_row_f64(intermediate_index, input_row)? as f32;
                let up_index = intermediate_index
                    .checked_add(geometry.shared_intermediate)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let up = shared_gate_up_weight.dot_row_f64(up_index, input_row)? as f32;
                *mid.get_mut(intermediate_index)
                    .ok_or(KESTREL_ERR_INVALID_ARG)? = silu_f32(gate) * up;
            }
            let shared_mid = row_slice(&mid, 0, geometry.shared_intermediate)?;
            let gate_scale = if let Some(gate_weight) = &shared_gate_weight {
                sigmoid_f32(gate_weight.dot_row_f64(0, input_row)? as f32)
            } else {
                1.0f32
            };
            for output_index in 0..geometry.hidden {
                let shared_out =
                    shared_down_weight.dot_row_f64(output_index, shared_mid)? as f32 * gate_scale;
                let output_value = token_out
                    .get_mut(output_index)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                *output_value += shared_out;
            }
        }
    }
    out.write_f32(&out_values)
}

pub(crate) unsafe extern "C" fn api_moe_forward(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMoeForwardArgs,
) -> KestrelStatus {
    guard(
        || match unsafe { moe_forward_impl(context, stream, args) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
