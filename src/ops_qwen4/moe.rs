use core::mem::size_of;

use kestrel_backend_abi::*;

use crate::dtype::require_float_dtype;
use crate::util::{guard, read_host_slice, try_vec_f32};
use crate::view::parse_required_view;

use super::expert::{SharedExpert, accumulate};
use super::math::{row_slice, row_slice_mut};
use super::router::RouterWorkspace;
use super::{
    expect_view_shape, expect_weight_shape, to_usize, validate_context_stream, weight_ref,
};

struct MoeGeometry {
    tokens: usize,
    experts: usize,
    top_k: usize,
    intermediate: usize,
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

    let ExpertWeights {
        router,
        gate_up_weights,
        down_weights,
        shared,
    } = unsafe { load_experts(args_ref, &geometry)? };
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
    let max_intermediate = geometry
        .intermediate
        .max(shared.as_ref().map_or(0, SharedExpert::width));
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
        for &(expert, probability) in selected {
            let gate_up = gate_up_weights.get(expert).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let down = down_weights.get(expert).ok_or(KESTREL_ERR_INVALID_ARG)?;
            accumulate(
                gate_up,
                down,
                input_row,
                &mut mid[..geometry.intermediate],
                token_out,
                probability,
            )?;
        }
        if let Some(expert) = &shared {
            expert.accumulate(input_row, &mut mid, token_out)?;
        }
    }
    out.write_f32(&out_values)
}

struct ExpertWeights<'a> {
    router: super::WeightRef<'a>,
    gate_up_weights: Vec<super::WeightRef<'a>>,
    down_weights: Vec<super::WeightRef<'a>>,
    shared: Option<SharedExpert<'a>>,
}

// All input pointers must refer to live weights for the duration of this call.
unsafe fn load_experts<'a>(
    args_ref: &'a KestrelMoeForwardArgs,
    geometry: &MoeGeometry,
) -> Result<ExpertWeights<'a>, KestrelStatus> {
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

    let shared = unsafe {
        SharedExpert::parse(
            args_ref.shared_gate_up,
            args_ref.shared_down,
            args_ref.shared_gate_weight,
            args_ref.hidden_size,
            args_ref.shared_intermediate_size,
        )?
    };
    Ok(ExpertWeights {
        router,
        gate_up_weights,
        down_weights,
        shared,
    })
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
