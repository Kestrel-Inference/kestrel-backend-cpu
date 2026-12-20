use kestrel_backend_abi::*;
use kestrel_model_mistral5_ext::*;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::view::{parse_required_view, parse_view};

use super::moe::{RouteParams, select_route};
use super::{
    check_args_header, expect_view_shape, expect_weight_shape, to_usize, validate_context_stream,
    weight_ref,
};

struct RouteArgs<'a> {
    shortcut: crate::view::ViewRef,
    selected_idx: crate::view::ViewRef,
    selected_weight: crate::view::ViewRef,
    router_bias: Option<crate::view::ViewRef>,
    gate: super::M5WeightRef<'a>,
}

fn parse_optional_bias(
    args: &KestrelMistral5LatentMoeRouteArgs,
) -> Result<Option<crate::view::ViewRef>, KestrelStatus> {
    let Some(view) = (unsafe { parse_view(&args.router_bias)? }) else {
        return Ok(None);
    };
    require_dtype(&view, KESTREL_DTYPE_F32)?;
    if view.rank() != 1 || view.shape()[0] != u64::from(args.num_experts) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(Some(view))
}

unsafe fn parse_route_args(
    args: *const KestrelMistral5LatentMoeRouteArgs,
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
) -> Result<KestrelMistral5LatentMoeRouteArgs, KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_args_header(
        args,
        args_ref.struct_size,
        args_ref.flags,
        KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS,
    )?;
    Ok(*args_ref)
}

fn validate_route_views(
    context: *mut KestrelContext,
    parsed: &RouteArgs<'_>,
    args: &KestrelMistral5LatentMoeRouteArgs,
) -> Result<(usize, usize), KestrelStatus> {
    for view in [
        &parsed.shortcut,
        &parsed.selected_idx,
        &parsed.selected_weight,
    ] {
        if !view.belongs_to(context) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    if let Some(bias) = parsed.router_bias.as_ref()
        && !bias.belongs_to(context)
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    require_float_dtype(&parsed.shortcut)?;
    require_dtype(&parsed.selected_idx, KESTREL_DTYPE_UINT32)?;
    require_dtype(&parsed.selected_weight, KESTREL_DTYPE_F32)?;
    if args.num_experts == 0
        || args.top_k == 0
        || args.top_k > args.num_experts
        || args.hidden_size == 0
        || !args.routed_scale.is_finite()
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if parsed.shortcut.rank() != 2
        || parsed.selected_idx.rank() != 2
        || parsed.selected_weight.rank() != 2
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens_u = parsed.shortcut.shape()[0];
    let hidden_u = u64::from(args.hidden_size);
    let top_k_u = u64::from(args.top_k);
    expect_view_shape(&parsed.shortcut, &[tokens_u, hidden_u])?;
    expect_view_shape(&parsed.selected_idx, &[tokens_u, top_k_u])?;
    expect_view_shape(&parsed.selected_weight, &[tokens_u, top_k_u])?;
    if parsed.selected_idx.overlaps(&parsed.shortcut)
        || parsed.selected_weight.overlaps(&parsed.shortcut)
        || parsed.selected_idx.overlaps(&parsed.selected_weight)
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if let Some(bias) = parsed.router_bias.as_ref()
        && (parsed.selected_idx.overlaps(bias) || parsed.selected_weight.overlaps(bias))
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    expect_weight_shape(&parsed.gate, u64::from(args.num_experts), hidden_u)?;
    Ok((to_usize(tokens_u)?, to_usize(hidden_u)?))
}

pub(crate) unsafe fn latent_moe_route_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5LatentMoeRouteArgs,
) -> Result<(), KestrelStatus> {
    let args = unsafe { parse_route_args(args, context, stream)? };
    let bias_on_logits = args.flags & KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS != 0;
    let shortcut = unsafe { parse_required_view(&args.shortcut)? };
    let selected_idx = unsafe { parse_required_view(&args.selected_idx)? };
    let selected_weight = unsafe { parse_required_view(&args.selected_weight)? };
    let router_bias = parse_optional_bias(&args)?;
    let gate = unsafe { weight_ref(args.gate_weight)? };
    let parsed = RouteArgs {
        shortcut,
        selected_idx,
        selected_weight,
        router_bias,
        gate,
    };
    let (tokens, hidden) = validate_route_views(context, &parsed, &args)?;
    if tokens == 0 {
        return Ok(());
    }
    let shortcut_values = parsed.shortcut.read_f32()?;
    let bias_values = match parsed.router_bias.as_ref() {
        Some(bias) => Some(bias.read_f32()?),
        None => None,
    };
    let experts = to_usize(u64::from(args.num_experts))?;
    let top_k = to_usize(u64::from(args.top_k))?;
    let params = RouteParams {
        experts,
        top_k,
        bias_on_logits,
        routed_scale: args.routed_scale,
    };
    let mut idx_values =
        crate::util::try_vec_u32(tokens.checked_mul(top_k).ok_or(KESTREL_ERR_OUT_OF_MEMORY)?)?;
    let mut weight_values =
        crate::util::try_vec_f32(tokens.checked_mul(top_k).ok_or(KESTREL_ERR_OUT_OF_MEMORY)?)?;
    for token in 0..tokens {
        let start = token.checked_mul(hidden).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let row = shortcut_values
            .get(start..start + hidden)
            .ok_or(KESTREL_ERR_INTERNAL)?;
        let (selected, weights) = select_route(&parsed.gate, row, bias_values.as_deref(), &params)?;
        let base = token.checked_mul(top_k).ok_or(KESTREL_ERR_INVALID_ARG)?;
        for (rank, &expert) in selected.iter().enumerate() {
            *idx_values
                .get_mut(base + rank)
                .ok_or(KESTREL_ERR_INVALID_ARG)? =
                u32::try_from(expert).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
            weight_values[base + rank] = weights[rank];
        }
    }
    parsed.selected_idx.write_u32(&idx_values)?;
    parsed.selected_weight.write_f32(&weight_values)
}

pub(crate) unsafe extern "C" fn api_latent_moe_route(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5LatentMoeRouteArgs,
) -> KestrelStatus {
    super::api_guard(|| unsafe { latent_moe_route_impl(context, stream, args) })
}
