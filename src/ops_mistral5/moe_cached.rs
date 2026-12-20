use kestrel_backend_abi::*;
use kestrel_model_mistral5_ext::*;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::ops_qwen4::{RefExpertPool, pool_ref};
use crate::util::try_vec_f32;
use crate::view::{ViewRef, parse_required_view};

use super::math::clamped_relu2_f32;
use super::{
    M5WeightRef, expect_view_shape, expect_weight_shape, to_usize, validate_context_stream,
    weight_ref,
};

struct CachedShape {
    tokens: usize,
    hidden: usize,
    latent: usize,
    expert_hidden: usize,
    shared_hidden: usize,
    experts: usize,
    top_k: usize,
}

fn parse_cached_args(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: &KestrelMistral5LatentMoeCachedArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if (args.struct_size as usize) < core::mem::size_of::<KestrelMistral5LatentMoeCachedArgs>()
        || args.flags != 0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args.num_experts == 0
        || args.top_k == 0
        || args.top_k > args.num_experts
        || args.hidden_size == 0
        || args.latent_size == 0
        || args.expert_hidden_size == 0
        || args.shared_hidden_size == 0
        || !args.clamp_scale.is_finite()
        || args.clamp_scale <= 0.0
        || !args.eps.is_finite()
        || args.eps < 0.0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(())
}

struct CachedViews {
    ffn_input: ViewRef,
    shortcut: ViewRef,
    routed_norm: ViewRef,
    expert_slots: ViewRef,
    selected_idx: ViewRef,
    selected_weight: ViewRef,
    out: ViewRef,
}

fn load_views(
    context: *mut KestrelContext,
    args: &KestrelMistral5LatentMoeCachedArgs,
) -> Result<CachedViews, KestrelStatus> {
    let views = CachedViews {
        ffn_input: unsafe { parse_required_view(&args.ffn_input)? },
        shortcut: unsafe { parse_required_view(&args.shortcut)? },
        routed_norm: unsafe { parse_required_view(&args.routed_norm_weight)? },
        expert_slots: unsafe { parse_required_view(&args.expert_slots)? },
        selected_idx: unsafe { parse_required_view(&args.selected_idx)? },
        selected_weight: unsafe { parse_required_view(&args.selected_weight)? },
        out: unsafe { parse_required_view(&args.out)? },
    };
    for view in [
        &views.ffn_input,
        &views.shortcut,
        &views.routed_norm,
        &views.expert_slots,
        &views.selected_idx,
        &views.selected_weight,
        &views.out,
    ] {
        if !view.belongs_to(context) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    require_float_dtype(&views.ffn_input)?;
    require_float_dtype(&views.shortcut)?;
    require_float_dtype(&views.routed_norm)?;
    require_float_dtype(&views.out)?;
    let dtype = views.ffn_input.dtype();
    if views.shortcut.dtype() != dtype
        || views.routed_norm.dtype() != dtype
        || views.out.dtype() != dtype
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    require_dtype(&views.expert_slots, KESTREL_DTYPE_UINT32)?;
    require_dtype(&views.selected_idx, KESTREL_DTYPE_UINT32)?;
    require_dtype(&views.selected_weight, KESTREL_DTYPE_F32)?;
    for (index, left) in [
        &views.ffn_input,
        &views.shortcut,
        &views.routed_norm,
        &views.expert_slots,
        &views.selected_idx,
        &views.selected_weight,
        &views.out,
    ]
    .iter()
    .enumerate()
    {
        for right in [
            &views.ffn_input,
            &views.shortcut,
            &views.routed_norm,
            &views.expert_slots,
            &views.selected_idx,
            &views.selected_weight,
            &views.out,
        ]
        .iter()
        .skip(index + 1)
        {
            if left.overlaps(right) {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
        }
    }
    Ok(views)
}

fn validate_geometry(
    args: &KestrelMistral5LatentMoeCachedArgs,
    views: &CachedViews,
) -> Result<CachedShape, KestrelStatus> {
    for view in [&views.ffn_input, &views.shortcut, &views.out] {
        if view.rank() != 2 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    if views.selected_idx.rank() != 2
        || views.selected_weight.rank() != 2
        || views.routed_norm.rank() != 1
        || views.expert_slots.rank() != 1
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens_u = views.ffn_input.shape()[0];
    let hidden_u = u64::from(args.hidden_size);
    let latent_u = u64::from(args.latent_size);
    let top_k_u = u64::from(args.top_k);
    let experts_u = u64::from(args.num_experts);
    expect_view_shape(&views.ffn_input, &[tokens_u, hidden_u])?;
    expect_view_shape(&views.shortcut, &[tokens_u, hidden_u])?;
    expect_view_shape(&views.out, &[tokens_u, hidden_u])?;
    expect_view_shape(&views.routed_norm, &[latent_u])?;
    expect_view_shape(&views.expert_slots, &[experts_u])?;
    expect_view_shape(&views.selected_idx, &[tokens_u, top_k_u])?;
    expect_view_shape(&views.selected_weight, &[tokens_u, top_k_u])?;
    Ok(CachedShape {
        tokens: to_usize(tokens_u)?,
        hidden: to_usize(hidden_u)?,
        latent: to_usize(latent_u)?,
        expert_hidden: to_usize(u64::from(args.expert_hidden_size))?,
        shared_hidden: to_usize(u64::from(args.shared_hidden_size))?,
        experts: to_usize(experts_u)?,
        top_k: to_usize(top_k_u)?,
    })
}

struct CachedWeights<'a> {
    routed_down: M5WeightRef<'a>,
    routed_up: M5WeightRef<'a>,
    shared_w1: M5WeightRef<'a>,
    shared_w2: M5WeightRef<'a>,
}

unsafe fn load_weights<'a>(
    args: &KestrelMistral5LatentMoeCachedArgs,
    shape: &CachedShape,
) -> Result<CachedWeights<'a>, KestrelStatus> {
    let hidden = u64::try_from(shape.hidden).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let latent = u64::try_from(shape.latent).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let shared = u64::try_from(shape.shared_hidden).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let routed_down = unsafe { weight_ref(args.routed_down_weight)? };
    let routed_up = unsafe { weight_ref(args.routed_up_weight)? };
    let shared_w1 = unsafe { weight_ref(args.shared_w1)? };
    let shared_w2 = unsafe { weight_ref(args.shared_w2)? };
    expect_weight_shape(&routed_down, latent, hidden)?;
    expect_weight_shape(&routed_up, hidden, latent)?;
    expect_weight_shape(&shared_w1, shared, hidden)?;
    expect_weight_shape(&shared_w2, hidden, shared)?;
    Ok(CachedWeights {
        routed_down,
        routed_up,
        shared_w1,
        shared_w2,
    })
}

fn validate_pool(
    pool: &RefExpertPool,
    context: *mut KestrelContext,
    shape: &CachedShape,
) -> Result<(), KestrelStatus> {
    if pool.context != context {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let two_experts = shape
        .expert_hidden
        .checked_mul(2)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if usize::try_from(pool.gate_up_rows).map_err(|_| KESTREL_ERR_INVALID_ARG)? != two_experts
        || usize::try_from(pool.gate_up_cols).map_err(|_| KESTREL_ERR_INVALID_ARG)? != shape.latent
        || usize::try_from(pool.down_rows).map_err(|_| KESTREL_ERR_INVALID_ARG)? != shape.latent
        || usize::try_from(pool.down_cols).map_err(|_| KESTREL_ERR_INVALID_ARG)?
            != shape.expert_hidden
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let native = crate::native::NativeFormat::from_quant_kind(pool.quant_kind).is_some();
    let canonical = matches!(
        pool.quant_kind,
        KESTREL_QUANT_BLOCK_SCALED | KESTREL_QUANT_PER_CHANNEL | KESTREL_QUANT_NVFP4
    );
    if !native && !canonical {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(())
}

pub(crate) unsafe fn latent_moe_cached_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5LatentMoeCachedArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    parse_cached_args(context, stream, args_ref)?;
    let views = load_views(context, args_ref)?;
    let shape = validate_geometry(args_ref, &views)?;
    let weights = unsafe { load_weights(args_ref, &shape)? };
    if args_ref.expert_pool.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let pool = unsafe { pool_ref(args_ref.expert_pool)? };
    validate_pool(pool, context, &shape)?;
    if shape.tokens == 0 {
        return Ok(());
    }
    let ffn_values = views.ffn_input.read_f32()?;
    let shortcut_values = views.shortcut.read_f32()?;
    let norm_values = views.routed_norm.read_f32()?;
    let selected_idx_values = views.selected_idx.read_u32()?;
    let selected_weight_values = views.selected_weight.read_f32()?;
    let expert_slots_values = views.expert_slots.read_u32()?;
    if selected_idx_values.len() != shape.tokens * shape.top_k
        || selected_weight_values.len() != shape.tokens * shape.top_k
        || expert_slots_values.len() != shape.experts
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let out_len = shape
        .tokens
        .checked_mul(shape.hidden)
        .ok_or(KESTREL_ERR_OUT_OF_MEMORY)?;
    let mut out_values = try_vec_f32(out_len)?;
    let mut latent = try_vec_f32(shape.latent)?;
    let mut acc = try_vec_f32(shape.latent)?;
    let mut mid = try_vec_f32(shape.expert_hidden.max(shape.shared_hidden))?;

    for token in 0..shape.tokens {
        let hidden_base = token
            .checked_mul(shape.hidden)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let shortcut_row = shortcut_values
            .get(hidden_base..hidden_base + shape.hidden)
            .ok_or(KESTREL_ERR_INTERNAL)?;
        let ffn_row = ffn_values
            .get(hidden_base..hidden_base + shape.hidden)
            .ok_or(KESTREL_ERR_INTERNAL)?;
        let latent_input = weights.routed_down.matmul_rows(shortcut_row, 1)?;
        latent.copy_from_slice(&latent_input);
        for value in acc.iter_mut() {
            *value = 0.0;
        }
        let rank_base = token
            .checked_mul(shape.top_k)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        for rank in 0..shape.top_k {
            let index = rank_base.checked_add(rank).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let expert_id = *selected_idx_values
                .get(index)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            if expert_id as usize >= shape.experts {
                continue;
            }
            let slot_value = *expert_slots_values
                .get(expert_id as usize)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            if slot_value == u32::MAX {
                continue;
            }
            if slot_value as usize >= pool.max_slots as usize {
                continue;
            }
            let slot = pool
                .slots
                .get(slot_value as usize)
                .and_then(Option::as_ref)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let weight = *selected_weight_values
                .get(index)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            for (intermediate_index, mid_value) in
                mid.iter_mut().take(shape.expert_hidden).enumerate()
            {
                let h = slot.gate_up.dot_row_f64(intermediate_index, &latent)? as f32;
                *mid_value = clamped_relu2_f32(h, args_ref.clamp_scale);
            }
            let mid_slice = &mid[..shape.expert_hidden];
            for (latent_index, acc_value) in acc.iter_mut().take(shape.latent).enumerate() {
                let expert_out = slot.down.dot_row_f64(latent_index, mid_slice)? as f32;
                *acc_value =
                    (f64::from(*acc_value) + f64::from(weight) * f64::from(expert_out)) as f32;
            }
        }
        let mut sum_squares = 0.0f64;
        for &value in &acc {
            sum_squares += f64::from(value) * f64::from(value);
        }
        let rstd = 1.0 / (sum_squares / shape.latent as f64 + f64::from(args_ref.eps)).sqrt();
        let mut normed = try_vec_f32(shape.latent)?;
        for latent_index in 0..shape.latent {
            normed[latent_index] = ((f64::from(acc[latent_index]) * rstd)
                * f64::from(norm_values[latent_index])) as f32;
        }
        let routed_out = weights.routed_up.matmul_rows(&normed, 1)?;
        let shared_mid_raw = weights.shared_w1.matmul_rows(ffn_row, 1)?;
        for value_index in 0..shape.shared_hidden {
            mid[value_index] = clamped_relu2_f32(shared_mid_raw[value_index], args_ref.clamp_scale);
        }
        let shared_out = weights
            .shared_w2
            .matmul_rows(&mid[..shape.shared_hidden], 1)?;
        for d in 0..shape.hidden {
            out_values[hidden_base + d] =
                (f64::from(routed_out[d]) + f64::from(shared_out[d])) as f32;
        }
    }
    views.out.write_f32(&out_values)
}

pub(crate) unsafe extern "C" fn api_latent_moe_cached(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5LatentMoeCachedArgs,
) -> KestrelStatus {
    super::api_guard(|| unsafe { latent_moe_cached_impl(context, stream, args) })
}
