use kestrel_backend_abi::*;
use kestrel_model_mistral5_ext::*;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::util::{read_host_slice, try_vec_f32};
use crate::view::{parse_required_view, parse_view};

use super::math::{clamped_relu2_f32, select_topk_indices, sigmoid_f32};
use super::{
    M5WeightRef, check_args_header, expect_view_shape, expect_weight_shape, to_usize,
    validate_context_stream, weight_ref,
};

struct MoeWeights<'a> {
    gate: M5WeightRef<'a>,
    routed_down: M5WeightRef<'a>,
    routed_up: M5WeightRef<'a>,
    expert_w1: Vec<M5WeightRef<'a>>,
    expert_w2: Vec<M5WeightRef<'a>>,
    shared_w1: M5WeightRef<'a>,
    shared_w2: M5WeightRef<'a>,
}

struct MoeDims {
    tokens: usize,
    experts: usize,
    top_k: usize,
    hidden: usize,
    latent: usize,
    expert_hidden: usize,
    shared_hidden: usize,
    bias_on_logits: bool,
}

pub(super) struct RouteParams {
    pub(super) experts: usize,
    pub(super) top_k: usize,
    pub(super) bias_on_logits: bool,
    pub(super) routed_scale: f32,
}

pub(super) fn select_route(
    gate: &M5WeightRef<'_>,
    shortcut_row: &[f32],
    bias: Option<&[f32]>,
    params: &RouteParams,
) -> Result<(Vec<usize>, Vec<f32>), KestrelStatus> {
    let logits = gate.matmul_rows(shortcut_row, 1)?;
    let mut scores = try_vec_f32(params.experts)?;
    let mut keys = try_vec_f32(params.experts)?;
    for expert in 0..params.experts {
        let score = sigmoid_f32(logits[expert]);
        scores[expert] = score;
        keys[expert] = match bias {
            Some(bias) => {
                if params.bias_on_logits {
                    logits[expert] + bias[expert]
                } else {
                    score + bias[expert]
                }
            }
            None => {
                if params.bias_on_logits {
                    logits[expert]
                } else {
                    score
                }
            }
        };
    }
    let selected = select_topk_indices(&keys, params.top_k);
    let mut score_sum = 0.0f64;
    for &expert in &selected {
        score_sum += f64::from(scores[expert]);
    }
    let mut route_weights = try_vec_f32(selected.len())?;
    if score_sum > 0.0 {
        for (index, &expert) in selected.iter().enumerate() {
            route_weights[index] =
                ((f64::from(scores[expert]) / score_sum) * f64::from(params.routed_scale)) as f32;
        }
    }
    Ok((selected, route_weights))
}

fn parse_optional_bias(
    args: &KestrelMistral5LatentMoeArgs,
) -> Result<Option<Vec<f32>>, KestrelStatus> {
    let Some(view) = (unsafe { parse_view(&args.router_bias)? }) else {
        return Ok(None);
    };
    require_dtype(&view, KESTREL_DTYPE_F32)?;
    if view.rank() != 1 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let expected = u64::from(args.num_experts);
    if view.shape()[0] != expected {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(Some(view.read_f32()?))
}

fn load_weights<'a>(
    args: &KestrelMistral5LatentMoeArgs,
    dims: &MoeDims,
) -> Result<MoeWeights<'a>, KestrelStatus> {
    let experts_u = u64::from(args.num_experts);
    let hidden_u = u64::from(args.hidden_size);
    let latent_u = u64::from(args.latent_size);
    let expert_hidden_u = u64::from(args.expert_hidden_size);
    let shared_hidden_u = u64::from(args.shared_hidden_size);
    let gate = unsafe { weight_ref(args.gate_weight)? };
    let routed_down = unsafe { weight_ref(args.routed_down_weight)? };
    let routed_up = unsafe { weight_ref(args.routed_up_weight)? };
    let shared_w1 = unsafe { weight_ref(args.shared_w1)? };
    let shared_w2 = unsafe { weight_ref(args.shared_w2)? };
    expect_weight_shape(&gate, experts_u, hidden_u)?;
    expect_weight_shape(&routed_down, latent_u, hidden_u)?;
    expect_weight_shape(&routed_up, hidden_u, latent_u)?;
    expect_weight_shape(&shared_w1, shared_hidden_u, hidden_u)?;
    expect_weight_shape(&shared_w2, hidden_u, shared_hidden_u)?;
    let w1_ptrs =
        unsafe { read_host_slice::<*mut KestrelPreparedWeight>(args.expert_w1, dims.experts)? };
    let w2_ptrs =
        unsafe { read_host_slice::<*mut KestrelPreparedWeight>(args.expert_w2, dims.experts)? };
    let mut expert_w1 = Vec::new();
    expert_w1
        .try_reserve_exact(dims.experts)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    let mut expert_w2 = Vec::new();
    expert_w2
        .try_reserve_exact(dims.experts)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    for pointer in w1_ptrs {
        let weight = unsafe { weight_ref(pointer)? };
        expect_weight_shape(&weight, expert_hidden_u, latent_u)?;
        expert_w1.push(weight);
    }
    for pointer in w2_ptrs {
        let weight = unsafe { weight_ref(pointer)? };
        expect_weight_shape(&weight, latent_u, expert_hidden_u)?;
        expert_w2.push(weight);
    }
    Ok(MoeWeights {
        gate,
        routed_down,
        routed_up,
        expert_w1,
        expert_w2,
        shared_w1,
        shared_w2,
    })
}

pub(crate) unsafe fn latent_moe_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5LatentMoeArgs,
) -> Result<(), KestrelStatus> {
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
    let bias_on_logits = args_ref.flags & KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS != 0;
    let ffn_input = unsafe { parse_required_view(&args_ref.ffn_input)? };
    let shortcut = unsafe { parse_required_view(&args_ref.shortcut)? };
    let routed_norm = unsafe { parse_required_view(&args_ref.routed_norm_weight)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    require_float_dtype(&ffn_input)?;
    require_float_dtype(&shortcut)?;
    require_float_dtype(&routed_norm)?;
    require_float_dtype(&out)?;
    let dtype = ffn_input.dtype();
    for view in [&shortcut, &routed_norm, &out] {
        if view.dtype() != dtype {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    if args_ref.num_experts == 0
        || args_ref.top_k == 0
        || args_ref.top_k > args_ref.num_experts
        || args_ref.hidden_size == 0
        || args_ref.latent_size == 0
        || args_ref.expert_hidden_size == 0
        || args_ref.shared_hidden_size == 0
        || !args_ref.routed_scale.is_finite()
        || !args_ref.clamp_scale.is_finite()
        || args_ref.clamp_scale <= 0.0
        || !args_ref.eps.is_finite()
        || args_ref.eps < 0.0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let hidden_u = u64::from(args_ref.hidden_size);
    let latent_u = u64::from(args_ref.latent_size);
    if ffn_input.rank() != 2 || shortcut.rank() != 2 || out.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens_u = ffn_input.shape()[0];
    expect_view_shape(&ffn_input, &[tokens_u, hidden_u])?;
    expect_view_shape(&shortcut, &[tokens_u, hidden_u])?;
    expect_view_shape(&routed_norm, &[latent_u])?;
    expect_view_shape(&out, &[tokens_u, hidden_u])?;
    let bias = parse_optional_bias(args_ref)?;
    for input in [&ffn_input, &shortcut, &routed_norm] {
        if out.overlaps(input) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let dims = MoeDims {
        tokens: to_usize(tokens_u)?,
        experts: to_usize(u64::from(args_ref.num_experts))?,
        top_k: to_usize(u64::from(args_ref.top_k))?,
        hidden: to_usize(hidden_u)?,
        latent: to_usize(latent_u)?,
        expert_hidden: to_usize(u64::from(args_ref.expert_hidden_size))?,
        shared_hidden: to_usize(u64::from(args_ref.shared_hidden_size))?,
        bias_on_logits,
    };
    let weights = load_weights(args_ref, &dims)?;
    if dims.tokens == 0 {
        return Ok(());
    }
    let ffn_values = ffn_input.read_f32()?;
    let shortcut_values = shortcut.read_f32()?;
    let norm_values = routed_norm.read_f32()?;
    let mut out_values = try_vec_f32(
        dims.tokens
            .checked_mul(dims.hidden)
            .ok_or(KESTREL_ERR_OUT_OF_MEMORY)?,
    )?;
    let route_params = RouteParams {
        experts: dims.experts,
        top_k: dims.top_k,
        bias_on_logits: dims.bias_on_logits,
        routed_scale: args_ref.routed_scale,
    };
    let mut latent = try_vec_f32(dims.latent)?;
    let mut acc = try_vec_f32(dims.latent)?;
    let mut mid = try_vec_f32(dims.expert_hidden.max(dims.shared_hidden))?;
    for token in 0..dims.tokens {
        let hidden_base = token
            .checked_mul(dims.hidden)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let shortcut_row = &shortcut_values[hidden_base..hidden_base + dims.hidden];
        let ffn_row = &ffn_values[hidden_base..hidden_base + dims.hidden];
        let (selected, route_weights) =
            select_route(&weights.gate, shortcut_row, bias.as_deref(), &route_params)?;
        let latent_input = weights.routed_down.matmul_rows(shortcut_row, 1)?;
        latent.copy_from_slice(&latent_input);
        for value in acc.iter_mut() {
            *value = 0.0;
        }
        for (index, &expert) in selected.iter().enumerate() {
            let hidden_mid = weights.expert_w1[expert].matmul_rows(&latent, 1)?;
            for value_index in 0..dims.expert_hidden {
                mid[value_index] = clamped_relu2_f32(hidden_mid[value_index], args_ref.clamp_scale);
            }
            let expert_out =
                weights.expert_w2[expert].matmul_rows(&mid[..dims.expert_hidden], 1)?;
            let weight = route_weights[index];
            for latent_index in 0..dims.latent {
                acc[latent_index] = (f64::from(acc[latent_index])
                    + f64::from(weight) * f64::from(expert_out[latent_index]))
                    as f32;
            }
        }
        let mut sum_squares = 0.0f64;
        for &value in &acc {
            sum_squares += f64::from(value) * f64::from(value);
        }
        let rstd = 1.0 / (sum_squares / dims.latent as f64 + f64::from(args_ref.eps)).sqrt();
        let mut normed = try_vec_f32(dims.latent)?;
        for latent_index in 0..dims.latent {
            normed[latent_index] = ((f64::from(acc[latent_index]) * rstd)
                * f64::from(norm_values[latent_index])) as f32;
        }
        let routed_out = weights.routed_up.matmul_rows(&normed, 1)?;
        let shared_mid_raw = weights.shared_w1.matmul_rows(ffn_row, 1)?;
        for value_index in 0..dims.shared_hidden {
            mid[value_index] = clamped_relu2_f32(shared_mid_raw[value_index], args_ref.clamp_scale);
        }
        let shared_out = weights
            .shared_w2
            .matmul_rows(&mid[..dims.shared_hidden], 1)?;
        for d in 0..dims.hidden {
            let value = f64::from(routed_out[d]) + f64::from(shared_out[d]);
            out_values[hidden_base + d] = value as f32;
        }
    }
    out.write_f32(&out_values)
}

pub(crate) unsafe extern "C" fn api_latent_moe(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5LatentMoeArgs,
) -> KestrelStatus {
    super::api_guard(|| unsafe { latent_moe_impl(context, stream, args) })
}
