use kestrel_backend_abi::*;
use kestrel_model_mistral5_ext::*;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::util::try_vec_f32;
use crate::view::parse_required_view;

use super::math::{dot_f64, parse_sequences, sigmoid_f32, silu_f32, softplus_f32};
use super::{check_args_header, expect_view_shape, to_usize, validate_context_stream};

struct GdpDims {
    tokens: usize,
    slots: usize,
    heads: usize,
    householder: usize,
    key_dim: usize,
    value_dim: usize,
    kernel: usize,
    history: usize,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    out_dim: usize,
    conv_dim: usize,
    lower_bound: Option<f32>,
}

pub(crate) unsafe fn gdp_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5GdpArgs,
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
        KESTREL_MISTRAL5_GDP_FLAG_DECAY_LOWER_BOUND,
    )?;
    let q_view = unsafe { parse_required_view(&args_ref.q)? };
    let k_view = unsafe { parse_required_view(&args_ref.k)? };
    let v_view = unsafe { parse_required_view(&args_ref.v)? };
    let gate_view = unsafe { parse_required_view(&args_ref.gate)? };
    let decay_view = unsafe { parse_required_view(&args_ref.decay)? };
    let beta_view = unsafe { parse_required_view(&args_ref.beta)? };
    let conv_weight = unsafe { parse_required_view(&args_ref.conv_weight)? };
    let dt_bias = unsafe { parse_required_view(&args_ref.dt_bias)? };
    let a_log = unsafe { parse_required_view(&args_ref.a_log)? };
    let norm_weight = unsafe { parse_required_view(&args_ref.norm_weight)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    let conv_state = unsafe { parse_required_view(&args_ref.conv_state)? };
    let ssm_state = unsafe { parse_required_view(&args_ref.ssm_state)? };
    let seq_slots = unsafe { parse_required_view(&args_ref.seq_slots)? };
    let query_lens = unsafe { parse_required_view(&args_ref.query_lens)? };

    require_float_dtype(&q_view)?;
    require_float_dtype(&k_view)?;
    require_float_dtype(&v_view)?;
    require_float_dtype(&gate_view)?;
    require_float_dtype(&decay_view)?;
    require_float_dtype(&beta_view)?;
    require_float_dtype(&conv_weight)?;
    require_float_dtype(&norm_weight)?;
    require_float_dtype(&out)?;
    require_float_dtype(&conv_state)?;
    require_dtype(&dt_bias, KESTREL_DTYPE_F32)?;
    require_dtype(&a_log, KESTREL_DTYPE_F32)?;
    require_dtype(&ssm_state, KESTREL_DTYPE_F32)?;
    let dtype = q_view.dtype();
    for view in [
        &k_view,
        &v_view,
        &gate_view,
        &decay_view,
        &beta_view,
        &conv_weight,
        &norm_weight,
        &out,
        &conv_state,
    ] {
        if view.dtype() != dtype {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let has_lower_bound = args_ref.flags & KESTREL_MISTRAL5_GDP_FLAG_DECAY_LOWER_BOUND != 0;
    if has_lower_bound && !args_ref.decay_lower_bound.is_finite() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.num_k_heads == 0
        || args_ref.num_v_heads == 0
        || args_ref.num_k_heads != args_ref.num_v_heads
        || args_ref.num_householder == 0
        || args_ref.key_head_dim == 0
        || args_ref.value_head_dim == 0
        || args_ref.conv_kernel == 0
        || !args_ref.rms_eps.is_finite()
        || args_ref.rms_eps < 0.0
        || !args_ref.l2norm_eps.is_finite()
        || args_ref.l2norm_eps < 0.0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let heads_u = u64::from(args_ref.num_k_heads);
    let householder_u = u64::from(args_ref.num_householder);
    let key_dim_u = u64::from(args_ref.key_head_dim);
    let value_dim_u = u64::from(args_ref.value_head_dim);
    let kernel_u = u64::from(args_ref.conv_kernel);
    let q_dim_u = heads_u
        .checked_mul(key_dim_u)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let k_dim_u = heads_u
        .checked_mul(householder_u)
        .and_then(|value| value.checked_mul(key_dim_u))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let v_dim_u = heads_u
        .checked_mul(householder_u)
        .and_then(|value| value.checked_mul(value_dim_u))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let out_dim_u = heads_u
        .checked_mul(value_dim_u)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let conv_dim_u = q_dim_u
        .checked_add(k_dim_u)
        .and_then(|value| value.checked_add(v_dim_u))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let history_u = kernel_u.checked_sub(1).ok_or(KESTREL_ERR_INVALID_ARG)?;
    if q_view.rank() != 2 || k_view.rank() != 2 || v_view.rank() != 2 || gate_view.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if decay_view.rank() != 2 || beta_view.rank() != 2 || out.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens_u = q_view.shape()[0];
    expect_view_shape(&q_view, &[tokens_u, q_dim_u])?;
    expect_view_shape(&k_view, &[tokens_u, k_dim_u])?;
    expect_view_shape(&v_view, &[tokens_u, v_dim_u])?;
    expect_view_shape(&gate_view, &[tokens_u, out_dim_u])?;
    expect_view_shape(&decay_view, &[tokens_u, heads_u])?;
    expect_view_shape(&beta_view, &[tokens_u, heads_u * householder_u])?;
    expect_view_shape(&conv_weight, &[conv_dim_u, kernel_u])?;
    expect_view_shape(&dt_bias, &[heads_u])?;
    expect_view_shape(&a_log, &[heads_u])?;
    expect_view_shape(&norm_weight, &[out_dim_u])?;
    expect_view_shape(&out, &[tokens_u, out_dim_u])?;
    if conv_state.rank() != 3 || ssm_state.rank() != 4 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let slots_u = conv_state.shape()[0];
    if ssm_state.shape()[0] != slots_u {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    expect_view_shape(&conv_state, &[slots_u, conv_dim_u, history_u])?;
    expect_view_shape(&ssm_state, &[slots_u, heads_u, value_dim_u, key_dim_u])?;
    for input in [
        &q_view,
        &k_view,
        &v_view,
        &gate_view,
        &decay_view,
        &beta_view,
        &conv_weight,
        &dt_bias,
        &a_log,
        &norm_weight,
        &conv_state,
        &ssm_state,
        &seq_slots,
        &query_lens,
    ] {
        if out.overlaps(input) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let dims = GdpDims {
        tokens: to_usize(tokens_u)?,
        slots: to_usize(slots_u)?,
        heads: to_usize(heads_u)?,
        householder: to_usize(householder_u)?,
        key_dim: to_usize(key_dim_u)?,
        value_dim: to_usize(value_dim_u)?,
        kernel: to_usize(kernel_u)?,
        history: to_usize(history_u)?,
        q_dim: to_usize(q_dim_u)?,
        k_dim: to_usize(k_dim_u)?,
        v_dim: to_usize(v_dim_u)?,
        out_dim: to_usize(out_dim_u)?,
        conv_dim: to_usize(conv_dim_u)?,
        lower_bound: has_lower_bound.then_some(args_ref.decay_lower_bound),
    };
    let sequences = parse_sequences(&seq_slots, &query_lens, dims.tokens, dims.slots)?;
    if dims.tokens == 0 {
        return Ok(());
    }
    let q_values = q_view.read_f32()?;
    let k_values = k_view.read_f32()?;
    let v_values = v_view.read_f32()?;
    let gate_values = gate_view.read_f32()?;
    let decay_values = decay_view.read_f32()?;
    let beta_values = beta_view.read_f32()?;
    let conv_weights = conv_weight.read_f32()?;
    let dt_bias_values = dt_bias.read_f32()?;
    let a_log_values = a_log.read_f32()?;
    let norm_values = norm_weight.read_f32()?;
    let mut conv_states = conv_state.read_f32()?;
    let mut ssm_states = ssm_state.read_f32()?;
    let mut out_values = try_vec_f32(
        dims.tokens
            .checked_mul(dims.out_dim)
            .ok_or(KESTREL_ERR_OUT_OF_MEMORY)?,
    )?;
    let mut raw = try_vec_f32(dims.conv_dim)?;
    let mut conv = try_vec_f32(dims.conv_dim)?;
    let mut q_hat = try_vec_f32(dims.q_dim)?;
    let mut k_hat = try_vec_f32(dims.heads * dims.householder * dims.key_dim)?;
    let mut o_raw = try_vec_f32(dims.out_dim)?;
    let mut gated = try_vec_f32(dims.out_dim)?;
    let inv_sqrt_k = 1.0 / (dims.key_dim as f64).sqrt();

    for (slot_raw, start, len) in sequences {
        let slot = super::to_usize(u64::from(slot_raw))?;
        for token in start..start + len {
            let q_row = token
                .checked_mul(dims.q_dim)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let k_row = token
                .checked_mul(dims.k_dim)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let v_row = token
                .checked_mul(dims.v_dim)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            raw[..dims.q_dim].copy_from_slice(&q_values[q_row..q_row + dims.q_dim]);
            raw[dims.q_dim..dims.q_dim + dims.k_dim]
                .copy_from_slice(&k_values[k_row..k_row + dims.k_dim]);
            raw[dims.q_dim + dims.k_dim..].copy_from_slice(&v_values[v_row..v_row + dims.v_dim]);

            for channel in 0..dims.conv_dim {
                let history_base = (slot * dims.conv_dim + channel) * dims.history;
                let weight_base = channel * dims.kernel;
                let mut acc = 0.0f64;
                for tap in 0..dims.kernel - 1 {
                    acc += f64::from(conv_weights[weight_base + tap])
                        * f64::from(conv_states[history_base + tap]);
                }
                acc += f64::from(conv_weights[weight_base + dims.kernel - 1])
                    * f64::from(raw[channel]);
                conv[channel] = silu_f32(acc as f32);
                if dims.history > 0 {
                    for index in 0..dims.history - 1 {
                        conv_states[history_base + index] = conv_states[history_base + index + 1];
                    }
                    conv_states[history_base + dims.history - 1] = raw[channel];
                }
            }

            normalize_l2(
                &conv[..dims.q_dim],
                dims.heads,
                dims.key_dim,
                args_ref.l2norm_eps,
                inv_sqrt_k as f32,
                &mut q_hat,
            )?;
            normalize_l2(
                &conv[dims.q_dim..dims.q_dim + dims.k_dim],
                dims.heads * dims.householder,
                dims.key_dim,
                args_ref.l2norm_eps,
                1.0,
                &mut k_hat,
            )?;
            let v_conv = &conv[dims.q_dim + dims.k_dim..];

            for head in 0..dims.heads {
                let decay_logit = decay_values[token * dims.heads + head] + dt_bias_values[head];
                let mut log_decay =
                    -f64::from(a_log_values[head]).exp() * f64::from(softplus_f32(decay_logit));
                if let Some(lower) = dims.lower_bound
                    && log_decay < f64::from(lower)
                {
                    log_decay = f64::from(lower);
                }
                let decay_factor = log_decay.exp() as f32;
                let state_base = (slot * dims.heads + head) * dims.value_dim * dims.key_dim;
                for state in &mut ssm_states[state_base..state_base + dims.value_dim * dims.key_dim]
                {
                    *state *= decay_factor;
                }
                let k_head_base = head * dims.householder * dims.key_dim;
                let v_head_base = head * dims.householder * dims.value_dim;
                for step in 0..dims.householder {
                    let beta_index = (token * dims.heads + head) * dims.householder + step;
                    let beta = sigmoid_f32(beta_values[beta_index]);
                    let k_step_base = k_head_base + step * dims.key_dim;
                    let k_step = &k_hat[k_step_base..k_step_base + dims.key_dim];
                    let v_step_base = v_head_base + step * dims.value_dim;
                    for value_index in 0..dims.value_dim {
                        let state_row = state_base + value_index * dims.key_dim;
                        let mem = dot_f64(&ssm_states[state_row..state_row + dims.key_dim], k_step)?
                            as f32;
                        let v_value = v_conv[v_step_base + value_index];
                        let delta = (v_value - mem) * beta;
                        for key_index in 0..dims.key_dim {
                            ssm_states[state_row + key_index] += delta * k_step[key_index];
                        }
                    }
                }
                let q_head_base = head * dims.key_dim;
                let q_head = &q_hat[q_head_base..q_head_base + dims.key_dim];
                for value_index in 0..dims.value_dim {
                    let state_row = state_base + value_index * dims.key_dim;
                    o_raw[head * dims.value_dim + value_index] =
                        dot_f64(&ssm_states[state_row..state_row + dims.key_dim], q_head)? as f32;
                }
            }

            for index in 0..dims.out_dim {
                let gate_value = gate_values[token * dims.out_dim + index];
                gated[index] = o_raw[index] * silu_f32(gate_value);
            }
            for head in 0..dims.heads {
                let base = head * dims.value_dim;
                let group = &gated[base..base + dims.value_dim];
                let mut sum_squares = 0.0f64;
                for &value in group {
                    sum_squares += f64::from(value) * f64::from(value);
                }
                let rstd = 1.0
                    / (sum_squares / dims.value_dim as f64 + f64::from(args_ref.rms_eps)).sqrt();
                for (d, &group_value) in group.iter().enumerate() {
                    let index = base + d;
                    out_values[token * dims.out_dim + index] =
                        ((f64::from(group_value) * rstd) * f64::from(norm_values[index])) as f32;
                }
            }
        }
    }
    out.write_f32(&out_values)?;
    conv_state.write_f32(&conv_states)?;
    ssm_state.write_f32(&ssm_states)
}

fn normalize_l2(
    input: &[f32],
    groups: usize,
    dim: usize,
    eps: f32,
    scale: f32,
    out: &mut [f32],
) -> Result<(), KestrelStatus> {
    if input.len() != groups * dim || out.len() != groups * dim {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    for group in 0..groups {
        let base = group * dim;
        let mut sum = 0.0f64;
        for &value in &input[base..base + dim] {
            sum += f64::from(value) * f64::from(value);
        }
        let inv = 1.0 / (sum + f64::from(eps)).sqrt();
        for d in 0..dim {
            out[base + d] = ((f64::from(input[base + d]) * inv) * f64::from(scale)) as f32;
        }
    }
    Ok(())
}

pub(crate) unsafe extern "C" fn api_gdp(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelMistral5GdpArgs,
) -> KestrelStatus {
    super::api_guard(|| unsafe { gdp_impl(context, stream, args) })
}
