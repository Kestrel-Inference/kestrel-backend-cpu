use crate::dtype::round_f32;
use crate::matrix::dot_f64;
use kestrel_backend_abi::*;
use kestrel_model_mistral5_ext::*;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::util::try_vec_f32;
use crate::view::parse_required_view;

use super::math::{parse_sequences, sigmoid_f32, silu_f32, softplus_f32};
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
    let views = GdpViews {
        q_view,
        k_view,
        v_view,
        gate_view,
        decay_view,
        beta_view,
        conv_weight,
        dt_bias,
        a_log,
        norm_weight,
        out,
        conv_state,
        ssm_state,
        seq_slots,
        query_lens,
    };
    views.validate_types()?;
    let dims = views.geometry(args_ref)?;
    views.compute(args_ref, &dims)
}

struct GdpViews {
    q_view: crate::view::ViewRef,
    k_view: crate::view::ViewRef,
    v_view: crate::view::ViewRef,
    gate_view: crate::view::ViewRef,
    decay_view: crate::view::ViewRef,
    beta_view: crate::view::ViewRef,
    conv_weight: crate::view::ViewRef,
    dt_bias: crate::view::ViewRef,
    a_log: crate::view::ViewRef,
    norm_weight: crate::view::ViewRef,
    out: crate::view::ViewRef,
    conv_state: crate::view::ViewRef,
    ssm_state: crate::view::ViewRef,
    seq_slots: crate::view::ViewRef,
    query_lens: crate::view::ViewRef,
}

impl GdpViews {
    fn validate_types(&self) -> Result<(), KestrelStatus> {
        require_float_dtype(&self.q_view)?;
        require_float_dtype(&self.k_view)?;
        require_float_dtype(&self.v_view)?;
        require_float_dtype(&self.gate_view)?;
        require_float_dtype(&self.decay_view)?;
        require_float_dtype(&self.beta_view)?;
        require_float_dtype(&self.conv_weight)?;
        require_float_dtype(&self.norm_weight)?;
        require_float_dtype(&self.out)?;
        require_float_dtype(&self.conv_state)?;
        require_dtype(&self.dt_bias, KESTREL_DTYPE_F32)?;
        require_dtype(&self.a_log, KESTREL_DTYPE_F32)?;
        require_dtype(&self.ssm_state, KESTREL_DTYPE_F32)?;
        let dtype = self.q_view.dtype();
        for view in [
            &self.k_view,
            &self.v_view,
            &self.gate_view,
            &self.decay_view,
            &self.beta_view,
            &self.conv_weight,
            &self.norm_weight,
            &self.out,
            &self.conv_state,
        ] {
            if view.dtype() != dtype {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
        }
        for input in [
            &self.q_view,
            &self.k_view,
            &self.v_view,
            &self.gate_view,
            &self.decay_view,
            &self.beta_view,
            &self.conv_weight,
            &self.dt_bias,
            &self.a_log,
            &self.norm_weight,
            &self.conv_state,
            &self.ssm_state,
            &self.seq_slots,
            &self.query_lens,
        ] {
            if self.out.overlaps(input) {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
        }
        Ok(())
    }

    fn geometry(&self, args_ref: &KestrelMistral5GdpArgs) -> Result<GdpDims, KestrelStatus> {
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
        if self.q_view.rank() != 2
            || self.k_view.rank() != 2
            || self.v_view.rank() != 2
            || self.gate_view.rank() != 2
        {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        if self.decay_view.rank() != 2 || self.beta_view.rank() != 2 || self.out.rank() != 2 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let tokens_u = self.q_view.shape()[0];
        expect_view_shape(&self.q_view, &[tokens_u, q_dim_u])?;
        expect_view_shape(&self.k_view, &[tokens_u, k_dim_u])?;
        expect_view_shape(&self.v_view, &[tokens_u, v_dim_u])?;
        expect_view_shape(&self.gate_view, &[tokens_u, out_dim_u])?;
        expect_view_shape(&self.decay_view, &[tokens_u, heads_u])?;
        expect_view_shape(&self.beta_view, &[tokens_u, heads_u * householder_u])?;
        expect_view_shape(&self.conv_weight, &[conv_dim_u, kernel_u])?;
        expect_view_shape(&self.dt_bias, &[heads_u])?;
        expect_view_shape(&self.a_log, &[heads_u])?;
        expect_view_shape(&self.norm_weight, &[out_dim_u])?;
        expect_view_shape(&self.out, &[tokens_u, out_dim_u])?;
        if self.conv_state.rank() != 3 || self.ssm_state.rank() != 4 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let slots_u = self.conv_state.shape()[0];
        if self.ssm_state.shape()[0] != slots_u {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        expect_view_shape(&self.conv_state, &[slots_u, conv_dim_u, history_u])?;
        expect_view_shape(&self.ssm_state, &[slots_u, heads_u, value_dim_u, key_dim_u])?;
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
        Ok(dims)
    }

    fn compute(
        &self,
        args_ref: &KestrelMistral5GdpArgs,
        dims: &GdpDims,
    ) -> Result<(), KestrelStatus> {
        let sequences =
            parse_sequences(&self.seq_slots, &self.query_lens, dims.tokens, dims.slots)?;
        if dims.tokens == 0 {
            return Ok(());
        }
        let q_values = self.q_view.read_f32()?;
        let k_values = self.k_view.read_f32()?;
        let v_values = self.v_view.read_f32()?;
        let gate_values = self.gate_view.read_f32()?;
        let decay_values = self.decay_view.read_f32()?;
        let beta_values = self.beta_view.read_f32()?;
        let conv_weights = self.conv_weight.read_f32()?;
        let dt_bias_values = self.dt_bias.read_f32()?;
        let a_log_values = self.a_log.read_f32()?;
        let norm_values = self.norm_weight.read_f32()?;
        let mut conv_states = self.conv_state.read_f32()?;
        let mut ssm_states = self.ssm_state.read_f32()?;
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

        let recurrence = Recurrence {
            decay_values: &decay_values,
            dt_bias_values: &dt_bias_values,
            a_log_values: &a_log_values,
            beta_values: &beta_values,
        };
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
                raw[dims.q_dim + dims.k_dim..]
                    .copy_from_slice(&v_values[v_row..v_row + dims.v_dim]);

                convolve(dims, slot, &conv_weights, &mut conv_states, &raw, &mut conv);
                normalize_l2(
                    &conv[..dims.q_dim],
                    dims.heads,
                    dims.key_dim,
                    args_ref.l2norm_eps,
                    round_f32(inv_sqrt_k),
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

                recurrence.update(
                    dims,
                    Step {
                        slot,
                        token,
                        q_hat: &q_hat,
                        k_hat: &k_hat,
                        v_conv,
                    },
                    &mut ssm_states,
                    &mut o_raw,
                )?;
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
                        / (sum_squares / dims.value_dim as f64 + f64::from(args_ref.rms_eps))
                            .sqrt();
                    for (d, &group_value) in group.iter().enumerate() {
                        let index = base + d;
                        out_values[token * dims.out_dim + index] = round_f32(
                            (f64::from(group_value) * rstd) * f64::from(norm_values[index]),
                        );
                    }
                }
            }
        }
        self.out.write_f32(&out_values)?;
        self.conv_state.write_f32(&conv_states)?;
        self.ssm_state.write_f32(&ssm_states)
    }
}

fn convolve(
    dims: &GdpDims,
    slot: usize,
    conv_weights: &[f32],
    conv_states: &mut [f32],
    raw: &[f32],
    conv: &mut [f32],
) {
    for channel in 0..dims.conv_dim {
        let history_base = (slot * dims.conv_dim + channel) * dims.history;
        let weight_base = channel * dims.kernel;
        let mut acc = 0.0f64;
        for tap in 0..dims.kernel - 1 {
            acc += f64::from(conv_weights[weight_base + tap])
                * f64::from(conv_states[history_base + tap]);
        }
        acc += f64::from(conv_weights[weight_base + dims.kernel - 1]) * f64::from(raw[channel]);
        conv[channel] = silu_f32(round_f32(acc));
        if dims.history > 0 {
            for index in 0..dims.history - 1 {
                conv_states[history_base + index] = conv_states[history_base + index + 1];
            }
            conv_states[history_base + dims.history - 1] = raw[channel];
        }
    }
}

struct Recurrence<'a> {
    decay_values: &'a [f32],
    dt_bias_values: &'a [f32],
    a_log_values: &'a [f32],
    beta_values: &'a [f32],
}

struct Step<'a> {
    slot: usize,
    token: usize,
    q_hat: &'a [f32],
    k_hat: &'a [f32],
    v_conv: &'a [f32],
}

impl Recurrence<'_> {
    fn update(
        &self,
        dims: &GdpDims,
        step: Step<'_>,
        ssm_states: &mut [f32],
        o_raw: &mut [f32],
    ) -> Result<(), KestrelStatus> {
        let Recurrence {
            decay_values,
            dt_bias_values,
            a_log_values,
            beta_values,
        } = *self;
        let Step {
            slot,
            token,
            q_hat,
            k_hat,
            v_conv,
        } = step;
        for head in 0..dims.heads {
            let decay_logit = decay_values[token * dims.heads + head] + dt_bias_values[head];
            let mut log_decay =
                -f64::from(a_log_values[head]).exp() * f64::from(softplus_f32(decay_logit));
            if let Some(lower) = dims.lower_bound
                && log_decay < f64::from(lower)
            {
                log_decay = f64::from(lower);
            }
            let decay_factor = round_f32(log_decay.exp());
            let state_base = (slot * dims.heads + head) * dims.value_dim * dims.key_dim;
            for state in &mut ssm_states[state_base..state_base + dims.value_dim * dims.key_dim] {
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
                    let mem = round_f32(dot_f64(
                        &ssm_states[state_row..state_row + dims.key_dim],
                        k_step,
                    )?);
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
                o_raw[head * dims.value_dim + value_index] = round_f32(dot_f64(
                    &ssm_states[state_row..state_row + dims.key_dim],
                    q_head,
                )?);
            }
        }
        Ok(())
    }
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
            out[base + d] = round_f32((f64::from(input[base + d]) * inv) * f64::from(scale));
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
