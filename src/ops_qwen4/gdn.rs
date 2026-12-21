use crate::dtype::round_f32;
use core::mem::size_of;

use kestrel_backend_abi::*;
use kestrel_model_qwen4_ext::{KESTREL_GDN_FLAG_SIGMOID_GATE, KestrelGdnCoreArgs};

use crate::dtype::{require_dtype, require_float_dtype};
use crate::util::{guard, try_vec_f32, try_vec_u32};

use crate::view::{ViewRef, parse_required_view};

use super::math::{
    causal_conv_step, row_slice, row_slice_mut, sigmoid_f32, silu_f32, softplus_f32,
};
use super::{expect_view_shape, to_usize, validate_context_stream};

struct GdnDims {
    tokens: usize,
    num_slots: usize,
    k_heads: usize,
    v_heads: usize,
    k_dim: usize,
    v_dim: usize,
    conv_dim: usize,
    kernel: usize,
    history: usize,
    k_total: usize,
    v_total: usize,
    repeat: usize,
}

fn parse_dims(
    args: &KestrelGdnCoreArgs,
    qkv: &ViewRef,
    conv_state: &ViewRef,
) -> Result<GdnDims, KestrelStatus> {
    if args.num_k_heads == 0
        || args.num_v_heads == 0
        || args.key_head_dim == 0
        || args.value_head_dim == 0
        || args.conv_kernel == 0
        || !args.num_v_heads.is_multiple_of(args.num_k_heads)
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if !args.rms_eps.is_finite()
        || args.rms_eps < 0.0
        || !args.l2norm_eps.is_finite()
        || args.l2norm_eps < 0.0
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let hk = args.num_k_heads as u64;
    let hv = args.num_v_heads as u64;
    let dk = args.key_head_dim as u64;
    let dv = args.value_head_dim as u64;
    let kernel = args.conv_kernel as u64;
    let k_total = hk.checked_mul(dk).ok_or(KESTREL_ERR_INVALID_ARG)?;
    let v_total = hv.checked_mul(dv).ok_or(KESTREL_ERR_INVALID_ARG)?;
    let conv_dim = k_total
        .checked_mul(2)
        .and_then(|value| value.checked_add(v_total))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let history = kernel - 1;
    if qkv.rank() != 2 || conv_state.rank() != 3 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let tokens = qkv.shape()[0];
    let num_slots = conv_state.shape()[0];
    expect_view_shape(qkv, &[tokens, conv_dim])?;
    expect_view_shape(conv_state, &[num_slots, conv_dim, history])?;
    Ok(GdnDims {
        tokens: to_usize(tokens)?,
        num_slots: to_usize(num_slots)?,
        k_heads: to_usize(hk)?,
        v_heads: to_usize(hv)?,
        k_dim: to_usize(dk)?,
        v_dim: to_usize(dv)?,
        conv_dim: to_usize(conv_dim)?,
        kernel: to_usize(kernel)?,
        history: to_usize(history)?,
        k_total: to_usize(k_total)?,
        v_total: to_usize(v_total)?,
        repeat: to_usize(hv / hk)?,
    })
}

pub(crate) unsafe fn gdn_core_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelGdnCoreArgs,
) -> Result<(), KestrelStatus> {
    unsafe { validate_context_stream(context, stream)? };
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    if (args_ref.struct_size as usize) < size_of::<KestrelGdnCoreArgs>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if args_ref.flags & !KESTREL_GDN_FLAG_SIGMOID_GATE != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let sigmoid_gate = args_ref.flags & KESTREL_GDN_FLAG_SIGMOID_GATE != 0;
    let qkv = unsafe { parse_required_view(&args_ref.qkv)? };
    let z = unsafe { parse_required_view(&args_ref.z)? };
    let b_view = unsafe { parse_required_view(&args_ref.b)? };
    let a_view = unsafe { parse_required_view(&args_ref.a)? };
    let conv_weight = unsafe { parse_required_view(&args_ref.conv_weight)? };
    let dt_bias = unsafe { parse_required_view(&args_ref.dt_bias)? };
    let a_log = unsafe { parse_required_view(&args_ref.a_log)? };
    let norm_weight = unsafe { parse_required_view(&args_ref.norm_weight)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    let conv_state = unsafe { parse_required_view(&args_ref.conv_state)? };
    let ssm_state = unsafe { parse_required_view(&args_ref.ssm_state)? };
    let seq_slots = unsafe { parse_required_view(&args_ref.seq_slots)? };
    let query_lens = unsafe { parse_required_view(&args_ref.query_lens)? };
    let views = GdnViews {
        qkv,
        z,
        b_view,
        a_view,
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
    let dims = views.validate(args_ref)?;
    views.compute(args_ref, &dims, sigmoid_gate)
}

struct GdnViews {
    qkv: ViewRef,
    z: ViewRef,
    b_view: ViewRef,
    a_view: ViewRef,
    conv_weight: ViewRef,
    dt_bias: ViewRef,
    a_log: ViewRef,
    norm_weight: ViewRef,
    out: ViewRef,
    conv_state: ViewRef,
    ssm_state: ViewRef,
    seq_slots: ViewRef,
    query_lens: ViewRef,
}

impl GdnViews {
    fn validate(&self, args_ref: &KestrelGdnCoreArgs) -> Result<GdnDims, KestrelStatus> {
        require_float_dtype(&self.qkv)?;
        for view in [
            &self.z,
            &self.b_view,
            &self.a_view,
            &self.conv_weight,
            &self.norm_weight,
            &self.out,
            &self.conv_state,
        ] {
            require_float_dtype(view)?;
            if view.dtype() != self.qkv.dtype() {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
        }
        require_dtype(&self.dt_bias, KESTREL_DTYPE_F32)?;
        require_dtype(&self.a_log, KESTREL_DTYPE_F32)?;
        require_dtype(&self.ssm_state, KESTREL_DTYPE_F32)?;

        let dims = parse_dims(args_ref, &self.qkv, &self.conv_state)?;
        let hv_u64 = dims.v_heads as u64;
        let dk_u64 = dims.k_dim as u64;
        let dv_u64 = dims.v_dim as u64;
        let history_u64 = dims.history as u64;
        let tokens_u64 = dims.tokens as u64;
        let slots_u64 = dims.num_slots as u64;
        let conv_dim_u64 = dims.conv_dim as u64;
        let kernel_u64 = dims.kernel as u64;
        let v_total_u64 = dims.v_total as u64;

        expect_view_shape(&self.z, &[tokens_u64, v_total_u64])?;
        expect_view_shape(&self.b_view, &[tokens_u64, hv_u64])?;
        expect_view_shape(&self.a_view, &[tokens_u64, hv_u64])?;
        expect_view_shape(&self.conv_weight, &[conv_dim_u64, kernel_u64])?;
        expect_view_shape(&self.dt_bias, &[hv_u64])?;
        expect_view_shape(&self.a_log, &[hv_u64])?;
        expect_view_shape(&self.norm_weight, &[dv_u64])?;
        expect_view_shape(&self.out, &[tokens_u64, v_total_u64])?;
        if self.ssm_state.rank() != 4 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        if self.ssm_state.shape()[0] != slots_u64 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        expect_view_shape(&self.ssm_state, &[slots_u64, hv_u64, dk_u64, dv_u64])?;
        expect_view_shape(&self.conv_state, &[slots_u64, conv_dim_u64, history_u64])?;

        if self.seq_slots.rank() != 1 || self.query_lens.rank() != 1 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        if self.seq_slots.dtype() != KESTREL_DTYPE_UINT32
            || self.query_lens.dtype() != KESTREL_DTYPE_UINT32
        {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let num_seqs_u64 = self.seq_slots.shape()[0];
        expect_view_shape(&self.query_lens, &[num_seqs_u64])?;
        for input in [
            &self.qkv,
            &self.z,
            &self.b_view,
            &self.a_view,
            &self.conv_weight,
            &self.dt_bias,
            &self.a_log,
            &self.norm_weight,
            &self.conv_state,
            &self.ssm_state,
        ] {
            if self.out.overlaps(input) {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
        }

        Ok(dims)
    }

    fn sequences(&self, dims: &GdnDims) -> Result<(Vec<u32>, Vec<u32>), KestrelStatus> {
        let slots_u64 = dims.num_slots as u64;
        let tokens_u64 = dims.tokens as u64;
        let num_seqs_u64 = self.seq_slots.shape()[0];
        let slot_values = self.seq_slots.read_u32()?;
        let lens_values = self.query_lens.read_u32()?;
        let num_seqs = to_usize(num_seqs_u64)?;
        if slot_values.len() != num_seqs || lens_values.len() != num_seqs {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        for &slot in &slot_values {
            if (slot as u64) >= slots_u64 {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
        }
        let mut sorted_slots = try_vec_u32(num_seqs)?;
        sorted_slots.copy_from_slice(&slot_values);
        sorted_slots.sort_unstable();
        if sorted_slots
            .iter()
            .zip(sorted_slots.iter().skip(1))
            .any(|(left, right)| left == right)
        {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let mut total_tokens = 0u64;
        for &length in &lens_values {
            total_tokens = total_tokens
                .checked_add(length as u64)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
        }
        if total_tokens != tokens_u64 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        Ok((slot_values, lens_values))
    }

    fn compute(
        &self,
        args_ref: &KestrelGdnCoreArgs,
        dims: &GdnDims,
        sigmoid_gate: bool,
    ) -> Result<(), KestrelStatus> {
        let (slot_values, lens_values) = self.sequences(dims)?;
        let num_seqs = slot_values.len();
        if dims.tokens == 0 {
            return Ok(());
        }

        let qkv_values = self.qkv.read_f32()?;
        let z_values = self.z.read_f32()?;
        let b_values = self.b_view.read_f32()?;
        let a_values = self.a_view.read_f32()?;
        let conv_weight_values = self.conv_weight.read_f32()?;
        let dt_bias_values = self.dt_bias.read_f32()?;
        let a_log_values = self.a_log.read_f32()?;
        let norm_weight_values = self.norm_weight.read_f32()?;
        let mut conv_state_values = self.conv_state.read_f32()?;
        let mut ssm_state_values = self.ssm_state.read_f32()?;

        let out_len = dims
            .tokens
            .checked_mul(dims.v_total)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let mut out_values = try_vec_f32(out_len)?;
        let mut conv_out = try_vec_f32(dims.conv_dim)?;
        let mut q_norm = try_vec_f32(dims.k_total)?;
        let mut k_norm = try_vec_f32(dims.k_total)?;

        let mut recurrence = GdnRecurrence {
            dims,
            dt_bias_values: &dt_bias_values,
            a_log_values: &a_log_values,
            norm_weight_values: &norm_weight_values,
            sigmoid_gate,
            rms_eps: args_ref.rms_eps as f64,
            kv_mem: try_vec_f32(dims.v_dim)?,
            delta: try_vec_f32(dims.v_dim)?,
            o_values: try_vec_f32(dims.v_dim)?,
        };
        let ssm_head_stride = dims
            .k_dim
            .checked_mul(dims.v_dim)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;

        let l2norm_eps = args_ref.l2norm_eps as f64;
        let mut token_index = 0usize;
        for seq_index in 0..num_seqs {
            let slot = to_usize(slot_values[seq_index] as u64)?;
            let seq_len = to_usize(lens_values[seq_index] as u64)?;
            let conv_slot_base = slot
                .checked_mul(dims.conv_dim)
                .and_then(|base| base.checked_mul(dims.history))
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let ssm_slot_base = slot
                .checked_mul(dims.v_heads)
                .and_then(|base| base.checked_mul(ssm_head_stride))
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            for _ in 0..seq_len {
                if token_index >= dims.tokens {
                    return Err(KESTREL_ERR_INVALID_ARG);
                }
                let qkv_row = row_slice(
                    &qkv_values,
                    token_index
                        .checked_mul(dims.conv_dim)
                        .ok_or(KESTREL_ERR_INVALID_ARG)?,
                    dims.conv_dim,
                )?;
                convolve(
                    dims,
                    qkv_row,
                    &conv_weight_values,
                    &mut conv_state_values,
                    conv_slot_base,
                    &mut conv_out,
                )?;
                normalize_keys(dims, l2norm_eps, &conv_out, &mut q_norm, &mut k_norm)?;
                let v_raw = row_slice(
                    &conv_out,
                    dims.k_total.checked_mul(2).ok_or(KESTREL_ERR_INVALID_ARG)?,
                    dims.v_total,
                )?;

                let head_start = token_index
                    .checked_mul(dims.v_heads)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let value_start = token_index
                    .checked_mul(dims.v_total)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let b_row = row_slice(&b_values, head_start, dims.v_heads)?;
                let a_row = row_slice(&a_values, head_start, dims.v_heads)?;
                let z_row = row_slice(&z_values, value_start, dims.v_total)?;
                let out_row = row_slice_mut(&mut out_values, value_start, dims.v_total)?;
                recurrence.update(
                    GdnToken {
                        q_norm: &q_norm,
                        k_norm: &k_norm,
                        v_raw,
                        b_row,
                        a_row,
                        z_row,
                    },
                    &mut ssm_state_values,
                    ssm_slot_base,
                    ssm_head_stride,
                    out_row,
                )?;
                token_index += 1;
            }
        }
        if token_index != dims.tokens {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        self.out.write_f32(&out_values)?;
        self.conv_state.write_f32(&conv_state_values)?;
        self.ssm_state.write_f32(&ssm_state_values)?;
        Ok(())
    }
}

fn convolve(
    dims: &GdnDims,
    qkv_row: &[f32],
    conv_weight_values: &[f32],
    conv_state_values: &mut [f32],
    conv_slot_base: usize,
    conv_out: &mut [f32],
) -> Result<(), KestrelStatus> {
    for channel in 0..dims.conv_dim {
        let current = *qkv_row.get(channel).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let weight_start = channel
            .checked_mul(dims.kernel)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let weight_row = row_slice(conv_weight_values, weight_start, dims.kernel)?;
        let hist_start = channel
            .checked_mul(dims.history)
            .and_then(|offset| conv_slot_base.checked_add(offset))
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let history = row_slice_mut(conv_state_values, hist_start, dims.history)?;
        let conv_value = causal_conv_step(weight_row, history, current, dims.kernel, 1)?;
        *conv_out.get_mut(channel).ok_or(KESTREL_ERR_INVALID_ARG)? = silu_f32(conv_value);
    }
    Ok(())
}

fn normalize_keys(
    dims: &GdnDims,
    l2norm_eps: f64,
    conv_out: &[f32],
    q_norm: &mut [f32],
    k_norm: &mut [f32],
) -> Result<(), KestrelStatus> {
    let sqrt_k_dim = (dims.k_dim as f64).sqrt();
    let q_raw = row_slice(conv_out, 0, dims.k_total)?;
    let k_raw = row_slice(conv_out, dims.k_total, dims.k_total)?;
    for head in 0..dims.k_heads {
        let head_start = head
            .checked_mul(dims.k_dim)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let q_head = row_slice(q_raw, head_start, dims.k_dim)?;
        let k_head = row_slice(k_raw, head_start, dims.k_dim)?;
        let q_sq = dot_squares(q_head);
        let k_sq = dot_squares(k_head);
        let q_scale = 1.0 / (q_sq + l2norm_eps).sqrt() / sqrt_k_dim;
        let k_scale = 1.0 / (k_sq + l2norm_eps).sqrt();
        let q_dst = row_slice_mut(q_norm, head_start, dims.k_dim)?;
        let k_dst = row_slice_mut(k_norm, head_start, dims.k_dim)?;
        for dim in 0..dims.k_dim {
            let q_value = *q_head.get(dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let k_value = *k_head.get(dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
            *q_dst.get_mut(dim).ok_or(KESTREL_ERR_INVALID_ARG)? =
                round_f32((q_value as f64) * q_scale);
            *k_dst.get_mut(dim).ok_or(KESTREL_ERR_INVALID_ARG)? =
                round_f32((k_value as f64) * k_scale);
        }
    }
    Ok(())
}

struct GdnToken<'a> {
    q_norm: &'a [f32],
    k_norm: &'a [f32],
    v_raw: &'a [f32],
    b_row: &'a [f32],
    a_row: &'a [f32],
    z_row: &'a [f32],
}

struct GdnRecurrence<'a> {
    dims: &'a GdnDims,
    dt_bias_values: &'a [f32],
    a_log_values: &'a [f32],
    norm_weight_values: &'a [f32],
    sigmoid_gate: bool,
    rms_eps: f64,
    kv_mem: Vec<f32>,
    delta: Vec<f32>,
    o_values: Vec<f32>,
}

impl GdnRecurrence<'_> {
    fn update(
        &mut self,
        token: GdnToken<'_>,
        ssm_state_values: &mut [f32],
        ssm_slot_base: usize,
        ssm_head_stride: usize,
        out_row: &mut [f32],
    ) -> Result<(), KestrelStatus> {
        let GdnToken {
            q_norm,
            k_norm,
            v_raw,
            b_row,
            a_row,
            z_row,
        } = token;
        let Self {
            dims,
            dt_bias_values,
            a_log_values,
            norm_weight_values,
            sigmoid_gate,
            rms_eps,
            kv_mem,
            delta,
            o_values,
        } = self;
        let v_dim_f = dims.v_dim as f64;
        for v_head in 0..dims.v_heads {
            let k_head_index = v_head / dims.repeat;
            let k_base = k_head_index
                .checked_mul(dims.k_dim)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let k_head = row_slice(k_norm, k_base, dims.k_dim)?;
            let q_head = row_slice(q_norm, k_base, dims.k_dim)?;
            let beta = sigmoid_f32(*b_row.get(v_head).ok_or(KESTREL_ERR_INVALID_ARG)?);
            let a_value = *a_row.get(v_head).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let dt_value = *dt_bias_values.get(v_head).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let a_log_value = *a_log_values.get(v_head).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let decay = round_f32(
                (-((a_log_value as f64).exp() * (softplus_f32(a_value + dt_value) as f64))).exp(),
            );
            let v_base = v_head
                .checked_mul(dims.v_dim)
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let v_row = row_slice(v_raw, v_base, dims.v_dim)?;
            let z_head = row_slice(z_row, v_base, dims.v_dim)?;
            let state_start = v_head
                .checked_mul(ssm_head_stride)
                .and_then(|offset| ssm_slot_base.checked_add(offset))
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let state = row_slice_mut(ssm_state_values, state_start, ssm_head_stride)?;
            for value in state.iter_mut() {
                *value *= decay;
            }
            project_state(dims, k_head, state, kv_mem)?;
            for dim in 0..dims.v_dim {
                let v_value = *v_row.get(dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let kv_value = *kv_mem.get(dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
                *delta.get_mut(dim).ok_or(KESTREL_ERR_INVALID_ARG)? = (v_value - kv_value) * beta;
            }
            for k_index in 0..dims.k_dim {
                let k_value = *k_head.get(k_index).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let row_start = k_index
                    .checked_mul(dims.v_dim)
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                let state_row = row_slice_mut(state, row_start, dims.v_dim)?;
                for dim in 0..dims.v_dim {
                    let delta_value = *delta.get(dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
                    let state_value = state_row.get_mut(dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
                    *state_value += k_value * delta_value;
                }
            }
            project_state(dims, q_head, state, o_values)?;
            let var = dot_squares(o_values) / v_dim_f;
            let inv_scale = 1.0 / (var + *rms_eps).sqrt();
            for dim in 0..dims.v_dim {
                let o_value = *o_values.get(dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let z_value = *z_head.get(dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let gate = if *sigmoid_gate {
                    sigmoid_f32(z_value)
                } else {
                    silu_f32(z_value)
                };
                let gamma = *norm_weight_values.get(dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let value =
                    round_f32((o_value as f64) * inv_scale * (gamma as f64) * (gate as f64));
                let out_index = v_base.checked_add(dim).ok_or(KESTREL_ERR_INVALID_ARG)?;
                *out_row.get_mut(out_index).ok_or(KESTREL_ERR_INVALID_ARG)? = value;
            }
        }
        Ok(())
    }
}

fn project_state(
    dims: &GdnDims,
    head: &[f32],
    state: &[f32],
    output: &mut [f32],
) -> Result<(), KestrelStatus> {
    for dim in 0..dims.v_dim {
        let mut sum = 0.0f64;
        for k_index in 0..dims.k_dim {
            let index = k_index
                .checked_mul(dims.v_dim)
                .and_then(|offset| offset.checked_add(dim))
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            let q_value = *head.get(k_index).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let state_value = *state.get(index).ok_or(KESTREL_ERR_INVALID_ARG)?;
            sum += (q_value as f64) * (state_value as f64);
        }
        *output.get_mut(dim).ok_or(KESTREL_ERR_INVALID_ARG)? = round_f32(sum);
    }
    Ok(())
}

fn dot_squares(values: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for &value in values {
        let value = value as f64;
        sum += value * value;
    }
    sum
}

pub(crate) unsafe extern "C" fn api_gdn_core(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelGdnCoreArgs,
) -> KestrelStatus {
    guard(|| match unsafe { gdn_core_impl(context, stream, args) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}
