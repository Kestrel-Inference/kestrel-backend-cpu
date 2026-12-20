use kestrel_backend_abi::*;
use kestrel_model_mistral5_ext::*;

use crate::test_util::TestEnv;

fn sigmoid64(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

fn silu64(value: f64) -> f64 {
    value * sigmoid64(value)
}

fn softplus64(value: f64) -> f64 {
    value.max(0.0) + (-value.abs()).exp().ln_1p()
}

fn clamped_relu2_64(value: f64, scale: f64) -> f64 {
    let clamped = scale * (value / scale).tanh();
    let relu = clamped.max(0.0);
    relu * relu
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (index, (&left, &right)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (left - right).abs() <= tolerance,
            "{label} index {index}: actual {left} expected {right}"
        );
    }
}

fn naive_wide_read(
    streams: &[f32],
    tokens: usize,
    stream_count: usize,
    hidden: usize,
    read_logit: &[f32],
    norm_weight: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens * hidden];
    for token in 0..tokens {
        let row = token * stream_count * hidden;
        let mut mix = vec![0.0f64; hidden];
        for s in 0..stream_count {
            let factor = sigmoid64(read_logit[s] as f64);
            for d in 0..hidden {
                mix[d] += factor * streams[row + s * hidden + d] as f64;
            }
        }
        let sum_sq: f64 = mix.iter().map(|value| value * value).sum();
        let rstd = 1.0 / (sum_sq / hidden as f64 + eps as f64).sqrt();
        for d in 0..hidden {
            out[token * hidden + d] = (mix[d] * rstd * norm_weight[d] as f64) as f32;
        }
    }
    out
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn naive_wide_write(
    streams: &[f32],
    update: &[f32],
    extra: Option<&[f32]>,
    tokens: usize,
    stream_count: usize,
    hidden: usize,
    write_logit: &[f32],
    retention_logit: &[f32],
    max_forget: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens * stream_count * hidden];
    for token in 0..tokens {
        let row = token * stream_count * hidden;
        for s in 0..stream_count {
            let write = 2.0 * sigmoid64(write_logit[s] as f64);
            let retention = 1.0 - max_forget as f64 * sigmoid64(-(retention_logit[s] as f64));
            for d in 0..hidden {
                let mut total = update[token * hidden + d] as f64;
                if let Some(extra) = extra {
                    total += extra[token * hidden + d] as f64;
                }
                out[row + s * hidden + d] =
                    (streams[row + s * hidden + d] as f64 * retention + total * write) as f32;
            }
        }
    }
    out
}

#[test]
fn wide_read_write_and_clamped_relu2_match_naive_reference() {
    let mut env = TestEnv::new();
    let tokens = 2usize;
    let streams_count = 3usize;
    let hidden = 4usize;
    let streams: Vec<f32> = (0..tokens * streams_count * hidden)
        .map(|index| ((index * 7) % 19) as f32 * 0.125 - 1.0)
        .collect();
    let read_logit = [0.5f32, -0.25, 1.0];
    let norm_weight = [1.0f32, 0.5, 1.5, 2.0];
    let eps = 1e-5f32;
    let streams_buf = env.upload_f32(&streams, KESTREL_DTYPE_F32);
    let read_logit_buf = env.upload_f32(&read_logit, KESTREL_DTYPE_F32);
    let norm_buf = env.upload_f32(&norm_weight, KESTREL_DTYPE_F32);
    let out_buf = env.alloc_buffer((tokens * hidden * 4) as u64);
    let mut args = KestrelMistral5WideReadArgs::new();
    args.streams = env.view(
        streams_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, (streams_count * hidden) as u64],
    );
    args.read_logit = env.view(read_logit_buf, KESTREL_DTYPE_F32, &[streams_count as u64]);
    args.norm_weight = env.view(norm_buf, KESTREL_DTYPE_F32, &[hidden as u64]);
    args.out = env.view(out_buf, KESTREL_DTYPE_F32, &[tokens as u64, hidden as u64]);
    args.num_streams = streams_count as u32;
    args.hidden_size = hidden as u32;
    args.eps = eps;
    let wide_read = env.mistral5_ops().wide_read.expect("wide_read");
    assert_eq!(unsafe { wide_read(env.ctx, env.stream, &args) }, KESTREL_OK);
    let expected_read = naive_wide_read(
        &streams,
        tokens,
        streams_count,
        hidden,
        &read_logit,
        &norm_weight,
        eps,
    );
    assert_close(
        &env.read_f32(out_buf, tokens * hidden, KESTREL_DTYPE_F32),
        &expected_read,
        1e-5,
        "wide_read",
    );

    let update: Vec<f32> = (0..tokens * hidden)
        .map(|index| (index as f32) * 0.25 - 0.5)
        .collect();
    let extra: Vec<f32> = (0..tokens * hidden)
        .map(|index| ((index * 3) % 7) as f32 * 0.125 - 0.25)
        .collect();
    let write_logit = [0.2f32, -0.5, 1.1];
    let retention_logit = [-0.3f32, 0.7, 0.1];
    let max_forget = 0.1f32;
    let write_logit_buf = env.upload_f32(&write_logit, KESTREL_DTYPE_F32);
    let retention_logit_buf = env.upload_f32(&retention_logit, KESTREL_DTYPE_F32);
    let update_buf = env.upload_f32(&update, KESTREL_DTYPE_F32);
    let extra_buf = env.upload_f32(&extra, KESTREL_DTYPE_F32);
    let out_write_buf = env.alloc_buffer((tokens * streams_count * hidden * 4) as u64);
    let mut write_args = KestrelMistral5WideWriteArgs::new();
    write_args.streams = args.streams;
    write_args.update = env.view(
        update_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, hidden as u64],
    );
    write_args.extra_update = env.view(
        extra_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, hidden as u64],
    );
    write_args.write_logit = env.view(write_logit_buf, KESTREL_DTYPE_F32, &[streams_count as u64]);
    write_args.retention_logit = env.view(
        retention_logit_buf,
        KESTREL_DTYPE_F32,
        &[streams_count as u64],
    );
    write_args.out = env.view(
        out_write_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, (streams_count * hidden) as u64],
    );
    write_args.num_streams = streams_count as u32;
    write_args.hidden_size = hidden as u32;
    write_args.max_forget = max_forget;
    let wide_write = env.mistral5_ops().wide_write.expect("wide_write");
    assert_eq!(
        unsafe { wide_write(env.ctx, env.stream, &write_args) },
        KESTREL_OK
    );
    let expected_write = naive_wide_write(
        &streams,
        &update,
        Some(&extra),
        tokens,
        streams_count,
        hidden,
        &write_logit,
        &retention_logit,
        max_forget,
    );
    assert_close(
        &env.read_f32(
            out_write_buf,
            tokens * streams_count * hidden,
            KESTREL_DTYPE_F32,
        ),
        &expected_write,
        1e-5,
        "wide_write extra",
    );

    let values = [-3.0f32, -0.5, 0.0, 0.5, 8.0, 20.0];
    let clamp_scale = 16.0f32;
    let input_buf = env.upload_f32(&values, KESTREL_DTYPE_F32);
    let relu_out_buf = env.alloc_buffer((values.len() * 4) as u64);
    let mut relu_args = KestrelMistral5ClampedRelu2Args::new();
    relu_args.input = env.view(
        input_buf,
        KESTREL_DTYPE_F32,
        &[2, (values.len() / 2) as u64],
    );
    relu_args.out = env.view(
        relu_out_buf,
        KESTREL_DTYPE_F32,
        &[2, (values.len() / 2) as u64],
    );
    relu_args.clamp_scale = clamp_scale;
    let relu = env.mistral5_ops().clamped_relu2.expect("clamped_relu2");
    assert_eq!(unsafe { relu(env.ctx, env.stream, &relu_args) }, KESTREL_OK);
    let expected_relu: Vec<f32> = values
        .iter()
        .map(|&value| clamped_relu2_64(value as f64, clamp_scale as f64) as f32)
        .collect();
    assert_close(
        &env.read_f32(relu_out_buf, values.len(), KESTREL_DTYPE_F32),
        &expected_relu,
        1e-4,
        "clamped_relu2",
    );
}

struct GdpCase<'a> {
    tokens: usize,
    heads: usize,
    householder: usize,
    key_dim: usize,
    value_dim: usize,
    kernel: usize,
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    gate: &'a [f32],
    decay: &'a [f32],
    beta: &'a [f32],
    conv_weight: &'a [f32],
    dt_bias: &'a [f32],
    a_log: &'a [f32],
    norm_weight: &'a [f32],
    conv_state: &'a mut [f32],
    ssm_state: &'a mut [f32],
    lower_bound: Option<f32>,
    rms_eps: f32,
    l2norm_eps: f32,
}

fn naive_gdp(case: &mut GdpCase<'_>) -> Vec<f32> {
    let heads = case.heads;
    let nh = case.householder;
    let key_dim = case.key_dim;
    let value_dim = case.value_dim;
    let q_dim = heads * key_dim;
    let k_dim = heads * nh * key_dim;
    let v_dim = heads * nh * value_dim;
    let conv_dim = q_dim + k_dim + v_dim;
    let out_dim = heads * value_dim;
    let history = case.kernel - 1;
    let mut out = vec![0.0f32; case.tokens * out_dim];
    for token in 0..case.tokens {
        let mut raw = Vec::with_capacity(conv_dim);
        raw.extend_from_slice(&case.q[token * q_dim..(token + 1) * q_dim]);
        raw.extend_from_slice(&case.k[token * k_dim..(token + 1) * k_dim]);
        raw.extend_from_slice(&case.v[token * v_dim..(token + 1) * v_dim]);
        let mut conv = vec![0.0f32; conv_dim];
        for channel in 0..conv_dim {
            let mut acc = 0.0f64;
            for tap in 0..history {
                acc += case.conv_weight[channel * case.kernel + tap] as f64
                    * case.conv_state[channel * history + tap] as f64;
            }
            acc += case.conv_weight[channel * case.kernel + history] as f64 * raw[channel] as f64;
            conv[channel] = silu64(acc) as f32;
            if history > 0 {
                for index in 0..history - 1 {
                    case.conv_state[channel * history + index] =
                        case.conv_state[channel * history + index + 1];
                }
                case.conv_state[channel * history + history - 1] = raw[channel];
            }
        }
        let mut q_hat = vec![0.0f32; q_dim];
        for head in 0..heads {
            let base = head * key_dim;
            let sum_sq: f64 = conv[base..base + key_dim]
                .iter()
                .map(|&value| (value as f64) * (value as f64))
                .sum();
            let inv = 1.0 / (sum_sq + case.l2norm_eps as f64).sqrt();
            let scale = 1.0 / (key_dim as f64).sqrt();
            for d in 0..key_dim {
                q_hat[base + d] = (conv[base + d] as f64 * inv * scale) as f32;
            }
        }
        let k_conv = &conv[q_dim..q_dim + k_dim];
        let v_conv = &conv[q_dim + k_dim..];
        let mut k_hat = vec![0.0f32; k_dim];
        for group in 0..heads * nh {
            let base = group * key_dim;
            let sum_sq: f64 = k_conv[base..base + key_dim]
                .iter()
                .map(|&value| (value as f64) * (value as f64))
                .sum();
            let inv = 1.0 / (sum_sq + case.l2norm_eps as f64).sqrt();
            for d in 0..key_dim {
                k_hat[base + d] = (k_conv[base + d] as f64 * inv) as f32;
            }
        }
        let mut o_raw = vec![0.0f32; out_dim];
        for head in 0..heads {
            let decay_logit = case.decay[token * heads + head] + case.dt_bias[head];
            let mut log_decay = -(case.a_log[head] as f64).exp() * softplus64(decay_logit as f64);
            if let Some(lower) = case.lower_bound {
                log_decay = log_decay.max(lower as f64);
            }
            let factor = log_decay.exp();
            let state_base = head * value_dim * key_dim;
            for index in 0..value_dim * key_dim {
                case.ssm_state[state_base + index] =
                    (case.ssm_state[state_base + index] as f64 * factor) as f32;
            }
            for step in 0..nh {
                let beta = sigmoid64(case.beta[(token * heads + head) * nh + step] as f64);
                let k_base = (head * nh + step) * key_dim;
                for value_index in 0..value_dim {
                    let state_row = state_base + value_index * key_dim;
                    let mut mem = 0.0f64;
                    for key_index in 0..key_dim {
                        mem += case.ssm_state[state_row + key_index] as f64
                            * k_hat[k_base + key_index] as f64;
                    }
                    let v_value = v_conv[(head * nh + step) * value_dim + value_index];
                    let delta = (v_value as f64 - mem) * beta;
                    for key_index in 0..key_dim {
                        case.ssm_state[state_row + key_index] =
                            (case.ssm_state[state_row + key_index] as f64
                                + delta * k_hat[k_base + key_index] as f64)
                                as f32;
                    }
                }
            }
            for value_index in 0..value_dim {
                let state_row = state_base + value_index * key_dim;
                let mut value = 0.0f64;
                for key_index in 0..key_dim {
                    value += case.ssm_state[state_row + key_index] as f64
                        * q_hat[head * key_dim + key_index] as f64;
                }
                o_raw[head * value_dim + value_index] = value as f32;
            }
        }
        let mut gated = vec![0.0f32; out_dim];
        for index in 0..out_dim {
            gated[index] =
                (o_raw[index] as f64 * silu64(case.gate[token * out_dim + index] as f64)) as f32;
        }
        for head in 0..heads {
            let base = head * value_dim;
            let sum_sq: f64 = gated[base..base + value_dim]
                .iter()
                .map(|&value| (value as f64) * (value as f64))
                .sum();
            let rstd = 1.0 / (sum_sq / value_dim as f64 + case.rms_eps as f64).sqrt();
            for d in 0..value_dim {
                let index = base + d;
                out[token * out_dim + index] =
                    (gated[index] as f64 * rstd * case.norm_weight[index] as f64) as f32;
            }
        }
    }
    out
}

#[test]
fn gdp_matches_naive_recurrence_and_is_continuous_across_calls() {
    let tokens = 3usize;
    let heads = 1usize;
    let householder = 2usize;
    let key_dim = 2usize;
    let value_dim = 2usize;
    let kernel = 2usize;
    let q_dim = heads * key_dim;
    let k_dim = heads * householder * key_dim;
    let v_dim = heads * householder * value_dim;
    let out_dim = heads * value_dim;
    let conv_dim = q_dim + k_dim + v_dim;
    let history = kernel - 1;
    let q: Vec<f32> = (0..tokens * q_dim)
        .map(|index| (index as f32) * 0.25 - 0.5)
        .collect();
    let k: Vec<f32> = (0..tokens * k_dim)
        .map(|index| ((index * 3) % 11) as f32 * 0.125 - 0.6)
        .collect();
    let v: Vec<f32> = (0..tokens * v_dim)
        .map(|index| ((index * 5) % 13) as f32 * 0.125 - 0.75)
        .collect();
    let gate: Vec<f32> = (0..tokens * out_dim)
        .map(|index| (index as f32) * 0.375 - 1.0)
        .collect();
    let decay = vec![0.25f32, -0.75, 0.5];
    let beta: Vec<f32> = (0..tokens * heads * householder)
        .map(|index| (index as f32) * 0.3 - 0.4)
        .collect();
    let conv_weight: Vec<f32> = (0..conv_dim * kernel)
        .map(|index| ((index * 7) % 9) as f32 * 0.125 - 0.5)
        .collect();
    let dt_bias = [0.125f32];
    let a_log = [-0.5f32];
    let norm_weight = [1.0f32, 1.5];
    let rms_eps = 1e-5f32;
    let l2norm_eps = 1e-5f32;
    let lower_bound = -1.5f32;

    let mut naive_conv_state = vec![0.0f32; conv_dim * history];
    let mut naive_ssm_state = vec![0.0f32; heads * value_dim * key_dim];
    let expected = naive_gdp(&mut GdpCase {
        tokens,
        heads,
        householder,
        key_dim,
        value_dim,
        kernel,
        q: &q,
        k: &k,
        v: &v,
        gate: &gate,
        decay: &decay,
        beta: &beta,
        conv_weight: &conv_weight,
        dt_bias: &dt_bias,
        a_log: &a_log,
        norm_weight: &norm_weight,
        conv_state: &mut naive_conv_state,
        ssm_state: &mut naive_ssm_state,
        lower_bound: Some(lower_bound),
        rms_eps,
        l2norm_eps,
    });

    let mut env = TestEnv::new();
    let q_buf = env.upload_f32(&q, KESTREL_DTYPE_F32);
    let k_buf = env.upload_f32(&k, KESTREL_DTYPE_F32);
    let v_buf = env.upload_f32(&v, KESTREL_DTYPE_F32);
    let gate_buf = env.upload_f32(&gate, KESTREL_DTYPE_F32);
    let decay_buf = env.upload_f32(&decay, KESTREL_DTYPE_F32);
    let beta_buf = env.upload_f32(&beta, KESTREL_DTYPE_F32);
    let conv_weight_buf = env.upload_f32(&conv_weight, KESTREL_DTYPE_F32);
    let dt_bias_buf = env.upload_f32(&dt_bias, KESTREL_DTYPE_F32);
    let a_log_buf = env.upload_f32(&a_log, KESTREL_DTYPE_F32);
    let norm_buf = env.upload_f32(&norm_weight, KESTREL_DTYPE_F32);
    let out_buf = env.alloc_buffer((tokens * out_dim * 4) as u64);
    let conv_state_buf = env.alloc_buffer((conv_dim * history * 4) as u64);
    let ssm_state_buf = env.alloc_buffer((heads * value_dim * key_dim * 4) as u64);
    let slots_buf = env.upload_u32(&[0]);
    let lens_buf = env.upload_u32(&[tokens as u32]);
    let mut args = KestrelMistral5GdpArgs::new();
    args.q = env.view(q_buf, KESTREL_DTYPE_F32, &[tokens as u64, q_dim as u64]);
    args.k = env.view(k_buf, KESTREL_DTYPE_F32, &[tokens as u64, k_dim as u64]);
    args.v = env.view(v_buf, KESTREL_DTYPE_F32, &[tokens as u64, v_dim as u64]);
    args.gate = env.view(
        gate_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, out_dim as u64],
    );
    args.decay = env.view(decay_buf, KESTREL_DTYPE_F32, &[tokens as u64, heads as u64]);
    args.beta = env.view(
        beta_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, (heads * householder) as u64],
    );
    args.conv_weight = env.view(
        conv_weight_buf,
        KESTREL_DTYPE_F32,
        &[conv_dim as u64, kernel as u64],
    );
    args.dt_bias = env.view(dt_bias_buf, KESTREL_DTYPE_F32, &[heads as u64]);
    args.a_log = env.view(a_log_buf, KESTREL_DTYPE_F32, &[heads as u64]);
    args.norm_weight = env.view(norm_buf, KESTREL_DTYPE_F32, &[out_dim as u64]);
    args.out = env.view(out_buf, KESTREL_DTYPE_F32, &[tokens as u64, out_dim as u64]);
    args.conv_state = env.view(
        conv_state_buf,
        KESTREL_DTYPE_F32,
        &[1, conv_dim as u64, history as u64],
    );
    args.ssm_state = env.view(
        ssm_state_buf,
        KESTREL_DTYPE_F32,
        &[1, heads as u64, value_dim as u64, key_dim as u64],
    );
    args.seq_slots = env.view(slots_buf, KESTREL_DTYPE_UINT32, &[1]);
    args.query_lens = env.view(lens_buf, KESTREL_DTYPE_UINT32, &[1]);
    args.decay_lower_bound = lower_bound;
    args.rms_eps = rms_eps;
    args.l2norm_eps = l2norm_eps;
    args.num_k_heads = heads as u32;
    args.num_v_heads = heads as u32;
    args.num_householder = householder as u32;
    args.key_head_dim = key_dim as u32;
    args.value_head_dim = value_dim as u32;
    args.conv_kernel = kernel as u32;
    args.flags = KESTREL_MISTRAL5_GDP_FLAG_DECAY_LOWER_BOUND;
    let gdp = env.mistral5_ops().gdp.expect("gdp");
    assert_eq!(unsafe { gdp(env.ctx, env.stream, &args) }, KESTREL_OK);
    assert_close(
        &env.read_f32(out_buf, tokens * out_dim, KESTREL_DTYPE_F32),
        &expected,
        1e-4,
        "gdp out",
    );
    assert_close(
        &env.read_f32(conv_state_buf, conv_dim * history, KESTREL_DTYPE_F32),
        &naive_conv_state,
        1e-6,
        "gdp conv state",
    );
    assert_close(
        &env.read_f32(
            ssm_state_buf,
            heads * value_dim * key_dim,
            KESTREL_DTYPE_F32,
        ),
        &naive_ssm_state,
        1e-4,
        "gdp ssm state",
    );

    // Continuation call: one token using the mutated state must match a
    // single run over all four tokens from fresh state.
    let q4: Vec<f32> = (0..4 * q_dim)
        .map(|index| (index as f32) * 0.25 - 0.5)
        .collect();
    // Build a four-token input by appending a fifth-style token to the original
    // three; reuse the same generator offsets for token 3.
    let mut q_ext = q.clone();
    let mut k_ext = k.clone();
    let mut v_ext = v.clone();
    let mut gate_ext = gate.clone();
    let mut beta_ext = beta.clone();
    let mut decay_ext = decay.clone();
    q_ext.extend_from_slice(&q4[3 * q_dim..4 * q_dim]);
    for index in 3 * k_dim..4 * k_dim {
        k_ext.push(((index * 3) % 11) as f32 * 0.125 - 0.6);
    }
    for index in 3 * v_dim..4 * v_dim {
        v_ext.push(((index * 5) % 13) as f32 * 0.125 - 0.75);
    }
    for index in 3 * out_dim..4 * out_dim {
        gate_ext.push((index as f32) * 0.375 - 1.0);
    }
    for index in 3 * heads * householder..4 * heads * householder {
        beta_ext.push((index as f32) * 0.3 - 0.4);
    }
    decay_ext.push(0.125);
    let mut conv_ext = vec![0.0f32; conv_dim * history];
    let mut ssm_ext = vec![0.0f32; heads * value_dim * key_dim];
    let expected_ext = naive_gdp(&mut GdpCase {
        tokens: 4,
        heads,
        householder,
        key_dim,
        value_dim,
        kernel,
        q: &q_ext,
        k: &k_ext,
        v: &v_ext,
        gate: &gate_ext,
        decay: &decay_ext,
        beta: &beta_ext,
        conv_weight: &conv_weight,
        dt_bias: &dt_bias,
        a_log: &a_log,
        norm_weight: &norm_weight,
        conv_state: &mut conv_ext,
        ssm_state: &mut ssm_ext,
        lower_bound: Some(lower_bound),
        rms_eps,
        l2norm_eps,
    });
    let tail_q = env.upload_f32(&q_ext[3 * q_dim..], KESTREL_DTYPE_F32);
    let tail_k = env.upload_f32(&k_ext[3 * k_dim..], KESTREL_DTYPE_F32);
    let tail_v = env.upload_f32(&v_ext[3 * v_dim..], KESTREL_DTYPE_F32);
    let tail_gate = env.upload_f32(&gate_ext[3 * out_dim..], KESTREL_DTYPE_F32);
    let tail_decay = env.upload_f32(&decay_ext[3..], KESTREL_DTYPE_F32);
    let tail_beta = env.upload_f32(&beta_ext[3 * heads * householder..], KESTREL_DTYPE_F32);
    let tail_out = env.alloc_buffer((out_dim * 4) as u64);
    let mut tail = args;
    tail.q = env.view(tail_q, KESTREL_DTYPE_F32, &[1, q_dim as u64]);
    tail.k = env.view(tail_k, KESTREL_DTYPE_F32, &[1, k_dim as u64]);
    tail.v = env.view(tail_v, KESTREL_DTYPE_F32, &[1, v_dim as u64]);
    tail.gate = env.view(tail_gate, KESTREL_DTYPE_F32, &[1, out_dim as u64]);
    tail.decay = env.view(tail_decay, KESTREL_DTYPE_F32, &[1, heads as u64]);
    tail.beta = env.view(
        tail_beta,
        KESTREL_DTYPE_F32,
        &[1, (heads * householder) as u64],
    );
    tail.out = env.view(tail_out, KESTREL_DTYPE_F32, &[1, out_dim as u64]);
    let tail_slots = env.upload_u32(&[0]);
    let tail_lens = env.upload_u32(&[1]);
    tail.seq_slots = env.view(tail_slots, KESTREL_DTYPE_UINT32, &[1]);
    tail.query_lens = env.view(tail_lens, KESTREL_DTYPE_UINT32, &[1]);
    assert_eq!(unsafe { gdp(env.ctx, env.stream, &tail) }, KESTREL_OK);
    assert_close(
        &env.read_f32(tail_out, out_dim, KESTREL_DTYPE_F32),
        &expected_ext[3 * out_dim..],
        2e-4,
        "gdp continuation out",
    );
}

#[test]
fn mistral5_extension_validation_paths() {
    let env = TestEnv::new();
    let ops = env.mistral5_ops();
    assert!(ops.gdp.is_some());
    let mut args = KestrelMistral5WideReadArgs::new();
    args.struct_size -= 1;
    let wide_read = ops.wide_read.expect("wide_read");
    assert_eq!(
        unsafe { wide_read(env.ctx, env.stream, &args) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut complete = KestrelMistral5ClampedRelu2Args::new();
    complete.flags = 1;
    let relu = ops.clamped_relu2.expect("clamped_relu2");
    assert_eq!(
        unsafe { relu(env.ctx, env.stream, &complete) },
        KESTREL_ERR_INVALID_ARG
    );
}
