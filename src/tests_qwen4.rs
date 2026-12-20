use kestrel_backend_abi::*;
use kestrel_model_qwen4_ext::{KestrelHyperConnectionPostArgs, KestrelHyperConnectionPreArgs};

use crate::test_util::TestEnv;

fn sigmoid64(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

fn silu64(value: f64) -> f64 {
    value * sigmoid64(value)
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

#[test]
fn sigmoid_mul_analytic_alias_and_dtypes() {
    let value = [0.5f32, -1.0, 1.5, -0.25];
    let gate = [0.75f32, -0.25, 1.0, -1.5];
    let expected: Vec<f32> = value
        .iter()
        .zip(gate.iter())
        .map(|(&value, &gate)| value * sigmoid64(gate as f64) as f32)
        .collect();
    let shape = [2u64, 2];
    for (dtype, tolerance) in [
        (KESTREL_DTYPE_F32, 1e-5f32),
        (KESTREL_DTYPE_F16, 2e-2f32),
        (KESTREL_DTYPE_BF16, 5e-2f32),
    ] {
        let mut env = TestEnv::new();
        let value_buffer = env.upload_f32(&value, dtype);
        let gate_buffer = env.upload_f32(&gate, dtype);
        let out_buffer = env.alloc_buffer(16);
        let mut args = KestrelSigmoidMulArgs::new();
        args.value = env.view(value_buffer, dtype, &shape);
        args.gate = env.view(gate_buffer, dtype, &shape);
        args.out = env.view(out_buffer, dtype, &shape);
        let op = env.api.sigmoid_mul.expect("sigmoid_mul");
        assert_eq!(unsafe { op(env.ctx, env.stream, &args) }, KESTREL_OK);
        let actual = env.read_f32(out_buffer, 4, dtype);
        assert_close(&actual, &expected, tolerance, "sigmoid_mul");

        let alias_buffer = env.upload_f32(&value, dtype);
        let mut alias = args;
        alias.value = env.view(alias_buffer, dtype, &shape);
        alias.out = env.view(alias_buffer, dtype, &shape);
        assert_eq!(unsafe { op(env.ctx, env.stream, &alias) }, KESTREL_OK);
        let actual = env.read_f32(alias_buffer, 4, dtype);
        assert_close(&actual, &expected, tolerance, "sigmoid_mul alias");
    }
}

struct HyperPreCase<'a> {
    input: &'a [f32],
    norm_weight: &'a [f32],
    down: &'a [f32],
    up: &'a [f32],
    inject: &'a [f32],
    tokens: usize,
    hc: usize,
    hidden: usize,
    lowrank: usize,
    eps: f32,
}

fn hyper_pre_expected(case: &HyperPreCase<'_>) -> (Vec<f32>, Vec<f32>) {
    let input = case.input;
    let norm_weight = case.norm_weight;
    let down = case.down;
    let up = case.up;
    let inject = case.inject;
    let tokens = case.tokens;
    let hc = case.hc;
    let hidden = case.hidden;
    let lowrank = case.lowrank;
    let eps = case.eps;
    let channel = hc * hidden;
    let mut hn = vec![0.0f64; tokens * channel];
    for token in 0..tokens {
        for stream in 0..hc {
            let base = token * channel + stream * hidden;
            let sum_sq: f64 = input[base..base + hidden]
                .iter()
                .map(|&value| (value as f64) * (value as f64))
                .sum();
            let scale = 1.0 / (sum_sq / hidden as f64 + eps as f64).sqrt();
            for dim in 0..hidden {
                hn[base + dim] = input[base + dim] as f64 * scale * norm_weight[base + dim] as f64;
            }
        }
    }
    let mut low = vec![0.0f64; tokens * lowrank];
    for token in 0..tokens {
        for rank in 0..lowrank {
            let mut sum = 0.0f64;
            for index in 0..channel {
                sum += hn[token * channel + index] * down[rank * channel + index] as f64;
            }
            low[token * lowrank + rank] = silu64(sum / hc as f64);
        }
    }
    let mut up_values = vec![0.0f64; tokens * channel];
    for token in 0..tokens {
        for index in 0..channel {
            let mut sum = 0.0f64;
            for rank in 0..lowrank {
                sum += low[token * lowrank + rank] * up[index * lowrank + rank] as f64;
            }
            up_values[token * channel + index] = sigmoid64(sum);
        }
    }
    let mut mixed = vec![0.0f32; tokens * hidden];
    for token in 0..tokens {
        for dim in 0..hidden {
            let mut sum = 0.0f64;
            for stream in 0..hc {
                let index = token * channel + stream * hidden + dim;
                sum += up_values[index] * hn[index];
            }
            mixed[token * hidden + dim] = (sum / hc as f64) as f32;
        }
    }
    let mut inject_out = vec![0.0f32; tokens * hc];
    for token in 0..tokens {
        for stream in 0..hc {
            let mut sum = 0.0f64;
            for index in 0..channel {
                sum += hn[token * channel + index] * inject[stream * channel + index] as f64;
            }
            inject_out[token * hc + stream] = (2.0 * sigmoid64(sum / hc as f64)) as f32;
        }
    }
    (mixed, inject_out)
}

#[test]
fn hyper_pre_post_analytic_and_in_place_alias() {
    let mut env = TestEnv::new();
    let tokens = 1usize;
    let hc = 2usize;
    let hidden = 2usize;
    let lowrank = 1usize;
    let channel = hc * hidden;
    let input = [1.0f32, 2.0, -1.0, 0.5];
    let norm_weight = [1.0f32, 0.5, 1.5, 2.0];
    let down = [0.5f32, -1.0, 0.25, 2.0];
    let up = [1.0f32, -0.5, -1.0, 0.75];
    let inject = [0.5f32, 0.25, -1.0, 1.5, -0.5, 1.0, 0.75, -0.25];
    let down_weight =
        env.prepare_weight(&down, [lowrank as u64, channel as u64], KESTREL_DTYPE_F32);
    let up_weight = env.prepare_weight(&up, [channel as u64, lowrank as u64], KESTREL_DTYPE_F32);
    let inject_weight = env.prepare_weight(&inject, [hc as u64, channel as u64], KESTREL_DTYPE_F32);
    let input_buf = env.upload_f32(&input, KESTREL_DTYPE_F32);
    let norm_buf = env.upload_f32(&norm_weight, KESTREL_DTYPE_F32);
    let mixed_buf = env.alloc_buffer(8);
    let inject_buf = env.alloc_buffer(8);
    let mut args = KestrelHyperConnectionPreArgs::new();
    args.input = env.view(
        input_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, channel as u64],
    );
    args.norm_weight = env.view(norm_buf, KESTREL_DTYPE_F32, &[channel as u64]);
    args.down_weight = down_weight;
    args.up_weight = up_weight;
    args.inject_weight = inject_weight;
    args.mixed_out = env.view(
        mixed_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, hidden as u64],
    );
    args.inject_out = env.view(inject_buf, KESTREL_DTYPE_F32, &[tokens as u64, hc as u64]);
    args.eps = 1e-5;
    args.hc_count = hc as u32;
    args.hidden_size = hidden as u32;
    args.lowrank = lowrank as u32;
    let pre = env
        .qwen4_ops()
        .hyper_connection_pre
        .expect("hyper_connection_pre");
    assert_eq!(unsafe { pre(env.ctx, env.stream, &args) }, KESTREL_OK);
    let (expected_mixed, expected_inject) = hyper_pre_expected(&HyperPreCase {
        input: &input,
        norm_weight: &norm_weight,
        down: &down,
        up: &up,
        inject: &inject,
        tokens,
        hc,
        hidden,
        lowrank,
        eps: 1e-5,
    });
    assert_close(
        &env.read_f32(mixed_buf, tokens * hidden, KESTREL_DTYPE_F32),
        &expected_mixed,
        1e-5,
        "hyper_pre mixed",
    );
    assert_close(
        &env.read_f32(inject_buf, tokens * hc, KESTREL_DTYPE_F32),
        &expected_inject,
        1e-5,
        "hyper_pre inject",
    );

    let mixed_only_buf = env.alloc_buffer(8);
    let mut absent = args;
    absent.inject_weight = core::ptr::null_mut();
    absent.inject_out = empty_tensor_view();
    absent.mixed_out = env.view(
        mixed_only_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, hidden as u64],
    );
    assert_eq!(unsafe { pre(env.ctx, env.stream, &absent) }, KESTREL_OK);
    assert_close(
        &env.read_f32(mixed_only_buf, tokens * hidden, KESTREL_DTYPE_F32),
        &expected_mixed,
        1e-5,
        "hyper_pre without inject",
    );

    let residual = [1.0f32, -2.0, 0.5, 3.0];
    let block = [2.0f32, -1.0];
    let inject_w = [0.5f32, 2.0];
    let expected_post = [1.0 + 2.0 * 0.5, -2.0 - 0.5, 0.5 + 2.0 * 2.0, 3.0 - 2.0];
    let residual_buf = env.upload_f32(&residual, KESTREL_DTYPE_F32);
    let block_buf = env.upload_f32(&block, KESTREL_DTYPE_F32);
    let inject_w_buf = env.upload_f32(&inject_w, KESTREL_DTYPE_F32);
    let out_buf = env.alloc_buffer(16);
    let mut post = KestrelHyperConnectionPostArgs::new();
    post.residual = env.view(residual_buf, KESTREL_DTYPE_F32, &[1, 4]);
    post.block_out = env.view(block_buf, KESTREL_DTYPE_F32, &[1, 2]);
    post.inject_w = env.view(inject_w_buf, KESTREL_DTYPE_F32, &[1, 2]);
    post.out = env.view(out_buf, KESTREL_DTYPE_F32, &[1, 4]);
    post.hc_count = 2;
    post.hidden_size = 2;
    let post_op = env
        .qwen4_ops()
        .hyper_connection_post
        .expect("hyper_connection_post");
    assert_eq!(unsafe { post_op(env.ctx, env.stream, &post) }, KESTREL_OK);
    assert_close(
        &env.read_f32(out_buf, 4, KESTREL_DTYPE_F32),
        &expected_post,
        1e-6,
        "hyper_post",
    );

    let alias_buf = env.upload_f32(&residual, KESTREL_DTYPE_F32);
    let mut alias = post;
    alias.residual = env.view(alias_buf, KESTREL_DTYPE_F32, &[1, 4]);
    alias.out = env.view(alias_buf, KESTREL_DTYPE_F32, &[1, 4]);
    assert_eq!(unsafe { post_op(env.ctx, env.stream, &alias) }, KESTREL_OK);
    assert_close(
        &env.read_f32(alias_buf, 4, KESTREL_DTYPE_F32),
        &expected_post,
        1e-6,
        "hyper_post alias",
    );
}

#[test]
fn moe_forward_tiny_router_shared_and_norm_flag() {
    let run = |norm_topk: bool| -> f32 {
        let mut env = TestEnv::new();
        let hidden = [1.0f32];
        let router = [1.0f32, -1.0];
        let expert0_gate_up = [0.5f32, 1.5];
        let expert0_down = [2.0f32];
        let expert1_gate_up = [0.25f32, 0.75];
        let expert1_down = [3.0f32];
        let shared_gate_up = [-0.5f32, 0.5];
        let shared_down = [1.5f32];
        let shared_gate_weight = [0.25f32];
        let router_w = env.prepare_weight(&router, [2, 1], KESTREL_DTYPE_F32);
        let g0 = env.prepare_weight(&expert0_gate_up, [2, 1], KESTREL_DTYPE_F32);
        let g1 = env.prepare_weight(&expert1_gate_up, [2, 1], KESTREL_DTYPE_F32);
        let d0 = env.prepare_weight(&expert0_down, [1, 1], KESTREL_DTYPE_F32);
        let d1 = env.prepare_weight(&expert1_down, [1, 1], KESTREL_DTYPE_F32);
        let sg = env.prepare_weight(&shared_gate_up, [2, 1], KESTREL_DTYPE_F32);
        let sd = env.prepare_weight(&shared_down, [1, 1], KESTREL_DTYPE_F32);
        let sw = env.prepare_weight(&shared_gate_weight, [1, 1], KESTREL_DTYPE_F32);
        let hidden_buf = env.upload_f32(&hidden, KESTREL_DTYPE_F32);
        let out_buf = env.alloc_buffer(4);
        let gate_ptrs = [g0, g1];
        let down_ptrs = [d0, d1];
        let mut args = KestrelMoeForwardArgs::new();
        args.hidden = env.view(hidden_buf, KESTREL_DTYPE_F32, &[1, 1]);
        args.out = env.view(out_buf, KESTREL_DTYPE_F32, &[1, 1]);
        args.router_weight = router_w;
        args.expert_gate_up = gate_ptrs.as_ptr();
        args.expert_down = down_ptrs.as_ptr();
        args.shared_gate_up = sg;
        args.shared_down = sd;
        args.shared_gate_weight = sw;
        args.num_experts = 2;
        args.top_k = 1;
        args.moe_intermediate_size = 1;
        args.shared_intermediate_size = 1;
        args.hidden_size = 1;
        args.flags = if norm_topk {
            KESTREL_MOE_FLAG_NORM_TOPK_PROB
        } else {
            0
        };
        let moe = env.api.moe_forward.expect("moe_forward");
        assert_eq!(unsafe { moe(env.ctx, env.stream, &args) }, KESTREL_OK);
        let actual = env.read_f32(out_buf, 1, KESTREL_DTYPE_F32);

        let logits = [1.0f64, -1.0];
        let max_logit = logits[0].max(logits[1]);
        let exps = [(logits[0] - max_logit).exp(), (logits[1] - max_logit).exp()];
        let sum = exps[0] + exps[1];
        let prob = if norm_topk { 1.0 } else { exps[0] / sum };
        let gate = silu64(0.5);
        let routed = prob * gate * 1.5 * 2.0;
        let shared_mid = silu64(-0.5) * 0.5;
        let shared = shared_mid * 1.5 * sigmoid64(0.25);
        let expected = [(routed + shared) as f32];
        assert_close(&actual, &expected, 1e-5, "moe_forward");
        actual[0]
    };
    let unnormalized = run(false);
    let normalized = run(true);
    assert!(unnormalized.is_finite() && normalized.is_finite());
    assert!((unnormalized - normalized).abs() > 1e-4);
}

#[test]
fn moe_forward_tie_breaks_to_lower_expert_and_supports_absent_shared() {
    let mut env = TestEnv::new();
    let hidden = [1.0f32];
    let router = [0.0f32, 0.0];
    let expert0_gate_up = [1.0f32, 1.0];
    let expert0_down = [1.0f32];
    let expert1_gate_up = [1.0f32, 1.0];
    let expert1_down = [10.0f32];
    let router_w = env.prepare_weight(&router, [2, 1], KESTREL_DTYPE_F32);
    let g0 = env.prepare_weight(&expert0_gate_up, [2, 1], KESTREL_DTYPE_F32);
    let g1 = env.prepare_weight(&expert1_gate_up, [2, 1], KESTREL_DTYPE_F32);
    let d0 = env.prepare_weight(&expert0_down, [1, 1], KESTREL_DTYPE_F32);
    let d1 = env.prepare_weight(&expert1_down, [1, 1], KESTREL_DTYPE_F32);
    let hidden_buf = env.upload_f32(&hidden, KESTREL_DTYPE_F32);
    let out_buf = env.alloc_buffer(4);
    let gate_ptrs = [g0, g1];
    let down_ptrs = [d0, d1];
    let mut args = KestrelMoeForwardArgs::new();
    args.hidden = env.view(hidden_buf, KESTREL_DTYPE_F32, &[1, 1]);
    args.out = env.view(out_buf, KESTREL_DTYPE_F32, &[1, 1]);
    args.router_weight = router_w;
    args.expert_gate_up = gate_ptrs.as_ptr();
    args.expert_down = down_ptrs.as_ptr();
    args.num_experts = 2;
    args.top_k = 1;
    args.moe_intermediate_size = 1;
    args.shared_intermediate_size = 0;
    args.hidden_size = 1;
    let moe = env.api.moe_forward.expect("moe_forward");
    assert_eq!(unsafe { moe(env.ctx, env.stream, &args) }, KESTREL_OK);
    let actual = env.read_f32(out_buf, 1, KESTREL_DTYPE_F32)[0];
    let expected = (0.5 * silu64(1.0)) as f32;
    assert!(
        (actual - expected).abs() <= 1e-5,
        "tie selected unexpected expert: actual {actual} expected {expected}"
    );
}
