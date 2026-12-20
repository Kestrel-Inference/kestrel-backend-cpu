// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::*;
use kestrel_model_mistral5_ext::*;

use super::tests_mistral5_dsa_moe::{
    assert_close, clamped_relu2_64, matvec, pattern, sigmoid64, topk_order,
};
use crate::test_util::TestEnv;

struct MoeGolden<'a> {
    ffn_input: &'a [f32],
    shortcut: &'a [f32],
    tokens: usize,
    hidden: usize,
    latent: usize,
    expert_hidden: usize,
    shared_hidden: usize,
    experts: usize,
    top_k: usize,
    routed_scale: f32,
    clamp_scale: f32,
    eps: f32,
    bias_on_logits: bool,
    gate: &'a [f32],
    bias: &'a [f32],
    routed_down: &'a [f32],
    routed_norm: &'a [f32],
    routed_up: &'a [f32],
    expert_w1: &'a [Vec<f32>],
    expert_w2: &'a [Vec<f32>],
    shared_w1: &'a [f32],
    shared_w2: &'a [f32],
}

fn golden_moe(case: &MoeGolden<'_>) -> Vec<f32> {
    let mut out = vec![0.0f32; case.tokens * case.hidden];
    for token in 0..case.tokens {
        let ffn_row = &case.ffn_input[token * case.hidden..(token + 1) * case.hidden];
        let shortcut = &case.shortcut[token * case.hidden..(token + 1) * case.hidden];
        let logits = matvec(case.gate, case.experts, case.hidden, shortcut);
        let scores: Vec<f32> = logits
            .iter()
            .map(|&value| sigmoid64(value as f64) as f32)
            .collect();
        let keys: Vec<f32> = (0..case.experts)
            .map(|expert| {
                if case.bias_on_logits {
                    logits[expert] + case.bias[expert]
                } else {
                    scores[expert] + case.bias[expert]
                }
            })
            .collect();
        let selected = topk_order(&keys, case.top_k);
        let score_sum: f64 = selected.iter().map(|&expert| scores[expert] as f64).sum();
        let latent = matvec(case.routed_down, case.latent, case.hidden, shortcut);
        let mut acc = vec![0.0f64; case.latent];
        for &expert in &selected {
            let weight = scores[expert] as f64 / score_sum * case.routed_scale as f64;
            let mid = matvec(
                &case.expert_w1[expert],
                case.expert_hidden,
                case.latent,
                &latent,
            );
            let activated: Vec<f32> = mid
                .iter()
                .map(|&value| clamped_relu2_64(value as f64, case.clamp_scale as f64) as f32)
                .collect();
            let expert_out = matvec(
                &case.expert_w2[expert],
                case.latent,
                case.expert_hidden,
                &activated,
            );
            for index in 0..case.latent {
                acc[index] += weight * expert_out[index] as f64;
            }
        }
        let sum_sq: f64 = acc.iter().map(|&value| value * value).sum();
        let rstd = 1.0 / (sum_sq / case.latent as f64 + case.eps as f64).sqrt();
        let normed: Vec<f32> = (0..case.latent)
            .map(|index| (acc[index] * rstd * case.routed_norm[index] as f64) as f32)
            .collect();
        let routed_out = matvec(case.routed_up, case.hidden, case.latent, &normed);
        let shared_mid = matvec(case.shared_w1, case.shared_hidden, case.hidden, ffn_row);
        let shared_act: Vec<f32> = shared_mid
            .iter()
            .map(|&value| clamped_relu2_64(value as f64, case.clamp_scale as f64) as f32)
            .collect();
        let shared_out = matvec(case.shared_w2, case.hidden, case.shared_hidden, &shared_act);
        for index in 0..case.hidden {
            out[token * case.hidden + index] =
                ((routed_out[index] as f64) + shared_out[index] as f64) as f32;
        }
    }
    out
}

#[test]
fn latent_moe_matches_naive_reference_for_score_and_logit_bias() {
    let tokens = 2usize;
    let hidden = 4usize;
    let latent = 3usize;
    let expert_hidden = 4usize;
    let shared_hidden = 3usize;
    let experts = 3usize;
    let top_k = 2usize;
    let routed_scale = 2.5f32;
    let clamp_scale = 16.0f32;
    let eps = 1e-5f32;
    let ffn_input = pattern(tokens * hidden, 41);
    let shortcut = pattern(tokens * hidden, 42);
    let gate = pattern(experts * hidden, 43);
    let bias = pattern(experts, 44);
    let routed_down = pattern(latent * hidden, 45);
    let routed_norm = pattern(latent, 46);
    let routed_up = pattern(hidden * latent, 47);
    let expert_w1: Vec<Vec<f32>> = (0..experts)
        .map(|expert| pattern(expert_hidden * latent, 50 + expert))
        .collect();
    let expert_w2: Vec<Vec<f32>> = (0..experts)
        .map(|expert| pattern(latent * expert_hidden, 60 + expert))
        .collect();
    let shared_w1 = pattern(shared_hidden * hidden, 70);
    let shared_w2 = pattern(hidden * shared_hidden, 71);

    for (bias_on_logits, flag) in [
        (false, 0u32),
        (true, KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS),
    ] {
        let mut env = TestEnv::new();
        let ffn_buf = env.upload_f32(&ffn_input, KESTREL_DTYPE_F32);
        let shortcut_buf = env.upload_f32(&shortcut, KESTREL_DTYPE_F32);
        let gate_w = env.prepare_weight(&gate, [experts as u64, hidden as u64], KESTREL_DTYPE_F32);
        let bias_buf = env.upload_f32(&bias, KESTREL_DTYPE_F32);
        let down_w = env.prepare_weight(
            &routed_down,
            [latent as u64, hidden as u64],
            KESTREL_DTYPE_F32,
        );
        let norm_buf = env.upload_f32(&routed_norm, KESTREL_DTYPE_F32);
        let up_w = env.prepare_weight(
            &routed_up,
            [hidden as u64, latent as u64],
            KESTREL_DTYPE_F32,
        );
        let mut w1_ptrs = Vec::new();
        let mut w2_ptrs = Vec::new();
        for expert in 0..experts {
            w1_ptrs.push(env.prepare_weight(
                &expert_w1[expert],
                [expert_hidden as u64, latent as u64],
                KESTREL_DTYPE_F32,
            ));
            w2_ptrs.push(env.prepare_weight(
                &expert_w2[expert],
                [latent as u64, expert_hidden as u64],
                KESTREL_DTYPE_F32,
            ));
        }
        let shared_w1_w = env.prepare_weight(
            &shared_w1,
            [shared_hidden as u64, hidden as u64],
            KESTREL_DTYPE_F32,
        );
        let shared_w2_w = env.prepare_weight(
            &shared_w2,
            [hidden as u64, shared_hidden as u64],
            KESTREL_DTYPE_F32,
        );
        let out_buf = env.alloc_buffer((tokens * hidden * 4) as u64);
        let mut args = KestrelMistral5LatentMoeArgs::new();
        args.ffn_input = env.view(ffn_buf, KESTREL_DTYPE_F32, &[tokens as u64, hidden as u64]);
        args.shortcut = env.view(
            shortcut_buf,
            KESTREL_DTYPE_F32,
            &[tokens as u64, hidden as u64],
        );
        args.gate_weight = gate_w;
        args.router_bias = env.view(bias_buf, KESTREL_DTYPE_F32, &[experts as u64]);
        args.routed_down_weight = down_w;
        args.routed_norm_weight = env.view(norm_buf, KESTREL_DTYPE_F32, &[latent as u64]);
        args.routed_up_weight = up_w;
        args.expert_w1 = w1_ptrs.as_ptr();
        args.expert_w2 = w2_ptrs.as_ptr();
        args.shared_w1 = shared_w1_w;
        args.shared_w2 = shared_w2_w;
        args.out = env.view(out_buf, KESTREL_DTYPE_F32, &[tokens as u64, hidden as u64]);
        args.routed_scale = routed_scale;
        args.clamp_scale = clamp_scale;
        args.eps = eps;
        args.num_experts = experts as u32;
        args.top_k = top_k as u32;
        args.hidden_size = hidden as u32;
        args.latent_size = latent as u32;
        args.expert_hidden_size = expert_hidden as u32;
        args.shared_hidden_size = shared_hidden as u32;
        args.flags = flag;
        let moe = env.mistral5_ops().latent_moe.expect("latent_moe");
        assert_eq!(unsafe { moe(env.ctx, env.stream, &args) }, KESTREL_OK);
        let expected = golden_moe(&MoeGolden {
            ffn_input: &ffn_input,
            shortcut: &shortcut,
            tokens,
            hidden,
            latent,
            expert_hidden,
            shared_hidden,
            experts,
            top_k,
            routed_scale,
            clamp_scale,
            eps,
            bias_on_logits,
            gate: &gate,
            bias: &bias,
            routed_down: &routed_down,
            routed_norm: &routed_norm,
            routed_up: &routed_up,
            expert_w1: &expert_w1,
            expert_w2: &expert_w2,
            shared_w1: &shared_w1,
            shared_w2: &shared_w2,
        });
        assert_close(
            &env.read_f32(out_buf, tokens * hidden, KESTREL_DTYPE_F32),
            &expected,
            2e-4,
            if bias_on_logits {
                "moe logit bias"
            } else {
                "moe score bias"
            },
        );
    }
}
