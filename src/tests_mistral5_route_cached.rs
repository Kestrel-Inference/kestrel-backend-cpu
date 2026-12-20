// SPDX-License-Identifier: Apache-2.0

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;
use kestrel_model_mistral5_ext::*;
use kestrel_weights::MxFormat;

use super::tests_mistral5_dsa_moe::{
    assert_close, clamped_relu2_64, matvec, pattern, sigmoid64, topk_order,
};
use crate::test_util::{
    QuantizedMatrix, TestEnv, create_expert_pool, destroy_expert_pool, upload_expert_pool_slot,
};

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn golden_route(
    shortcut: &[f32],
    tokens: usize,
    hidden: usize,
    experts: usize,
    top_k: usize,
    gate: &[f32],
    bias: Option<&[f32]>,
    bias_on_logits: bool,
    routed_scale: f32,
) -> (Vec<u32>, Vec<f32>) {
    let mut idx = vec![0u32; tokens * top_k];
    let mut weight = vec![0.0f32; tokens * top_k];
    for token in 0..tokens {
        let row = &shortcut[token * hidden..(token + 1) * hidden];
        let logits = matvec(gate, experts, hidden, row);
        let scores: Vec<f32> = logits
            .iter()
            .map(|&value| sigmoid64(value as f64) as f32)
            .collect();
        let keys: Vec<f32> = (0..experts)
            .map(|expert| match bias {
                Some(bias) => {
                    if bias_on_logits {
                        logits[expert] + bias[expert]
                    } else {
                        scores[expert] + bias[expert]
                    }
                }
                None => {
                    if bias_on_logits {
                        logits[expert]
                    } else {
                        scores[expert]
                    }
                }
            })
            .collect();
        let selected = topk_order(&keys, top_k);
        let sum: f64 = selected.iter().map(|&expert| scores[expert] as f64).sum();
        for (rank, &expert) in selected.iter().enumerate() {
            idx[token * top_k + rank] = expert as u32;
            weight[token * top_k + rank] = if sum > 0.0 {
                ((scores[expert] as f64 / sum) * routed_scale as f64) as f32
            } else {
                0.0
            };
        }
    }
    (idx, weight)
}

#[test]
fn latent_moe_route_matches_golden_for_bias_modes_and_dtypes() {
    let tokens = 2usize;
    let hidden = 4usize;
    let experts = 3usize;
    let top_k = 2usize;
    let routed_scale = 2.5f32;
    let shortcut = pattern(tokens * hidden, 81);
    let gate = pattern(experts * hidden, 82);
    let bias = pattern(experts, 83);
    for (dtype, bias_on_logits, use_bias) in [
        (KESTREL_DTYPE_F32, false, false),
        (KESTREL_DTYPE_F32, false, true),
        (KESTREL_DTYPE_F32, true, true),
        (KESTREL_DTYPE_F16, true, true),
        (KESTREL_DTYPE_BF16, false, true),
    ] {
        let mut env = TestEnv::new();
        let shortcut_buf = env.upload_f32(&shortcut, dtype);
        let gate_weight = env.prepare_weight(&gate, [experts as u64, hidden as u64], dtype);
        let bias_buf = use_bias.then(|| env.upload_f32(&bias, KESTREL_DTYPE_F32));
        let idx_buf = env.alloc_buffer((tokens * top_k * 4) as u64);
        let weight_buf = env.alloc_buffer((tokens * top_k * 4) as u64);
        let mut args = KestrelMistral5LatentMoeRouteArgs::new();
        args.shortcut = env.view(shortcut_buf, dtype, &[tokens as u64, hidden as u64]);
        args.gate_weight = gate_weight;
        args.router_bias = bias_buf.as_ref().map_or(empty_tensor_view(), |buf| {
            env.view(*buf, KESTREL_DTYPE_F32, &[experts as u64])
        });
        args.selected_idx = env.view(
            idx_buf,
            KESTREL_DTYPE_UINT32,
            &[tokens as u64, top_k as u64],
        );
        args.selected_weight = env.view(
            weight_buf,
            KESTREL_DTYPE_F32,
            &[tokens as u64, top_k as u64],
        );
        args.routed_scale = routed_scale;
        args.num_experts = experts as u32;
        args.top_k = top_k as u32;
        args.hidden_size = hidden as u32;
        args.flags = if bias_on_logits {
            KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS
        } else {
            0
        };
        let route = env
            .mistral5_ops()
            .latent_moe_route
            .expect("latent_moe_route");
        assert_eq!(unsafe { route(env.ctx, env.stream, &args) }, KESTREL_OK);
        let actual_idx = env.read_u32(idx_buf, tokens * top_k);
        let actual_weight = env.read_f32(weight_buf, tokens * top_k, KESTREL_DTYPE_F32);
        let shortcut_use = match dtype {
            KESTREL_DTYPE_F32 => shortcut.clone(),
            other => {
                let raw = kestrel_weights::encode_f32_values(&shortcut, other).expect("encode");
                kestrel_weights::decode_to_f32(&raw, other).expect("decode")
            }
        };
        let gate_use = match dtype {
            KESTREL_DTYPE_F32 => gate.clone(),
            other => {
                let raw = kestrel_weights::encode_f32_values(&gate, other).expect("encode");
                kestrel_weights::decode_to_f32(&raw, other).expect("decode")
            }
        };
        let (expected_idx, expected_weight) = golden_route(
            &shortcut_use,
            tokens,
            hidden,
            experts,
            top_k,
            &gate_use,
            bias_buf.as_ref().map(|_| bias.as_slice()),
            bias_on_logits,
            routed_scale,
        );
        assert_eq!(actual_idx, expected_idx, "route idx dtype {dtype}");
        assert_close(&actual_weight, &expected_weight, 2e-4, "route weight");

        // T == 0 succeeds after validation.
        args.shortcut = env.view(shortcut_buf, dtype, &[0, hidden as u64]);
        args.selected_idx = env.view(idx_buf, KESTREL_DTYPE_UINT32, &[0, top_k as u64]);
        args.selected_weight = env.view(weight_buf, KESTREL_DTYPE_F32, &[0, top_k as u64]);
        assert_eq!(unsafe { route(env.ctx, env.stream, &args) }, KESTREL_OK);
    }
}

#[test]
fn latent_moe_route_validation_paths() {
    let mut env = TestEnv::new();
    let route = env.mistral5_ops().latent_moe_route.expect("route");
    assert_eq!(
        unsafe { route(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let args = KestrelMistral5LatentMoeRouteArgs::new();
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &args) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut short = KestrelMistral5LatentMoeRouteArgs::new();
    short.struct_size = size_of::<KestrelMistral5LatentMoeRouteArgs>() as u32 - 4;
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &short) },
        KESTREL_ERR_INVALID_ARG
    );
    let shortcut = env.upload_f32(&[0.0f32; 8], KESTREL_DTYPE_F32);
    let gate = env.prepare_weight(&[0.0f32; 12], [3, 4], KESTREL_DTYPE_F32);
    let idx = env.alloc_buffer(16);
    let weight = env.alloc_buffer(16);
    let mut valid = KestrelMistral5LatentMoeRouteArgs::new();
    valid.shortcut = env.view(shortcut, KESTREL_DTYPE_F32, &[2, 4]);
    valid.gate_weight = gate;
    valid.selected_idx = env.view(idx, KESTREL_DTYPE_UINT32, &[2, 2]);
    valid.selected_weight = env.view(weight, KESTREL_DTYPE_F32, &[2, 2]);
    valid.routed_scale = 1.0;
    valid.num_experts = 3;
    valid.top_k = 2;
    valid.hidden_size = 4;
    assert_eq!(unsafe { route(env.ctx, env.stream, &valid) }, KESTREL_OK);
    let mut bad = valid;
    bad.flags = 2;
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    bad.flags = 0;
    bad.top_k = 4;
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    bad.top_k = 2;
    bad.selected_idx = env.view(shortcut, KESTREL_DTYPE_UINT32, &[2, 2]);
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    bad.selected_idx = valid.selected_idx;
    bad.gate_weight = ptr::null_mut();
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
}

struct CachedCase {
    hidden: usize,
    latent: usize,
    expert_hidden: usize,
    shared_hidden: usize,
    experts: usize,
    top_k: usize,
    tokens: usize,
    clamp_scale: f32,
    eps: f32,
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn golden_cached(
    case: &CachedCase,
    ffn: &[f32],
    shortcut: &[f32],
    routed_down: &[f32],
    routed_norm: &[f32],
    routed_up: &[f32],
    shared_w1: &[f32],
    shared_w2: &[f32],
    selected_idx: &[u32],
    selected_weight: &[f32],
    slots_w1: &[Vec<f32>],
    slots_w2: &[Vec<f32>],
    expert_slots: &[u32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; case.tokens * case.hidden];
    for token in 0..case.tokens {
        let shortcut_row = &shortcut[token * case.hidden..(token + 1) * case.hidden];
        let ffn_row = &ffn[token * case.hidden..(token + 1) * case.hidden];
        let latent = matvec(routed_down, case.latent, case.hidden, shortcut_row);
        let mut acc = vec![0.0f64; case.latent];
        for rank in 0..case.top_k {
            let index = token * case.top_k + rank;
            let expert = selected_idx[index] as usize;
            if expert >= case.experts {
                continue;
            }
            let slot = expert_slots[expert];
            if slot == u32::MAX || slot as usize >= slots_w1.len() {
                continue;
            }
            let weight = selected_weight[index];
            let mid = matvec(
                &slots_w1[slot as usize],
                case.expert_hidden,
                case.latent,
                &latent,
            );
            let activated: Vec<f32> = mid
                .iter()
                .map(|&value| clamped_relu2_64(value as f64, case.clamp_scale as f64) as f32)
                .collect();
            let expert_out = matvec(
                &slots_w2[slot as usize],
                case.latent,
                case.expert_hidden,
                &activated,
            );
            for l in 0..case.latent {
                acc[l] += weight as f64 * expert_out[l] as f64;
            }
        }
        let sum_sq: f64 = acc.iter().map(|&value| value * value).sum();
        let rstd = 1.0 / (sum_sq / case.latent as f64 + case.eps as f64).sqrt();
        let normed: Vec<f32> = (0..case.latent)
            .map(|l| (acc[l] * rstd * routed_norm[l] as f64) as f32)
            .collect();
        let routed_out = matvec(routed_up, case.hidden, case.latent, &normed);
        let shared_mid = matvec(shared_w1, case.shared_hidden, case.hidden, ffn_row);
        let shared_act: Vec<f32> = shared_mid
            .iter()
            .map(|&value| clamped_relu2_64(value as f64, case.clamp_scale as f64) as f32)
            .collect();
        let shared_out = matvec(shared_w2, case.hidden, case.shared_hidden, &shared_act);
        for d in 0..case.hidden {
            out[token * case.hidden + d] = ((routed_out[d] as f64) + (shared_out[d] as f64)) as f32;
        }
    }
    out
}

fn native_mxfp4_host_matrix(_rows: u32, _cols: u32, values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let blocks = MxFormat::MxFp4E2M1.encode(values).expect("encode mxfp4");
    let decoded = MxFormat::MxFp4E2M1.decode(&blocks).expect("decode mxfp4");
    (blocks, decoded)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn upload_mxfp4(
    env: &TestEnv,
    pool: *mut KestrelExpertPool,
    slot: u32,
    gate_up_values: &[f32],
    down_values: &[f32],
    gate_up_rows: u32,
    gate_up_cols: u32,
    down_rows: u32,
    down_cols: u32,
) -> (Vec<f32>, Vec<f32>, KestrelStatus) {
    let (gate_blocks, gate_decoded) =
        native_mxfp4_host_matrix(gate_up_rows, gate_up_cols, gate_up_values);
    let (down_blocks, down_decoded) = native_mxfp4_host_matrix(down_rows, down_cols, down_values);
    let gate = KestrelHostQuantMatrix {
        struct_size: size_of::<KestrelHostQuantMatrix>() as u32,
        quant_kind: KESTREL_QUANT_MXFP4,
        rows: gate_up_rows,
        cols: gate_up_cols,
        group_size: 32,
        reserved0: 0,
        cache_key: 0,
        data: gate_blocks.as_ptr().cast(),
        scales: ptr::null(),
        data_bytes: gate_blocks.len() as u64,
        scales_bytes: 0,
    };
    let down = KestrelHostQuantMatrix {
        struct_size: size_of::<KestrelHostQuantMatrix>() as u32,
        quant_kind: KESTREL_QUANT_MXFP4,
        rows: down_rows,
        cols: down_cols,
        group_size: 32,
        reserved0: 0,
        cache_key: 0,
        data: down_blocks.as_ptr().cast(),
        scales: ptr::null(),
        data_bytes: down_blocks.len() as u64,
        scales_bytes: 0,
    };
    let status = unsafe {
        (env.api.expert_pool_upload.expect("expert_pool_upload"))(
            env.ctx, env.stream, pool, slot, &gate, &down,
        )
    };
    (gate_decoded, down_decoded, status)
}

#[test]
fn latent_moe_cached_matches_golden_for_pool_kinds_and_missing_slots() {
    let case = CachedCase {
        hidden: 4,
        latent: 32,
        expert_hidden: 32,
        shared_hidden: 32,
        experts: 3,
        top_k: 2,
        tokens: 2,
        clamp_scale: 16.0,
        eps: 1e-5,
    };
    let ffn = pattern(case.tokens * case.hidden, 101);
    let shortcut = pattern(case.tokens * case.hidden, 102);
    let routed_down = pattern(case.latent * case.hidden, 103);
    let routed_norm = pattern(case.latent, 104);
    let routed_up = pattern(case.hidden * case.latent, 105);
    let shared_w1 = pattern(case.shared_hidden * case.hidden, 106);
    let shared_w2 = pattern(case.hidden * case.shared_hidden, 107);
    let gate = pattern(case.experts * case.hidden, 108);
    let bias = pattern(case.experts, 109);
    let expert_w1: Vec<Vec<f32>> = (0..case.experts)
        .map(|expert| pattern(case.expert_hidden * case.latent, 120 + expert))
        .collect();
    let expert_w2: Vec<Vec<f32>> = (0..case.experts)
        .map(|expert| pattern(case.latent * case.expert_hidden, 130 + expert))
        .collect();
    let gate_up_rows = case.expert_hidden * 2;
    let gate_up_per_expert: Vec<Vec<f32>> = expert_w1
        .iter()
        .map(|w1| {
            let mut values = Vec::with_capacity(gate_up_rows * case.latent);
            values.extend_from_slice(w1);
            values.extend_from_slice(w1);
            values
        })
        .collect();
    let routed_scale = 2.5f32;

    for kind in [
        KESTREL_QUANT_MXFP4,
        KESTREL_QUANT_BLOCK_SCALED,
        KESTREL_QUANT_PER_CHANNEL,
    ] {
        let group = match kind {
            KESTREL_QUANT_MXFP4 => 32,
            KESTREL_QUANT_BLOCK_SCALED => 32,
            _ => 0,
        };
        let mut env = TestEnv::new();
        let pool = create_expert_pool(
            &env,
            3,
            gate_up_rows as u32,
            case.latent as u32,
            case.latent as u32,
            case.expert_hidden as u32,
            kind,
            group,
        );
        let mut slot_w1 = Vec::new();
        let mut slot_w2 = Vec::new();
        for slot in 0..case.experts {
            let (w1_decoded, w2_decoded, status) = if kind == KESTREL_QUANT_MXFP4 {
                let (gate_dec, down_dec, status) = upload_mxfp4(
                    &env,
                    pool,
                    slot as u32,
                    &gate_up_per_expert[slot],
                    &expert_w2[slot],
                    gate_up_rows as u32,
                    case.latent as u32,
                    case.latent as u32,
                    case.expert_hidden as u32,
                );
                let w1 = gate_dec[..case.expert_hidden * case.latent].to_vec();
                (w1, down_dec, status)
            } else {
                let gate_up = QuantizedMatrix::from_values(
                    &gate_up_per_expert[slot],
                    gate_up_rows as u32,
                    case.latent as u32,
                    kind,
                );
                let down = QuantizedMatrix::from_values(
                    &expert_w2[slot],
                    case.latent as u32,
                    case.expert_hidden as u32,
                    kind,
                );
                let status = upload_expert_pool_slot(&env, pool, slot as u32, &gate_up, &down);
                let decoded_up = gate_up.dequantized();
                let decoded_down = down.dequantized();
                (
                    decoded_up[..case.expert_hidden * case.latent].to_vec(),
                    decoded_down,
                    status,
                )
            };
            assert_eq!(status, KESTREL_OK, "pool upload kind {kind}");
            slot_w1.push(w1_decoded);
            slot_w2.push(w2_decoded);
        }

        let ffn_buf = env.upload_f32(&ffn, KESTREL_DTYPE_F32);
        let shortcut_buf = env.upload_f32(&shortcut, KESTREL_DTYPE_F32);
        let norm_buf = env.upload_f32(&routed_norm, KESTREL_DTYPE_F32);
        let down_w = env.prepare_weight(
            &routed_down,
            [case.latent as u64, case.hidden as u64],
            KESTREL_DTYPE_F32,
        );
        let up_w = env.prepare_weight(
            &routed_up,
            [case.hidden as u64, case.latent as u64],
            KESTREL_DTYPE_F32,
        );
        let shared_w1_w = env.prepare_weight(
            &shared_w1,
            [case.shared_hidden as u64, case.hidden as u64],
            KESTREL_DTYPE_F32,
        );
        let shared_w2_w = env.prepare_weight(
            &shared_w2,
            [case.hidden as u64, case.shared_hidden as u64],
            KESTREL_DTYPE_F32,
        );
        let gate_w = env.prepare_weight(
            &gate,
            [case.experts as u64, case.hidden as u64],
            KESTREL_DTYPE_F32,
        );
        let bias_buf = env.upload_f32(&bias, KESTREL_DTYPE_F32);
        let idx_buf = env.alloc_buffer((case.tokens * case.top_k * 4) as u64);
        let weight_buf = env.alloc_buffer((case.tokens * case.top_k * 4) as u64);
        let mut route_args = KestrelMistral5LatentMoeRouteArgs::new();
        route_args.shortcut = env.view(
            shortcut_buf,
            KESTREL_DTYPE_F32,
            &[case.tokens as u64, case.hidden as u64],
        );
        route_args.gate_weight = gate_w;
        route_args.router_bias = env.view(bias_buf, KESTREL_DTYPE_F32, &[case.experts as u64]);
        route_args.selected_idx = env.view(
            idx_buf,
            KESTREL_DTYPE_UINT32,
            &[case.tokens as u64, case.top_k as u64],
        );
        route_args.selected_weight = env.view(
            weight_buf,
            KESTREL_DTYPE_F32,
            &[case.tokens as u64, case.top_k as u64],
        );
        route_args.routed_scale = routed_scale;
        route_args.num_experts = case.experts as u32;
        route_args.top_k = case.top_k as u32;
        route_args.hidden_size = case.hidden as u32;
        let route = env.mistral5_ops().latent_moe_route.expect("route");
        assert_eq!(
            unsafe { route(env.ctx, env.stream, &route_args) },
            KESTREL_OK
        );
        let selected_idx = env.read_u32(idx_buf, case.tokens * case.top_k);
        let selected_weight = env.read_f32(weight_buf, case.tokens * case.top_k, KESTREL_DTYPE_F32);

        for missing in [false, true] {
            let expert_slots = if missing {
                vec![0u32, 1u32, u32::MAX]
            } else {
                vec![0u32, 1u32, 2u32]
            };
            let slots_buf = env.upload_u32(&expert_slots);
            let out_buf = env.alloc_buffer((case.tokens * case.hidden * 4) as u64);
            let mut args = KestrelMistral5LatentMoeCachedArgs::new();
            args.ffn_input = env.view(
                ffn_buf,
                KESTREL_DTYPE_F32,
                &[case.tokens as u64, case.hidden as u64],
            );
            args.shortcut = env.view(
                shortcut_buf,
                KESTREL_DTYPE_F32,
                &[case.tokens as u64, case.hidden as u64],
            );
            args.routed_down_weight = down_w;
            args.routed_norm_weight = env.view(norm_buf, KESTREL_DTYPE_F32, &[case.latent as u64]);
            args.routed_up_weight = up_w;
            args.shared_w1 = shared_w1_w;
            args.shared_w2 = shared_w2_w;
            args.expert_pool = pool;
            args.expert_slots = env.view(slots_buf, KESTREL_DTYPE_UINT32, &[case.experts as u64]);
            args.selected_idx = env.view(
                idx_buf,
                KESTREL_DTYPE_UINT32,
                &[case.tokens as u64, case.top_k as u64],
            );
            args.selected_weight = env.view(
                weight_buf,
                KESTREL_DTYPE_F32,
                &[case.tokens as u64, case.top_k as u64],
            );
            args.out = env.view(
                out_buf,
                KESTREL_DTYPE_F32,
                &[case.tokens as u64, case.hidden as u64],
            );
            args.clamp_scale = case.clamp_scale;
            args.eps = case.eps;
            args.num_experts = case.experts as u32;
            args.top_k = case.top_k as u32;
            args.hidden_size = case.hidden as u32;
            args.latent_size = case.latent as u32;
            args.expert_hidden_size = case.expert_hidden as u32;
            args.shared_hidden_size = case.shared_hidden as u32;
            let cached = env.mistral5_ops().latent_moe_cached.expect("cached");
            assert_eq!(
                unsafe { cached(env.ctx, env.stream, &args) },
                KESTREL_OK,
                "kind {kind} missing {missing}"
            );
            let actual = env.read_f32(out_buf, case.tokens * case.hidden, KESTREL_DTYPE_F32);
            let expected = golden_cached(
                &case,
                &ffn,
                &shortcut,
                &routed_down,
                &routed_norm,
                &routed_up,
                &shared_w1,
                &shared_w2,
                &selected_idx,
                &selected_weight,
                &slot_w1,
                &slot_w2,
                &expert_slots,
            );
            assert_close(
                &actual,
                &expected,
                3e-4,
                &format!("cached kind {kind} missing {missing}"),
            );
        }
        assert_eq!(destroy_expert_pool(&env, pool), KESTREL_OK);
    }
}

#[test]
fn latent_moe_cached_validation_and_pool_mismatch() {
    let mut env = TestEnv::new();
    let cached = env.mistral5_ops().latent_moe_cached.expect("cached");
    assert_eq!(
        unsafe { cached(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let args = KestrelMistral5LatentMoeCachedArgs::new();
    assert_eq!(
        unsafe { cached(env.ctx, env.stream, &args) },
        KESTREL_ERR_INVALID_ARG
    );
    let pool = create_expert_pool(&env, 1, 64, 32, 32, 32, KESTREL_QUANT_MXFP4, 32);
    let mut bad = KestrelMistral5LatentMoeCachedArgs::new();
    bad.expert_pool = pool;
    assert_eq!(
        unsafe { cached(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    // Wrong pool layout: create a pool with different gate_up cols.
    let mismatched = create_expert_pool(&env, 1, 64, 64, 32, 32, KESTREL_QUANT_MXFP4, 32);
    let mut good = KestrelMistral5LatentMoeCachedArgs::new();
    good.struct_size = size_of::<KestrelMistral5LatentMoeCachedArgs>() as u32;
    good.clamp_scale = 16.0;
    good.eps = 1e-5;
    good.num_experts = 1;
    good.top_k = 1;
    good.hidden_size = 4;
    good.latent_size = 32;
    good.expert_hidden_size = 32;
    good.shared_hidden_size = 32;
    let ffn = env.upload_f32(&[0.0f32; 4], KESTREL_DTYPE_F32);
    let norm = env.upload_f32(&[1.0f32; 32], KESTREL_DTYPE_F32);
    let slots = env.upload_u32(&[0]);
    let idx = env.upload_u32(&[0]);
    let weights = env.upload_f32(&[1.0f32], KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(16);
    let down = env.prepare_weight(&[0.0f32; 32 * 4], [32, 4], KESTREL_DTYPE_F32);
    let up = env.prepare_weight(&[0.0f32; 4 * 32], [4, 32], KESTREL_DTYPE_F32);
    let shared_w1 = env.prepare_weight(&[0.0f32; 32 * 4], [32, 4], KESTREL_DTYPE_F32);
    let shared_w2 = env.prepare_weight(&[0.0f32; 4 * 32], [4, 32], KESTREL_DTYPE_F32);
    good.ffn_input = env.view(ffn, KESTREL_DTYPE_F32, &[1, 4]);
    good.shortcut = good.ffn_input;
    good.routed_down_weight = down;
    good.routed_norm_weight = env.view(norm, KESTREL_DTYPE_F32, &[32]);
    good.routed_up_weight = up;
    good.shared_w1 = shared_w1;
    good.shared_w2 = shared_w2;
    good.expert_slots = env.view(slots, KESTREL_DTYPE_UINT32, &[1]);
    good.selected_idx = env.view(idx, KESTREL_DTYPE_UINT32, &[1, 1]);
    good.selected_weight = env.view(weights, KESTREL_DTYPE_F32, &[1, 1]);
    good.out = env.view(out, KESTREL_DTYPE_F32, &[1, 4]);
    // Overlapping ffn/shortcut views must fail.
    assert_eq!(
        unsafe { cached(env.ctx, env.stream, &good) },
        KESTREL_ERR_INVALID_ARG
    );
    let other_ffn = env.upload_f32(&[0.0f32; 4], KESTREL_DTYPE_F32);
    good.shortcut = env.view(other_ffn, KESTREL_DTYPE_F32, &[1, 4]);
    good.expert_pool = mismatched;
    assert_eq!(
        unsafe { cached(env.ctx, env.stream, &good) },
        KESTREL_ERR_INVALID_ARG
    );
    good.expert_pool = ptr::null_mut();
    assert_eq!(
        unsafe { cached(env.ctx, env.stream, &good) },
        KESTREL_ERR_INVALID_ARG
    );
    good.expert_pool = pool;
    good.flags = 1;
    assert_eq!(
        unsafe { cached(env.ctx, env.stream, &good) },
        KESTREL_ERR_INVALID_ARG
    );
    good.flags = 0;
    good.clamp_scale = 0.0;
    assert_eq!(
        unsafe { cached(env.ctx, env.stream, &good) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(destroy_expert_pool(&env, pool), KESTREL_OK);
    assert_eq!(destroy_expert_pool(&env, mismatched), KESTREL_OK);
}
