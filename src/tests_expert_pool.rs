use core::cmp::Ordering;
use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;

use crate::test_util::{
    QuantizedMatrix, TestEnv, assert_close_values, create_expert_pool,
    create_secondary_context_stream, decode_f32, destroy_expert_pool,
    destroy_secondary_context_stream, encode_f32, quant_group_size, sample_values,
    upload_expert_pool_slot,
};

fn moe_route_args() -> KestrelMoeRouteArgs {
    KestrelMoeRouteArgs {
        struct_size: size_of::<KestrelMoeRouteArgs>() as u32,
        flags: 0,
        hidden: empty_tensor_view(),
        router_weight: ptr::null_mut(),
        selected_idx: empty_tensor_view(),
        selected_prob: empty_tensor_view(),
        num_experts: 0,
        top_k: 0,
        hidden_size: 0,
        reserved0: 0,
    }
}

fn softmax_probabilities(logits: &[f32]) -> Vec<f32> {
    let max_logit = logits
        .iter()
        .fold(f64::NEG_INFINITY, |acc, &value| acc.max(value as f64));
    let exps: Vec<f64> = logits
        .iter()
        .map(|&value| ((value as f64) - max_logit).exp())
        .collect();
    let sum: f64 = exps.iter().sum();
    exps.iter().map(|&value| (value / sum) as f32).collect()
}

fn reference_route(
    hidden_values: &[f32],
    tokens: usize,
    hidden_size: usize,
    router_values: &[f32],
    experts: usize,
    top_k: usize,
    norm_topk: bool,
) -> (Vec<u32>, Vec<f32>) {
    let mut indices = Vec::new();
    let mut probabilities_out = Vec::new();
    for token in 0..tokens {
        let row = &hidden_values[token * hidden_size..(token + 1) * hidden_size];
        let mut logits = vec![0.0f32; experts];
        for expert in 0..experts {
            let mut sum = 0.0f64;
            for index in 0..hidden_size {
                sum += (row[index] as f64) * (router_values[expert * hidden_size + index] as f64);
            }
            logits[expert] = sum as f32;
        }
        let probabilities = softmax_probabilities(&logits);
        let mut order: Vec<usize> = (0..experts).collect();
        order.sort_by(|&left, &right| {
            let ordering = match probabilities[right].partial_cmp(&probabilities[left]) {
                Some(ordering) => ordering,
                None => Ordering::Equal,
            };
            ordering.then_with(|| left.cmp(&right))
        });
        let mut selected: Vec<(u32, f32)> = order
            .iter()
            .take(top_k)
            .map(|&expert| (expert as u32, probabilities[expert]))
            .collect();
        if norm_topk {
            let sum: f64 = selected
                .iter()
                .map(|&(_, probability)| probability as f64)
                .sum();
            for (_, probability) in &mut selected {
                *probability = ((*probability as f64) / sum) as f32;
            }
        }
        for (expert, probability) in selected {
            indices.push(expert);
            probabilities_out.push(probability);
        }
    }
    (indices, probabilities_out)
}

#[test]
fn moe_route_matches_reference_across_dtypes_and_norm_flag() {
    let tokens = 3usize;
    let hidden = 4usize;
    let experts = 3usize;
    let top_k = 2usize;
    let hidden_values = sample_values(tokens as u32, hidden as u32, 11);
    let router_values = sample_values(experts as u32, hidden as u32, 12);
    for norm_topk in [false, true] {
        for dtype in [KESTREL_DTYPE_F32, KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16] {
            let mut env = TestEnv::new();
            let hidden_buffer = env.upload_f32(&hidden_values, dtype);
            let router = env.prepare_weight(
                &router_values,
                [experts as u64, hidden as u64],
                KESTREL_DTYPE_F32,
            );
            let idx_buffer = env.alloc_buffer((tokens * top_k * 4) as u64);
            let prob_buffer = env.alloc_buffer((tokens * top_k * 4) as u64);
            let mut args = moe_route_args();
            args.flags = if norm_topk {
                KESTREL_MOE_FLAG_NORM_TOPK_PROB
            } else {
                0
            };
            args.hidden = env.view(hidden_buffer, dtype, &[tokens as u64, hidden as u64]);
            args.router_weight = router;
            args.selected_idx = env.view(
                idx_buffer,
                KESTREL_DTYPE_UINT32,
                &[tokens as u64, top_k as u64],
            );
            args.selected_prob = env.view(
                prob_buffer,
                KESTREL_DTYPE_F32,
                &[tokens as u64, top_k as u64],
            );
            args.num_experts = experts as u32;
            args.top_k = top_k as u32;
            args.hidden_size = hidden as u32;
            let route = env.api.moe_route.expect("moe_route");
            assert_eq!(unsafe { route(env.ctx, env.stream, &args) }, KESTREL_OK);
            let actual_idx = env.read_u32(idx_buffer, tokens * top_k);
            let actual_prob = env.read_f32(prob_buffer, tokens * top_k, KESTREL_DTYPE_F32);
            let decoded_hidden = decode_f32(&encode_f32(&hidden_values, dtype), dtype);
            let (expected_idx, expected_prob) = reference_route(
                &decoded_hidden,
                tokens,
                hidden,
                &router_values,
                experts,
                top_k,
                norm_topk,
            );
            assert_eq!(actual_idx, expected_idx, "route indices dtype {dtype}");
            assert_close_values(
                &actual_prob,
                &expected_prob,
                1e-6,
                &format!("route probabilities dtype {dtype} norm {norm_topk}"),
            );
        }
    }
}

#[test]
fn moe_route_tie_breaks_to_lowest_expert_and_normalizes() {
    let hidden = 4usize;
    let experts = 3usize;
    let top_k = 2usize;
    let router_values = [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ];
    for (hidden_values, norm_topk) in [
        (vec![0.0f32; 4], false),
        (vec![0.0f32; 4], true),
        (vec![1.0f32, 0.0, 0.0, 0.0], false),
        (vec![1.0f32, 0.0, 0.0, 0.0], true),
    ] {
        let mut env = TestEnv::new();
        let hidden_buffer = env.upload_f32(&hidden_values, KESTREL_DTYPE_F32);
        let router = env.prepare_weight(
            &router_values,
            [experts as u64, hidden as u64],
            KESTREL_DTYPE_F32,
        );
        let idx_buffer = env.alloc_buffer(8);
        let prob_buffer = env.alloc_buffer(8);
        let mut args = moe_route_args();
        args.flags = if norm_topk {
            KESTREL_MOE_FLAG_NORM_TOPK_PROB
        } else {
            0
        };
        args.hidden = env.view(hidden_buffer, KESTREL_DTYPE_F32, &[1, hidden as u64]);
        args.router_weight = router;
        args.selected_idx = env.view(idx_buffer, KESTREL_DTYPE_UINT32, &[1, top_k as u64]);
        args.selected_prob = env.view(prob_buffer, KESTREL_DTYPE_F32, &[1, top_k as u64]);
        args.num_experts = experts as u32;
        args.top_k = top_k as u32;
        args.hidden_size = hidden as u32;
        let route = env.api.moe_route.expect("moe_route");
        assert_eq!(unsafe { route(env.ctx, env.stream, &args) }, KESTREL_OK);
        let (expected_idx, expected_prob) = reference_route(
            &hidden_values,
            1,
            hidden,
            &router_values,
            experts,
            top_k,
            norm_topk,
        );
        assert_eq!(env.read_u32(idx_buffer, top_k), expected_idx);
        assert_close_values(
            &env.read_f32(prob_buffer, top_k, KESTREL_DTYPE_F32),
            &expected_prob,
            1e-6,
            "route tie/norm",
        );
    }

    let mut env = TestEnv::new();
    let visible = env.upload_f32(&[0.0f32; 4], KESTREL_DTYPE_F32);
    let router = env.prepare_weight(
        &router_values,
        [experts as u64, hidden as u64],
        KESTREL_DTYPE_F32,
    );
    let idx_buffer = env.alloc_buffer(8);
    let prob_buffer = env.alloc_buffer(8);
    let mut args = moe_route_args();
    args.flags = KESTREL_MOE_FLAG_NORM_TOPK_PROB;
    args.hidden = env.view(visible, KESTREL_DTYPE_F32, &[1, hidden as u64]);
    args.router_weight = router;
    args.selected_idx = env.view(idx_buffer, KESTREL_DTYPE_UINT32, &[1, top_k as u64]);
    args.selected_prob = env.view(prob_buffer, KESTREL_DTYPE_F32, &[1, top_k as u64]);
    args.num_experts = experts as u32;
    args.top_k = top_k as u32;
    args.hidden_size = hidden as u32;
    let route = env.api.moe_route.expect("moe_route");
    assert_eq!(unsafe { route(env.ctx, env.stream, &args) }, KESTREL_OK);
    assert_eq!(env.read_u32(idx_buffer, top_k), vec![0, 1]);
    let prob = env.read_f32(prob_buffer, top_k, KESTREL_DTYPE_F32);
    assert_close_values(&prob, &[0.5, 0.5], 1e-6, "tie normalized");
}

#[test]
fn moe_route_validation_and_zero_tokens() {
    let mut env = TestEnv::new();
    let hidden = 4usize;
    let experts = 3usize;
    let top_k = 2usize;
    let hidden_values = sample_values(1, hidden as u32, 31);
    let hidden_buffer = env.upload_f32(&hidden_values, KESTREL_DTYPE_F32);
    let router = env.prepare_weight(
        &sample_values(experts as u32, hidden as u32, 32),
        [experts as u64, hidden as u64],
        KESTREL_DTYPE_F32,
    );
    let idx_buffer = env.alloc_buffer(16);
    let prob_buffer = env.alloc_buffer(16);
    let mut args = moe_route_args();
    args.hidden = env.view(hidden_buffer, KESTREL_DTYPE_F32, &[1, hidden as u64]);
    args.router_weight = router;
    args.selected_idx = env.view(idx_buffer, KESTREL_DTYPE_UINT32, &[1, top_k as u64]);
    args.selected_prob = env.view(prob_buffer, KESTREL_DTYPE_F32, &[1, top_k as u64]);
    args.num_experts = experts as u32;
    args.top_k = top_k as u32;
    args.hidden_size = hidden as u32;
    let route = env.api.moe_route.expect("moe_route");
    assert_eq!(unsafe { route(env.ctx, env.stream, &args) }, KESTREL_OK);

    assert_eq!(
        unsafe { route(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.struct_size = (size_of::<KestrelMoeRouteArgs>() - 4) as u32;
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.flags = 2;
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    for mutate in [
        (|value: &mut KestrelMoeRouteArgs| value.num_experts = 0) as fn(&mut KestrelMoeRouteArgs),
        |value| value.top_k = 0,
        |value| value.top_k = 4,
        |value| value.hidden_size = 0,
    ] {
        let mut bad = args;
        mutate(&mut bad);
        assert_eq!(
            unsafe { route(env.ctx, env.stream, &bad) },
            KESTREL_ERR_INVALID_ARG
        );
    }
    let mut bad = args;
    bad.hidden = env.view(hidden_buffer, KESTREL_DTYPE_F32, &[1, 2]);
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.hidden = env.view(hidden_buffer, KESTREL_DTYPE_UINT32, &[1, hidden as u64]);
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut bad = args;
    bad.selected_idx = env.view(idx_buffer, KESTREL_DTYPE_F32, &[1, top_k as u64]);
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.selected_prob = env.view(prob_buffer, KESTREL_DTYPE_F16, &[1, top_k as u64]);
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.selected_idx = env.view(idx_buffer, KESTREL_DTYPE_UINT32, &[1, 1]);
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.router_weight = ptr::null_mut();
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let short_router = env.prepare_weight(&[0.25f32; 8], [2, hidden as u64], KESTREL_DTYPE_F32);
    let mut bad = args;
    bad.router_weight = short_router;
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );

    let (second_ctx, second_stream) = create_secondary_context_stream(&env);
    assert_eq!(
        unsafe { route(env.ctx, second_stream, &args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { route(second_ctx, env.stream, &args) },
        KESTREL_ERR_INVALID_ARG
    );
    destroy_secondary_context_stream(&env, second_ctx, second_stream);

    let mut zero_args = moe_route_args();
    zero_args.hidden = env.view(hidden_buffer, KESTREL_DTYPE_F32, &[0, hidden as u64]);
    zero_args.router_weight = router;
    zero_args.selected_idx = env.view(idx_buffer, KESTREL_DTYPE_UINT32, &[0, top_k as u64]);
    zero_args.selected_prob = env.view(prob_buffer, KESTREL_DTYPE_F32, &[0, top_k as u64]);
    zero_args.num_experts = experts as u32;
    zero_args.top_k = top_k as u32;
    zero_args.hidden_size = hidden as u32;
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &zero_args) },
        KESTREL_OK
    );
}

#[test]
fn expert_pool_validation_and_upload_error_paths() {
    let env = TestEnv::new();
    let kind = KESTREL_QUANT_BLOCK_SCALED;
    let group = quant_group_size(kind);
    let gate_up_rows = 8u32;
    let gate_up_cols = 32u32;
    let down_rows = 4u32;
    let down_cols = 32u32;
    let gate_up = QuantizedMatrix::from_values(
        &sample_values(gate_up_rows, gate_up_cols, 41),
        gate_up_rows,
        gate_up_cols,
        kind,
    );
    let down = QuantizedMatrix::from_values(
        &sample_values(down_rows, down_cols, 42),
        down_rows,
        down_cols,
        kind,
    );
    let create = env.api.expert_pool_create.expect("expert_pool_create");
    let upload = env.api.expert_pool_upload.expect("expert_pool_upload");
    let destroy = env.api.expert_pool_destroy.expect("expert_pool_destroy");
    let mut out: *mut KestrelExpertPool = ptr::dangling_mut();
    assert_eq!(
        unsafe {
            create(
                ptr::null_mut(),
                2,
                gate_up_rows,
                gate_up_cols,
                down_rows,
                down_cols,
                kind,
                group,
                &mut out,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(out.is_null());
    assert_eq!(
        unsafe {
            create(
                env.ctx,
                2,
                gate_up_rows,
                gate_up_cols,
                down_rows,
                down_cols,
                kind,
                group,
                ptr::null_mut(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            create(
                env.ctx,
                2,
                gate_up_rows,
                gate_up_cols,
                down_rows,
                down_cols,
                99,
                group,
                &mut out,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            create(
                env.ctx,
                2,
                gate_up_rows,
                gate_up_cols,
                down_rows,
                down_cols,
                kind,
                16,
                &mut out,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            create(
                env.ctx,
                2,
                0,
                gate_up_cols,
                down_rows,
                down_cols,
                kind,
                group,
                &mut out,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            create(
                env.ctx,
                2,
                gate_up_rows,
                16,
                down_rows,
                down_cols,
                kind,
                group,
                &mut out,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(out.is_null());

    let pool = create_expert_pool(
        &env,
        2,
        gate_up_rows,
        gate_up_cols,
        down_rows,
        down_cols,
        kind,
        group,
    );
    let good_gate = gate_up.descriptor();
    let good_down = down.descriptor();
    assert_eq!(
        unsafe {
            upload(
                env.ctx,
                env.stream,
                ptr::null_mut(),
                0,
                &good_gate,
                &good_down,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 2, &good_gate, &good_down) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, ptr::null(), &good_down) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &good_gate, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut bad = gate_up.descriptor();
    bad.struct_size = (size_of::<KestrelHostQuantMatrix>() - 4) as u32;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_up.descriptor();
    bad.reserved0 = 1;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_up.descriptor();
    bad.quant_kind = KESTREL_QUANT_PER_CHANNEL;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_up.descriptor();
    bad.group_size = 16;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_up.descriptor();
    bad.rows += 1;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_up.descriptor();
    bad.cols = 64;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_up.descriptor();
    bad.data_bytes += 1;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_up.descriptor();
    bad.scales_bytes -= 1;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_up.descriptor();
    bad.data = ptr::null();
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_up.descriptor();
    bad.scales = ptr::null();
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &good_down, &good_gate) },
        KESTREL_ERR_INVALID_ARG
    );

    let (second_ctx, second_stream) = create_secondary_context_stream(&env);
    assert_eq!(
        unsafe { upload(second_ctx, second_stream, pool, 0, &good_gate, &good_down,) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { upload(env.ctx, second_stream, pool, 0, &good_gate, &good_down,) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { upload(second_ctx, env.stream, pool, 0, &good_gate, &good_down,) },
        KESTREL_ERR_INVALID_ARG
    );
    destroy_secondary_context_stream(&env, second_ctx, second_stream);

    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &good_gate, &good_down) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 1, &good_gate, &good_down) },
        KESTREL_OK
    );
    let replacement = QuantizedMatrix::from_values(
        &sample_values(gate_up_rows, gate_up_cols, 43),
        gate_up_rows,
        gate_up_cols,
        kind,
    );
    let replacement_down = QuantizedMatrix::from_values(
        &sample_values(down_rows, down_cols, 44),
        down_rows,
        down_cols,
        kind,
    );
    assert_eq!(
        upload_expert_pool_slot(&env, pool, 0, &replacement, &replacement_down),
        KESTREL_OK
    );

    let zero_pool = create_expert_pool(
        &env,
        0,
        gate_up_rows,
        gate_up_cols,
        down_rows,
        down_cols,
        kind,
        group,
    );
    assert_eq!(
        upload_expert_pool_slot(&env, zero_pool, 0, &gate_up, &down),
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(destroy_expert_pool(&env, zero_pool), KESTREL_OK);
    assert_eq!(unsafe { destroy(ptr::null_mut()) }, KESTREL_ERR_INVALID_ARG);
    assert_eq!(destroy_expert_pool(&env, pool), KESTREL_OK);

    let w8_kind = KESTREL_QUANT_PER_CHANNEL;
    let w8_group = quant_group_size(w8_kind);
    let w8_gate_up = QuantizedMatrix::from_values(&sample_values(4, 4, 45), 4, 4, w8_kind);
    let w8_down = QuantizedMatrix::from_values(&sample_values(4, 2, 46), 4, 2, w8_kind);
    let w8_pool = create_expert_pool(&env, 1, 4, 4, 4, 2, w8_kind, w8_group);
    assert_eq!(
        upload_expert_pool_slot(&env, w8_pool, 0, &w8_gate_up, &w8_down),
        KESTREL_OK
    );
    let mut bad_w8 = w8_gate_up.descriptor();
    bad_w8.quant_kind = KESTREL_QUANT_BLOCK_SCALED;
    bad_w8.group_size = quant_group_size(KESTREL_QUANT_BLOCK_SCALED);
    let w8_down_desc = w8_down.descriptor();
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, w8_pool, 0, &bad_w8, &w8_down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(destroy_expert_pool(&env, w8_pool), KESTREL_OK);
}
