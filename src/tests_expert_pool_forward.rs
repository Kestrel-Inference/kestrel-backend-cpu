use core::ptr;

use kestrel_backend_abi::*;

use crate::test_util::{
    QuantizedMatrix, TestEnv, assert_close_values, create_expert_pool, decode_f32,
    destroy_expert_pool, empty_moe_forward_cached_test_args, empty_moe_route_test_args, encode_f32,
    quant_group_size, upload_expert_pool_slot,
};
use crate::tests_expert_pool_support::{
    TestExpert, model_values, reference_cached_output, reference_expert_output,
};

#[test]
fn moe_forward_cached_matches_resident_and_reference_for_w4_and_w8() {
    let configs = [
        (
            KESTREL_QUANT_BLOCK_SCALED,
            32usize,
            32usize,
            32usize,
            3usize,
            2usize,
            2usize,
        ),
        (
            KESTREL_QUANT_PER_CHANNEL,
            4usize,
            2usize,
            2usize,
            3usize,
            2usize,
            2usize,
        ),
    ];
    for (kind, hidden, intermediate, shared_intermediate, experts, top_k, tokens) in configs {
        let group = quant_group_size(kind);
        let gate_ups: Vec<QuantizedMatrix> = (0..experts)
            .map(|expert| {
                QuantizedMatrix::from_values(
                    &model_values(
                        (2 * intermediate) as u32,
                        hidden as u32,
                        100 + expert as u32,
                    ),
                    (2 * intermediate) as u32,
                    hidden as u32,
                    kind,
                )
            })
            .collect();
        let downs: Vec<QuantizedMatrix> = (0..experts)
            .map(|expert| {
                QuantizedMatrix::from_values(
                    &model_values(hidden as u32, intermediate as u32, 200 + expert as u32),
                    hidden as u32,
                    intermediate as u32,
                    kind,
                )
            })
            .collect();
        let shared_gate_up = QuantizedMatrix::from_values(
            &model_values((2 * shared_intermediate) as u32, hidden as u32, 300),
            (2 * shared_intermediate) as u32,
            hidden as u32,
            kind,
        );
        let shared_down = QuantizedMatrix::from_values(
            &model_values(hidden as u32, shared_intermediate as u32, 301),
            hidden as u32,
            shared_intermediate as u32,
            kind,
        );
        let shared_gate_weight_values = model_values(1, hidden as u32, 302);
        let router_values = model_values(experts as u32, hidden as u32, 303);
        let hidden_values = model_values(tokens as u32, hidden as u32, 304);
        let dequantized_gate_ups: Vec<Vec<f32>> =
            gate_ups.iter().map(|matrix| matrix.dequantized()).collect();
        let dequantized_downs: Vec<Vec<f32>> =
            downs.iter().map(|matrix| matrix.dequantized()).collect();
        let dequantized_shared_gate_up = shared_gate_up.dequantized();
        let dequantized_shared_down = shared_down.dequantized();
        let slot_refs: Vec<Option<TestExpert<'_>>> = (0..experts)
            .map(|expert| {
                Some(TestExpert {
                    gate_up: &dequantized_gate_ups[expert],
                    down: &dequantized_downs[expert],
                })
            })
            .collect();
        for dtype in [KESTREL_DTYPE_F32, KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16] {
            for shared_mode in 0..3u8 {
                let mut env = TestEnv::new();
                let pool = create_expert_pool(
                    &env,
                    experts as u32,
                    (2 * intermediate) as u32,
                    hidden as u32,
                    hidden as u32,
                    intermediate as u32,
                    kind,
                    group,
                );
                for expert in 0..experts {
                    assert_eq!(
                        upload_expert_pool_slot(
                            &env,
                            pool,
                            expert as u32,
                            &gate_ups[expert],
                            &downs[expert],
                        ),
                        KESTREL_OK
                    );
                }
                let mut resident_gate_up = Vec::new();
                let mut resident_down = Vec::new();
                for expert in 0..experts {
                    resident_gate_up.push(env.prepare_weight(
                        &dequantized_gate_ups[expert],
                        [(2 * intermediate) as u64, hidden as u64],
                        KESTREL_DTYPE_F32,
                    ));
                    resident_down.push(env.prepare_weight(
                        &dequantized_downs[expert],
                        [hidden as u64, intermediate as u64],
                        KESTREL_DTYPE_F32,
                    ));
                }
                let router = env.prepare_weight(
                    &router_values,
                    [experts as u64, hidden as u64],
                    KESTREL_DTYPE_F32,
                );
                let (shared_up_ptr, shared_down_ptr, shared_gate_ptr) = if shared_mode > 0 {
                    let up = env.prepare_weight(
                        &dequantized_shared_gate_up,
                        [(2 * shared_intermediate) as u64, hidden as u64],
                        KESTREL_DTYPE_F32,
                    );
                    let down = env.prepare_weight(
                        &dequantized_shared_down,
                        [hidden as u64, shared_intermediate as u64],
                        KESTREL_DTYPE_F32,
                    );
                    let gate = if shared_mode == 2 {
                        env.prepare_weight(
                            &shared_gate_weight_values,
                            [1, hidden as u64],
                            KESTREL_DTYPE_F32,
                        )
                    } else {
                        ptr::null_mut()
                    };
                    (up, down, gate)
                } else {
                    (ptr::null_mut(), ptr::null_mut(), ptr::null_mut())
                };
                let hidden_buffer = env.upload_f32(&hidden_values, dtype);
                let idx_buffer = env.alloc_buffer((tokens * top_k * 4) as u64);
                let prob_buffer = env.alloc_buffer((tokens * top_k * 4) as u64);
                let mut route_args = empty_moe_route_test_args();
                route_args.hidden = env.view(hidden_buffer, dtype, &[tokens as u64, hidden as u64]);
                route_args.router_weight = router;
                route_args.selected_idx = env.view(
                    idx_buffer,
                    KESTREL_DTYPE_UINT32,
                    &[tokens as u64, top_k as u64],
                );
                route_args.selected_prob = env.view(
                    prob_buffer,
                    KESTREL_DTYPE_F32,
                    &[tokens as u64, top_k as u64],
                );
                route_args.num_experts = experts as u32;
                route_args.top_k = top_k as u32;
                route_args.hidden_size = hidden as u32;
                let route = env.api.moe_route.expect("moe_route");
                assert_eq!(
                    unsafe { route(env.ctx, env.stream, &route_args) },
                    KESTREL_OK
                );
                let selected_idx_values = env.read_u32(idx_buffer, tokens * top_k);
                let selected_prob_values =
                    env.read_f32(prob_buffer, tokens * top_k, KESTREL_DTYPE_F32);

                let resident_out = env.alloc_buffer((tokens * hidden * 4) as u64);
                let mut resident_args = KestrelMoeForwardArgs::new();
                resident_args.hidden = route_args.hidden;
                resident_args.out = env.view(resident_out, dtype, &[tokens as u64, hidden as u64]);
                resident_args.router_weight = router;
                resident_args.expert_gate_up = resident_gate_up.as_ptr();
                resident_args.expert_down = resident_down.as_ptr();
                resident_args.shared_gate_up = shared_up_ptr;
                resident_args.shared_down = shared_down_ptr;
                resident_args.shared_gate_weight = shared_gate_ptr;
                resident_args.num_experts = experts as u32;
                resident_args.top_k = top_k as u32;
                resident_args.moe_intermediate_size = intermediate as u32;
                resident_args.shared_intermediate_size = if shared_mode > 0 {
                    shared_intermediate as u32
                } else {
                    0
                };
                resident_args.hidden_size = hidden as u32;
                let resident_forward = env.api.moe_forward.expect("moe_forward");
                assert_eq!(
                    unsafe { resident_forward(env.ctx, env.stream, &resident_args) },
                    KESTREL_OK
                );
                let resident_values = env.read_f32(resident_out, tokens * hidden, dtype);

                let cached_out = env.alloc_buffer((tokens * hidden * 4) as u64);
                let expert_slots_values: Vec<u32> = (0..experts as u32).collect();
                let slots_buffer = env.upload_u32(&expert_slots_values);
                let mut cached_args = empty_moe_forward_cached_test_args();
                cached_args.hidden = route_args.hidden;
                cached_args.out = env.view(cached_out, dtype, &[tokens as u64, hidden as u64]);
                cached_args.selected_idx = route_args.selected_idx;
                cached_args.selected_prob = route_args.selected_prob;
                cached_args.expert_slots =
                    env.view(slots_buffer, KESTREL_DTYPE_UINT32, &[experts as u64]);
                cached_args.shared_gate_up = shared_up_ptr;
                cached_args.shared_down = shared_down_ptr;
                cached_args.shared_gate_weight = shared_gate_ptr;
                cached_args.pool = pool;
                cached_args.num_experts = experts as u32;
                cached_args.top_k = top_k as u32;
                cached_args.moe_intermediate_size = intermediate as u32;
                cached_args.shared_intermediate_size = if shared_mode > 0 {
                    shared_intermediate as u32
                } else {
                    0
                };
                cached_args.hidden_size = hidden as u32;
                let cached_forward = env.api.moe_forward_cached.expect("moe_forward_cached");
                assert_eq!(
                    unsafe { cached_forward(env.ctx, env.stream, &cached_args) },
                    KESTREL_OK
                );
                let cached_values = env.read_f32(cached_out, tokens * hidden, dtype);
                let label =
                    format!("cached vs resident kind {kind} dtype {dtype} shared {shared_mode}");
                assert_close_values(&cached_values, &resident_values, 1e-5, &label);

                let decoded_hidden = decode_f32(&encode_f32(&hidden_values, dtype), dtype);
                let shared_ref = if shared_mode > 0 {
                    Some((
                        dequantized_shared_gate_up.as_slice(),
                        dequantized_shared_down.as_slice(),
                        if shared_mode == 2 {
                            Some(shared_gate_weight_values.as_slice())
                        } else {
                            None
                        },
                        shared_intermediate,
                    ))
                } else {
                    None
                };
                let expected = reference_cached_output(
                    &decoded_hidden,
                    tokens,
                    hidden,
                    intermediate,
                    top_k,
                    &selected_idx_values,
                    &selected_prob_values,
                    &expert_slots_values,
                    &slot_refs,
                    shared_ref,
                );
                let expected_quantized = decode_f32(&encode_f32(&expected, dtype), dtype);
                let label =
                    format!("cached vs reference kind {kind} dtype {dtype} shared {shared_mode}");
                assert_close_values(&cached_values, &expected_quantized, 1e-4, &label);
                assert_eq!(destroy_expert_pool(&env, pool), KESTREL_OK);
            }
        }
    }
}

#[test]
fn moe_forward_cached_skips_missing_slots_and_merges_host_fallback() {
    let hidden = 4usize;
    let intermediate = 2usize;
    let shared_intermediate = 2usize;
    let experts = 3usize;
    let top_k = 2usize;
    let tokens = 2usize;
    let kind = KESTREL_QUANT_PER_CHANNEL;
    let group = quant_group_size(kind);
    let gate_ups: Vec<QuantizedMatrix> = (0..experts)
        .map(|expert| {
            QuantizedMatrix::from_values(
                &model_values(
                    (2 * intermediate) as u32,
                    hidden as u32,
                    400 + expert as u32,
                ),
                (2 * intermediate) as u32,
                hidden as u32,
                kind,
            )
        })
        .collect();
    let downs: Vec<QuantizedMatrix> = (0..experts)
        .map(|expert| {
            QuantizedMatrix::from_values(
                &model_values(hidden as u32, intermediate as u32, 420 + expert as u32),
                hidden as u32,
                intermediate as u32,
                kind,
            )
        })
        .collect();
    let dequantized_gate_ups: Vec<Vec<f32>> =
        gate_ups.iter().map(|matrix| matrix.dequantized()).collect();
    let dequantized_downs: Vec<Vec<f32>> =
        downs.iter().map(|matrix| matrix.dequantized()).collect();
    let shared_gate_up = QuantizedMatrix::from_values(
        &model_values((2 * shared_intermediate) as u32, hidden as u32, 440),
        (2 * shared_intermediate) as u32,
        hidden as u32,
        kind,
    );
    let shared_down = QuantizedMatrix::from_values(
        &model_values(hidden as u32, shared_intermediate as u32, 441),
        hidden as u32,
        shared_intermediate as u32,
        kind,
    );
    let dequantized_shared_gate_up = shared_gate_up.dequantized();
    let dequantized_shared_down = shared_down.dequantized();
    let shared_gate_weight_values = model_values(1, hidden as u32, 442);
    let hidden_values = vec![0.5f32; tokens * hidden];
    let mut router_values = vec![0.0f32; experts * hidden];
    for index in 0..hidden {
        router_values[2 * hidden + index] = 0.25;
    }
    let mut env = TestEnv::new();
    let pool = create_expert_pool(
        &env,
        3,
        (2 * intermediate) as u32,
        hidden as u32,
        hidden as u32,
        intermediate as u32,
        kind,
        group,
    );
    assert_eq!(
        upload_expert_pool_slot(&env, pool, 0, &gate_ups[0], &downs[0]),
        KESTREL_OK
    );
    assert_eq!(
        upload_expert_pool_slot(&env, pool, 1, &gate_ups[1], &downs[1]),
        KESTREL_OK
    );
    let shared_up_ptr = env.prepare_weight(
        &dequantized_shared_gate_up,
        [(2 * shared_intermediate) as u64, hidden as u64],
        KESTREL_DTYPE_F32,
    );
    let shared_down_ptr = env.prepare_weight(
        &dequantized_shared_down,
        [hidden as u64, shared_intermediate as u64],
        KESTREL_DTYPE_F32,
    );
    let shared_gate_ptr = env.prepare_weight(
        &shared_gate_weight_values,
        [1, hidden as u64],
        KESTREL_DTYPE_F32,
    );
    let router = env.prepare_weight(
        &router_values,
        [experts as u64, hidden as u64],
        KESTREL_DTYPE_F32,
    );
    let hidden_buffer = env.upload_f32(&hidden_values, KESTREL_DTYPE_F32);
    let idx_buffer = env.alloc_buffer((tokens * top_k * 4) as u64);
    let prob_buffer = env.alloc_buffer((tokens * top_k * 4) as u64);
    let mut route_args = empty_moe_route_test_args();
    route_args.hidden = env.view(
        hidden_buffer,
        KESTREL_DTYPE_F32,
        &[tokens as u64, hidden as u64],
    );
    route_args.router_weight = router;
    route_args.selected_idx = env.view(
        idx_buffer,
        KESTREL_DTYPE_UINT32,
        &[tokens as u64, top_k as u64],
    );
    route_args.selected_prob = env.view(
        prob_buffer,
        KESTREL_DTYPE_F32,
        &[tokens as u64, top_k as u64],
    );
    route_args.num_experts = experts as u32;
    route_args.top_k = top_k as u32;
    route_args.hidden_size = hidden as u32;
    let route = env.api.moe_route.expect("moe_route");
    assert_eq!(
        unsafe { route(env.ctx, env.stream, &route_args) },
        KESTREL_OK
    );
    let selected_idx_values = env.read_u32(idx_buffer, tokens * top_k);
    let selected_prob_values = env.read_f32(prob_buffer, tokens * top_k, KESTREL_DTYPE_F32);
    for token in 0..tokens {
        assert_eq!(selected_idx_values[token * top_k], 2);
        assert_eq!(selected_idx_values[token * top_k + 1], 0);
    }

    let out_buffer = env.alloc_buffer((tokens * hidden * 4) as u64);
    let missing_slots = vec![0u32, 1u32, u32::MAX];
    let missing_buffer = env.upload_u32(&missing_slots);
    let mut cached_args = empty_moe_forward_cached_test_args();
    cached_args.hidden = route_args.hidden;
    cached_args.out = env.view(
        out_buffer,
        KESTREL_DTYPE_F32,
        &[tokens as u64, hidden as u64],
    );
    cached_args.selected_idx = route_args.selected_idx;
    cached_args.selected_prob = route_args.selected_prob;
    cached_args.expert_slots = env.view(missing_buffer, KESTREL_DTYPE_UINT32, &[experts as u64]);
    cached_args.shared_gate_up = shared_up_ptr;
    cached_args.shared_down = shared_down_ptr;
    cached_args.shared_gate_weight = shared_gate_ptr;
    cached_args.pool = pool;
    cached_args.num_experts = experts as u32;
    cached_args.top_k = top_k as u32;
    cached_args.moe_intermediate_size = intermediate as u32;
    cached_args.shared_intermediate_size = shared_intermediate as u32;
    cached_args.hidden_size = hidden as u32;
    let cached_forward = env.api.moe_forward_cached.expect("moe_forward_cached");
    assert_eq!(
        unsafe { cached_forward(env.ctx, env.stream, &cached_args) },
        KESTREL_OK
    );
    let partial = env.read_f32(out_buffer, tokens * hidden, KESTREL_DTYPE_F32);
    let slots_ref = vec![
        Some(TestExpert {
            gate_up: &dequantized_gate_ups[0],
            down: &dequantized_downs[0],
        }),
        Some(TestExpert {
            gate_up: &dequantized_gate_ups[1],
            down: &dequantized_downs[1],
        }),
        None,
    ];
    let expected_partial = reference_cached_output(
        &hidden_values,
        tokens,
        hidden,
        intermediate,
        top_k,
        &selected_idx_values,
        &selected_prob_values,
        &missing_slots,
        &slots_ref,
        Some((
            &dequantized_shared_gate_up,
            &dequantized_shared_down,
            Some(&shared_gate_weight_values),
            shared_intermediate,
        )),
    );
    assert_close_values(&partial, &expected_partial, 1e-5, "missing slot partial");

    assert_eq!(
        upload_expert_pool_slot(&env, pool, 2, &gate_ups[2], &downs[2]),
        KESTREL_OK
    );
    let full_slots = vec![0u32, 1u32, 2u32];
    let full_buffer = env.upload_u32(&full_slots);
    cached_args.expert_slots = env.view(full_buffer, KESTREL_DTYPE_UINT32, &[experts as u64]);
    assert_eq!(
        unsafe { cached_forward(env.ctx, env.stream, &cached_args) },
        KESTREL_OK
    );
    let full_output = env.read_f32(out_buffer, tokens * hidden, KESTREL_DTYPE_F32);
    let mut merged = partial.clone();
    for token in 0..tokens {
        let input = &hidden_values[token * hidden..(token + 1) * hidden];
        let fallback = reference_expert_output(
            input,
            &dequantized_gate_ups[2],
            &dequantized_downs[2],
            hidden,
            intermediate,
        );
        for rank in 0..top_k {
            let entry = token * top_k + rank;
            if selected_idx_values[entry] == 2 {
                for output in 0..hidden {
                    merged[token * hidden + output] +=
                        selected_prob_values[entry] * fallback[output];
                }
            }
        }
    }
    assert_close_values(&merged, &full_output, 1e-5, "host fallback merge");
    let full_ref_slots = vec![
        Some(TestExpert {
            gate_up: &dequantized_gate_ups[0],
            down: &dequantized_downs[0],
        }),
        Some(TestExpert {
            gate_up: &dequantized_gate_ups[1],
            down: &dequantized_downs[1],
        }),
        Some(TestExpert {
            gate_up: &dequantized_gate_ups[2],
            down: &dequantized_downs[2],
        }),
    ];
    let expected_full = reference_cached_output(
        &hidden_values,
        tokens,
        hidden,
        intermediate,
        top_k,
        &selected_idx_values,
        &selected_prob_values,
        &full_slots,
        &full_ref_slots,
        Some((
            &dequantized_shared_gate_up,
            &dequantized_shared_down,
            Some(&shared_gate_weight_values),
            shared_intermediate,
        )),
    );
    assert_close_values(&full_output, &expected_full, 1e-5, "full slot output");

    assert_eq!(
        upload_expert_pool_slot(&env, pool, 0, &gate_ups[1], &downs[1]),
        KESTREL_OK
    );
    assert_eq!(
        unsafe { cached_forward(env.ctx, env.stream, &cached_args) },
        KESTREL_OK
    );
    let overwritten = env.read_f32(out_buffer, tokens * hidden, KESTREL_DTYPE_F32);
    let overwrite_slots_ref = vec![
        Some(TestExpert {
            gate_up: &dequantized_gate_ups[1],
            down: &dequantized_downs[1],
        }),
        Some(TestExpert {
            gate_up: &dequantized_gate_ups[1],
            down: &dequantized_downs[1],
        }),
        Some(TestExpert {
            gate_up: &dequantized_gate_ups[2],
            down: &dequantized_downs[2],
        }),
    ];
    let expected_overwrite = reference_cached_output(
        &hidden_values,
        tokens,
        hidden,
        intermediate,
        top_k,
        &selected_idx_values,
        &selected_prob_values,
        &full_slots,
        &overwrite_slots_ref,
        Some((
            &dequantized_shared_gate_up,
            &dequantized_shared_down,
            Some(&shared_gate_weight_values),
            shared_intermediate,
        )),
    );
    assert_close_values(&overwritten, &expected_overwrite, 1e-5, "overwritten slot");

    let sparse_pool = create_expert_pool(
        &env,
        3,
        (2 * intermediate) as u32,
        hidden as u32,
        hidden as u32,
        intermediate as u32,
        kind,
        group,
    );
    assert_eq!(
        upload_expert_pool_slot(&env, sparse_pool, 0, &gate_ups[0], &downs[0]),
        KESTREL_OK
    );
    cached_args.pool = sparse_pool;
    let unuploaded_slots = vec![0u32, u32::MAX, 2u32];
    let unuploaded_buffer = env.upload_u32(&unuploaded_slots);
    cached_args.expert_slots = env.view(unuploaded_buffer, KESTREL_DTYPE_UINT32, &[experts as u64]);
    assert_eq!(
        unsafe { cached_forward(env.ctx, env.stream, &cached_args) },
        KESTREL_ERR_INVALID_ARG
    );
    let out_of_bounds_slots = vec![0u32, 0u32, 3u32];
    let out_of_bounds_buffer = env.upload_u32(&out_of_bounds_slots);
    cached_args.expert_slots = env.view(
        out_of_bounds_buffer,
        KESTREL_DTYPE_UINT32,
        &[experts as u64],
    );
    assert_eq!(
        unsafe { cached_forward(env.ctx, env.stream, &cached_args) },
        KESTREL_ERR_INVALID_ARG
    );

    let skipped_idx = vec![5u32, 0u32, 5u32, 0u32];
    let skipped_idx_buffer = env.upload_u32(&skipped_idx);
    let skipped_slots = vec![u32::MAX, u32::MAX, u32::MAX];
    let skipped_slots_buffer = env.upload_u32(&skipped_slots);
    let skipped_prob_buffer = env.upload_f32(&[0.5f32; 4], KESTREL_DTYPE_F32);
    let mut skipped_args = cached_args;
    skipped_args.pool = pool;
    skipped_args.selected_idx = env.view(
        skipped_idx_buffer,
        KESTREL_DTYPE_UINT32,
        &[tokens as u64, top_k as u64],
    );
    skipped_args.selected_prob = env.view(
        skipped_prob_buffer,
        KESTREL_DTYPE_F32,
        &[tokens as u64, top_k as u64],
    );
    skipped_args.expert_slots = env.view(
        skipped_slots_buffer,
        KESTREL_DTYPE_UINT32,
        &[experts as u64],
    );
    assert_eq!(
        unsafe { cached_forward(env.ctx, env.stream, &skipped_args) },
        KESTREL_OK
    );
    let skipped_output = env.read_f32(out_buffer, tokens * hidden, KESTREL_DTYPE_F32);
    let expected_shared_only = reference_cached_output(
        &hidden_values,
        tokens,
        hidden,
        intermediate,
        top_k,
        &skipped_idx,
        &[0.5f32; 4],
        &skipped_slots,
        &overwrite_slots_ref,
        Some((
            &dequantized_shared_gate_up,
            &dequantized_shared_down,
            Some(&shared_gate_weight_values),
            shared_intermediate,
        )),
    );
    assert_close_values(
        &skipped_output,
        &expected_shared_only,
        1e-5,
        "out-of-range expert ids skipped",
    );
    assert_eq!(destroy_expert_pool(&env, sparse_pool), KESTREL_OK);
    assert_eq!(destroy_expert_pool(&env, pool), KESTREL_OK);
}

#[test]
fn moe_forward_cached_max_slots_zero_and_zero_tokens() {
    let hidden = 4usize;
    let intermediate = 2usize;
    let experts = 2usize;
    let top_k = 1usize;
    let kind = KESTREL_QUANT_PER_CHANNEL;
    let group = quant_group_size(kind);
    let mut env = TestEnv::new();
    let pool = create_expert_pool(
        &env,
        0,
        (2 * intermediate) as u32,
        hidden as u32,
        hidden as u32,
        intermediate as u32,
        kind,
        group,
    );
    let gate_up = QuantizedMatrix::from_values(
        &model_values((2 * intermediate) as u32, hidden as u32, 501),
        (2 * intermediate) as u32,
        hidden as u32,
        kind,
    );
    let down = QuantizedMatrix::from_values(
        &model_values(hidden as u32, intermediate as u32, 502),
        hidden as u32,
        intermediate as u32,
        kind,
    );
    assert_eq!(
        upload_expert_pool_slot(&env, pool, 0, &gate_up, &down),
        KESTREL_ERR_INVALID_ARG
    );
    let hidden_values = model_values(1, hidden as u32, 503);
    let hidden_buffer = env.upload_f32(&hidden_values, KESTREL_DTYPE_F32);
    let out_buffer = env.alloc_buffer((hidden * 4) as u64);
    let idx_buffer = env.upload_u32(&[0]);
    let prob_buffer = env.upload_f32(&[1.0f32], KESTREL_DTYPE_F32);
    let skipped_slots_buffer = env.upload_u32(&[u32::MAX, u32::MAX]);
    let mut args = empty_moe_forward_cached_test_args();
    args.hidden = env.view(hidden_buffer, KESTREL_DTYPE_F32, &[1, hidden as u64]);
    args.out = env.view(out_buffer, KESTREL_DTYPE_F32, &[1, hidden as u64]);
    args.selected_idx = env.view(idx_buffer, KESTREL_DTYPE_UINT32, &[1, top_k as u64]);
    args.selected_prob = env.view(prob_buffer, KESTREL_DTYPE_F32, &[1, top_k as u64]);
    args.expert_slots = env.view(
        skipped_slots_buffer,
        KESTREL_DTYPE_UINT32,
        &[experts as u64],
    );
    args.pool = pool;
    args.num_experts = experts as u32;
    args.top_k = top_k as u32;
    args.moe_intermediate_size = intermediate as u32;
    args.hidden_size = hidden as u32;
    let forward = env.api.moe_forward_cached.expect("moe_forward_cached");
    assert_eq!(unsafe { forward(env.ctx, env.stream, &args) }, KESTREL_OK);
    let output = env.read_f32(out_buffer, hidden, KESTREL_DTYPE_F32);
    assert_close_values(
        &output,
        &vec![0.0f32; hidden],
        0.0,
        "max_slots zero skipped",
    );

    let used_slot_buffer = env.upload_u32(&[0, u32::MAX]);
    args.expert_slots = env.view(used_slot_buffer, KESTREL_DTYPE_UINT32, &[experts as u64]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &args) },
        KESTREL_ERR_INVALID_ARG
    );

    let zero_idx_buffer = env.upload_u32(&[]);
    let zero_prob_buffer = env.upload_f32(&[], KESTREL_DTYPE_F32);
    let mut zero_args = args;
    zero_args.hidden = env.view(hidden_buffer, KESTREL_DTYPE_F32, &[0, hidden as u64]);
    zero_args.out = env.view(out_buffer, KESTREL_DTYPE_F32, &[0, hidden as u64]);
    zero_args.selected_idx = env.view(zero_idx_buffer, KESTREL_DTYPE_UINT32, &[0, top_k as u64]);
    zero_args.selected_prob = env.view(zero_prob_buffer, KESTREL_DTYPE_F32, &[0, top_k as u64]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &zero_args) },
        KESTREL_OK
    );
    assert_eq!(destroy_expert_pool(&env, pool), KESTREL_OK);
}
