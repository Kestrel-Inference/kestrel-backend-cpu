// SPDX-License-Identifier: Apache-2.0

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;

use crate::test_util::{
    TestEnv, create_expert_pool, destroy_expert_pool, empty_moe_forward_cached_test_args,
    empty_moe_route_test_args,
};
use crate::tests_expert_pool_support::{TestExpert, model_values, reference_cached_output};
use crate::tests_native_support::{
    all_native_kinds, block_info, fixture, host_source, native_host_matrix, native_weight_view,
};

fn assert_close_rel(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (index, (&left, &right)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 2e-4 + 2e-4 * right.abs();
        assert!(
            (left - right).abs() <= tolerance,
            "{label} index {index}: actual {left} expected {right}"
        );
    }
}

fn prepare_native_weight(
    env: &mut TestEnv,
    shape: [u64; 2],
    kind: u32,
    native: &crate::tests_native_support::NativeFixture,
) -> *mut KestrelPreparedWeight {
    let view = native_weight_view(shape, kind, host_source(&native.data));
    env.try_prepare_weight_view(&view)
        .expect("prepare native weight")
}

fn run_native_route(
    env: &mut TestEnv,
    hidden_buffer: *mut KestrelBuffer,
    router: *mut KestrelPreparedWeight,
    experts: usize,
    top_k: usize,
    hidden: usize,
    tokens: usize,
) -> (Vec<u32>, Vec<f32>) {
    let idx_buffer = env.alloc_buffer((tokens * top_k * 4) as u64);
    let prob_buffer = env.alloc_buffer((tokens * top_k * 4) as u64);
    let mut args = empty_moe_route_test_args();
    args.hidden = env.view(
        hidden_buffer,
        KESTREL_DTYPE_F32,
        &[tokens as u64, hidden as u64],
    );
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
    (
        env.read_u32(idx_buffer, tokens * top_k),
        env.read_f32(prob_buffer, tokens * top_k, KESTREL_DTYPE_F32),
    )
}

fn upload_slot(
    env: &TestEnv,
    pool: *mut KestrelExpertPool,
    slot: u32,
    gate: &crate::tests_native_support::NativeFixture,
    down: &crate::tests_native_support::NativeFixture,
    nonnull_scales: bool,
) -> KestrelStatus {
    let mut gate_desc = native_host_matrix(gate);
    let mut down_desc = native_host_matrix(down);
    let anchor = [0u8; 1];
    if nonnull_scales {
        gate_desc.scales = anchor.as_ptr().cast();
        down_desc.scales = anchor.as_ptr().cast();
    }
    let upload = env.api.expert_pool_upload.expect("expert_pool_upload");
    unsafe { upload(env.ctx, env.stream, pool, slot, &gate_desc, &down_desc) }
}

#[test]
fn native_expert_pool_and_moe_forward_match_reference_for_all_kinds() {
    for (index, &kind) in all_native_kinds().iter().enumerate() {
        let (block_elements, _) = block_info(kind);
        let hidden = block_elements as usize;
        let intermediate = block_elements as usize;
        let shared_intermediate = block_elements as usize;
        let experts = 2usize;
        let top_k = 1usize;
        let tokens = 1usize;
        let seed = 2000 + index * 20;
        let gates: Vec<_> = (0..experts)
            .map(|expert| {
                fixture(
                    kind,
                    (2 * intermediate) as u32,
                    hidden as u32,
                    seed + expert,
                )
            })
            .collect();
        let downs: Vec<_> = (0..experts)
            .map(|expert| fixture(kind, hidden as u32, intermediate as u32, seed + 2 + expert))
            .collect();
        let shared_gate_up = fixture(
            kind,
            (2 * shared_intermediate) as u32,
            hidden as u32,
            seed + 4,
        );
        let shared_down = fixture(kind, hidden as u32, shared_intermediate as u32, seed + 5);
        let shared_gate_weight = fixture(kind, 1, hidden as u32, seed + 6);
        let router_fixture = fixture(kind, experts as u32, hidden as u32, seed + 7);
        let mut env = TestEnv::new();

        let pool = create_expert_pool(
            &env,
            experts as u32,
            (2 * intermediate) as u32,
            hidden as u32,
            hidden as u32,
            intermediate as u32,
            kind,
            block_elements,
        );
        for expert in 0..experts {
            assert_eq!(
                upload_slot(
                    &env,
                    pool,
                    expert as u32,
                    &gates[expert],
                    &downs[expert],
                    expert == 1,
                ),
                KESTREL_OK,
                "kind {kind} upload slot {expert}"
            );
        }

        let hidden_values = model_values(tokens as u32, hidden as u32, (seed + 30) as u32);
        let hidden_buffer = env.upload_f32(&hidden_values, KESTREL_DTYPE_F32);
        let router_native = prepare_native_weight(
            &mut env,
            [experts as u64, hidden as u64],
            kind,
            &router_fixture,
        );
        let router_dense = env.prepare_weight(
            &router_fixture.values,
            [experts as u64, hidden as u64],
            KESTREL_DTYPE_F32,
        );
        let (native_idx, native_prob) = run_native_route(
            &mut env,
            hidden_buffer,
            router_native,
            experts,
            top_k,
            hidden,
            tokens,
        );
        let (dense_idx, dense_prob) = run_native_route(
            &mut env,
            hidden_buffer,
            router_dense,
            experts,
            top_k,
            hidden,
            tokens,
        );
        assert_eq!(native_idx, dense_idx, "kind {kind} route indices");
        assert_close_rel(&native_prob, &dense_prob, "route probs");

        let native_gate_ups: Vec<_> = (0..experts)
            .map(|expert| {
                prepare_native_weight(
                    &mut env,
                    [(2 * intermediate) as u64, hidden as u64],
                    kind,
                    &gates[expert],
                )
            })
            .collect();
        let native_downs: Vec<_> = (0..experts)
            .map(|expert| {
                prepare_native_weight(
                    &mut env,
                    [hidden as u64, intermediate as u64],
                    kind,
                    &downs[expert],
                )
            })
            .collect();
        let native_shared_up = prepare_native_weight(
            &mut env,
            [(2 * shared_intermediate) as u64, hidden as u64],
            kind,
            &shared_gate_up,
        );
        let native_shared_down = prepare_native_weight(
            &mut env,
            [hidden as u64, shared_intermediate as u64],
            kind,
            &shared_down,
        );
        let native_shared_gate =
            prepare_native_weight(&mut env, [1, hidden as u64], kind, &shared_gate_weight);

        let resident_out = env.alloc_buffer((tokens * hidden * 4) as u64);
        let mut resident_args = KestrelMoeForwardArgs::new();
        resident_args.hidden = env.view(
            hidden_buffer,
            KESTREL_DTYPE_F32,
            &[tokens as u64, hidden as u64],
        );
        resident_args.out = env.view(
            resident_out,
            KESTREL_DTYPE_F32,
            &[tokens as u64, hidden as u64],
        );
        resident_args.router_weight = router_native;
        resident_args.expert_gate_up = native_gate_ups.as_ptr();
        resident_args.expert_down = native_downs.as_ptr();
        resident_args.shared_gate_up = native_shared_up;
        resident_args.shared_down = native_shared_down;
        resident_args.shared_gate_weight = native_shared_gate;
        resident_args.num_experts = experts as u32;
        resident_args.top_k = top_k as u32;
        resident_args.moe_intermediate_size = intermediate as u32;
        resident_args.shared_intermediate_size = shared_intermediate as u32;
        resident_args.hidden_size = hidden as u32;
        let resident_forward = env.api.moe_forward.expect("moe_forward");
        assert_eq!(
            unsafe { resident_forward(env.ctx, env.stream, &resident_args) },
            KESTREL_OK,
            "kind {kind} resident forward"
        );
        let resident_values = env.read_f32(resident_out, tokens * hidden, KESTREL_DTYPE_F32);

        let slot_refs: Vec<Option<TestExpert<'_>>> = (0..experts)
            .map(|expert| {
                Some(TestExpert {
                    gate_up: &gates[expert].values,
                    down: &downs[expert].values,
                })
            })
            .collect();
        let expert_slots: Vec<u32> = (0..experts as u32).collect();
        let shared_ref = Some((
            shared_gate_up.values.as_slice(),
            shared_down.values.as_slice(),
            Some(shared_gate_weight.values.as_slice()),
            shared_intermediate,
        ));
        let resident_expected = reference_cached_output(
            &hidden_values,
            tokens,
            hidden,
            intermediate,
            top_k,
            &native_idx,
            &native_prob,
            &expert_slots,
            &slot_refs,
            shared_ref,
        );
        assert_close_rel(
            &resident_values,
            &resident_expected,
            &format!("kind {kind} resident"),
        );

        let cached_out = env.alloc_buffer((tokens * hidden * 4) as u64);
        let seq_idx_buffer = env.upload_u32(&[0u32]);
        let seq_prob_buffer = env.upload_f32(&[1.0f32], KESTREL_DTYPE_F32);
        let slots_buffer = env.upload_u32(&[0u32, 1u32]);
        let mut cached_args = empty_moe_forward_cached_test_args();
        cached_args.hidden = resident_args.hidden;
        cached_args.out = env.view(
            cached_out,
            KESTREL_DTYPE_F32,
            &[tokens as u64, hidden as u64],
        );
        cached_args.selected_idx = env.view(seq_idx_buffer, KESTREL_DTYPE_UINT32, &[1, 1]);
        cached_args.selected_prob = env.view(seq_prob_buffer, KESTREL_DTYPE_F32, &[1, 1]);
        cached_args.expert_slots = env.view(slots_buffer, KESTREL_DTYPE_UINT32, &[experts as u64]);
        cached_args.shared_gate_up = native_shared_up;
        cached_args.shared_down = native_shared_down;
        cached_args.shared_gate_weight = native_shared_gate;
        cached_args.pool = pool;
        cached_args.num_experts = experts as u32;
        cached_args.top_k = top_k as u32;
        cached_args.moe_intermediate_size = intermediate as u32;
        cached_args.shared_intermediate_size = shared_intermediate as u32;
        cached_args.hidden_size = hidden as u32;
        let cached_forward = env.api.moe_forward_cached.expect("moe_forward_cached");
        assert_eq!(
            unsafe { cached_forward(env.ctx, env.stream, &cached_args) },
            KESTREL_OK,
            "kind {kind} cached forward"
        );
        let cached_values = env.read_f32(cached_out, tokens * hidden, KESTREL_DTYPE_F32);
        let cached_expected = reference_cached_output(
            &hidden_values,
            tokens,
            hidden,
            intermediate,
            top_k,
            &[0u32],
            &[1.0f32],
            &[0u32, 1u32],
            &slot_refs,
            shared_ref,
        );
        assert_close_rel(
            &cached_values,
            &cached_expected,
            &format!("kind {kind} cached"),
        );
        assert_eq!(destroy_expert_pool(&env, pool), KESTREL_OK);
    }
}

#[test]
fn native_expert_pool_upload_validation_and_empty_scales() {
    let kind = KESTREL_QUANT_GGUF_Q4_K;
    let block_elements = block_info(kind).0;
    let hidden = block_elements as usize;
    let intermediate = block_elements as usize;
    let gate_rows = (2 * intermediate) as u32;
    let down_rows = hidden as u32;
    let gate = fixture(kind, gate_rows, hidden as u32, 11);
    let down = fixture(kind, down_rows, intermediate as u32, 12);
    let env = TestEnv::new();

    let create = env.api.expert_pool_create.expect("expert_pool_create");
    for (group_size, gate_cols, down_cols) in [
        (block_elements - 32, hidden as u32, intermediate as u32),
        (block_elements, 255, intermediate as u32),
        (block_elements, hidden as u32, 255),
    ] {
        let mut out: *mut KestrelExpertPool = ptr::dangling_mut();
        assert_eq!(
            unsafe {
                create(
                    env.ctx, 1, gate_rows, gate_cols, down_rows, down_cols, kind, group_size,
                    &mut out,
                )
            },
            KESTREL_ERR_INVALID_ARG,
            "invalid pool layout group {group_size} cols {gate_cols}/{down_cols}"
        );
        assert!(out.is_null());
    }

    let pool = create_expert_pool(
        &env,
        1,
        gate_rows,
        hidden as u32,
        down_rows,
        intermediate as u32,
        kind,
        block_elements,
    );
    assert_eq!(upload_slot(&env, pool, 0, &gate, &down, false), KESTREL_OK);
    // A non-NULL scales pointer with scales_bytes == 0 is accepted and ignored.
    assert_eq!(upload_slot(&env, pool, 0, &gate, &down, true), KESTREL_OK);

    let upload = env.api.expert_pool_upload.expect("expert_pool_upload");
    let good_gate = native_host_matrix(&gate);
    let good_down = native_host_matrix(&down);
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 1, &good_gate, &good_down) },
        KESTREL_ERR_INVALID_ARG,
        "slot out of range"
    );
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, ptr::null(), &good_down) },
        KESTREL_ERR_INVALID_ARG,
        "null gate"
    );
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &good_gate, ptr::null()) },
        KESTREL_ERR_INVALID_ARG,
        "null down"
    );
    let mut bad = good_gate;
    bad.struct_size = (size_of::<KestrelHostQuantMatrix>() - 4) as u32;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG,
        "struct size"
    );
    let mut bad = good_gate;
    bad.reserved0 = 1;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG,
        "reserved0"
    );
    let mut bad = good_gate;
    bad.quant_kind = KESTREL_QUANT_GGUF_Q6_K;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG,
        "kind mismatch"
    );
    let mut bad = good_gate;
    bad.group_size = 32;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG,
        "group size mismatch"
    );
    let mut bad = good_gate;
    bad.rows += 1;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG,
        "row mismatch"
    );
    let mut bad = good_gate;
    bad.cols = hidden as u32 - block_elements;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG,
        "col mismatch"
    );
    let mut bad = good_gate;
    bad.data_bytes += 1;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG,
        "data bytes too large"
    );
    let mut bad = good_gate;
    bad.data_bytes -= 1;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG,
        "data bytes too small"
    );
    let mut bad = good_gate;
    bad.data = ptr::null();
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG,
        "null data"
    );
    let mut bad = good_gate;
    bad.scales_bytes = 1;
    assert_eq!(
        unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &good_down) },
        KESTREL_ERR_INVALID_ARG,
        "non-empty scales"
    );
    assert_eq!(destroy_expert_pool(&env, pool), KESTREL_OK);
}

#[test]
fn native_cached_forward_skips_missing_slots_for_iq_formats() {
    let kinds = [
        KESTREL_QUANT_GGUF_IQ3_XXS,
        KESTREL_QUANT_GGUF_IQ3_S,
        KESTREL_QUANT_GGUF_IQ2_XXS,
        KESTREL_QUANT_GGUF_IQ2_XS,
        KESTREL_QUANT_GGUF_IQ2_S,
        KESTREL_QUANT_GGUF_IQ1_S,
        KESTREL_QUANT_GGUF_IQ1_M,
    ];
    for &kind in &kinds {
        let (block_elements, _) = block_info(kind);
        let hidden = block_elements as usize;
        let intermediate = hidden;
        let experts = 2usize;
        let top_k = 1usize;
        let tokens = 2usize;
        let seed = 2600 + kind as usize;
        let gate = fixture(kind, (2 * intermediate) as u32, hidden as u32, seed);
        let down = fixture(kind, hidden as u32, intermediate as u32, seed + 1);
        let mut env = TestEnv::new();
        let pool = create_expert_pool(
            &env,
            experts as u32,
            (2 * intermediate) as u32,
            hidden as u32,
            hidden as u32,
            intermediate as u32,
            kind,
            block_elements,
        );
        assert_eq!(
            upload_slot(&env, pool, 0, &gate, &down, false),
            KESTREL_OK,
            "kind {kind} upload slot 0"
        );
        let hidden_values = model_values(tokens as u32, hidden as u32, (seed + 2) as u32);
        let hidden_buffer = env.upload_f32(&hidden_values, KESTREL_DTYPE_F32);
        let out_buffer = env.alloc_buffer((tokens * hidden * 4) as u64);
        let idx_buffer = env.upload_u32(&[0u32, 1u32]);
        let prob_buffer = env.upload_f32(&[0.75f32, 0.5f32], KESTREL_DTYPE_F32);
        let slots_buffer = env.upload_u32(&[0u32, u32::MAX]);
        let mut args = empty_moe_forward_cached_test_args();
        args.hidden = env.view(
            hidden_buffer,
            KESTREL_DTYPE_F32,
            &[tokens as u64, hidden as u64],
        );
        args.out = env.view(
            out_buffer,
            KESTREL_DTYPE_F32,
            &[tokens as u64, hidden as u64],
        );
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
        args.expert_slots = env.view(slots_buffer, KESTREL_DTYPE_UINT32, &[experts as u64]);
        args.pool = pool;
        args.num_experts = experts as u32;
        args.top_k = top_k as u32;
        args.moe_intermediate_size = intermediate as u32;
        args.shared_intermediate_size = 0;
        args.hidden_size = hidden as u32;
        let cached = env.api.moe_forward_cached.expect("moe_forward_cached");
        assert_eq!(
            unsafe { cached(env.ctx, env.stream, &args) },
            KESTREL_OK,
            "kind {kind} cached forward"
        );
        let actual = env.read_f32(out_buffer, tokens * hidden, KESTREL_DTYPE_F32);
        let slot_refs: Vec<Option<TestExpert<'_>>> = vec![
            Some(TestExpert {
                gate_up: &gate.values,
                down: &down.values,
            }),
            None,
        ];
        let expected = reference_cached_output(
            &hidden_values,
            tokens,
            hidden,
            intermediate,
            top_k,
            &[0u32, 1u32],
            &[0.75f32, 0.5f32],
            &[0u32, u32::MAX],
            &slot_refs,
            None,
        );
        assert_close_rel(
            &actual,
            &expected,
            &format!("kind {kind} cached missing slot"),
        );
        for &value in &actual[hidden..] {
            assert_eq!(value, 0.0, "kind {kind} missing slot must yield zero");
        }
        assert_eq!(destroy_expert_pool(&env, pool), KESTREL_OK);
    }
}
