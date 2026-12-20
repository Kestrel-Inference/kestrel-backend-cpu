use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;

use crate::test_util::{
    QuantizedMatrix, TestEnv, create_expert_pool, create_secondary_context_stream,
    destroy_expert_pool, destroy_secondary_context_stream, empty_moe_forward_cached_test_args,
    quant_group_size, upload_expert_pool_slot,
};
use crate::tests_expert_pool_support::model_values;

#[test]
fn moe_forward_cached_validation_errors() {
    let hidden = 4usize;
    let intermediate = 2usize;
    let shared_intermediate = 2usize;
    let experts = 2usize;
    let top_k = 1usize;
    let tokens = 1usize;
    let kind = KESTREL_QUANT_PER_CHANNEL;
    let group = quant_group_size(kind);
    let mut env = TestEnv::new();
    let gate_up = QuantizedMatrix::from_values(
        &model_values((2 * intermediate) as u32, hidden as u32, 601),
        (2 * intermediate) as u32,
        hidden as u32,
        kind,
    );
    let down = QuantizedMatrix::from_values(
        &model_values(hidden as u32, intermediate as u32, 602),
        hidden as u32,
        intermediate as u32,
        kind,
    );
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
    for slot in 0..experts as u32 {
        assert_eq!(
            upload_expert_pool_slot(&env, pool, slot, &gate_up, &down),
            KESTREL_OK
        );
    }
    let shared_up_ptr = env.prepare_weight(
        &model_values((2 * shared_intermediate) as u32, hidden as u32, 603),
        [(2 * shared_intermediate) as u64, hidden as u64],
        KESTREL_DTYPE_F32,
    );
    let shared_down_ptr = env.prepare_weight(
        &model_values(hidden as u32, shared_intermediate as u32, 604),
        [hidden as u64, shared_intermediate as u64],
        KESTREL_DTYPE_F32,
    );
    let shared_gate_ptr = env.prepare_weight(
        &model_values(1, hidden as u32, 605),
        [1, hidden as u64],
        KESTREL_DTYPE_F32,
    );
    let hidden_values = model_values(tokens as u32, hidden as u32, 606);
    let hidden_buffer = env.upload_f32(&hidden_values, KESTREL_DTYPE_F32);
    let out_buffer = env.alloc_buffer((tokens * hidden * 4) as u64);
    let idx_buffer = env.upload_u32(&[0]);
    let prob_buffer = env.upload_f32(&[1.0f32], KESTREL_DTYPE_F32);
    let slots_buffer = env.upload_u32(&[0u32, 1u32]);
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
    args.shared_gate_up = shared_up_ptr;
    args.shared_down = shared_down_ptr;
    args.shared_gate_weight = shared_gate_ptr;
    args.pool = pool;
    args.num_experts = experts as u32;
    args.top_k = top_k as u32;
    args.moe_intermediate_size = intermediate as u32;
    args.shared_intermediate_size = shared_intermediate as u32;
    args.hidden_size = hidden as u32;
    let forward = env.api.moe_forward_cached.expect("moe_forward_cached");
    assert_eq!(unsafe { forward(env.ctx, env.stream, &args) }, KESTREL_OK);
    assert_eq!(
        unsafe { forward(ptr::null_mut(), env.stream, &args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { forward(env.ctx, ptr::null_mut(), &args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.struct_size = (size_of::<KestrelMoeForwardCachedArgs>() - 4) as u32;
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.flags = 1;
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.reserved0 = 1;
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    for mutate in [
        (|value: &mut KestrelMoeForwardCachedArgs| value.num_experts = 0)
            as fn(&mut KestrelMoeForwardCachedArgs),
        |value| value.top_k = 0,
        |value| value.top_k = 3,
        |value| value.moe_intermediate_size = 0,
        |value| value.shared_intermediate_size = 0,
        |value| value.hidden_size = 0,
    ] {
        let mut bad = args;
        mutate(&mut bad);
        assert_eq!(
            unsafe { forward(env.ctx, env.stream, &bad) },
            KESTREL_ERR_INVALID_ARG
        );
    }
    let mut bad = args;
    bad.hidden = env.view(hidden_buffer, KESTREL_DTYPE_F32, &[1, 2]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.hidden = env.view(hidden_buffer, KESTREL_DTYPE_UINT32, &[1, hidden as u64]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut bad = args;
    bad.out = env.view(out_buffer, KESTREL_DTYPE_F16, &[1, hidden as u64]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.out = bad.hidden;
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.out = env.view(out_buffer, KESTREL_DTYPE_F32, &[1, 2]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.selected_idx = env.view(idx_buffer, KESTREL_DTYPE_F32, &[1, top_k as u64]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.selected_prob = env.view(prob_buffer, KESTREL_DTYPE_F16, &[1, top_k as u64]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.expert_slots = env.view(slots_buffer, KESTREL_DTYPE_F32, &[experts as u64]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let wide_buffer = env.alloc_buffer(16);
    let mut bad = args;
    bad.selected_idx = env.view(wide_buffer, KESTREL_DTYPE_UINT32, &[1, 2]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.selected_prob = env.view(wide_buffer, KESTREL_DTYPE_F32, &[1, 2]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.selected_prob = env.view(prob_buffer, KESTREL_DTYPE_F32, &[1]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.expert_slots = env.view(slots_buffer, KESTREL_DTYPE_UINT32, &[1]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.expert_slots = env.view(slots_buffer, KESTREL_DTYPE_UINT32, &[1, 2]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut bad = args;
    bad.pool = ptr::null_mut();
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let wrong_layout_pool = create_expert_pool(
        &env,
        experts as u32,
        (2 * intermediate) as u32,
        hidden as u32,
        hidden as u32,
        (intermediate + 1) as u32,
        kind,
        group,
    );
    let mut bad = args;
    bad.pool = wrong_layout_pool;
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(destroy_expert_pool(&env, wrong_layout_pool), KESTREL_OK);

    let sparse_pool = create_expert_pool(
        &env,
        experts as u32,
        (2 * intermediate) as u32,
        hidden as u32,
        hidden as u32,
        intermediate as u32,
        kind,
        group,
    );
    assert_eq!(
        upload_expert_pool_slot(&env, sparse_pool, 0, &gate_up, &down),
        KESTREL_OK
    );
    let missing_idx_buffer = env.upload_u32(&[1]);
    let mut bad = args;
    bad.pool = sparse_pool;
    bad.selected_idx = env.view(
        missing_idx_buffer,
        KESTREL_DTYPE_UINT32,
        &[tokens as u64, top_k as u64],
    );
    bad.expert_slots = env.view(slots_buffer, KESTREL_DTYPE_UINT32, &[experts as u64]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let out_of_bounds_slots = env.upload_u32(&[2u32, 0u32]);
    let mut bad = args;
    bad.pool = sparse_pool;
    bad.expert_slots = env.view(out_of_bounds_slots, KESTREL_DTYPE_UINT32, &[experts as u64]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(destroy_expert_pool(&env, sparse_pool), KESTREL_OK);

    let mut bad = args;
    bad.shared_down = ptr::null_mut();
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.shared_gate_up = ptr::null_mut();
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.shared_gate_up = ptr::null_mut();
    bad.shared_down = ptr::null_mut();
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let wrong_shared_up = env.prepare_weight(
        &model_values(2, hidden as u32, 607),
        [2, hidden as u64],
        KESTREL_DTYPE_F32,
    );
    let mut bad = args;
    bad.shared_gate_up = wrong_shared_up;
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let wrong_shared_down = env.prepare_weight(
        &model_values(hidden as u32, hidden as u32, 608),
        [hidden as u64, hidden as u64],
        KESTREL_DTYPE_F32,
    );
    let mut bad = args;
    bad.shared_down = wrong_shared_down;
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let wrong_shared_gate = env.prepare_weight(
        &model_values(2, hidden as u32, 609),
        [2, hidden as u64],
        KESTREL_DTYPE_F32,
    );
    let mut bad = args;
    bad.shared_gate_weight = wrong_shared_gate;
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );

    let (second_ctx, second_stream) = create_secondary_context_stream(&env);
    assert_eq!(
        unsafe { forward(env.ctx, second_stream, &args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { forward(second_ctx, env.stream, &args) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut secondary_pool = ptr::null_mut();
    let create = env.api.expert_pool_create.expect("expert_pool_create");
    assert_eq!(
        unsafe {
            create(
                second_ctx,
                experts as u32,
                (2 * intermediate) as u32,
                hidden as u32,
                hidden as u32,
                intermediate as u32,
                kind,
                group,
                &mut secondary_pool,
            )
        },
        KESTREL_OK
    );
    let mut bad = args;
    bad.pool = secondary_pool;
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { (env.api.expert_pool_destroy.expect("expert_pool_destroy"))(secondary_pool) },
        KESTREL_OK
    );
    let mut secondary_buffer = ptr::null_mut();
    assert_eq!(
        unsafe {
            (env.api.buffer_alloc.expect("buffer_alloc"))(second_ctx, 8, &mut secondary_buffer)
        },
        KESTREL_OK
    );
    let mut bad = args;
    bad.selected_prob = env.view(secondary_buffer, KESTREL_DTYPE_F32, &[1, top_k as u64]);
    assert_eq!(
        unsafe { forward(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { (env.api.buffer_free.expect("buffer_free"))(secondary_buffer) },
        KESTREL_OK
    );
    destroy_secondary_context_stream(&env, second_ctx, second_stream);
    assert_eq!(destroy_expert_pool(&env, pool), KESTREL_OK);
}
