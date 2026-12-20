use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;
use kestrel_model_qwen4_ext::{
    KESTREL_GDN_FLAG_SIGMOID_GATE, KestrelGdnCoreArgs, KestrelHyperConnectionPostArgs,
    KestrelHyperConnectionPreArgs, KestrelPleForwardArgs,
};

use crate::test_util::TestEnv;

fn expect_status(actual: KestrelStatus, expected: KestrelStatus, label: &str) {
    assert_eq!(actual, expected, "{label}: status mismatch");
}

#[test]
fn gdn_core_validation_and_zero_tokens() {
    let mut env = TestEnv::new();
    let qkv = env.upload_f32(&[0.5; 12], KESTREL_DTYPE_F32);
    let z = env.upload_f32(&[0.5; 4], KESTREL_DTYPE_F32);
    let b = env.upload_f32(&[0.5; 4], KESTREL_DTYPE_F32);
    let a = env.upload_f32(&[0.5; 4], KESTREL_DTYPE_F32);
    let conv_weight = env.upload_f32(&[0.25; 6], KESTREL_DTYPE_F32);
    let dt_bias = env.upload_f32(&[0.25], KESTREL_DTYPE_F32);
    let a_log = env.upload_f32(&[-0.25], KESTREL_DTYPE_F32);
    let norm_weight = env.upload_f32(&[1.0], KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(32);
    let conv_state = env.upload_f32(&[0.5, -0.5, 0.25, 0.0, -0.25, 0.75], KESTREL_DTYPE_F32);
    let ssm_state = env.upload_f32(&[0.25, -0.5], KESTREL_DTYPE_F32);
    let slots = env.upload_u32(&[0]);
    let lens = env.upload_u32(&[1]);
    let mut args = KestrelGdnCoreArgs::new();
    args.qkv = env.view(qkv, KESTREL_DTYPE_F32, &[1, 3]);
    args.z = env.view(z, KESTREL_DTYPE_F32, &[1, 1]);
    args.b = env.view(b, KESTREL_DTYPE_F32, &[1, 1]);
    args.a = env.view(a, KESTREL_DTYPE_F32, &[1, 1]);
    args.conv_weight = env.view(conv_weight, KESTREL_DTYPE_F32, &[3, 2]);
    args.dt_bias = env.view(dt_bias, KESTREL_DTYPE_F32, &[1]);
    args.a_log = env.view(a_log, KESTREL_DTYPE_F32, &[1]);
    args.norm_weight = env.view(norm_weight, KESTREL_DTYPE_F32, &[1]);
    args.out = env.view(out, KESTREL_DTYPE_F32, &[1, 1]);
    args.conv_state = env.view(conv_state, KESTREL_DTYPE_F32, &[2, 3, 1]);
    args.ssm_state = env.view(ssm_state, KESTREL_DTYPE_F32, &[2, 1, 1, 1]);
    args.seq_slots = env.view(slots, KESTREL_DTYPE_UINT32, &[1]);
    args.query_lens = env.view(lens, KESTREL_DTYPE_UINT32, &[1]);
    args.rms_eps = 1e-5;
    args.l2norm_eps = 1e-5;
    args.num_k_heads = 1;
    args.num_v_heads = 1;
    args.key_head_dim = 1;
    args.value_head_dim = 1;
    args.conv_kernel = 2;
    let op = env.qwen4_ops().gdn_core.expect("gdn_core");

    expect_status(
        unsafe { op(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG,
        "gdn null args",
    );
    let mut bad = args;
    bad.struct_size = (size_of::<KestrelGdnCoreArgs>() - 4) as u32;
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gdn short args",
    );
    let mut bad = args;
    bad.flags = KESTREL_GDN_FLAG_SIGMOID_GATE | 2;
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gdn unknown flag bit",
    );
    let mut bad = args;
    bad.qkv = env.view(qkv, KESTREL_DTYPE_F32, &[1, 2]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gdn qkv shape",
    );
    let z_f16 = env.upload_f32(&[0.5, 0.5], KESTREL_DTYPE_F16);
    let mut bad = args;
    bad.z = env.view(z_f16, KESTREL_DTYPE_F16, &[1, 1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gdn dtype mismatch",
    );
    let bias_f16 = env.upload_f32(&[0.25], KESTREL_DTYPE_F16);
    let mut bad = args;
    bad.dt_bias = env.view(bias_f16, KESTREL_DTYPE_F16, &[1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gdn dt_bias dtype",
    );
    let mut bad = args;
    bad.qkv = empty_tensor_view();
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gdn missing qkv",
    );
    let mut bad = args;
    bad.qkv.flags = 1;
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED,
        "gdn tensor view flags",
    );
    let mut bad = args;
    bad.num_k_heads = 2;
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gdn head divisibility",
    );
    let mut bad = args;
    bad.out = env.view(out, KESTREL_DTYPE_F32, &[1, 2]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gdn out shape",
    );
    let mut bad = args;
    bad.out = env.view(qkv, KESTREL_DTYPE_F32, &[1, 3]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gdn out alias",
    );
    let bad_slots = env.upload_u32(&[2]);
    let mut bad = args;
    bad.seq_slots = env.view(bad_slots, KESTREL_DTYPE_UINT32, &[1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gdn slot out of range",
    );
    let sum_lens = env.upload_u32(&[2]);
    let mut bad = args;
    bad.query_lens = env.view(sum_lens, KESTREL_DTYPE_UINT32, &[1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gdn query sum mismatch",
    );
    let dup_slots = env.upload_u32(&[0, 0]);
    let dup_lens = env.upload_u32(&[1, 1]);
    let mut bad = args;
    bad.qkv = env.view(qkv, KESTREL_DTYPE_F32, &[2, 3]);
    bad.z = env.view(z, KESTREL_DTYPE_F32, &[2, 1]);
    bad.b = env.view(b, KESTREL_DTYPE_F32, &[2, 1]);
    bad.a = env.view(a, KESTREL_DTYPE_F32, &[2, 1]);
    bad.out = env.view(out, KESTREL_DTYPE_F32, &[2, 1]);
    bad.seq_slots = env.view(dup_slots, KESTREL_DTYPE_UINT32, &[2]);
    bad.query_lens = env.view(dup_lens, KESTREL_DTYPE_UINT32, &[2]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gdn duplicate slots",
    );

    let zero_slots = env.upload_u32(&[0]);
    let zero_lens = env.upload_u32(&[0]);
    let conv_before = env.read_f32(conv_state, 6, KESTREL_DTYPE_F32);
    let ssm_before = env.read_f32(ssm_state, 2, KESTREL_DTYPE_F32);
    let mut zero = args;
    zero.qkv = env.view(qkv, KESTREL_DTYPE_F32, &[0, 3]);
    zero.z = env.view(z, KESTREL_DTYPE_F32, &[0, 1]);
    zero.b = env.view(b, KESTREL_DTYPE_F32, &[0, 1]);
    zero.a = env.view(a, KESTREL_DTYPE_F32, &[0, 1]);
    zero.out = env.view(out, KESTREL_DTYPE_F32, &[0, 1]);
    zero.seq_slots = env.view(zero_slots, KESTREL_DTYPE_UINT32, &[1]);
    zero.query_lens = env.view(zero_lens, KESTREL_DTYPE_UINT32, &[1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &zero) },
        KESTREL_OK,
        "gdn zero tokens",
    );
    assert_eq!(env.read_f32(conv_state, 6, KESTREL_DTYPE_F32), conv_before);
    assert_eq!(env.read_f32(ssm_state, 2, KESTREL_DTYPE_F32), ssm_before);
}

#[test]
fn hyper_connection_and_sigmoid_validation() {
    let mut env = TestEnv::new();
    let weight = env.prepare_weight(&[1.0], [1, 1], KESTREL_DTYPE_F32);
    let inject_weight = env.prepare_weight(&[0.5], [1, 1], KESTREL_DTYPE_F32);
    let wrong_weight = env.prepare_weight(&[1.0, 1.0], [2, 1], KESTREL_DTYPE_F32);
    let input = env.upload_f32(&[1.0], KESTREL_DTYPE_F32);
    let norm = env.upload_f32(&[1.0], KESTREL_DTYPE_F32);
    let mixed = env.alloc_buffer(16);
    let inject_out = env.alloc_buffer(16);
    let mut pre = KestrelHyperConnectionPreArgs::new();
    pre.input = env.view(input, KESTREL_DTYPE_F32, &[1, 1]);
    pre.norm_weight = env.view(norm, KESTREL_DTYPE_F32, &[1]);
    pre.down_weight = weight;
    pre.up_weight = weight;
    pre.inject_weight = inject_weight;
    pre.mixed_out = env.view(mixed, KESTREL_DTYPE_F32, &[1, 1]);
    pre.inject_out = env.view(inject_out, KESTREL_DTYPE_F32, &[1, 1]);
    pre.eps = 1e-5;
    pre.hc_count = 1;
    pre.hidden_size = 1;
    pre.lowrank = 1;
    let pre_op = env
        .qwen4_ops()
        .hyper_connection_pre
        .expect("hyper_connection_pre");
    expect_status(
        unsafe { pre_op(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG,
        "hc pre null args",
    );
    let mut bad = pre;
    bad.struct_size = (size_of::<KestrelHyperConnectionPreArgs>() - 4) as u32;
    expect_status(
        unsafe { pre_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "hc pre short args",
    );
    let mut bad = pre;
    bad.flags = 1;
    expect_status(
        unsafe { pre_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "hc pre flags",
    );
    for eps in [0.0, -1.0, f32::NAN] {
        let mut bad = pre;
        bad.eps = eps;
        expect_status(
            unsafe { pre_op(env.ctx, env.stream, &bad) },
            KESTREL_ERR_INVALID_ARG,
            "hc pre eps",
        );
    }
    let mut bad = pre;
    bad.inject_out = empty_tensor_view();
    expect_status(
        unsafe { pre_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "hc pre missing inject_out",
    );
    let mut bad = pre;
    bad.inject_weight = ptr::null_mut();
    expect_status(
        unsafe { pre_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "hc pre missing inject_weight",
    );
    let mut bad = pre;
    bad.down_weight = ptr::null_mut();
    expect_status(
        unsafe { pre_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "hc pre null down weight",
    );
    let mut bad = pre;
    bad.up_weight = wrong_weight;
    expect_status(
        unsafe { pre_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "hc pre weight shape",
    );
    let mut bad = pre;
    bad.inject_weight = ptr::null_mut();
    bad.inject_out = empty_tensor_view();
    bad.hc_count = 0;
    expect_status(
        unsafe { pre_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "hc pre zero hc",
    );
    let mut bad = pre;
    bad.input = env.view(input, KESTREL_DTYPE_F32, &[1, 2]);
    expect_status(
        unsafe { pre_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "hc pre input shape",
    );
    let norm_f16 = env.upload_f32(&[1.0], KESTREL_DTYPE_F16);
    let mut bad = pre;
    bad.norm_weight = env.view(norm_f16, KESTREL_DTYPE_F16, &[1]);
    expect_status(
        unsafe { pre_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "hc pre dtype mismatch",
    );
    let int_input = env.upload_i32(&[1]);
    let mut bad = pre;
    bad.input = env.view(int_input, KESTREL_DTYPE_INT32, &[1, 1]);
    expect_status(
        unsafe { pre_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED,
        "hc pre non-float",
    );

    let residual = env.upload_f32(&[1.0], KESTREL_DTYPE_F32);
    let block = env.upload_f32(&[2.0, 3.0], KESTREL_DTYPE_F32);
    let inject_w = env.upload_f32(&[0.5], KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(16);
    let mut post = KestrelHyperConnectionPostArgs::new();
    post.residual = env.view(residual, KESTREL_DTYPE_F32, &[1, 1]);
    post.block_out = env.view(block, KESTREL_DTYPE_F32, &[1, 1]);
    post.inject_w = env.view(inject_w, KESTREL_DTYPE_F32, &[1, 1]);
    post.out = env.view(out, KESTREL_DTYPE_F32, &[1, 1]);
    post.hc_count = 1;
    post.hidden_size = 1;
    let post_op = env
        .qwen4_ops()
        .hyper_connection_post
        .expect("hyper_connection_post");
    expect_status(
        unsafe { post_op(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG,
        "hc post null args",
    );
    let mut bad = post;
    bad.struct_size = (size_of::<KestrelHyperConnectionPostArgs>() - 4) as u32;
    expect_status(
        unsafe { post_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "hc post short args",
    );
    let mut bad = post;
    bad.flags = 1;
    expect_status(
        unsafe { post_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "hc post flags",
    );
    let mut bad = post;
    bad.block_out = env.view(block, KESTREL_DTYPE_F32, &[1, 2]);
    expect_status(
        unsafe { post_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "hc post block shape",
    );
    let mut bad = post;
    bad.residual = empty_tensor_view();
    expect_status(
        unsafe { post_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "hc post null residual",
    );
    let inject_f16 = env.upload_f32(&[0.5], KESTREL_DTYPE_F16);
    let mut bad = post;
    bad.inject_w = env.view(inject_f16, KESTREL_DTYPE_F16, &[1, 1]);
    expect_status(
        unsafe { post_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "hc post dtype mismatch",
    );

    let value = env.upload_f32(&[0.5, -1.0, 1.5, -0.25], KESTREL_DTYPE_F32);
    let gate = env.upload_f32(&[0.75, -0.25, 1.0, -1.5], KESTREL_DTYPE_F32);
    let sig_out = env.alloc_buffer(16);
    let mut sig = KestrelSigmoidMulArgs::new();
    sig.value = env.view(value, KESTREL_DTYPE_F32, &[2, 2]);
    sig.gate = env.view(gate, KESTREL_DTYPE_F32, &[2, 2]);
    sig.out = env.view(sig_out, KESTREL_DTYPE_F32, &[2, 2]);
    let sig_op = env.api.sigmoid_mul.expect("sigmoid_mul");
    expect_status(
        unsafe { sig_op(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG,
        "sigmoid null args",
    );
    let mut bad = sig;
    bad.struct_size = (size_of::<KestrelSigmoidMulArgs>() - 4) as u32;
    expect_status(
        unsafe { sig_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "sigmoid short args",
    );
    let mut bad = sig;
    bad.flags = 1;
    expect_status(
        unsafe { sig_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "sigmoid flags",
    );
    let mut bad = sig;
    bad.gate = env.view(gate, KESTREL_DTYPE_F32, &[4]);
    expect_status(
        unsafe { sig_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "sigmoid shape mismatch",
    );
    let gate_f16 = env.upload_f32(&[0.75, -0.25, 1.0, -1.5], KESTREL_DTYPE_F16);
    let mut bad = sig;
    bad.gate = env.view(gate_f16, KESTREL_DTYPE_F16, &[2, 2]);
    expect_status(
        unsafe { sig_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "sigmoid dtype mismatch",
    );
    let mut bad = sig;
    bad.value = empty_tensor_view();
    expect_status(
        unsafe { sig_op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "sigmoid null value",
    );
    let mut empty = sig;
    empty.value = env.view(value, KESTREL_DTYPE_F32, &[0, 2]);
    empty.gate = env.view(gate, KESTREL_DTYPE_F32, &[0, 2]);
    empty.out = env.view(sig_out, KESTREL_DTYPE_F32, &[0, 2]);
    expect_status(
        unsafe { sig_op(env.ctx, env.stream, &empty) },
        KESTREL_OK,
        "sigmoid empty",
    );
}

#[test]
fn moe_forward_validation_and_zero_tokens() {
    let mut env = TestEnv::new();
    let hidden = env.upload_f32(&[1.0, 0.5], KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(16);
    let router = env.prepare_weight(&[0.5, -0.5], [2, 1], KESTREL_DTYPE_F32);
    let gate_up = env.prepare_weight(&[1.0, 2.0], [2, 1], KESTREL_DTYPE_F32);
    let down = env.prepare_weight(&[1.5], [1, 1], KESTREL_DTYPE_F32);
    let shared_gate_up = env.prepare_weight(&[0.5, 0.25], [2, 1], KESTREL_DTYPE_F32);
    let shared_down = env.prepare_weight(&[1.0], [1, 1], KESTREL_DTYPE_F32);
    let shared_gate_weight = env.prepare_weight(&[0.25], [1, 1], KESTREL_DTYPE_F32);
    let wrong_router = env.prepare_weight(&[1.0], [1, 1], KESTREL_DTYPE_F32);
    let wrong_gate_up = env.prepare_weight(&[1.0], [1, 1], KESTREL_DTYPE_F32);
    let gate_ptrs = [gate_up, gate_up];
    let down_ptrs = [down, down];
    let null_gate_ptrs = [gate_up, ptr::null_mut()];
    let mut args = KestrelMoeForwardArgs::new();
    args.hidden = env.view(hidden, KESTREL_DTYPE_F32, &[1, 1]);
    args.out = env.view(out, KESTREL_DTYPE_F32, &[1, 1]);
    args.router_weight = router;
    args.expert_gate_up = gate_ptrs.as_ptr();
    args.expert_down = down_ptrs.as_ptr();
    args.shared_gate_up = shared_gate_up;
    args.shared_down = shared_down;
    args.shared_gate_weight = shared_gate_weight;
    args.num_experts = 2;
    args.top_k = 1;
    args.moe_intermediate_size = 1;
    args.shared_intermediate_size = 1;
    args.hidden_size = 1;
    let op = env.api.moe_forward.expect("moe_forward");
    expect_status(
        unsafe { op(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG,
        "moe null args",
    );
    let mut bad = args;
    bad.struct_size = (size_of::<KestrelMoeForwardArgs>() - 4) as u32;
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "moe short args",
    );
    let mut bad = args;
    bad.flags = 2;
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "moe unknown flag bit",
    );
    for mutate in [
        (|value: &mut KestrelMoeForwardArgs| value.top_k = 0) as fn(&mut KestrelMoeForwardArgs),
        |value| value.top_k = 3,
        |value| value.num_experts = 0,
        |value| value.moe_intermediate_size = 0,
        |value| value.hidden_size = 0,
    ] {
        let mut bad = args;
        mutate(&mut bad);
        expect_status(
            unsafe { op(env.ctx, env.stream, &bad) },
            KESTREL_ERR_INVALID_ARG,
            "moe geometry",
        );
    }
    let mut bad = args;
    bad.router_weight = ptr::null_mut();
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "moe null router",
    );
    let mut bad = args;
    bad.router_weight = wrong_router;
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "moe router shape",
    );
    let mut bad = args;
    bad.expert_gate_up = ptr::null();
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "moe null gate_up array",
    );
    let mut bad = args;
    bad.expert_down = ptr::null();
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "moe null down array",
    );
    let mut bad = args;
    bad.expert_gate_up = null_gate_ptrs.as_ptr();
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "moe null expert pointer",
    );
    let bad_gate_ptrs = [wrong_gate_up, gate_up];
    let mut bad = args;
    bad.expert_gate_up = bad_gate_ptrs.as_ptr();
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "moe expert weight shape",
    );
    let mut bad = args;
    bad.shared_down = ptr::null_mut();
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "moe shared unpaired",
    );
    let mut bad = args;
    bad.shared_gate_up = ptr::null_mut();
    bad.shared_down = ptr::null_mut();
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "moe shared gate weight without shared",
    );
    let mut bad = args;
    bad.out = env.view(hidden, KESTREL_DTYPE_F32, &[1, 1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "moe out alias hidden",
    );
    let mut bad = args;
    bad.out = env.view(out, KESTREL_DTYPE_F32, &[1, 2]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "moe out shape",
    );
    let out_f16 = env.upload_f32(&[0.0, 0.0], KESTREL_DTYPE_F16);
    let mut bad = args;
    bad.out = env.view(out_f16, KESTREL_DTYPE_F16, &[1, 1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "moe dtype mismatch",
    );
    let mut bad = args;
    bad.hidden = empty_tensor_view();
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "moe null hidden",
    );
    let mut zero = args;
    zero.hidden = env.view(hidden, KESTREL_DTYPE_F32, &[0, 1]);
    zero.out = env.view(out, KESTREL_DTYPE_F32, &[0, 1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &zero) },
        KESTREL_OK,
        "moe zero tokens",
    );
}

#[test]
fn ple_forward_validation_and_zero_tokens() {
    let mut env = TestEnv::new();
    let hyper = env.upload_f32(&[0.5, -0.5], KESTREL_DTYPE_F32);
    let ngrams = env.upload_u32(&[0]);
    let key = env.prepare_weight(&[1.0, 0.5], [2, 1], KESTREL_DTYPE_F32);
    let value = env.prepare_weight(&[0.5, 1.0], [2, 1], KESTREL_DTYPE_F32);
    let table = env.prepare_weight(&[0.5, -1.0, 1.5], [3, 1], KESTREL_DTYPE_F32);
    let wrong_key = env.prepare_weight(&[1.0], [1, 1], KESTREL_DTYPE_F32);
    let wrong_table = env.prepare_weight(
        &[0.5, -1.0, 1.5, 0.25, 0.5, -0.5],
        [3, 2],
        KESTREL_DTYPE_F32,
    );
    let norm_key = env.upload_f32(&[1.0, 0.5], KESTREL_DTYPE_F32);
    let norm_query = env.upload_f32(&[0.5, 1.0], KESTREL_DTYPE_F32);
    let norm_conv = env.upload_f32(&[1.0, 1.5], KESTREL_DTYPE_F32);
    let conv_weight = env.upload_f32(&[0.5, 1.0, -0.5, 0.25], KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(16);
    let conv_state = env.upload_f32(&[0.25, -0.25, 0.5, 0.0], KESTREL_DTYPE_F32);
    let slots = env.upload_u32(&[0]);
    let lens = env.upload_u32(&[1]);
    let mut args = KestrelPleForwardArgs::new();
    args.hyper = env.view(hyper, KESTREL_DTYPE_F32, &[1, 2]);
    args.ngram_rows = env.view(ngrams, KESTREL_DTYPE_UINT32, &[1, 1]);
    args.key_weight = key;
    args.value_weight = value;
    args.table_weight = table;
    args.norm_key = env.view(norm_key, KESTREL_DTYPE_F32, &[2]);
    args.norm_query = env.view(norm_query, KESTREL_DTYPE_F32, &[2]);
    args.norm_conv = env.view(norm_conv, KESTREL_DTYPE_F32, &[2]);
    args.conv_weight = env.view(conv_weight, KESTREL_DTYPE_F32, &[2, 2]);
    args.out = env.view(out, KESTREL_DTYPE_F32, &[1, 2]);
    args.conv_state = env.view(conv_state, KESTREL_DTYPE_F32, &[2, 2, 1]);
    args.seq_slots = env.view(slots, KESTREL_DTYPE_UINT32, &[1]);
    args.query_lens = env.view(lens, KESTREL_DTYPE_UINT32, &[1]);
    args.eps = 1e-5;
    args.hc_count = 1;
    args.hidden_size = 2;
    args.ngram_heads = 1;
    args.head_dim_per_ngram = 1;
    args.ple_conv_kernel = 2;
    args.conv_dilation = 1;
    let op = env.qwen4_ops().ple_forward.expect("ple_forward");
    expect_status(
        unsafe { op(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG,
        "ple null args",
    );
    let mut bad = args;
    bad.struct_size = (size_of::<KestrelPleForwardArgs>() - 4) as u32;
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple short args",
    );
    let mut bad = args;
    bad.flags = 1;
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple flags",
    );
    for mutate in [
        (|value: &mut KestrelPleForwardArgs| value.conv_dilation = 0)
            as fn(&mut KestrelPleForwardArgs),
        |value| value.ple_conv_kernel = 0,
        |value| value.hc_count = 0,
        |value| value.hidden_size = 0,
        |value| value.ngram_heads = 0,
        |value| value.head_dim_per_ngram = 0,
        |value| value.eps = f32::NAN,
    ] {
        let mut bad = args;
        mutate(&mut bad);
        expect_status(
            unsafe { op(env.ctx, env.stream, &bad) },
            KESTREL_ERR_INVALID_ARG,
            "ple dimensions",
        );
    }
    let bad_row = env.upload_u32(&[3]);
    let mut bad = args;
    bad.ngram_rows = env.view(bad_row, KESTREL_DTYPE_UINT32, &[1, 1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple ngram row out of range",
    );
    let ngram_f32 = env.upload_f32(&[0.0], KESTREL_DTYPE_F32);
    let mut bad = args;
    bad.ngram_rows = env.view(ngram_f32, KESTREL_DTYPE_F32, &[1, 1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple ngram dtype",
    );
    let two_ngrams = env.upload_u32(&[0, 1]);
    let mut bad = args;
    bad.ngram_rows = env.view(two_ngrams, KESTREL_DTYPE_UINT32, &[1, 2]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple ngram shape",
    );
    let bad_slot = env.upload_u32(&[2]);
    let mut bad = args;
    bad.seq_slots = env.view(bad_slot, KESTREL_DTYPE_UINT32, &[1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple slot out of range",
    );
    let bad_lens = env.upload_u32(&[2]);
    let mut bad = args;
    bad.query_lens = env.view(bad_lens, KESTREL_DTYPE_UINT32, &[1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple query sum mismatch",
    );
    let dup_slots = env.upload_u32(&[0, 0]);
    let dup_lens = env.upload_u32(&[0, 0]);
    let mut bad = args;
    bad.hyper = env.view(hyper, KESTREL_DTYPE_F32, &[0, 2]);
    bad.ngram_rows = env.view(ngrams, KESTREL_DTYPE_UINT32, &[0, 1]);
    bad.out = env.view(out, KESTREL_DTYPE_F32, &[0, 2]);
    bad.seq_slots = env.view(dup_slots, KESTREL_DTYPE_UINT32, &[2]);
    bad.query_lens = env.view(dup_lens, KESTREL_DTYPE_UINT32, &[2]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple duplicate slots",
    );
    let mut bad = args;
    bad.key_weight = wrong_key;
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple key weight shape",
    );
    let mut bad = args;
    bad.table_weight = wrong_table;
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple table weight shape",
    );
    let mut bad = args;
    bad.norm_key = env.view(norm_key, KESTREL_DTYPE_F32, &[1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple norm shape",
    );
    let mut bad = args;
    bad.conv_state = env.view(conv_state, KESTREL_DTYPE_F32, &[2, 2, 2]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple conv state shape",
    );
    let norm_f16 = env.upload_f32(&[1.0, 0.5], KESTREL_DTYPE_F16);
    let mut bad = args;
    bad.norm_conv = env.view(norm_f16, KESTREL_DTYPE_F16, &[2]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple dtype mismatch",
    );
    let mut bad = args;
    bad.value_weight = ptr::null_mut();
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple null weight",
    );
    let mut bad = args;
    bad.out = env.view(out, KESTREL_DTYPE_F32, &[1, 2]);
    bad.hyper = env.view(hyper, KESTREL_DTYPE_F32, &[1, 1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "ple hyper shape",
    );

    let zero_lens = env.upload_u32(&[0]);
    let state_before = env.read_f32(conv_state, 4, KESTREL_DTYPE_F32);
    let mut zero = args;
    zero.hyper = env.view(hyper, KESTREL_DTYPE_F32, &[0, 2]);
    zero.ngram_rows = env.view(ngrams, KESTREL_DTYPE_UINT32, &[0, 1]);
    zero.out = env.view(out, KESTREL_DTYPE_F32, &[0, 2]);
    zero.query_lens = env.view(zero_lens, KESTREL_DTYPE_UINT32, &[1]);
    expect_status(
        unsafe { op(env.ctx, env.stream, &zero) },
        KESTREL_OK,
        "ple zero tokens",
    );
    assert_eq!(env.read_f32(conv_state, 4, KESTREL_DTYPE_F32), state_before);
}
