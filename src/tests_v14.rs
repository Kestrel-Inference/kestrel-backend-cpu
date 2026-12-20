use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;
use kestrel_model_dflash2_ext::{
    KestrelDflash2AttentionArgs, KestrelDflash2ConvArgs, KestrelDflash2SelectorArgs,
};

use crate::test_util::TestEnv;

fn expect_status(actual: KestrelStatus, expected: KestrelStatus, label: &str) {
    assert_eq!(actual, expected, "{label}: status mismatch");
}

#[test]
fn dflash2_conv_validates_and_computes_block_local_output() {
    let mut env = TestEnv::new();
    let input = env.upload_f32(&vec![1.0; 8 * 32], KESTREL_DTYPE_F32);
    let delta = env.upload_f32(&vec![0.0; 8 * 8], KESTREL_DTYPE_F32);
    let base = env.upload_f32(&[1.0; 4 * 32], KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(8 * 32 * 4);
    let mut args = KestrelDflash2ConvArgs::new();
    args.input = env.view(input, KESTREL_DTYPE_F32, &[8, 32]);
    args.delta = env.view(delta, KESTREL_DTYPE_F32, &[8, 8]);
    args.base_kernel = env.view(base, KESTREL_DTYPE_F32, &[2, 2, 32]);
    args.out = env.view(out, KESTREL_DTYPE_F32, &[8, 32]);
    args.hidden_size = 32;
    args.group_size = 16;
    args.kernel_size = 2;
    args.block_size = 4;
    args.side = 0;
    let call = env.dflash2_ops().dflash2_conv.expect("dflash2_conv");
    expect_status(
        unsafe { call(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG,
        "conv null args",
    );
    expect_status(
        unsafe { call(env.ctx, env.stream, &args) },
        KESTREL_OK,
        "conv valid args",
    );
    let values = env.read_f32(out, 8 * 32, KESTREL_DTYPE_F32);
    for block in 0..2 {
        for row in 0..4 {
            let expected = if row == 0 { 1.0 } else { 2.0 };
            for channel in 0..32 {
                let actual = values[(block * 4 + row) * 32 + channel];
                assert!(
                    (actual - expected).abs() < 1e-6,
                    "conv block {block} row {row} channel {channel}: {actual} != {expected}"
                );
            }
        }
    }

    let mut bad = args;
    bad.struct_size = (size_of::<KestrelDflash2ConvArgs>() - 4) as u32;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "conv truncated args",
    );
    let mut bad = args;
    bad.flags = 1;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "conv flags",
    );
    let mut bad = args;
    bad.kernel_size = 4;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED,
        "conv kernel_size unsupported",
    );
    let mut bad = args;
    bad.side = 2;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "conv side range",
    );
    let mut bad = args;
    bad.block_size = 3;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "conv block multiple",
    );
    let mut bad = args;
    bad.out = args.input;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "conv in-place alias rejected",
    );
    let delta_f16 = env.upload_f32(&vec![0.0; 8 * 8], KESTREL_DTYPE_F16);
    let mut bad = args;
    bad.delta = env.view(delta_f16, KESTREL_DTYPE_F16, &[8, 8]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "conv dtype mismatch",
    );
    let mut bad = args;
    bad.delta = env.view(delta, KESTREL_DTYPE_F32, &[8, 16]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "conv delta width",
    );
}

#[test]
fn dflash2_attention_validates_and_matches_windowed_average() {
    let mut env = TestEnv::new();
    let q = env.upload_f32(&[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], KESTREL_DTYPE_F32);
    let k_cache = env.upload_f32(&[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], KESTREL_DTYPE_F32);
    let v_values: Vec<f32> = (0..4).flat_map(|slot| [slot as f32, 0.0]).collect();
    let v_cache = env.upload_f32(&v_values, KESTREL_DTYPE_F32);
    let positions = env.upload_u32(&[2, 3]);
    let out = env.alloc_buffer(2 * 2 * 2 * 4);
    let mut args = KestrelDflash2AttentionArgs::new();
    args.q = env.view(q, KESTREL_DTYPE_F32, &[2, 2, 2]);
    args.k_cache = env.view(k_cache, KESTREL_DTYPE_F32, &[4, 1, 2]);
    args.v_cache = env.view(v_cache, KESTREL_DTYPE_F32, &[4, 1, 2]);
    args.out = env.view(out, KESTREL_DTYPE_F32, &[2, 2, 2]);
    args.positions = env.view(positions, KESTREL_DTYPE_UINT32, &[2]);
    args.softmax_scale = 1.0;
    args.window_left = 2;
    args.ring_size = 4;
    args.num_q_heads = 2;
    args.num_kv_heads = 1;
    args.head_dim = 2;
    args.block_size = 2;
    let call = env
        .dflash2_ops()
        .dflash2_attention
        .expect("dflash2_attention");
    expect_status(
        unsafe { call(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG,
        "attention null args",
    );
    expect_status(
        unsafe { call(env.ctx, env.stream, &args) },
        KESTREL_OK,
        "attention valid args",
    );
    let values = env.read_f32(out, 8, KESTREL_DTYPE_F32);
    // Row 0 at pos 2 sees slots 0,1,2 -> mean V 1; row 1 at pos 3 sees 1,2,3 -> mean 2.
    for head in 0..2 {
        assert!((values[head * 2] - 1.0).abs() < 1e-6);
        assert!((values[head * 2 + 1]).abs() < 1e-2);
        assert!((values[(2 + head) * 2] - 2.0).abs() < 1e-6);
        assert!((values[(2 + head) * 2 + 1]).abs() < 1e-2);
    }
    let mut bad = args;
    bad.struct_size = (size_of::<KestrelDflash2AttentionArgs>() - 4) as u32;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "attention truncated args",
    );
    let mut bad = args;
    bad.flags = 1;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "attention flags",
    );
    let mut bad = args;
    bad.block_size = 3;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "attention T equals block_size required",
    );
    let bad_positions = env.upload_u32(&[2, 4]);
    let mut bad = args;
    bad.positions = env.view(bad_positions, KESTREL_DTYPE_UINT32, &[2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "attention positions contiguous",
    );
    let mut bad = args;
    bad.num_q_heads = 3;
    bad.q = env.view(q, KESTREL_DTYPE_F32, &[2, 3, 2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "attention GQA divisibility",
    );
    let mut bad = args;
    bad.out = args.q;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "attention out alias rejected",
    );
    let v_f16 = env.upload_f32(&v_values, KESTREL_DTYPE_F16);
    let mut bad = args;
    bad.v_cache = env.view(v_f16, KESTREL_DTYPE_F16, &[4, 1, 2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "attention dtype mismatch",
    );
}

#[test]
fn topk_validates_and_orders_with_deterministic_ties() {
    let mut env = TestEnv::new();
    let values = [0.5_f32, 2.0, 1.0, 2.0, -1.0, 1.0, 1.0, 1.0, 0.0, 3.0];
    let logits = env.upload_f32(&values, KESTREL_DTYPE_F32);
    let out_indices = env.alloc_buffer(2 * 3 * 4);
    let out_values = env.alloc_buffer(2 * 3 * 4);
    let mut args = KestrelTopkArgs::new();
    args.logits = env.view(logits, KESTREL_DTYPE_F32, &[2, 5]);
    args.out_indices = env.view(out_indices, KESTREL_DTYPE_UINT32, &[2, 3]);
    args.out_values = env.view(out_values, KESTREL_DTYPE_F32, &[2, 3]);
    args.rows = 2;
    args.vocab = 5;
    args.k = 3;
    let call = env.api.topk.expect("topk");
    expect_status(
        unsafe { call(env.ctx, env.stream, &args) },
        KESTREL_OK,
        "topk valid args",
    );
    let index_bytes = env.read_bytes(out_indices, 6 * 4);
    let (index_chunks, _) = index_bytes.as_chunks::<4>();
    assert_eq!(
        index_chunks
            .iter()
            .map(|chunk| u32::from_ne_bytes(*chunk))
            .collect::<Vec<u32>>(),
        vec![1, 3, 2, 4, 0, 1]
    );
    let read_values = env.read_f32(out_values, 6, KESTREL_DTYPE_F32);
    assert_eq!(read_values, vec![2.0, 2.0, 1.0, 3.0, 1.0, 1.0]);

    let absent = KestrelTopkArgs {
        out_values: empty_tensor_view(),
        ..args
    };
    expect_status(
        unsafe { call(env.ctx, env.stream, &absent) },
        KESTREL_OK,
        "topk optional values absent",
    );
    let mut bad = args;
    bad.struct_size = (size_of::<KestrelTopkArgs>() - 4) as u32;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "topk truncated args",
    );
    let mut bad = args;
    bad.flags = 1;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "topk flags",
    );
    let mut bad = args;
    bad.k = 0;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "topk k zero",
    );
    let mut bad = args;
    bad.vocab = 6;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "topk scalar shape mismatch",
    );
    let mut bad = args;
    bad.out_indices = env.view(out_indices, KESTREL_DTYPE_INT32, &[2, 3]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "topk indices dtype",
    );
    let mut bad = args;
    bad.out_values = env.view(out_values, KESTREL_DTYPE_F32, &[2, 2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "topk values shape",
    );
}

fn selector_env(env: &mut TestEnv) -> (*mut KestrelPreparedWeight, *mut KestrelPreparedWeight) {
    let pred = [0.2_f32, 0.4, 0.1, -0.3, -0.5, 0.6, 0.7, -0.2, -0.1, 0.3];
    let succ = [0.3_f32, 0.1, -0.2, 0.5, 0.4, -0.6, -0.3, 0.2, 0.6, 0.7];
    let pred_weight = env.prepare_weight(&pred, [5, 2], KESTREL_DTYPE_F32);
    let succ_weight = env.prepare_weight(&succ, [5, 2], KESTREL_DTYPE_F32);
    (pred_weight, succ_weight)
}

#[test]
fn dflash2_selector_greedy_and_sampling() {
    let mut env = TestEnv::new();
    let (pred_weight, succ_weight) = selector_env(&mut env);
    let hidden = env.upload_f32(&[1.0, 2.0, 0.5, -1.0], KESTREL_DTYPE_F32);
    let candidates = env.upload_u32(&[0, 1, 2, 2, 3, 4]);
    let unary = env.upload_f32(&[1.0, 2.0, 3.0, 0.5, 0.25, 0.0], KESTREL_DTYPE_F32);
    let uniforms = env.upload_f32(&[0.31, 0.72], KESTREL_DTYPE_F32);
    let proposals = env.alloc_buffer(2 * 4);
    let out_q = env.alloc_buffer(2 * 3 * 4);
    let mut args = KestrelDflash2SelectorArgs::new();
    args.hidden_proj = env.view(hidden, KESTREL_DTYPE_F32, &[2, 2]);
    args.candidate_ids = env.view(candidates, KESTREL_DTYPE_UINT32, &[2, 3]);
    args.unary_logits = env.view(unary, KESTREL_DTYPE_F32, &[2, 3]);
    args.predecessor_codebook = pred_weight;
    args.successor_codebook = succ_weight;
    args.out_proposals = env.view(proposals, KESTREL_DTYPE_UINT32, &[2]);
    args.out_q = env.view(out_q, KESTREL_DTYPE_F32, &[2, 3]);
    args.uniforms = empty_tensor_view();
    args.anchor_id = 1;
    args.temperature = 0.0;
    args.rows = 2;
    args.topk = 3;
    args.rank = 2;
    args.vocab = 5;
    let call = env
        .dflash2_ops()
        .dflash2_selector
        .expect("dflash2_selector");
    expect_status(
        unsafe { call(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG,
        "selector null args",
    );
    expect_status(
        unsafe { call(env.ctx, env.stream, &args) },
        KESTREL_OK,
        "selector greedy",
    );
    let proposal_bytes = env.read_bytes(proposals, 2 * 4);
    let (proposal_chunks, _) = proposal_bytes.as_chunks::<4>();
    assert_eq!(
        proposal_chunks
            .iter()
            .map(|chunk| u32::from_ne_bytes(*chunk))
            .collect::<Vec<u32>>(),
        vec![2, 2]
    );
    assert_eq!(
        env.read_f32(out_q, 6, KESTREL_DTYPE_F32),
        vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    );

    let args = KestrelDflash2SelectorArgs {
        uniforms: env.view(uniforms, KESTREL_DTYPE_F32, &[2]),
        temperature: 1.0,
        ..args
    };
    expect_status(
        unsafe { call(env.ctx, env.stream, &args) },
        KESTREL_OK,
        "selector sampling",
    );
    let proposal_bytes = env.read_bytes(proposals, 2 * 4);
    let (proposal_chunks, _) = proposal_bytes.as_chunks::<4>();
    assert_eq!(
        proposal_chunks
            .iter()
            .map(|chunk| u32::from_ne_bytes(*chunk))
            .collect::<Vec<u32>>(),
        vec![2, 3]
    );
    let q_values = env.read_f32(out_q, 6, KESTREL_DTYPE_F32);
    for row in q_values.as_chunks::<3>().0 {
        let sum: f32 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "q row sum {sum}");
    }
    assert!((q_values[0] - 0.0695).abs() < 1e-2);
    assert!((q_values[4] - 0.3123).abs() < 1e-2);

    let mut no_q = KestrelDflash2SelectorArgs {
        out_q: empty_tensor_view(),
        ..args
    };
    expect_status(
        unsafe { call(env.ctx, env.stream, &no_q) },
        KESTREL_OK,
        "selector optional out_q absent",
    );
    no_q.out_q = args.out_q;
    no_q.uniforms = empty_tensor_view();
    expect_status(
        unsafe { call(env.ctx, env.stream, &no_q) },
        KESTREL_ERR_INVALID_ARG,
        "selector sampling requires uniforms",
    );

    let mut bad = args;
    bad.struct_size = (size_of::<KestrelDflash2SelectorArgs>() - 4) as u32;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "selector truncated args",
    );
    let mut bad = args;
    bad.flags = 1;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "selector flags",
    );
    let mut bad = args;
    bad.predecessor_codebook = ptr::null_mut();
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "selector null codebook",
    );
    let mut bad = args;
    bad.anchor_id = 5;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "selector anchor out of vocab",
    );
    let bad_candidates = env.upload_u32(&[0, 1, 5, 2, 3, 4]);
    let mut bad = args;
    bad.candidate_ids = env.view(bad_candidates, KESTREL_DTYPE_UINT32, &[2, 3]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "selector candidate id out of vocab",
    );
    let bad_uniforms = env.upload_f32(&[0.31, 1.0], KESTREL_DTYPE_F32);
    let mut bad = args;
    bad.uniforms = env.view(bad_uniforms, KESTREL_DTYPE_F32, &[2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "selector uniform out of range",
    );
    let wrong_hidden = env.upload_f32(&[1.0, 2.0], KESTREL_DTYPE_F32);
    let mut bad = args;
    bad.hidden_proj = env.view(wrong_hidden, KESTREL_DTYPE_F32, &[1, 2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "selector hidden_proj shape",
    );
    let mut bad = args;
    bad.out_proposals = args.unary_logits;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "selector output alias",
    );
    let mut bad = args;
    bad.out_q = args.unary_logits;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "selector out_q alias",
    );
    let mut bad = args;
    bad.rank = 3;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "selector rank mismatch with codebook",
    );
}
