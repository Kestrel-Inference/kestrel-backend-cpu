use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;
use kestrel_model_qwen4_ext::{
    KESTREL_QSA_INDEXER_FLAG_INTERLEAVED, KestrelQsaAttentionArgs, KestrelQsaIndexerArgs,
};

use crate::test_util::TestEnv;

fn expect_status(actual: KestrelStatus, expected: KestrelStatus, label: &str) {
    assert_eq!(actual, expected, "{label}: status mismatch");
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn indexer_args(
    env: &TestEnv,
    q: *mut KestrelBuffer,
    k_raw: *mut KestrelBuffer,
    k_norm: *mut KestrelBuffer,
    positions: *mut KestrelBuffer,
    cache: *mut KestrelBuffer,
    seq_slots: *mut KestrelBuffer,
    seq_lens: *mut KestrelBuffer,
    query_lens: *mut KestrelBuffer,
    pooled: *mut KestrelBuffer,
    tail: *mut KestrelBuffer,
    tail_pos: *mut KestrelBuffer,
    selected: *mut KestrelBuffer,
) -> KestrelQsaIndexerArgs {
    let mut args = KestrelQsaIndexerArgs::new();
    args.q = env.view(q, KESTREL_DTYPE_F32, &[2, 1, 2]);
    args.k_raw = env.view(k_raw, KESTREL_DTYPE_F32, &[2, 1, 2]);
    args.k_norm = env.view(k_norm, KESTREL_DTYPE_F32, &[2]);
    args.positions = env.view(positions, KESTREL_DTYPE_UINT32, &[2]);
    args.cos_sin_cache = env.view(cache, KESTREL_DTYPE_F32, &[4, 2]);
    args.seq_slots = env.view(seq_slots, KESTREL_DTYPE_UINT32, &[1]);
    args.seq_lens = env.view(seq_lens, KESTREL_DTYPE_UINT32, &[1]);
    args.query_lens = env.view(query_lens, KESTREL_DTYPE_UINT32, &[1]);
    args.pooled_keys = env.view(pooled, KESTREL_DTYPE_F32, &[1, 2, 1, 2]);
    args.tail_keys = env.view(tail, KESTREL_DTYPE_F32, &[1, 2, 1, 2]);
    args.tail_group_start_pos = env.view(tail_pos, KESTREL_DTYPE_UINT32, &[1]);
    args.selected_out = env.view(selected, KESTREL_DTYPE_INT32, &[2, 3]);
    args.eps = 1e-5;
    args.rotary_dim = 2;
    args.num_heads = 1;
    args.kv_heads = 1;
    args.head_dim = 2;
    args.compress_ratio = 2;
    args.budget = 2;
    args
}

#[test]
fn qsa_indexer_and_attention_validation_paths() {
    let mut env = TestEnv::new();
    let q = env.upload_f32(&[0.25; 4], KESTREL_DTYPE_F32);
    let k_raw = env.upload_f32(&[0.5; 4], KESTREL_DTYPE_F32);
    let k_norm = env.upload_f32(&[1.0, 1.0], KESTREL_DTYPE_F32);
    let positions = env.upload_u32(&[0, 1]);
    let cache = env.upload_f32(&[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], KESTREL_DTYPE_F32);
    let seq_slots = env.upload_u32(&[0]);
    let seq_lens = env.upload_u32(&[2]);
    let query_lens = env.upload_u32(&[2]);
    let pooled = env.upload_f32(&[0.0; 8], KESTREL_DTYPE_F32);
    let tail = env.upload_f32(&[0.0; 4], KESTREL_DTYPE_F32);
    let tail_pos = env.upload_u32(&[0]);
    let selected = env.alloc_buffer(2 * 3 * 4);
    let args = indexer_args(
        &env, q, k_raw, k_norm, positions, cache, seq_slots, seq_lens, query_lens, pooled, tail,
        tail_pos, selected,
    );
    let indexer = env.qwen4_qsa_ops().qsa_indexer.expect("qsa_indexer");
    expect_status(
        unsafe { indexer(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG,
        "indexer null args",
    );
    expect_status(
        unsafe { indexer(env.ctx, env.stream, &args) },
        KESTREL_OK,
        "indexer valid minimal args",
    );
    let mut bad = args;
    bad.struct_size = (size_of::<KestrelQsaIndexerArgs>() - 4) as u32;
    expect_status(
        unsafe { indexer(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "indexer truncated args",
    );
    let mut bad = args;
    bad.flags = KESTREL_QSA_INDEXER_FLAG_INTERLEAVED | 2;
    expect_status(
        unsafe { indexer(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "indexer unknown flags",
    );
    let bad_positions_buffer = env.upload_u32(&[0, 9]);
    let mut bad = args;
    bad.positions = env.view(bad_positions_buffer, KESTREL_DTYPE_UINT32, &[2]);
    expect_status(
        unsafe { indexer(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "indexer position out of cache",
    );
    let mut bad = args;
    bad.selected_out = env.view(selected, KESTREL_DTYPE_INT32, &[2, 4]);
    expect_status(
        unsafe { indexer(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "indexer selected shape",
    );
    let f16_norm = env.upload_f32(&[1.0, 1.0], KESTREL_DTYPE_F16);
    let mut bad = args;
    bad.k_norm = env.view(f16_norm, KESTREL_DTYPE_F16, &[2]);
    expect_status(
        unsafe { indexer(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "indexer dtype mismatch",
    );
    let mut bad = args;
    bad.pooled_keys = env.view(pooled, KESTREL_DTYPE_F32, &[1, 8]);
    expect_status(
        unsafe { indexer(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "indexer pooled rank",
    );

    let q_attn = env.upload_f32(&[0.25; 8], KESTREL_DTYPE_F32);
    let k_cache = env.upload_f32(&[0.5; 8], KESTREL_DTYPE_F32);
    let v_cache = env.upload_f32(&[0.75; 8], KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(8 * 4);
    let block_table = env.upload_i32(&[0]);
    let seq_lens = env.upload_u32(&[2]);
    let query_lens = env.upload_u32(&[1]);
    let selected = env.upload_i32(&[0]);
    let mut attention_args = KestrelQsaAttentionArgs::new();
    attention_args.q = env.view(q_attn, KESTREL_DTYPE_F32, &[2, 2, 2]);
    attention_args.k_cache = env.view(k_cache, KESTREL_DTYPE_F32, &[1, 2, 2, 2]);
    attention_args.v_cache = env.view(v_cache, KESTREL_DTYPE_F32, &[1, 2, 2, 2]);
    attention_args.out = env.view(out, KESTREL_DTYPE_F32, &[2, 2, 2]);
    attention_args.block_table = env.view(block_table, KESTREL_DTYPE_INT32, &[1, 1]);
    attention_args.seq_lens = env.view(seq_lens, KESTREL_DTYPE_UINT32, &[1]);
    attention_args.query_lens = env.view(query_lens, KESTREL_DTYPE_UINT32, &[1]);
    attention_args.selected_indices = env.view(selected, KESTREL_DTYPE_INT32, &[2, 1]);
    attention_args.softmax_scale = 0.5;
    attention_args.num_q_heads = 2;
    attention_args.num_kv_heads = 2;
    attention_args.head_dim = 2;
    attention_args.block_size = 2;
    let attention = env.qwen4_qsa_ops().qsa_attention.expect("qsa_attention");
    expect_status(
        unsafe { attention(env.ctx, env.stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG,
        "attention query_lens mismatch",
    );
    let query_lens_two = env.upload_u32(&[1, 1]);
    attention_args.query_lens = env.view(query_lens_two, KESTREL_DTYPE_UINT32, &[2]);
    expect_status(
        unsafe { attention(env.ctx, env.stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG,
        "attention seq metadata mismatch",
    );
    let seq_lens_two = env.upload_u32(&[2, 2]);
    let two_blocks = env.upload_i32(&[0, 0]);
    attention_args.seq_lens = env.view(seq_lens_two, KESTREL_DTYPE_UINT32, &[2]);
    attention_args.block_table = env.view(two_blocks, KESTREL_DTYPE_INT32, &[2, 1]);
    expect_status(
        unsafe { attention(env.ctx, env.stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG,
        "attention out-of-range block table",
    );
    let mut bad = attention_args;
    bad.flags = 1;
    expect_status(
        unsafe { attention(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "attention flags",
    );
    let mut bad = attention_args;
    bad.selected_indices = env.view(selected, KESTREL_DTYPE_INT32, &[1, 1]);
    expect_status(
        unsafe { attention(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "attention selected rows",
    );
}
