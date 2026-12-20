// SPDX-License-Identifier: Apache-2.0

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;
use kestrel_model_qwen4_ext::{KestrelPleEmbeddedArgs, KestrelPleForwardArgs};

use crate::test_util::TestEnv;

fn pattern(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| (((index * 5 + seed) % 13) as f32) * 0.25 - 1.0)
        .collect()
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

fn call_ple_embedded(env: &TestEnv, args: &KestrelPleEmbeddedArgs) -> KestrelStatus {
    let op = env
        .qwen4_ops()
        .ple_forward_embedded
        .expect("ple_forward_embedded");
    unsafe { op(env.ctx, env.stream, args) }
}

fn expect_status(
    env: &TestEnv,
    args: &KestrelPleEmbeddedArgs,
    expected: KestrelStatus,
    label: &str,
) {
    assert_eq!(call_ple_embedded(env, args), expected, "{label}");
}

#[test]
fn ple_embedded_matches_ple_forward_multihead_and_alias() {
    let mut env = TestEnv::new();
    let hc = 2usize;
    let hidden = 2usize;
    let channel = hc * hidden;
    let ngram_heads = 2usize;
    let head_dim = 2usize;
    let embed_dim = ngram_heads * head_dim;
    let tokens = 3usize;
    let num_slots = 2usize;
    let kernel = 2usize;
    let dilation = 1usize;
    let history = (kernel - 1) * dilation;
    let vocab_rows = 5usize;

    let key_values = pattern(channel * embed_dim, 1);
    let value_values = pattern(hidden * embed_dim, 2);
    let table_values = pattern(vocab_rows * head_dim, 3);
    let norm_key_values = pattern(channel, 4);
    let norm_query_values = pattern(channel, 5);
    let norm_conv_values = pattern(channel, 6);
    let conv_weight_values = pattern(channel * kernel, 7);
    let hyper_values = pattern(tokens * channel, 8);
    let conv_state_init = pattern(num_slots * channel * history, 9);
    let ngrams = [1u32, 4, 0, 2, 3, 3];
    let slots = [0u32, 1];
    let lens = [2u32, 1];

    let key_weight = env.prepare_weight(
        &key_values,
        [channel as u64, embed_dim as u64],
        KESTREL_DTYPE_F32,
    );
    let value_weight = env.prepare_weight(
        &value_values,
        [hidden as u64, embed_dim as u64],
        KESTREL_DTYPE_F32,
    );
    let table_weight = env.prepare_weight(
        &table_values,
        [vocab_rows as u64, head_dim as u64],
        KESTREL_DTYPE_F32,
    );

    let norm_key_buf = env.upload_f32(&norm_key_values, KESTREL_DTYPE_F32);
    let norm_query_buf = env.upload_f32(&norm_query_values, KESTREL_DTYPE_F32);
    let norm_conv_buf = env.upload_f32(&norm_conv_values, KESTREL_DTYPE_F32);
    let conv_weight_buf = env.upload_f32(&conv_weight_values, KESTREL_DTYPE_F32);

    let forward_hyper = env.upload_f32(&hyper_values, KESTREL_DTYPE_F32);
    let ngram_buf = env.upload_u32(&ngrams);
    let forward_out = env.alloc_buffer((tokens * channel * 4) as u64);
    let forward_state = env.upload_f32(&conv_state_init, KESTREL_DTYPE_F32);
    let forward_slots = env.upload_u32(&slots);
    let forward_lens = env.upload_u32(&lens);
    let mut forward = KestrelPleForwardArgs::new();
    forward.hyper = env.view(
        forward_hyper,
        KESTREL_DTYPE_F32,
        &[tokens as u64, channel as u64],
    );
    forward.ngram_rows = env.view(
        ngram_buf,
        KESTREL_DTYPE_UINT32,
        &[tokens as u64, ngram_heads as u64],
    );
    forward.key_weight = key_weight;
    forward.value_weight = value_weight;
    forward.table_weight = table_weight;
    forward.norm_key = env.view(norm_key_buf, KESTREL_DTYPE_F32, &[channel as u64]);
    forward.norm_query = env.view(norm_query_buf, KESTREL_DTYPE_F32, &[channel as u64]);
    forward.norm_conv = env.view(norm_conv_buf, KESTREL_DTYPE_F32, &[channel as u64]);
    forward.conv_weight = env.view(
        conv_weight_buf,
        KESTREL_DTYPE_F32,
        &[channel as u64, kernel as u64],
    );
    forward.out = env.view(
        forward_out,
        KESTREL_DTYPE_F32,
        &[tokens as u64, channel as u64],
    );
    forward.conv_state = env.view(
        forward_state,
        KESTREL_DTYPE_F32,
        &[num_slots as u64, channel as u64, history as u64],
    );
    forward.seq_slots = env.view(forward_slots, KESTREL_DTYPE_UINT32, &[slots.len() as u64]);
    forward.query_lens = env.view(forward_lens, KESTREL_DTYPE_UINT32, &[lens.len() as u64]);
    forward.eps = 1e-5;
    forward.hc_count = hc as u32;
    forward.hidden_size = hidden as u32;
    forward.ngram_heads = ngram_heads as u32;
    forward.head_dim_per_ngram = head_dim as u32;
    forward.ple_conv_kernel = kernel as u32;
    forward.conv_dilation = dilation as u32;
    let ple = env.qwen4_ops().ple_forward.expect("ple_forward");
    assert_eq!(unsafe { ple(env.ctx, env.stream, &forward) }, KESTREL_OK);
    let expected_out = env.read_f32(forward_out, tokens * channel, KESTREL_DTYPE_F32);
    let expected_state = env.read_f32(
        forward_state,
        num_slots * channel * history,
        KESTREL_DTYPE_F32,
    );

    let mut embeddings = Vec::with_capacity(tokens * embed_dim);
    for token in 0..tokens {
        for head in 0..ngram_heads {
            let row = ngrams[token * ngram_heads + head] as usize;
            let start = row * head_dim;
            embeddings.extend_from_slice(&table_values[start..start + head_dim]);
        }
    }

    let make_embedded = |env: &mut TestEnv, alias_out: bool| {
        let hyper_buf = env.upload_f32(&hyper_values, KESTREL_DTYPE_F32);
        let embeddings_buf = env.upload_f32(&embeddings, KESTREL_DTYPE_F32);
        let out_buf = if alias_out {
            hyper_buf
        } else {
            env.alloc_buffer((tokens * channel * 4) as u64)
        };
        let state_buf = env.upload_f32(&conv_state_init, KESTREL_DTYPE_F32);
        let slots_buf = env.upload_u32(&slots);
        let lens_buf = env.upload_u32(&lens);
        let mut args = KestrelPleEmbeddedArgs::new();
        args.hyper = env.view(
            hyper_buf,
            KESTREL_DTYPE_F32,
            &[tokens as u64, channel as u64],
        );
        args.embeddings = env.view(
            embeddings_buf,
            KESTREL_DTYPE_F32,
            &[tokens as u64, embed_dim as u64],
        );
        args.key_weight = key_weight;
        args.value_weight = value_weight;
        args.norm_key = env.view(norm_key_buf, KESTREL_DTYPE_F32, &[channel as u64]);
        args.norm_query = env.view(norm_query_buf, KESTREL_DTYPE_F32, &[channel as u64]);
        args.norm_conv = env.view(norm_conv_buf, KESTREL_DTYPE_F32, &[channel as u64]);
        args.conv_weight = env.view(
            conv_weight_buf,
            KESTREL_DTYPE_F32,
            &[channel as u64, kernel as u64],
        );
        args.out = env.view(out_buf, KESTREL_DTYPE_F32, &[tokens as u64, channel as u64]);
        args.conv_state = env.view(
            state_buf,
            KESTREL_DTYPE_F32,
            &[num_slots as u64, channel as u64, history as u64],
        );
        args.seq_slots = env.view(slots_buf, KESTREL_DTYPE_UINT32, &[slots.len() as u64]);
        args.query_lens = env.view(lens_buf, KESTREL_DTYPE_UINT32, &[lens.len() as u64]);
        args.eps = 1e-5;
        args.hc_count = hc as u32;
        args.hidden_size = hidden as u32;
        args.ple_embed_dim = embed_dim as u32;
        args.ple_conv_kernel = kernel as u32;
        args.conv_dilation = dilation as u32;
        assert_eq!(call_ple_embedded(env, &args), KESTREL_OK);
        (
            env.read_f32(out_buf, tokens * channel, KESTREL_DTYPE_F32),
            env.read_f32(state_buf, num_slots * channel * history, KESTREL_DTYPE_F32),
        )
    };
    let (out, state) = make_embedded(&mut env, false);
    assert_close(&out, &expected_out, 1e-5, "ple embedded out");
    assert_close(&state, &expected_state, 1e-5, "ple embedded state");
    let (alias_out, alias_state) = make_embedded(&mut env, true);
    assert_close(&alias_out, &expected_out, 1e-5, "ple embedded alias out");
    assert_close(
        &alias_state,
        &expected_state,
        1e-5,
        "ple embedded alias state",
    );
}

#[test]
fn ple_embedded_validation_and_zero_tokens() {
    let mut env = TestEnv::new();
    let hyper_values = [0.5f32, -0.5];
    let embedding_values = [0.25f32];
    let norm_key_values = [1.0f32, 0.5];
    let norm_query_values = [0.5f32, 1.0];
    let norm_conv_values = [1.0f32, 1.5];
    let conv_weight_values = [0.5f32, 1.0, -0.5, 0.25];
    let conv_state_values = [0.25f32, -0.25, 0.5, 0.0];
    let key = env.prepare_weight(&[1.0, 0.5], [2, 1], KESTREL_DTYPE_F32);
    let value = env.prepare_weight(&[0.5, 1.0], [2, 1], KESTREL_DTYPE_F32);
    let wrong_key = env.prepare_weight(&[1.0], [1, 1], KESTREL_DTYPE_F32);
    let wrong_value = env.prepare_weight(&[1.0, 0.5, 0.5, 1.0], [2, 2], KESTREL_DTYPE_F32);
    let hyper = env.upload_f32(&hyper_values, KESTREL_DTYPE_F32);
    let embeddings = env.upload_f32(&embedding_values, KESTREL_DTYPE_F32);
    let norm_key = env.upload_f32(&norm_key_values, KESTREL_DTYPE_F32);
    let norm_query = env.upload_f32(&norm_query_values, KESTREL_DTYPE_F32);
    let norm_conv = env.upload_f32(&norm_conv_values, KESTREL_DTYPE_F32);
    let conv_weight = env.upload_f32(&conv_weight_values, KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(16);
    let conv_state = env.upload_f32(&conv_state_values, KESTREL_DTYPE_F32);
    let slots = env.upload_u32(&[0]);
    let lens = env.upload_u32(&[1]);
    let mut args = KestrelPleEmbeddedArgs::new();
    args.hyper = env.view(hyper, KESTREL_DTYPE_F32, &[1, 2]);
    args.embeddings = env.view(embeddings, KESTREL_DTYPE_F32, &[1, 1]);
    args.key_weight = key;
    args.value_weight = value;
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
    args.ple_embed_dim = 1;
    args.ple_conv_kernel = 2;
    args.conv_dilation = 1;

    assert_eq!(call_ple_embedded(&env, &args), KESTREL_OK);
    assert_eq!(args.struct_size, size_of::<KestrelPleEmbeddedArgs>() as u32);

    let op = env
        .qwen4_ops()
        .ple_forward_embedded
        .expect("ple_forward_embedded");
    assert_eq!(
        unsafe { op(env.ctx, env.stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut bad = args;
    bad.struct_size = (size_of::<KestrelPleEmbeddedArgs>() - 4) as u32;
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "short args");
    let mut bad = args;
    bad.flags = 1;
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "flags");

    for mutate in [
        (|value: &mut KestrelPleEmbeddedArgs| value.hc_count = 0)
            as fn(&mut KestrelPleEmbeddedArgs),
        |value| value.hidden_size = 0,
        |value| value.ple_embed_dim = 0,
        |value| value.ple_conv_kernel = 0,
        |value| value.conv_dilation = 0,
        |value| value.eps = f32::NAN,
        |value| value.eps = -1.0,
    ] {
        let mut bad = args;
        mutate(&mut bad);
        expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "geometry");
    }

    for mutate in [
        (|value: &mut KestrelPleEmbeddedArgs| value.hyper = empty_tensor_view())
            as fn(&mut KestrelPleEmbeddedArgs),
        |value| value.embeddings = empty_tensor_view(),
        |value| value.norm_key = empty_tensor_view(),
        |value| value.norm_query = empty_tensor_view(),
        |value| value.norm_conv = empty_tensor_view(),
        |value| value.conv_weight = empty_tensor_view(),
        |value| value.out = empty_tensor_view(),
        |value| value.conv_state = empty_tensor_view(),
        |value| value.seq_slots = empty_tensor_view(),
        |value| value.query_lens = empty_tensor_view(),
    ] {
        let mut bad = args;
        mutate(&mut bad);
        expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "missing view");
    }
    let mut bad = args;
    bad.hyper.flags = 1;
    expect_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "view flags");
    let mut bad = args;
    bad.embeddings.quant.kind = KESTREL_QUANT_PER_CHANNEL;
    expect_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "view quant");

    let f16_pair = env.upload_f32(&[0.5, 0.5], KESTREL_DTYPE_F16);
    let f16_one = env.upload_f32(&[0.25], KESTREL_DTYPE_F16);
    let norm_key_f16 = env.upload_f32(&[1.0, 0.5], KESTREL_DTYPE_F16);
    let out_f16 = env.alloc_buffer(8);
    let state_f16 = env.upload_f32(&conv_state_values, KESTREL_DTYPE_F16);
    let conv_weight_f16 = env.upload_f32(&conv_weight_values, KESTREL_DTYPE_F16);
    let embeddings_f16 = env.upload_f32(&embedding_values, KESTREL_DTYPE_F16);
    let mut bad = args;
    bad.embeddings = env.view(embeddings_f16, KESTREL_DTYPE_F16, &[1, 1]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "embeddings dtype");
    let mut bad = args;
    bad.norm_key = env.view(norm_key_f16, KESTREL_DTYPE_F16, &[2]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "norm dtype");
    let mut bad = args;
    bad.out = env.view(out_f16, KESTREL_DTYPE_F16, &[1, 2]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "out dtype");
    let mut bad = args;
    bad.conv_state = env.view(state_f16, KESTREL_DTYPE_F16, &[2, 2, 1]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "state dtype");
    let mut bad = args;
    bad.conv_weight = env.view(conv_weight_f16, KESTREL_DTYPE_F16, &[2, 2]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "conv weight dtype");
    let mut bad = args;
    bad.hyper = env.view(f16_pair, KESTREL_DTYPE_F16, &[1, 2]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "hyper dtype mismatch");

    let int_pair = env.upload_i32(&[0, 0]);
    let int_one = env.upload_i32(&[0]);
    let mut bad = args;
    bad.hyper = env.view(int_pair, KESTREL_DTYPE_INT32, &[1, 2]);
    expect_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "hyper non-float");
    let mut bad = args;
    bad.embeddings = env.view(int_one, KESTREL_DTYPE_INT32, &[1, 1]);
    expect_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "embeddings non-float");
    let mut bad = args;
    bad.norm_conv = env.view(int_pair, KESTREL_DTYPE_INT32, &[2]);
    expect_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "norm non-float");

    let slots_f32 = env.upload_f32(&[0.0], KESTREL_DTYPE_F32);
    let lens_f32 = env.upload_f32(&[1.0], KESTREL_DTYPE_F32);
    let mut bad = args;
    bad.seq_slots = env.view(slots_f32, KESTREL_DTYPE_F32, &[1]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "slots dtype");
    let mut bad = args;
    bad.query_lens = env.view(lens_f32, KESTREL_DTYPE_F32, &[1]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "lens dtype");

    let two_embeddings = env.upload_f32(&[0.25, 0.5], KESTREL_DTYPE_F32);
    let three_out = env.alloc_buffer(24);
    let wide_conv_weight = env.upload_f32(&[0.5; 6], KESTREL_DTYPE_F32);
    let wide_norm = env.upload_f32(&[1.0, 0.5, 0.25], KESTREL_DTYPE_F32);
    let state_two_history = env.upload_f32(&conv_state_values, KESTREL_DTYPE_F32);
    let mut bad = args;
    bad.embeddings = env.view(two_embeddings, KESTREL_DTYPE_F32, &[1, 2]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "embeddings shape");
    let mut bad = args;
    bad.embeddings = env.view(embeddings, KESTREL_DTYPE_F32, &[1]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "embeddings rank");
    let mut bad = args;
    bad.out = env.view(three_out, KESTREL_DTYPE_F32, &[1, 3]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "out shape");
    let mut bad = args;
    bad.norm_key = env.view(wide_norm, KESTREL_DTYPE_F32, &[3]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "norm shape");
    let mut bad = args;
    bad.conv_weight = env.view(wide_conv_weight, KESTREL_DTYPE_F32, &[2, 3]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "conv weight shape");
    let mut bad = args;
    bad.conv_state = env.view(state_two_history, KESTREL_DTYPE_F32, &[2, 2, 2]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "state shape");
    let mut bad = args;
    bad.hyper = env.view(hyper, KESTREL_DTYPE_F32, &[1, 1]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "hyper shape");
    let mut bad = args;
    bad.embeddings = env.view(f16_one, KESTREL_DTYPE_F16, &[1, 1]);
    expect_status(
        &env,
        &bad,
        KESTREL_ERR_INVALID_ARG,
        "embeddings dtype again",
    );

    let mut bad = args;
    bad.key_weight = ptr::null_mut();
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "null key weight");
    let mut bad = args;
    bad.value_weight = ptr::null_mut();
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "null value weight");
    let mut bad = args;
    bad.key_weight = wrong_key;
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "key weight shape");
    let mut bad = args;
    bad.value_weight = wrong_value;
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "value weight shape");

    let bad_slot = env.upload_u32(&[2]);
    let mut bad = args;
    bad.seq_slots = env.view(bad_slot, KESTREL_DTYPE_UINT32, &[1]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "slot out of range");
    let bad_lens = env.upload_u32(&[2]);
    let mut bad = args;
    bad.query_lens = env.view(bad_lens, KESTREL_DTYPE_UINT32, &[1]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "lens sum mismatch");

    let dup_slots = env.upload_u32(&[0, 0]);
    let dup_lens = env.upload_u32(&[0, 0]);
    let mut bad = args;
    bad.hyper = env.view(hyper, KESTREL_DTYPE_F32, &[0, 2]);
    bad.embeddings = env.view(embeddings, KESTREL_DTYPE_F32, &[0, 1]);
    bad.out = env.view(out, KESTREL_DTYPE_F32, &[0, 2]);
    bad.seq_slots = env.view(dup_slots, KESTREL_DTYPE_UINT32, &[2]);
    bad.query_lens = env.view(dup_lens, KESTREL_DTYPE_UINT32, &[2]);
    expect_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "duplicate slots");

    let zero_lens = env.upload_u32(&[0]);
    let state_before = env.read_f32(conv_state, 4, KESTREL_DTYPE_F32);
    let mut zero = args;
    zero.hyper = env.view(hyper, KESTREL_DTYPE_F32, &[0, 2]);
    zero.embeddings = env.view(embeddings, KESTREL_DTYPE_F32, &[0, 1]);
    zero.out = env.view(out, KESTREL_DTYPE_F32, &[0, 2]);
    zero.query_lens = env.view(zero_lens, KESTREL_DTYPE_UINT32, &[1]);
    expect_status(&env, &zero, KESTREL_OK, "zero tokens");
    assert_eq!(env.read_f32(conv_state, 4, KESTREL_DTYPE_F32), state_before);

    let alias_buf = env.upload_f32(&hyper_values, KESTREL_DTYPE_F32);
    let mut alias = args;
    alias.hyper = env.view(alias_buf, KESTREL_DTYPE_F32, &[1, 2]);
    alias.out = alias.hyper;
    expect_status(&env, &alias, KESTREL_OK, "alias out");
}
