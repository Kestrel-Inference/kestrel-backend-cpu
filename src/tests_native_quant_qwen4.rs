// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::*;
use kestrel_model_dflash2_ext::KestrelDflash2SelectorArgs;
use kestrel_model_qwen4_ext::{KestrelHyperConnectionPreArgs, KestrelPleEmbeddedArgs};

use crate::test_util::TestEnv;
use crate::tests_expert_pool_support::model_values;
use crate::tests_native_support::{NativeFixture, fixture, host_source, native_weight_view};

fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (index, (&left, &right)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 1e-4 + 1e-4 * right.abs();
        assert!(
            (left - right).abs() <= tolerance,
            "{label} index {index}: actual {left} expected {right}"
        );
    }
}

fn prepare_weight_from(
    env: &mut TestEnv,
    kind: u32,
    shape: [u64; 2],
    native: &NativeFixture,
    raw: bool,
) -> *mut KestrelPreparedWeight {
    if raw {
        let view = native_weight_view(shape, kind, host_source(&native.data));
        env.try_prepare_weight_view(&view)
            .expect("prepare native qwen4 weight")
    } else {
        env.prepare_weight(&native.values, shape, KESTREL_DTYPE_F32)
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn run_hc(
    env: &mut TestEnv,
    kind: u32,
    down: &NativeFixture,
    up: &NativeFixture,
    inject: &NativeFixture,
    input: &[f32],
    norm: &[f32],
    raw: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let tokens = 1usize;
    let hc = 1usize;
    let hidden = 32usize;
    let lowrank = 32usize;
    let channel = hc * hidden;
    let down_w = prepare_weight_from(env, kind, [lowrank as u64, channel as u64], down, raw);
    let up_w = prepare_weight_from(env, kind, [channel as u64, lowrank as u64], up, raw);
    let inject_w = prepare_weight_from(env, kind, [hc as u64, channel as u64], inject, raw);
    let input_buf = env.upload_f32(input, KESTREL_DTYPE_F32);
    let norm_buf = env.upload_f32(norm, KESTREL_DTYPE_F32);
    let mixed_buf = env.alloc_buffer((tokens * hidden * 4) as u64);
    let inject_buf = env.alloc_buffer((tokens * hc * 4) as u64);
    let mut args = KestrelHyperConnectionPreArgs::new();
    args.input = env.view(
        input_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, channel as u64],
    );
    args.norm_weight = env.view(norm_buf, KESTREL_DTYPE_F32, &[channel as u64]);
    args.down_weight = down_w;
    args.up_weight = up_w;
    args.inject_weight = inject_w;
    args.mixed_out = env.view(
        mixed_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, hidden as u64],
    );
    args.inject_out = env.view(inject_buf, KESTREL_DTYPE_F32, &[tokens as u64, hc as u64]);
    args.eps = 1e-5;
    args.hc_count = hc as u32;
    args.hidden_size = hidden as u32;
    args.lowrank = lowrank as u32;
    let pre = env
        .qwen4_ops()
        .hyper_connection_pre
        .expect("hyper_connection_pre");
    assert_eq!(unsafe { pre(env.ctx, env.stream, &args) }, KESTREL_OK);
    (
        env.read_f32(input_buf, tokens * channel, KESTREL_DTYPE_F32),
        env.read_f32(mixed_buf, tokens * hidden, KESTREL_DTYPE_F32),
        env.read_f32(inject_buf, tokens * hc, KESTREL_DTYPE_F32),
    )
}

fn run_ple(
    env: &mut TestEnv,
    kind: u32,
    key: &NativeFixture,
    value: &NativeFixture,
    raw: bool,
) -> (Vec<f32>, Vec<f32>) {
    let hc = 1usize;
    let hidden = 32usize;
    let channel = hc * hidden;
    let embed_dim = 32usize;
    let tokens = 2usize;
    let num_slots = 1usize;
    let kernel = 2usize;
    let dilation = 1usize;
    let history = kernel - 1;
    let key_w = prepare_weight_from(env, kind, [channel as u64, embed_dim as u64], key, raw);
    let value_w = prepare_weight_from(env, kind, [hidden as u64, embed_dim as u64], value, raw);
    let hyper_values = model_values(tokens as u32, channel as u32, 71);
    let embeddings_values = model_values(tokens as u32, embed_dim as u32, 72);
    let norm_key = model_values(1, channel as u32, 73);
    let norm_query = model_values(1, channel as u32, 74);
    let norm_conv = model_values(1, channel as u32, 75);
    let conv_weight = model_values(1, (channel * kernel) as u32, 76);
    let conv_state_init = vec![0.0f32; num_slots * channel * history];
    let hyper_buf = env.upload_f32(&hyper_values, KESTREL_DTYPE_F32);
    let emb_buf = env.upload_f32(&embeddings_values, KESTREL_DTYPE_F32);
    let norm_key_buf = env.upload_f32(&norm_key, KESTREL_DTYPE_F32);
    let norm_query_buf = env.upload_f32(&norm_query, KESTREL_DTYPE_F32);
    let norm_conv_buf = env.upload_f32(&norm_conv, KESTREL_DTYPE_F32);
    let conv_weight_buf = env.upload_f32(&conv_weight, KESTREL_DTYPE_F32);
    let out_buf = env.alloc_buffer((tokens * channel * 4) as u64);
    let state_buf = env.upload_f32(&conv_state_init, KESTREL_DTYPE_F32);
    let slots_buf = env.upload_u32(&[0u32]);
    let lens_buf = env.upload_u32(&[tokens as u32]);
    let mut args = KestrelPleEmbeddedArgs::new();
    args.hyper = env.view(
        hyper_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, channel as u64],
    );
    args.embeddings = env.view(
        emb_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, embed_dim as u64],
    );
    args.key_weight = key_w;
    args.value_weight = value_w;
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
    args.seq_slots = env.view(slots_buf, KESTREL_DTYPE_UINT32, &[1]);
    args.query_lens = env.view(lens_buf, KESTREL_DTYPE_UINT32, &[1]);
    args.eps = 1e-5;
    args.hc_count = hc as u32;
    args.hidden_size = hidden as u32;
    args.ple_embed_dim = embed_dim as u32;
    args.ple_conv_kernel = kernel as u32;
    args.conv_dilation = dilation as u32;
    let ple = env
        .qwen4_ops()
        .ple_forward_embedded
        .expect("ple_forward_embedded");
    assert_eq!(unsafe { ple(env.ctx, env.stream, &args) }, KESTREL_OK);
    (
        env.read_f32(out_buf, tokens * channel, KESTREL_DTYPE_F32),
        env.read_f32(state_buf, num_slots * channel * history, KESTREL_DTYPE_F32),
    )
}

fn run_selector(
    env: &mut TestEnv,
    kind: u32,
    predecessor: &NativeFixture,
    successor: &NativeFixture,
    hidden_values: &[f32],
    raw: bool,
) -> (Vec<u32>, Vec<f32>) {
    let vocab = 3usize;
    let rank = 32usize;
    let rows = 1usize;
    let topk = 2usize;
    let pred_w = prepare_weight_from(env, kind, [vocab as u64, rank as u64], predecessor, raw);
    let succ_w = prepare_weight_from(env, kind, [vocab as u64, rank as u64], successor, raw);
    let hidden = env.upload_f32(hidden_values, KESTREL_DTYPE_F32);
    let candidates = env.upload_u32(&[1u32, 2]);
    let unary = env.upload_f32(&[1.0f32, 2.0], KESTREL_DTYPE_F32);
    let proposals = env.alloc_buffer((rows * 4) as u64);
    let out_q = env.alloc_buffer((rows * topk * 4) as u64);
    let mut args = KestrelDflash2SelectorArgs::new();
    args.hidden_proj = env.view(hidden, KESTREL_DTYPE_F32, &[rows as u64, rank as u64]);
    args.candidate_ids = env.view(
        candidates,
        KESTREL_DTYPE_UINT32,
        &[rows as u64, topk as u64],
    );
    args.unary_logits = env.view(unary, KESTREL_DTYPE_F32, &[rows as u64, topk as u64]);
    args.predecessor_codebook = pred_w;
    args.successor_codebook = succ_w;
    args.out_proposals = env.view(proposals, KESTREL_DTYPE_UINT32, &[rows as u64]);
    args.out_q = env.view(out_q, KESTREL_DTYPE_F32, &[rows as u64, topk as u64]);
    args.uniforms = empty_tensor_view();
    args.anchor_id = 0;
    args.temperature = 0.0;
    args.rows = rows as u32;
    args.topk = topk as u32;
    args.rank = rank as u32;
    args.vocab = vocab as u32;
    let selector = env
        .dflash2_ops()
        .dflash2_selector
        .expect("dflash2_selector");
    assert_eq!(unsafe { selector(env.ctx, env.stream, &args) }, KESTREL_OK);
    (
        env.read_u32(proposals, rows),
        env.read_f32(out_q, rows * topk, KESTREL_DTYPE_F32),
    )
}

#[test]
fn native_prepared_weights_match_dense_in_qwen4_ops() {
    for kind in [KESTREL_QUANT_MXFP4, KESTREL_QUANT_GGUF_Q4_0] {
        let seed = 5000 + kind as usize * 10;
        let down = fixture(kind, 32, 32, seed);
        let up = fixture(kind, 32, 32, seed + 1);
        let inject = fixture(kind, 1, 32, seed + 2);
        let key = fixture(kind, 32, 32, seed + 3);
        let value = fixture(kind, 32, 32, seed + 4);
        let input = model_values(1, 32, (seed + 5) as u32);
        let norm = model_values(1, 32, (seed + 6) as u32);
        let mut dense_env = TestEnv::new();
        let (_, dense_mixed, dense_inject) = run_hc(
            &mut dense_env,
            kind,
            &down,
            &up,
            &inject,
            &input,
            &norm,
            false,
        );
        let (dense_out, dense_state) = run_ple(&mut dense_env, kind, &key, &value, false);
        let mut native_env = TestEnv::new();
        let (_, native_mixed, native_inject) = run_hc(
            &mut native_env,
            kind,
            &down,
            &up,
            &inject,
            &input,
            &norm,
            true,
        );
        let (native_out, native_state) = run_ple(&mut native_env, kind, &key, &value, true);
        assert_close(
            &native_mixed,
            &dense_mixed,
            &format!("kind {kind} hyper mixed"),
        );
        assert_close(
            &native_inject,
            &dense_inject,
            &format!("kind {kind} hyper inject"),
        );
        assert_close(&native_out, &dense_out, &format!("kind {kind} ple out"));
        assert_close(
            &native_state,
            &dense_state,
            &format!("kind {kind} ple state"),
        );

        let pred = fixture(kind, 3, 32, seed + 7);
        let succ = fixture(kind, 3, 32, seed + 8);
        let selector_hidden = model_values(1, 32, (seed + 9) as u32);
        let mut dense_sel_env = TestEnv::new();
        let (dense_proposals, dense_q) = run_selector(
            &mut dense_sel_env,
            kind,
            &pred,
            &succ,
            &selector_hidden,
            false,
        );
        let mut native_sel_env = TestEnv::new();
        let (native_proposals, native_q) = run_selector(
            &mut native_sel_env,
            kind,
            &pred,
            &succ,
            &selector_hidden,
            true,
        );
        assert_eq!(native_proposals, dense_proposals, "selector proposals");
        assert_close(&native_q, &dense_q, "selector q");
    }
}
