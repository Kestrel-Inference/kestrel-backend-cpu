use kestrel_backend_abi::*;
use kestrel_model_qwen4_ext::{
    KESTREL_GDN_FLAG_SIGMOID_GATE, KestrelGdnCoreArgs, KestrelPleForwardArgs,
};

use crate::test_util::TestEnv;

fn sigmoid64(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

fn silu64(value: f64) -> f64 {
    value * sigmoid64(value)
}

fn softplus64(value: f64) -> f64 {
    value.max(0.0) + (-value.abs()).exp().ln_1p()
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

fn pattern(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| (((index * 5 + seed) % 13) as f32) * 0.25 - 1.0)
        .collect()
}

fn expected_tiny_gdn(sigmoid_gate: bool) -> (f32, f32) {
    let q_raw = silu64(0.5 * 1.0);
    let k_raw = silu64(-2.0);
    let v_raw = silu64(1.5 * 0.5);
    let l2_eps = 1e-5f64;
    let q_norm = q_raw / (q_raw * q_raw + l2_eps).sqrt();
    let k_norm = k_raw / (k_raw * k_raw + l2_eps).sqrt();
    let beta = sigmoid64(0.75);
    let a_log = -0.25f64;
    let decay = (-((a_log.exp()) * softplus64(-0.5 + 0.25))).exp();
    let s1 = 0.5 * decay;
    let kv_mem = k_norm * s1;
    let delta = (v_raw - kv_mem) * beta;
    let s2 = s1 + k_norm * delta;
    let o = q_norm * s2;
    let scale = 1.0 / (o * o + 1e-5).sqrt();
    let gate = if sigmoid_gate {
        sigmoid64(0.25)
    } else {
        silu64(0.25)
    };
    ((o * scale * 1.5 * gate) as f32, s2 as f32)
}

#[test]
fn gdn_core_tiny_analytic_with_initial_state() {
    for sigmoid_gate in [true, false] {
        let mut env = TestEnv::new();
        let qkv = env.upload_f32(&[0.5, -1.0, 1.5], KESTREL_DTYPE_F32);
        let z = env.upload_f32(&[0.25], KESTREL_DTYPE_F32);
        let b = env.upload_f32(&[0.75], KESTREL_DTYPE_F32);
        let a = env.upload_f32(&[-0.5], KESTREL_DTYPE_F32);
        let conv_weight = env.upload_f32(&[1.0, 2.0, 0.5], KESTREL_DTYPE_F32);
        let dt_bias = env.upload_f32(&[0.25], KESTREL_DTYPE_F32);
        let a_log = env.upload_f32(&[-0.25], KESTREL_DTYPE_F32);
        let norm_weight = env.upload_f32(&[1.5], KESTREL_DTYPE_F32);
        let out = env.alloc_buffer(4);
        let conv_state = env.alloc_buffer(0);
        let ssm_state = env.upload_f32(&[0.5], KESTREL_DTYPE_F32);
        let slots = env.upload_u32(&[0]);
        let lens = env.upload_u32(&[1]);
        let mut args = KestrelGdnCoreArgs::new();
        args.qkv = env.view(qkv, KESTREL_DTYPE_F32, &[1, 3]);
        args.z = env.view(z, KESTREL_DTYPE_F32, &[1, 1]);
        args.b = env.view(b, KESTREL_DTYPE_F32, &[1, 1]);
        args.a = env.view(a, KESTREL_DTYPE_F32, &[1, 1]);
        args.conv_weight = env.view(conv_weight, KESTREL_DTYPE_F32, &[3, 1]);
        args.dt_bias = env.view(dt_bias, KESTREL_DTYPE_F32, &[1]);
        args.a_log = env.view(a_log, KESTREL_DTYPE_F32, &[1]);
        args.norm_weight = env.view(norm_weight, KESTREL_DTYPE_F32, &[1]);
        args.out = env.view(out, KESTREL_DTYPE_F32, &[1, 1]);
        args.conv_state = env.view(conv_state, KESTREL_DTYPE_F32, &[1, 3, 0]);
        args.ssm_state = env.view(ssm_state, KESTREL_DTYPE_F32, &[1, 1, 1, 1]);
        args.seq_slots = env.view(slots, KESTREL_DTYPE_UINT32, &[1]);
        args.query_lens = env.view(lens, KESTREL_DTYPE_UINT32, &[1]);
        args.rms_eps = 1e-5;
        args.l2norm_eps = 1e-5;
        args.num_k_heads = 1;
        args.num_v_heads = 1;
        args.key_head_dim = 1;
        args.value_head_dim = 1;
        args.conv_kernel = 1;
        args.flags = if sigmoid_gate {
            KESTREL_GDN_FLAG_SIGMOID_GATE
        } else {
            0
        };
        let gdn = env.qwen4_ops().gdn_core.expect("gdn_core");
        assert_eq!(unsafe { gdn(env.ctx, env.stream, &args) }, KESTREL_OK);
        let (expected_out, expected_state) = expected_tiny_gdn(sigmoid_gate);
        assert_close(
            &env.read_f32(out, 1, KESTREL_DTYPE_F32),
            &[expected_out],
            1e-5,
            "gdn tiny out",
        );
        assert_close(
            &env.read_f32(ssm_state, 1, KESTREL_DTYPE_F32),
            &[expected_state],
            1e-5,
            "gdn tiny ssm state",
        );
    }
}

struct GdnBuffers {
    conv_weight: *mut KestrelBuffer,
    dt_bias: *mut KestrelBuffer,
    a_log: *mut KestrelBuffer,
    norm_weight: *mut KestrelBuffer,
}

struct GdnCallData<'a> {
    qkv: &'a [f32],
    z: &'a [f32],
    b: &'a [f32],
    a: &'a [f32],
    tokens: usize,
    slots: &'a [u32],
    lens: &'a [u32],
    sigmoid_gate: bool,
}

fn gdn_call(
    env: &mut TestEnv,
    weights: &GdnBuffers,
    conv_state: *mut KestrelBuffer,
    ssm_state: *mut KestrelBuffer,
    data: &GdnCallData<'_>,
) -> Vec<f32> {
    let tokens = data.tokens;
    let qkv_buf = env.upload_f32(data.qkv, KESTREL_DTYPE_F32);
    let z_buf = env.upload_f32(data.z, KESTREL_DTYPE_F32);
    let b_buf = env.upload_f32(data.b, KESTREL_DTYPE_F32);
    let a_buf = env.upload_f32(data.a, KESTREL_DTYPE_F32);
    let slots_buf = env.upload_u32(data.slots);
    let lens_buf = env.upload_u32(data.lens);
    let out_buf = env.alloc_buffer((tokens * 4 * 4) as u64);
    let mut args = KestrelGdnCoreArgs::new();
    args.qkv = env.view(qkv_buf, KESTREL_DTYPE_F32, &[tokens as u64, 8]);
    args.z = env.view(z_buf, KESTREL_DTYPE_F32, &[tokens as u64, 4]);
    args.b = env.view(b_buf, KESTREL_DTYPE_F32, &[tokens as u64, 2]);
    args.a = env.view(a_buf, KESTREL_DTYPE_F32, &[tokens as u64, 2]);
    args.conv_weight = env.view(weights.conv_weight, KESTREL_DTYPE_F32, &[8, 2]);
    args.dt_bias = env.view(weights.dt_bias, KESTREL_DTYPE_F32, &[2]);
    args.a_log = env.view(weights.a_log, KESTREL_DTYPE_F32, &[2]);
    args.norm_weight = env.view(weights.norm_weight, KESTREL_DTYPE_F32, &[2]);
    args.out = env.view(out_buf, KESTREL_DTYPE_F32, &[tokens as u64, 4]);
    args.conv_state = env.view(conv_state, KESTREL_DTYPE_F32, &[2, 8, 1]);
    args.ssm_state = env.view(ssm_state, KESTREL_DTYPE_F32, &[2, 2, 2, 2]);
    args.seq_slots = env.view(slots_buf, KESTREL_DTYPE_UINT32, &[data.slots.len() as u64]);
    args.query_lens = env.view(lens_buf, KESTREL_DTYPE_UINT32, &[data.lens.len() as u64]);
    args.rms_eps = 1e-5;
    args.l2norm_eps = 1e-5;
    args.num_k_heads = 1;
    args.num_v_heads = 2;
    args.key_head_dim = 2;
    args.value_head_dim = 2;
    args.conv_kernel = 2;
    args.flags = if data.sigmoid_gate {
        KESTREL_GDN_FLAG_SIGMOID_GATE
    } else {
        0
    };
    let gdn = env.qwen4_ops().gdn_core.expect("gdn_core");
    assert_eq!(unsafe { gdn(env.ctx, env.stream, &args) }, KESTREL_OK);
    env.read_f32(out_buf, tokens * 4, KESTREL_DTYPE_F32)
}

#[test]
fn gdn_core_mixed_sequences_and_prefill_decode_continuity() {
    let mut env = TestEnv::new();
    let weights = GdnBuffers {
        conv_weight: env.upload_f32(&pattern(16, 1), KESTREL_DTYPE_F32),
        dt_bias: env.upload_f32(&[-0.5, 0.25], KESTREL_DTYPE_F32),
        a_log: env.upload_f32(&[0.25, -0.25], KESTREL_DTYPE_F32),
        norm_weight: env.upload_f32(&[1.0, 1.5], KESTREL_DTYPE_F32),
    };
    let conv_init = pattern(16, 2);
    let ssm_init = pattern(16, 3);
    let qkv = pattern(24, 4);
    let z = pattern(12, 5);
    let b = pattern(6, 6);
    let a = pattern(6, 7);

    let conv_full = env.upload_f32(&conv_init, KESTREL_DTYPE_F32);
    let ssm_full = env.upload_f32(&ssm_init, KESTREL_DTYPE_F32);
    let out_full = gdn_call(
        &mut env,
        &weights,
        conv_full,
        ssm_full,
        &GdnCallData {
            qkv: &qkv,
            z: &z,
            b: &b,
            a: &a,
            tokens: 3,
            slots: &[0, 1],
            lens: &[2, 1],
            sigmoid_gate: true,
        },
    );
    let conv_a = env.upload_f32(&conv_init, KESTREL_DTYPE_F32);
    let ssm_a = env.upload_f32(&ssm_init, KESTREL_DTYPE_F32);
    let out_a = gdn_call(
        &mut env,
        &weights,
        conv_a,
        ssm_a,
        &GdnCallData {
            qkv: &qkv[..16],
            z: &z[..8],
            b: &b[..4],
            a: &a[..4],
            tokens: 2,
            slots: &[0],
            lens: &[2],
            sigmoid_gate: true,
        },
    );
    let conv_b = env.upload_f32(&conv_init, KESTREL_DTYPE_F32);
    let ssm_b = env.upload_f32(&ssm_init, KESTREL_DTYPE_F32);
    let out_b = gdn_call(
        &mut env,
        &weights,
        conv_b,
        ssm_b,
        &GdnCallData {
            qkv: &qkv[16..],
            z: &z[8..],
            b: &b[4..],
            a: &a[4..],
            tokens: 1,
            slots: &[1],
            lens: &[1],
            sigmoid_gate: true,
        },
    );
    let mut combined = out_a;
    combined.extend_from_slice(&out_b);
    assert_close(&combined, &out_full, 1e-5, "gdn mixed sequences");
    let full_conv = env.read_f32(conv_full, 16, KESTREL_DTYPE_F32);
    let seq0_conv = env.read_f32(conv_a, 16, KESTREL_DTYPE_F32);
    let seq1_conv = env.read_f32(conv_b, 16, KESTREL_DTYPE_F32);
    assert_close(
        &full_conv[..8],
        &seq0_conv[..8],
        1e-5,
        "gdn multi seq conv slot0",
    );
    assert_close(
        &full_conv[8..],
        &seq1_conv[8..],
        1e-5,
        "gdn multi seq conv slot1",
    );
    let full_ssm = env.read_f32(ssm_full, 16, KESTREL_DTYPE_F32);
    let seq0_ssm = env.read_f32(ssm_a, 16, KESTREL_DTYPE_F32);
    let seq1_ssm = env.read_f32(ssm_b, 16, KESTREL_DTYPE_F32);
    assert_close(
        &full_ssm[..8],
        &seq0_ssm[..8],
        1e-5,
        "gdn multi seq ssm slot0",
    );
    assert_close(
        &full_ssm[8..],
        &seq1_ssm[8..],
        1e-5,
        "gdn multi seq ssm slot1",
    );

    let conv_one = env.upload_f32(&conv_init, KESTREL_DTYPE_F32);
    let ssm_one = env.upload_f32(&ssm_init, KESTREL_DTYPE_F32);
    let out_one = gdn_call(
        &mut env,
        &weights,
        conv_one,
        ssm_one,
        &GdnCallData {
            qkv: &qkv[..24],
            z: &z[..12],
            b: &b[..6],
            a: &a[..6],
            tokens: 3,
            slots: &[0],
            lens: &[3],
            sigmoid_gate: false,
        },
    );
    let conv_split = env.upload_f32(&conv_init, KESTREL_DTYPE_F32);
    let ssm_split = env.upload_f32(&ssm_init, KESTREL_DTYPE_F32);
    let prefill = gdn_call(
        &mut env,
        &weights,
        conv_split,
        ssm_split,
        &GdnCallData {
            qkv: &qkv[..16],
            z: &z[..8],
            b: &b[..4],
            a: &a[..4],
            tokens: 2,
            slots: &[0],
            lens: &[2],
            sigmoid_gate: false,
        },
    );
    let decode = gdn_call(
        &mut env,
        &weights,
        conv_split,
        ssm_split,
        &GdnCallData {
            qkv: &qkv[16..],
            z: &z[8..],
            b: &b[4..],
            a: &a[4..],
            tokens: 1,
            slots: &[0],
            lens: &[1],
            sigmoid_gate: false,
        },
    );
    let mut split_out = prefill;
    split_out.extend_from_slice(&decode);
    assert_close(&split_out, &out_one, 1e-5, "gdn prefill/decode out");
    assert_close(
        &env.read_f32(conv_one, 16, KESTREL_DTYPE_F32),
        &env.read_f32(conv_split, 16, KESTREL_DTYPE_F32),
        1e-5,
        "gdn prefill/decode conv state",
    );
    assert_close(
        &env.read_f32(ssm_one, 16, KESTREL_DTYPE_F32),
        &env.read_f32(ssm_split, 16, KESTREL_DTYPE_F32),
        1e-5,
        "gdn prefill/decode ssm state",
    );
}

struct PleFixture {
    key_weight: *mut KestrelPreparedWeight,
    value_weight: *mut KestrelPreparedWeight,
    table_weight: *mut KestrelPreparedWeight,
    norm_key: *mut KestrelBuffer,
    norm_query: *mut KestrelBuffer,
    norm_conv: *mut KestrelBuffer,
    conv_weight: *mut KestrelBuffer,
}

struct PleCallData<'a> {
    hyper: &'a [f32],
    ngrams: &'a [u32],
    tokens: usize,
    slots: &'a [u32],
    lens: &'a [u32],
    alias_out: bool,
}

fn ple_call(
    env: &mut TestEnv,
    fixture: &PleFixture,
    conv_state: *mut KestrelBuffer,
    data: &PleCallData<'_>,
) -> Vec<f32> {
    let tokens = data.tokens;
    let hyper_buf = env.upload_f32(data.hyper, KESTREL_DTYPE_F32);
    let out_buf = if data.alias_out {
        hyper_buf
    } else {
        env.alloc_buffer((tokens * 2 * 4) as u64)
    };
    let ngram_buf = env.upload_u32(data.ngrams);
    let slots_buf = env.upload_u32(data.slots);
    let lens_buf = env.upload_u32(data.lens);
    let mut args = KestrelPleForwardArgs::new();
    args.hyper = env.view(hyper_buf, KESTREL_DTYPE_F32, &[tokens as u64, 2]);
    args.ngram_rows = env.view(ngram_buf, KESTREL_DTYPE_UINT32, &[tokens as u64, 1]);
    args.key_weight = fixture.key_weight;
    args.value_weight = fixture.value_weight;
    args.table_weight = fixture.table_weight;
    args.norm_key = env.view(fixture.norm_key, KESTREL_DTYPE_F32, &[2]);
    args.norm_query = env.view(fixture.norm_query, KESTREL_DTYPE_F32, &[2]);
    args.norm_conv = env.view(fixture.norm_conv, KESTREL_DTYPE_F32, &[2]);
    args.conv_weight = env.view(fixture.conv_weight, KESTREL_DTYPE_F32, &[2, 3]);
    args.out = env.view(out_buf, KESTREL_DTYPE_F32, &[tokens as u64, 2]);
    args.conv_state = env.view(conv_state, KESTREL_DTYPE_F32, &[3, 2, 4]);
    args.seq_slots = env.view(slots_buf, KESTREL_DTYPE_UINT32, &[data.slots.len() as u64]);
    args.query_lens = env.view(lens_buf, KESTREL_DTYPE_UINT32, &[data.lens.len() as u64]);
    args.eps = 1e-5;
    args.hc_count = 1;
    args.hidden_size = 2;
    args.ngram_heads = 1;
    args.head_dim_per_ngram = 1;
    args.ple_conv_kernel = 3;
    args.conv_dilation = 2;
    let ple = env.qwen4_ops().ple_forward.expect("ple_forward");
    assert_eq!(unsafe { ple(env.ctx, env.stream, &args) }, KESTREL_OK);
    env.read_f32(out_buf, tokens * 2, KESTREL_DTYPE_F32)
}

#[test]
fn ple_forward_dilated_conv_continuity_multiseq_and_alias() {
    let mut env = TestEnv::new();
    let table = [0.5f32, -1.0, 1.5, -0.25];
    let fixture = PleFixture {
        key_weight: env.prepare_weight(&pattern(2, 8), [2, 1], KESTREL_DTYPE_F32),
        value_weight: env.prepare_weight(&pattern(2, 9), [2, 1], KESTREL_DTYPE_F32),
        table_weight: env.prepare_weight(&table, [4, 1], KESTREL_DTYPE_F32),
        norm_key: env.upload_f32(&pattern(2, 10), KESTREL_DTYPE_F32),
        norm_query: env.upload_f32(&pattern(2, 11), KESTREL_DTYPE_F32),
        norm_conv: env.upload_f32(&pattern(2, 12), KESTREL_DTYPE_F32),
        conv_weight: env.upload_f32(&pattern(6, 13), KESTREL_DTYPE_F32),
    };
    let state_len = 3 * 2 * 4;
    let state_init = pattern(state_len, 14);
    let hyper = pattern(8, 15);
    let ngrams = [1u32, 3, 0, 2];

    let state_full = env.upload_f32(&state_init, KESTREL_DTYPE_F32);
    let out_full = ple_call(
        &mut env,
        &fixture,
        state_full,
        &PleCallData {
            hyper: &hyper,
            ngrams: &ngrams,
            tokens: 4,
            slots: &[0],
            lens: &[4],
            alias_out: false,
        },
    );
    let state_split = env.upload_f32(&state_init, KESTREL_DTYPE_F32);
    let mut split = ple_call(
        &mut env,
        &fixture,
        state_split,
        &PleCallData {
            hyper: &hyper[..4],
            ngrams: &ngrams[..2],
            tokens: 2,
            slots: &[0],
            lens: &[2],
            alias_out: false,
        },
    );
    split.extend_from_slice(&ple_call(
        &mut env,
        &fixture,
        state_split,
        &PleCallData {
            hyper: &hyper[4..],
            ngrams: &ngrams[2..],
            tokens: 2,
            slots: &[0],
            lens: &[2],
            alias_out: false,
        },
    ));
    assert_close(&split, &out_full, 1e-5, "ple prefill/decode out");
    assert_close(
        &env.read_f32(state_full, state_len, KESTREL_DTYPE_F32),
        &env.read_f32(state_split, state_len, KESTREL_DTYPE_F32),
        1e-5,
        "ple prefill/decode state",
    );

    let state_alias = env.upload_f32(&state_init, KESTREL_DTYPE_F32);
    let alias_out = ple_call(
        &mut env,
        &fixture,
        state_alias,
        &PleCallData {
            hyper: &hyper,
            ngrams: &ngrams,
            tokens: 4,
            slots: &[0],
            lens: &[4],
            alias_out: true,
        },
    );
    assert_close(&alias_out, &out_full, 1e-5, "ple alias out");
    assert_close(
        &env.read_f32(state_full, state_len, KESTREL_DTYPE_F32),
        &env.read_f32(state_alias, state_len, KESTREL_DTYPE_F32),
        1e-5,
        "ple alias state",
    );

    let state_multi = env.upload_f32(&state_init, KESTREL_DTYPE_F32);
    let out_multi = ple_call(
        &mut env,
        &fixture,
        state_multi,
        &PleCallData {
            hyper: &hyper,
            ngrams: &ngrams,
            tokens: 4,
            slots: &[0, 2],
            lens: &[2, 2],
            alias_out: false,
        },
    );
    let state_seq0 = env.upload_f32(&state_init, KESTREL_DTYPE_F32);
    let out_seq0 = ple_call(
        &mut env,
        &fixture,
        state_seq0,
        &PleCallData {
            hyper: &hyper[..4],
            ngrams: &ngrams[..2],
            tokens: 2,
            slots: &[0],
            lens: &[2],
            alias_out: false,
        },
    );
    let state_seq2 = env.upload_f32(&state_init, KESTREL_DTYPE_F32);
    let out_seq2 = ple_call(
        &mut env,
        &fixture,
        state_seq2,
        &PleCallData {
            hyper: &hyper[4..],
            ngrams: &ngrams[2..],
            tokens: 2,
            slots: &[2],
            lens: &[2],
            alias_out: false,
        },
    );
    let mut combined = out_seq0;
    combined.extend_from_slice(&out_seq2);
    assert_close(&combined, &out_multi, 1e-5, "ple multiple sequences");
    let full_state = env.read_f32(state_multi, state_len, KESTREL_DTYPE_F32);
    let seq0_state = env.read_f32(state_seq0, state_len, KESTREL_DTYPE_F32);
    let seq2_state = env.read_f32(state_seq2, state_len, KESTREL_DTYPE_F32);
    assert_close(
        &full_state[..8],
        &seq0_state[..8],
        1e-5,
        "ple multi state slot0",
    );
    assert_close(
        &full_state[16..24],
        &seq2_state[16..24],
        1e-5,
        "ple multi state slot2",
    );
}
