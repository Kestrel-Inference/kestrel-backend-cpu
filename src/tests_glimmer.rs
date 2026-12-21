use kestrel_backend_abi::*;
use kestrel_model_glimmer_ext::*;

use crate::dtype::e4m3_encode;
use crate::dtype::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};
use crate::test_util::TestEnv;

fn row_bytes(head_dim: usize, quant_kind: u32) -> usize {
    let groups = head_dim / 32;
    let data = match quant_kind {
        KESTREL_GLIMMER_KV_QUANT_W4 => head_dim / 2,
        _ => head_dim,
    };
    groups * 2 + data
}

fn round_to_dtype(value: f32, dtype: u32) -> f32 {
    match dtype {
        KESTREL_DTYPE_F16 => f16_bits_to_f32(f32_to_f16_bits(value)),
        KESTREL_DTYPE_BF16 => bf16_bits_to_f32(f32_to_bf16_bits(value)),
        _ => value,
    }
}

/// Independent naive quantization following the header contract.
fn naive_quantize_row(input: &[f32], quant_kind: u32) -> Vec<u8> {
    let head_dim = input.len();
    let groups = head_dim / 32;
    let mut out = vec![0u8; row_bytes(head_dim, quant_kind)];
    let data_start = groups * 2;
    for group in 0..groups {
        let values = &input[group * 32..group * 32 + 32];
        let amax = values.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let qmax = match quant_kind {
            KESTREL_GLIMMER_KV_QUANT_INT8 => 127.0,
            KESTREL_GLIMMER_KV_QUANT_FP8 => 448.0,
            KESTREL_GLIMMER_KV_QUANT_W4 => 7.0,
            _ => panic!("bad quant kind"),
        };
        let bits = if amax == 0.0 {
            0
        } else {
            f32_to_f16_bits(amax / qmax)
        };
        let scale = f16_bits_to_f32(bits);
        out[group * 2..group * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        match quant_kind {
            KESTREL_GLIMMER_KV_QUANT_INT8 => {
                for (i, &value) in values.iter().enumerate() {
                    let code = if scale == 0.0 {
                        0
                    } else {
                        ((value / scale).round_ties_even().clamp(-127.0, 127.0) as i8) as u8
                    };
                    out[data_start + group * 32 + i] = code;
                }
            }
            KESTREL_GLIMMER_KV_QUANT_FP8 => {
                for (i, &value) in values.iter().enumerate() {
                    out[data_start + group * 32 + i] = if scale == 0.0 {
                        0
                    } else {
                        e4m3_encode(value / scale)
                    };
                }
            }
            KESTREL_GLIMMER_KV_QUANT_W4 => {
                for pair in 0..16 {
                    let low = if scale == 0.0 {
                        0
                    } else {
                        (values[pair * 2] / scale)
                            .round_ties_even()
                            .clamp(-8.0, 7.0) as i8 as u8
                            & 0x0F
                    };
                    let high = if scale == 0.0 {
                        0
                    } else {
                        (values[pair * 2 + 1] / scale)
                            .round_ties_even()
                            .clamp(-8.0, 7.0) as i8 as u8
                            & 0x0F
                    };
                    out[data_start + group * 16 + pair] = low | (high << 4);
                }
            }
            _ => unreachable!(),
        }
    }
    out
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
        .map(|i| ((i * 37 + seed * 19) % 41) as f32 / 8.0 - 2.5)
        .collect()
}

#[test]
fn logit_softcap_rejects_stream_from_another_context_before_writing() {
    let mut env = TestEnv::new();
    let foreign = TestEnv::new();
    let call = env.glimmer_ops().logit_softcap.expect("softcap");
    let input = env.upload_f32(&[2.0], KESTREL_DTYPE_F32);
    let out = env.upload_f32(&[9.0], KESTREL_DTYPE_F32);
    let mut args = KestrelGlimmerLogitSoftcapArgs::new();
    args.input = env.view(input, KESTREL_DTYPE_F32, &[1, 1]);
    args.out = env.view(out, KESTREL_DTYPE_F32, &[1, 1]);
    args.cap = 20.0;
    args.multiplier = 0.5;
    assert_eq!(
        unsafe { call(env.ctx, foreign.stream, &args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(env.read_f32(out, 1, KESTREL_DTYPE_F32), [9.0]);
}

#[test]
fn logit_softcap_matches_reference_and_fails_closed() {
    let mut env = TestEnv::new();
    let ops = env.glimmer_ops();
    let (ctx, stream) = (env.ctx, env.stream);
    let call = ops.logit_softcap.expect("logit_softcap");
    for dtype in [KESTREL_DTYPE_F32, KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16] {
        let values = pattern(12, 1);
        let input = env.upload_f32(&values, dtype);
        let out = env.alloc_buffer(12 * 4);
        let mut args = KestrelGlimmerLogitSoftcapArgs::new();
        args.input = env.view(input, dtype, &[3, 4]);
        args.out = env.view(out, dtype, &[3, 4]);
        args.cap = 20.0;
        args.multiplier = 0.5;
        let status = unsafe { call(ctx, stream, &args) };
        assert_eq!(status, KESTREL_OK);
        let actual = env.read_f32(out, 12, dtype);
        let expected: Vec<f32> = values
            .iter()
            .map(|&value| {
                let value = round_to_dtype(value, dtype);
                let scaled = f64::from(value) * 0.5 / 20.0;
                round_to_dtype((20.0 * scaled.tanh()) as f32, dtype)
            })
            .collect();
        assert_close(
            &actual,
            &expected,
            if dtype == KESTREL_DTYPE_F32 {
                1e-6
            } else {
                1e-3
            },
            "softcap",
        );
    }
    // T == 0 succeeds after validation.
    let empty = env.upload_bytes(&[]);
    let empty_out = env.alloc_buffer(0);
    let mut zero = KestrelGlimmerLogitSoftcapArgs::new();
    zero.input = env.view(empty, KESTREL_DTYPE_F32, &[0, 4]);
    zero.out = env.view(empty_out, KESTREL_DTYPE_F32, &[0, 4]);
    zero.cap = 20.0;
    zero.multiplier = 0.5;
    assert_eq!(unsafe { call(ctx, stream, &zero) }, KESTREL_OK);

    let input = env.upload_f32(&pattern(4, 2), KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(16);
    let mut base = KestrelGlimmerLogitSoftcapArgs::new();
    base.input = env.view(input, KESTREL_DTYPE_F32, &[2, 2]);
    base.out = env.view(out, KESTREL_DTYPE_F32, &[2, 2]);
    base.cap = 20.0;
    base.multiplier = 0.5;
    assert_eq!(
        unsafe { call(ctx, stream, core::ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = base;
    bad.flags = 1;
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = base;
    bad.cap = 0.0;
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = base;
    bad.cap = f32::NAN;
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = base;
    bad.multiplier = f32::INFINITY;
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = base;
    bad.struct_size -= 4;
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = base;
    bad.out = env.view(input, KESTREL_DTYPE_F32, &[2, 2]);
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = base;
    bad.input = env.view(input, KESTREL_DTYPE_F32, &[2, 2]);
    bad.out = env.view(out, KESTREL_DTYPE_F32, &[3, 2]);
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);

    // Cache a valid op then verify kv/attention validation entry points exist.
    let _ = env.glimmer_ops().kv_write_quant.expect("kv_write_quant");
    let _ = env
        .glimmer_ops()
        .paged_attention_quant
        .expect("paged_attention_quant");
}

#[test]
fn kv_write_quant_encodes_canonical_rows_and_rejects_bad_inputs() {
    for quant_kind in [
        KESTREL_GLIMMER_KV_QUANT_INT8,
        KESTREL_GLIMMER_KV_QUANT_FP8,
        KESTREL_GLIMMER_KV_QUANT_W4,
    ] {
        let mut env = TestEnv::new();
        let ops = env.glimmer_ops();
        let call = ops.kv_write_quant.expect("kv_write_quant");
        let (ctx, stream) = (env.ctx, env.stream);
        let (tokens, heads, head_dim, blocks, block_size) =
            (3usize, 2usize, 32usize, 2usize, 2usize);
        let mut k_values = pattern(tokens * heads * head_dim, 3);
        let mut v_values = pattern(tokens * heads * head_dim, 4);
        // Include an all-zero token-0 row group and exact-zero edge case.
        let zero_len = heads * head_dim;
        for i in 0..zero_len {
            k_values[i] = 0.0;
            v_values[i] = 0.0;
        }
        let k = env.upload_f32(&k_values, KESTREL_DTYPE_F32);
        let v = env.upload_f32(&v_values, KESTREL_DTYPE_F32);
        let cache_bytes = blocks * block_size * heads * row_bytes(head_dim, quant_kind);
        let k_cache = env.alloc_buffer(cache_bytes as u64);
        let v_cache = env.alloc_buffer(cache_bytes as u64);
        let slots = [0i32, 2, 3];
        let slots_buf = env.upload_i32(&slots);
        let mut args = KestrelGlimmerKvWriteQuantArgs::new();
        args.k = env.view(
            k,
            KESTREL_DTYPE_F32,
            &[tokens as u64, heads as u64, head_dim as u64],
        );
        args.v = env.view(
            v,
            KESTREL_DTYPE_F32,
            &[tokens as u64, heads as u64, head_dim as u64],
        );
        args.k_cache = env.view(k_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]);
        args.v_cache = env.view(v_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]);
        args.slot_mapping = env.view(slots_buf, KESTREL_DTYPE_INT32, &[tokens as u64]);
        args.num_tokens = tokens as u32;
        args.num_blocks = blocks as u32;
        args.block_size = block_size as u32;
        args.num_kv_heads = heads as u32;
        args.head_dim = head_dim as u32;
        args.quant_kind = quant_kind;
        assert_eq!(unsafe { call(ctx, stream, &args) }, KESTREL_OK);
        let k_cache_bytes = env.read_bytes(k_cache, cache_bytes);
        let v_cache_bytes = env.read_bytes(v_cache, cache_bytes);
        let rbytes = row_bytes(head_dim, quant_kind);
        for (token, &slot_raw) in slots.iter().enumerate() {
            let slot = slot_raw as usize;
            for head in 0..heads {
                let src = (token * heads + head) * head_dim;
                let row_off = (slot * heads + head) * rbytes;
                let expected_k = naive_quantize_row(&k_values[src..src + head_dim], quant_kind);
                let expected_v = naive_quantize_row(&v_values[src..src + head_dim], quant_kind);
                assert_eq!(
                    &k_cache_bytes[row_off..row_off + rbytes],
                    expected_k.as_slice()
                );
                assert_eq!(
                    &v_cache_bytes[row_off..row_off + rbytes],
                    expected_v.as_slice()
                );
            }
        }
        // Token 0 zero row => zero scales and zero codes.
        for head in 0..heads {
            let row_off = head * rbytes;
            assert!(k_cache_bytes[row_off..row_off + 2].iter().all(|&b| b == 0));
            assert!(v_cache_bytes[row_off..row_off + 2].iter().all(|&b| b == 0));
        }

        // T == 0 succeeds after validation.
        let empty = env.upload_bytes(&[]);
        let zero_cache_half = env.alloc_buffer(cache_bytes as u64);
        let mut zero = args;
        zero.k = env.view(
            empty,
            KESTREL_DTYPE_F32,
            &[0, heads as u64, head_dim as u64],
        );
        zero.v = env.view(
            empty,
            KESTREL_DTYPE_F32,
            &[0, heads as u64, head_dim as u64],
        );
        zero.slot_mapping = env.view(empty, KESTREL_DTYPE_INT32, &[0]);
        zero.k_cache = env.view(zero_cache_half, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]);
        zero.v_cache = env.view(zero_cache_half, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]);
        zero.num_tokens = 0;
        // Same buffer overlap between caches is rejected even for T == 0.
        assert_eq!(unsafe { call(ctx, stream, &zero) }, KESTREL_ERR_INVALID_ARG);
        let zero_v = env.alloc_buffer(cache_bytes as u64);
        zero.v_cache = env.view(zero_v, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]);
        assert_eq!(unsafe { call(ctx, stream, &zero) }, KESTREL_OK);
    }
}

#[test]
fn kv_write_quant_validation_fail_closed() {
    let mut env = TestEnv::new();
    let ops = env.glimmer_ops();
    let call = ops.kv_write_quant.expect("kv_write_quant");
    let (ctx, stream) = (env.ctx, env.stream);
    let (tokens, heads, head_dim) = (1usize, 1usize, 32usize);
    let k = env.upload_f32(&pattern(tokens * heads * head_dim, 1), KESTREL_DTYPE_F32);
    let v = env.upload_f32(&pattern(tokens * heads * head_dim, 2), KESTREL_DTYPE_F32);
    let cache_bytes = 2 * 2 * heads * row_bytes(head_dim, KESTREL_GLIMMER_KV_QUANT_INT8);
    let k_cache = env.alloc_buffer(cache_bytes as u64);
    let v_cache = env.alloc_buffer(cache_bytes as u64);
    let slots = env.upload_i32(&[0]);
    let mut args = KestrelGlimmerKvWriteQuantArgs::new();
    args.k = env.view(k, KESTREL_DTYPE_F32, &[1, 1, 32]);
    args.v = env.view(v, KESTREL_DTYPE_F32, &[1, 1, 32]);
    args.k_cache = env.view(k_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]);
    args.v_cache = env.view(v_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]);
    args.slot_mapping = env.view(slots, KESTREL_DTYPE_INT32, &[1]);
    args.num_tokens = 1;
    args.num_blocks = 2;
    args.block_size = 2;
    args.num_kv_heads = 1;
    args.head_dim = 32;
    args.quant_kind = KESTREL_GLIMMER_KV_QUANT_INT8;
    assert_eq!(unsafe { call(ctx, stream, &args) }, KESTREL_OK);
    assert_eq!(
        unsafe { call(ctx, stream, core::ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.flags = 1;
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = args;
    bad.quant_kind = 0;
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = args;
    bad.quant_kind = 9;
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = args;
    bad.head_dim = 16;
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = args;
    bad.num_blocks = 0;
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = args;
    bad.block_size = 0;
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = args;
    bad.num_kv_heads = 2;
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = args;
    bad.num_tokens = 2;
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = args;
    bad.k_cache = env.view(k_cache, KESTREL_DTYPE_UINT8, &[(cache_bytes - 1) as u64]);
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = args;
    bad.k_cache = env.view(k_cache, KESTREL_DTYPE_F32, &[cache_bytes as u64 / 4]);
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = args;
    bad.v_cache = bad.k_cache;
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = args;
    bad.slot_mapping = env.view(slots, KESTREL_DTYPE_UINT32, &[1]);
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    bad = args;
    bad.k = env.view(k, KESTREL_DTYPE_UINT8, &[128]);
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_UNSUPPORTED);
    let bad_slot = env.upload_i32(&[4]);
    bad = args;
    bad.slot_mapping = env.view(bad_slot, KESTREL_DTYPE_INT32, &[1]);
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
    let negative_slot = env.upload_i32(&[-1]);
    bad.slot_mapping = env.view(negative_slot, KESTREL_DTYPE_INT32, &[1]);
    assert_eq!(unsafe { call(ctx, stream, &bad) }, KESTREL_ERR_INVALID_ARG);
}
