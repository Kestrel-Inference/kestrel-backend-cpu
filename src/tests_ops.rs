use kestrel_backend_abi::*;

use crate::test_util::TestEnv;
use crate::view::{parse_required_view, parse_view};

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&left, &right)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (left - right).abs() <= tolerance,
            "index {index}: actual {left} expected {right}"
        );
    }
}

#[test]
fn view_validation_checks_layout_bounds_and_dtype() {
    let mut env = TestEnv::new();
    let buffer = env.upload_bytes(&[0u8; 64]);
    let valid = env.view(buffer, KESTREL_DTYPE_F32, &[2, 3]);
    let parsed = unsafe { parse_view(&valid) }
        .expect("valid view")
        .expect("present view");
    assert_eq!(parsed.shape(), &[2, 3]);
    assert_eq!(parsed.numel(), 6);
    assert_eq!(parsed.dtype(), KESTREL_DTYPE_F32);
    assert!(
        unsafe { parse_view(&empty_tensor_view()) }
            .expect("absent view")
            .is_none()
    );
    assert_eq!(
        unsafe { parse_required_view(&empty_tensor_view()) }.err(),
        Some(KESTREL_ERR_INVALID_ARG)
    );

    let mut non_dense = valid;
    non_dense.strides[0] = 4;
    assert_eq!(
        unsafe { parse_view(&non_dense) }.err(),
        Some(KESTREL_ERR_UNSUPPORTED)
    );
    let mut bad_rank = valid;
    bad_rank.rank = 0;
    assert_eq!(
        unsafe { parse_view(&bad_rank) }.err(),
        Some(KESTREL_ERR_INVALID_ARG)
    );
    let mut bad_rank_large = valid;
    bad_rank_large.rank = 5;
    assert_eq!(
        unsafe { parse_view(&bad_rank_large) }.err(),
        Some(KESTREL_ERR_INVALID_ARG)
    );
    let mut unsupported_dtype = valid;
    unsupported_dtype.dtype = KESTREL_DTYPE_INT8;
    assert_eq!(
        unsafe { parse_view(&unsupported_dtype) }.err(),
        Some(KESTREL_ERR_UNSUPPORTED)
    );
    let mut quantized = valid;
    quantized.quant.kind = KESTREL_QUANT_PER_TENSOR;
    assert_eq!(
        unsafe { parse_view(&quantized) }.err(),
        Some(KESTREL_ERR_UNSUPPORTED)
    );
    let mut flagged = valid;
    flagged.flags = 1;
    assert_eq!(
        unsafe { parse_view(&flagged) }.err(),
        Some(KESTREL_ERR_UNSUPPORTED)
    );
    let mut short_struct = valid;
    short_struct.struct_size = 4;
    assert_eq!(
        unsafe { parse_view(&short_struct) }.err(),
        Some(KESTREL_ERR_INVALID_ARG)
    );
    let mut out_of_bounds = valid;
    out_of_bounds.byte_offset = 48;
    assert_eq!(
        unsafe { parse_view(&out_of_bounds) }.err(),
        Some(KESTREL_ERR_INVALID_ARG)
    );
    let mut overflow = valid;
    overflow.byte_offset = u64::MAX;
    assert_eq!(
        unsafe { parse_view(&overflow) }.err(),
        Some(KESTREL_ERR_INVALID_ARG)
    );

    let zero_dim = env.view(buffer, KESTREL_DTYPE_F32, &[0, 3]);
    let parsed_zero = unsafe { parse_view(&zero_dim) }
        .expect("zero shape view")
        .expect("present view");
    assert_eq!(parsed_zero.numel(), 0);

    let unaligned = env.view_offset(buffer, KESTREL_DTYPE_F32, &[2], 1);
    let parsed_unaligned = unsafe { parse_view(&unaligned) }
        .expect("unaligned view")
        .expect("present view");
    parsed_unaligned
        .write_f32(&[1.5, -2.25])
        .expect("write unaligned");
    assert_eq!(
        parsed_unaligned.read_f32().expect("read unaligned"),
        vec![1.5, -2.25]
    );
}

#[test]
fn embedding_lookup_copies_rows_and_validates_ids() {
    let mut env = TestEnv::new();
    let weight = env.prepare_weight(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2], KESTREL_DTYPE_F32);
    let tokens = env.upload_u32(&[2, 0, 1, 2]);
    let token_view = env.view(tokens, KESTREL_DTYPE_UINT32, &[4]);
    let out = env.alloc_buffer(4 * 2 * 4);
    let out_view = env.view(out, KESTREL_DTYPE_F32, &[4, 2]);
    let mut args = KestrelEmbeddingArgs::new();
    args.weight = weight;
    args.token_ids = token_view;
    args.out = out_view;
    let lookup = env.api.embedding_lookup.expect("embedding_lookup");
    assert_eq!(unsafe { lookup(env.ctx, env.stream, &args) }, KESTREL_OK);
    assert_eq!(
        env.read_f32(out, 8, KESTREL_DTYPE_F32),
        vec![5.0, 6.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );

    let empty_tokens = env.alloc_buffer(0);
    let empty_out = env.alloc_buffer(0);
    let mut empty_args = KestrelEmbeddingArgs::new();
    empty_args.weight = weight;
    empty_args.token_ids = env.view(empty_tokens, KESTREL_DTYPE_UINT32, &[0]);
    empty_args.out = env.view(empty_out, KESTREL_DTYPE_F32, &[0, 2]);
    assert_eq!(
        unsafe { lookup(env.ctx, env.stream, &empty_args) },
        KESTREL_OK
    );

    let bad_tokens = env.upload_u32(&[3]);
    let bad_out = env.alloc_buffer(2 * 4);
    let mut bad_args = KestrelEmbeddingArgs::new();
    bad_args.weight = weight;
    bad_args.token_ids = env.view(bad_tokens, KESTREL_DTYPE_UINT32, &[1]);
    bad_args.out = env.view(bad_out, KESTREL_DTYPE_F32, &[1, 2]);
    assert_eq!(
        unsafe { lookup(env.ctx, env.stream, &bad_args) },
        KESTREL_ERR_INVALID_ARG
    );

    let f16_weight = env.prepare_weight(&[1.0, 2.0, 3.0, 4.0], [2, 2], KESTREL_DTYPE_F16);
    let f16_out = env.alloc_buffer(2 * 4);
    let mut mismatch_args = KestrelEmbeddingArgs::new();
    mismatch_args.weight = f16_weight;
    mismatch_args.token_ids = env.view(bad_tokens, KESTREL_DTYPE_UINT32, &[1]);
    mismatch_args.out = env.view(f16_out, KESTREL_DTYPE_F32, &[1, 2]);
    assert_eq!(
        unsafe { lookup(env.ctx, env.stream, &mismatch_args) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut null_weight_args = KestrelEmbeddingArgs::new();
    null_weight_args.token_ids = env.view(bad_tokens, KESTREL_DTYPE_UINT32, &[1]);
    null_weight_args.out = env.view(f16_out, KESTREL_DTYPE_F32, &[1, 2]);
    assert_eq!(
        unsafe { lookup(env.ctx, env.stream, &null_weight_args) },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn embedding_lookup_f16_rounding_and_out_dtype_match() {
    let mut env = TestEnv::new();
    let weight = env.prepare_weight(&[1.0, 2.0, 3.0, 4.0], [2, 2], KESTREL_DTYPE_F16);
    let tokens = env.upload_u32(&[1]);
    let out = env.alloc_buffer(2 * 2);
    let mut args = KestrelEmbeddingArgs::new();
    args.weight = weight;
    args.token_ids = env.view(tokens, KESTREL_DTYPE_UINT32, &[1]);
    args.out = env.view(out, KESTREL_DTYPE_F16, &[1, 2]);
    let lookup = env.api.embedding_lookup.expect("embedding_lookup");
    assert_eq!(unsafe { lookup(env.ctx, env.stream, &args) }, KESTREL_OK);
    assert_eq!(env.read_f32(out, 2, KESTREL_DTYPE_F16), vec![3.0, 4.0]);
}

#[test]
fn rms_norm_matches_reference_and_supports_in_place() {
    let mut env = TestEnv::new();
    let input_values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let weight_values = [1.0f32, 0.5, 2.0];
    let eps = 1e-5f32;
    let mut expected = Vec::new();
    for row in input_values.as_chunks::<3>().0 {
        let sum: f64 = row.iter().map(|&value| (value as f64).powi(2)).sum();
        let inv = 1.0 / (sum / 3.0 + eps as f64).sqrt();
        for (&value, &weight) in row.iter().zip(weight_values.iter()) {
            expected.push(((value as f64) * inv * (weight as f64)) as f32);
        }
    }

    let input = env.upload_f32(&input_values, KESTREL_DTYPE_F32);
    let weight = env.upload_f32(&weight_values, KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(6 * 4);
    let mut args = KestrelRmsNormArgs::new();
    args.input = env.view(input, KESTREL_DTYPE_F32, &[2, 3]);
    args.weight = env.view(weight, KESTREL_DTYPE_F32, &[3]);
    args.out = env.view(out, KESTREL_DTYPE_F32, &[2, 3]);
    args.eps = eps;
    let rms_norm = env.api.rms_norm.expect("rms_norm");
    assert_eq!(unsafe { rms_norm(env.ctx, env.stream, &args) }, KESTREL_OK);
    assert_close(&env.read_f32(out, 6, KESTREL_DTYPE_F32), &expected, 1e-5);

    let in_place_input = env.upload_f32(&input_values, KESTREL_DTYPE_F32);
    let mut in_place_args = KestrelRmsNormArgs::new();
    in_place_args.input = env.view(in_place_input, KESTREL_DTYPE_F32, &[2, 3]);
    in_place_args.weight = env.view(weight, KESTREL_DTYPE_F32, &[3]);
    in_place_args.out = in_place_args.input;
    in_place_args.eps = eps;
    assert_eq!(
        unsafe { rms_norm(env.ctx, env.stream, &in_place_args) },
        KESTREL_OK
    );
    assert_close(
        &env.read_f32(in_place_input, 6, KESTREL_DTYPE_F32),
        &expected,
        1e-5,
    );

    let mut bad_eps = args;
    bad_eps.eps = f32::NAN;
    assert_eq!(
        unsafe { rms_norm(env.ctx, env.stream, &bad_eps) },
        KESTREL_ERR_INVALID_ARG
    );
    bad_eps.eps = -1.0;
    assert_eq!(
        unsafe { rms_norm(env.ctx, env.stream, &bad_eps) },
        KESTREL_ERR_INVALID_ARG
    );

    let empty = env.alloc_buffer(0);
    let mut empty_args = KestrelRmsNormArgs::new();
    empty_args.input = env.view(empty, KESTREL_DTYPE_F32, &[0, 3]);
    empty_args.weight = env.view(weight, KESTREL_DTYPE_F32, &[3]);
    empty_args.out = env.view(empty, KESTREL_DTYPE_F32, &[0, 3]);
    empty_args.eps = eps;
    assert_eq!(
        unsafe { rms_norm(env.ctx, env.stream, &empty_args) },
        KESTREL_OK
    );

    let mut zero_hidden = empty_args;
    zero_hidden.input = env.view(empty, KESTREL_DTYPE_F32, &[2, 0]);
    zero_hidden.weight = env.view(empty, KESTREL_DTYPE_F32, &[0]);
    zero_hidden.out = env.view(empty, KESTREL_DTYPE_F32, &[2, 0]);
    assert_eq!(
        unsafe { rms_norm(env.ctx, env.stream, &zero_hidden) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut wrong_shape = args;
    wrong_shape.weight = env.view(weight, KESTREL_DTYPE_F32, &[4]);
    assert_eq!(
        unsafe { rms_norm(env.ctx, env.stream, &wrong_shape) },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn add_supports_aliasing_and_zero_elements() {
    let mut env = TestEnv::new();
    let a = env.upload_f32(&[1.0, 2.0, 3.0, 4.0], KESTREL_DTYPE_F32);
    let b = env.upload_f32(&[10.0, 20.0, 30.0, 40.0], KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(16);
    let mut args = KestrelAddArgs::new();
    args.a = env.view(a, KESTREL_DTYPE_F32, &[2, 2]);
    args.b = env.view(b, KESTREL_DTYPE_F32, &[2, 2]);
    args.out = env.view(out, KESTREL_DTYPE_F32, &[2, 2]);
    let add = env.api.add.expect("add");
    assert_eq!(unsafe { add(env.ctx, env.stream, &args) }, KESTREL_OK);
    assert_eq!(
        env.read_f32(out, 4, KESTREL_DTYPE_F32),
        vec![11.0, 22.0, 33.0, 44.0]
    );

    let alias = env.upload_f32(&[1.0, 2.0, 3.0, 4.0], KESTREL_DTYPE_F32);
    let mut alias_args = KestrelAddArgs::new();
    alias_args.a = env.view(alias, KESTREL_DTYPE_F32, &[2, 2]);
    alias_args.b = env.view(b, KESTREL_DTYPE_F32, &[2, 2]);
    alias_args.out = alias_args.a;
    assert_eq!(unsafe { add(env.ctx, env.stream, &alias_args) }, KESTREL_OK);
    assert_eq!(
        env.read_f32(alias, 4, KESTREL_DTYPE_F32),
        vec![11.0, 22.0, 33.0, 44.0]
    );

    let empty = env.alloc_buffer(0);
    let mut empty_args = KestrelAddArgs::new();
    empty_args.a = env.view(empty, KESTREL_DTYPE_F32, &[0, 3]);
    empty_args.b = env.view(empty, KESTREL_DTYPE_F32, &[0, 3]);
    empty_args.out = env.view(empty, KESTREL_DTYPE_F32, &[0, 3]);
    assert_eq!(unsafe { add(env.ctx, env.stream, &empty_args) }, KESTREL_OK);

    let mut mismatch = args;
    mismatch.b = env.view(b, KESTREL_DTYPE_F32, &[2, 1]);
    assert_eq!(
        unsafe { add(env.ctx, env.stream, &mismatch) },
        KESTREL_ERR_INVALID_ARG
    );
    let b_f16 = env.upload_f32(&[10.0, 20.0, 30.0, 40.0], KESTREL_DTYPE_F16);
    let mut dtype_mismatch = args;
    dtype_mismatch.b = env.view(b_f16, KESTREL_DTYPE_F16, &[2, 2]);
    assert_eq!(
        unsafe { add(env.ctx, env.stream, &dtype_mismatch) },
        KESTREL_ERR_INVALID_ARG
    );
    let int_buffer = env.upload_u32(&[1, 2, 3, 4]);
    let mut int_args = args;
    int_args.a = env.view(int_buffer, KESTREL_DTYPE_UINT32, &[2, 2]);
    int_args.b = int_args.a;
    int_args.out = int_args.a;
    assert_eq!(
        unsafe { add(env.ctx, env.stream, &int_args) },
        KESTREL_ERR_UNSUPPORTED
    );
}

#[test]
fn silu_and_mul_matches_reference() {
    let mut env = TestEnv::new();
    let input_values = [1.0f32, -1.0, 2.0, 3.0, 0.0, 2.0, 1.0, 4.0];
    let mut expected = Vec::new();
    for row in input_values.as_chunks::<4>().0 {
        for pair in 0..2 {
            let gate = row[pair] as f64;
            let up = row[pair + 2] as f64;
            let silu = gate / (1.0 + (-gate).exp());
            expected.push((silu * up) as f32);
        }
    }
    let input = env.upload_f32(&input_values, KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(4 * 4);
    let mut args = KestrelSiluMulArgs::new();
    args.input = env.view(input, KESTREL_DTYPE_F32, &[2, 4]);
    args.out = env.view(out, KESTREL_DTYPE_F32, &[2, 2]);
    let silu = env.api.silu_and_mul.expect("silu_and_mul");
    assert_eq!(unsafe { silu(env.ctx, env.stream, &args) }, KESTREL_OK);
    assert_close(&env.read_f32(out, 4, KESTREL_DTYPE_F32), &expected, 1e-5);

    let empty = env.alloc_buffer(0);
    let mut zero_width = KestrelSiluMulArgs::new();
    zero_width.input = env.view(empty, KESTREL_DTYPE_F32, &[2, 0]);
    zero_width.out = env.view(empty, KESTREL_DTYPE_F32, &[2, 0]);
    assert_eq!(
        unsafe { silu(env.ctx, env.stream, &zero_width) },
        KESTREL_OK
    );

    let mut bad_width = args;
    bad_width.out = env.view(out, KESTREL_DTYPE_F32, &[2, 3]);
    assert_eq!(
        unsafe { silu(env.ctx, env.stream, &bad_width) },
        KESTREL_ERR_INVALID_ARG
    );
    let f16_input = env.upload_f32(&input_values, KESTREL_DTYPE_F16);
    let mut bad_dtype = args;
    bad_dtype.input = env.view(f16_input, KESTREL_DTYPE_F16, &[2, 4]);
    assert_eq!(
        unsafe { silu(env.ctx, env.stream, &bad_dtype) },
        KESTREL_ERR_INVALID_ARG
    );
}

fn rope_cache(max_positions: usize, rotary_dim: usize) -> Vec<f32> {
    let mut cache = Vec::new();
    for position in 0..max_positions {
        for index in 0..rotary_dim / 2 {
            cache.push(1.0 - 0.05 * position as f32 - 0.1 * index as f32);
        }
        for index in 0..rotary_dim / 2 {
            cache.push(0.2 + 0.03 * position as f32 + 0.07 * index as f32);
        }
    }
    cache
}

fn rope_expected(
    source: &[f32],
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    positions: &[u32],
    cache: &[f32],
    interleaved: bool,
) -> Vec<f32> {
    let mut values = source.to_vec();
    let half = rotary_dim / 2;
    for (token, &position) in positions.iter().enumerate() {
        for head in 0..heads {
            let base = (token * heads + head) * head_dim;
            for pair in 0..half {
                let cos = cache[position as usize * rotary_dim + pair] as f64;
                let sin = cache[position as usize * rotary_dim + pair + half] as f64;
                let (first, second) = if interleaved {
                    (pair * 2, pair * 2 + 1)
                } else {
                    (pair, pair + half)
                };
                let x1 = values[base + first] as f64;
                let x2 = values[base + second] as f64;
                values[base + first] = (x1 * cos - x2 * sin) as f32;
                values[base + second] = (x2 * cos + x1 * sin) as f32;
            }
        }
    }
    values
}

#[test]
fn rope_split_half_interleaved_and_optional_k() {
    let mut env = TestEnv::new();
    let cache_values = rope_cache(8, 4);
    let cache = env.upload_f32(&cache_values, KESTREL_DTYPE_F32);
    let positions_values = [1u32, 3];
    let positions = env.upload_u32(&positions_values);
    let q_values: Vec<f32> = (1..=16).map(|value| value as f32 * 0.25).collect();
    let k_values: Vec<f32> = (0..8).map(|value| value as f32 * 0.5 - 1.0).collect();
    let expected_q = rope_expected(&q_values, 2, 4, 4, &positions_values, &cache_values, false);
    let expected_k = rope_expected(&k_values, 1, 4, 4, &positions_values, &cache_values, false);

    let q = env.upload_f32(&q_values, KESTREL_DTYPE_F32);
    let k = env.upload_f32(&k_values, KESTREL_DTYPE_F32);
    let mut args = KestrelRopeArgs::new();
    args.q = env.view(q, KESTREL_DTYPE_F32, &[2, 2, 4]);
    args.k = env.view(k, KESTREL_DTYPE_F32, &[2, 1, 4]);
    args.positions = env.view(positions, KESTREL_DTYPE_UINT32, &[2]);
    args.cos_sin_cache = env.view(cache, KESTREL_DTYPE_F32, &[8, 4]);
    args.rotary_dim = 4;
    let rope = env.api.rope.expect("rope");
    assert_eq!(unsafe { rope(env.ctx, env.stream, &args) }, KESTREL_OK);
    assert_close(&env.read_f32(q, 16, KESTREL_DTYPE_F32), &expected_q, 1e-5);
    assert_close(&env.read_f32(k, 8, KESTREL_DTYPE_F32), &expected_k, 1e-5);

    let interleaved_expected_q =
        rope_expected(&q_values, 2, 4, 4, &positions_values, &cache_values, true);
    let q2 = env.upload_f32(&q_values, KESTREL_DTYPE_F32);
    let mut interleaved_args = args;
    interleaved_args.q = env.view(q2, KESTREL_DTYPE_F32, &[2, 2, 4]);
    interleaved_args.k = empty_tensor_view();
    interleaved_args.flags = KESTREL_ROPE_FLAG_INTERLEAVED;
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &interleaved_args) },
        KESTREL_OK
    );
    assert_close(
        &env.read_f32(q2, 16, KESTREL_DTYPE_F32),
        &interleaved_expected_q,
        1e-5,
    );

    let q3 = env.upload_f32(&q_values, KESTREL_DTYPE_F32);
    let mut split_no_k = args;
    split_no_k.q = env.view(q3, KESTREL_DTYPE_F32, &[2, 2, 4]);
    split_no_k.k = empty_tensor_view();
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &split_no_k) },
        KESTREL_OK
    );
    assert_close(&env.read_f32(q3, 16, KESTREL_DTYPE_F32), &expected_q, 1e-5);
}

#[test]
fn rope_rejects_invalid_positions_cache_and_flags() {
    let mut env = TestEnv::new();
    let cache_values = rope_cache(8, 4);
    let cache = env.upload_f32(&cache_values, KESTREL_DTYPE_F32);
    let q_values: Vec<f32> = (1..=8).map(|value| value as f32).collect();
    let q = env.upload_f32(&q_values, KESTREL_DTYPE_F32);
    let positions = env.upload_u32(&[1]);
    let mut args = KestrelRopeArgs::new();
    args.q = env.view(q, KESTREL_DTYPE_F32, &[1, 2, 4]);
    args.k = empty_tensor_view();
    args.positions = env.view(positions, KESTREL_DTYPE_UINT32, &[1]);
    args.cos_sin_cache = env.view(cache, KESTREL_DTYPE_F32, &[8, 4]);
    args.rotary_dim = 4;
    let rope = env.api.rope.expect("rope");

    let mut bad_position = args;
    let positions_bad = env.upload_u32(&[8]);
    bad_position.positions = env.view(positions_bad, KESTREL_DTYPE_UINT32, &[1]);
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &bad_position) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut odd_rotary = args;
    odd_rotary.rotary_dim = 3;
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &odd_rotary) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut zero_rotary = args;
    zero_rotary.rotary_dim = 0;
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &zero_rotary) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut large_rotary = args;
    large_rotary.rotary_dim = 6;
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &large_rotary) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad_flags = args;
    bad_flags.flags = 1 << 3;
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &bad_flags) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut bad_cache_shape = args;
    bad_cache_shape.cos_sin_cache = env.view(cache, KESTREL_DTYPE_F32, &[8, 2]);
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &bad_cache_shape) },
        KESTREL_ERR_INVALID_ARG
    );
    let cache_f16 = env.upload_f32(&cache_values, KESTREL_DTYPE_F16);
    let mut bad_cache_dtype = args;
    bad_cache_dtype.cos_sin_cache = env.view(cache_f16, KESTREL_DTYPE_F16, &[8, 4]);
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &bad_cache_dtype) },
        KESTREL_ERR_INVALID_ARG
    );
    let k_f16 = env.upload_f32(&q_values, KESTREL_DTYPE_F16);
    let mut bad_k_dtype = args;
    bad_k_dtype.k = env.view(k_f16, KESTREL_DTYPE_F16, &[1, 1, 4]);
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &bad_k_dtype) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut missing_q = args;
    missing_q.q = empty_tensor_view();
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &missing_q) },
        KESTREL_ERR_INVALID_ARG
    );
}
