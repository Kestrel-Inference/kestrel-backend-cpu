use kestrel_backend_abi::*;

use crate::test_util::TestEnv;

fn read_u32s(env: &TestEnv, buffer: *mut KestrelBuffer, count: usize) -> Vec<u32> {
    let bytes = env.read_bytes(buffer, count * 4);
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks
        .iter()
        .map(|chunk| u32::from_ne_bytes(*chunk))
        .collect()
}

#[test]
fn argmax_handles_ties_nan_and_optional_values() {
    let mut env = TestEnv::new();
    let logits_values = [
        1.0f32,
        3.0,
        3.0,
        2.0,
        f32::NAN,
        f32::NEG_INFINITY,
        f32::NAN,
        -2.0,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        f32::NAN,
    ];
    let logits = env.upload_f32(&logits_values, KESTREL_DTYPE_F32);
    let out_indices = env.alloc_buffer(3 * 4);
    let out_values = env.alloc_buffer(3 * 4);
    let argmax = env.api.argmax.expect("argmax");
    let mut args = KestrelArgmaxArgs::new();
    args.logits = env.view(logits, KESTREL_DTYPE_F32, &[3, 4]);
    args.out_indices = env.view(out_indices, KESTREL_DTYPE_UINT32, &[3]);
    args.out_values = env.view(out_values, KESTREL_DTYPE_F32, &[3]);
    assert_eq!(unsafe { argmax(env.ctx, env.stream, &args) }, KESTREL_OK);
    assert_eq!(read_u32s(&env, out_indices, 3), vec![1, 3, 0]);
    let values = env.read_f32(out_values, 3, KESTREL_DTYPE_F32);
    assert_eq!(values[0], 3.0);
    assert_eq!(values[1], -2.0);
    assert!(values[2].is_nan());

    let out_indices_only = env.alloc_buffer(3 * 4);
    let mut without_values = args;
    without_values.out_indices = env.view(out_indices_only, KESTREL_DTYPE_UINT32, &[3]);
    without_values.out_values = empty_tensor_view();
    assert_eq!(
        unsafe { argmax(env.ctx, env.stream, &without_values) },
        KESTREL_OK
    );
    assert_eq!(read_u32s(&env, out_indices_only, 3), vec![1, 3, 0]);

    let empty = env.alloc_buffer(0);
    let empty_out = env.alloc_buffer(0);
    let mut empty_args = KestrelArgmaxArgs::new();
    empty_args.logits = env.view(empty, KESTREL_DTYPE_F32, &[0, 4]);
    empty_args.out_indices = env.view(empty_out, KESTREL_DTYPE_UINT32, &[0]);
    assert_eq!(
        unsafe { argmax(env.ctx, env.stream, &empty_args) },
        KESTREL_OK
    );

    let f16_logits_values = [0.5f32, 0.5, 1.5];
    let f16_logits = env.upload_f32(&f16_logits_values, KESTREL_DTYPE_F16);
    let f16_indices = env.alloc_buffer(4);
    let f16_values = env.alloc_buffer(4);
    let mut f16_args = KestrelArgmaxArgs::new();
    f16_args.logits = env.view(f16_logits, KESTREL_DTYPE_F16, &[1, 3]);
    f16_args.out_indices = env.view(f16_indices, KESTREL_DTYPE_UINT32, &[1]);
    f16_args.out_values = env.view(f16_values, KESTREL_DTYPE_F32, &[1]);
    assert_eq!(
        unsafe { argmax(env.ctx, env.stream, &f16_args) },
        KESTREL_OK
    );
    assert_eq!(read_u32s(&env, f16_indices, 1), vec![2]);
    assert_eq!(env.read_f32(f16_values, 1, KESTREL_DTYPE_F32), vec![1.5]);

    let mut bad = args;
    bad.flags = 1;
    assert_eq!(
        unsafe { argmax(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut bad = args;
    bad.logits = empty_tensor_view();
    assert_eq!(
        unsafe { argmax(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.out_indices = env.view(out_indices, KESTREL_DTYPE_INT32, &[3]);
    assert_eq!(
        unsafe { argmax(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.out_values = env.view(out_values, KESTREL_DTYPE_F16, &[3]);
    assert_eq!(
        unsafe { argmax(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.out_values = env.view(out_values, KESTREL_DTYPE_F32, &[4]);
    assert_eq!(
        unsafe { argmax(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.out_indices = env.view(out_indices, KESTREL_DTYPE_UINT32, &[2]);
    assert_eq!(
        unsafe { argmax(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let zero_vocab = env.alloc_buffer(0);
    let mut bad = args;
    bad.logits = env.view(zero_vocab, KESTREL_DTYPE_F32, &[3, 0]);
    assert_eq!(
        unsafe { argmax(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let int_logits = env.upload_u32(&[1, 2, 3, 4, 5, 6]);
    let mut bad = args;
    bad.logits = env.view(int_logits, KESTREL_DTYPE_UINT32, &[2, 3]);
    assert_eq!(
        unsafe { argmax(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED
    );
}

#[test]
fn sample_greedy_top_k_and_top_p_are_deterministic() {
    let mut env = TestEnv::new();
    let rows = 5usize;
    let vocab = 5usize;
    let logits_values = [
        0.1f32,
        2.0,
        2.0,
        1.0,
        -1.0,
        f32::NAN,
        1.0,
        1.0,
        f32::NAN,
        0.0,
        0.0,
        5.0,
        2.0,
        1.0,
        -5.0,
        0.0,
        1.0,
        4.0,
        2.0,
        -1.0,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        f32::NAN,
    ];
    let logits = env.upload_f32(&logits_values, KESTREL_DTYPE_F32);
    let out_tokens = env.alloc_buffer((rows * 4) as u64);
    let temperatures = [0.0f32, 0.0, 1.0, 1.0, 0.0];
    let top_p = [1.0f32, 1.0, 1.0, 1.0e-9, 1.0];
    let top_k = [0u32, 0, 1, 0, 0];
    let seeds = [0u64, 0, 0, 0, 0];
    let min_p = [0.0f32; 5];
    let mut args = KestrelSampleArgs::new();
    args.logits = env.view(logits, KESTREL_DTYPE_F32, &[5, 5]);
    args.out_tokens = env.view(out_tokens, KESTREL_DTYPE_UINT32, &[5]);
    args.temperatures = temperatures.as_ptr();
    args.top_p = top_p.as_ptr();
    args.top_k = top_k.as_ptr();
    args.seeds = seeds.as_ptr();
    args.min_p = min_p.as_ptr();
    args.num_rows = rows as u32;
    let sample = env.api.sample.expect("sample");
    assert_eq!(unsafe { sample(env.ctx, env.stream, &args) }, KESTREL_OK);
    assert_eq!(read_u32s(&env, out_tokens, rows), vec![1, 1, 1, 2, 0]);

    let deterministic_rows = 4usize;
    let repeated_row = [0.2f32, 0.7, -0.1, 0.7, 0.0];
    let repeated_logits: Vec<f32> = repeated_row
        .iter()
        .copied()
        .cycle()
        .take(deterministic_rows * vocab)
        .collect();
    let det_logits = env.upload_f32(&repeated_logits, KESTREL_DTYPE_F32);
    let det_out = env.alloc_buffer((deterministic_rows * 4) as u64);
    let det_temperatures = [0.9f32, 0.9, 0.9, 0.9];
    let det_top_p = [0.9f32, 0.9, 0.9, 0.9];
    let det_top_k = [3u32, 3, 0, 10000];
    let det_seeds = [123u64, 123, 456, 789];
    let det_min_p = [0.0f32; 4];
    let mut det_args = KestrelSampleArgs::new();
    det_args.logits = env.view(det_logits, KESTREL_DTYPE_F32, &[4, 5]);
    det_args.out_tokens = env.view(det_out, KESTREL_DTYPE_UINT32, &[4]);
    det_args.temperatures = det_temperatures.as_ptr();
    det_args.top_p = det_top_p.as_ptr();
    det_args.top_k = det_top_k.as_ptr();
    det_args.seeds = det_seeds.as_ptr();
    det_args.min_p = det_min_p.as_ptr();
    det_args.num_rows = deterministic_rows as u32;
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &det_args) },
        KESTREL_OK
    );
    let first = read_u32s(&env, det_out, deterministic_rows);
    assert_eq!(first[0], first[1]);
    assert!(first.iter().all(|&token| (token as usize) < vocab));

    let det_out_second = env.alloc_buffer((deterministic_rows * 4) as u64);
    det_args.out_tokens = env.view(det_out_second, KESTREL_DTYPE_UINT32, &[4]);
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &det_args) },
        KESTREL_OK
    );
    assert_eq!(read_u32s(&env, det_out_second, deterministic_rows), first);

    let empty_logits = env.alloc_buffer(0);
    let empty_out = env.alloc_buffer(0);
    let empty_temperatures: [f32; 0] = [];
    let empty_top_p: [f32; 0] = [];
    let empty_top_k: [u32; 0] = [];
    let empty_seeds: [u64; 0] = [];
    let empty_min_p: [f32; 0] = [];
    let mut empty_args = KestrelSampleArgs::new();
    empty_args.logits = env.view(empty_logits, KESTREL_DTYPE_F32, &[0, 5]);
    empty_args.out_tokens = env.view(empty_out, KESTREL_DTYPE_UINT32, &[0]);
    empty_args.temperatures = empty_temperatures.as_ptr();
    empty_args.top_p = empty_top_p.as_ptr();
    empty_args.top_k = empty_top_k.as_ptr();
    empty_args.seeds = empty_seeds.as_ptr();
    empty_args.min_p = empty_min_p.as_ptr();
    empty_args.num_rows = 0;
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &empty_args) },
        KESTREL_OK
    );
}

#[test]
fn sample_f16_and_invalid_parameters() {
    let mut env = TestEnv::new();
    let sample = env.api.sample.expect("sample");
    let f16_logits_values = [0.0f32, 1.0, 1.0, -2.0];
    let f16_logits = env.upload_f32(&f16_logits_values, KESTREL_DTYPE_F16);
    let out = env.alloc_buffer(4);
    let temperatures = [0.0f32];
    let top_p = [1.0f32];
    let top_k = [0u32];
    let seeds = [0u64];
    let min_p = [0.0f32];
    let mut args = KestrelSampleArgs::new();
    args.logits = env.view(f16_logits, KESTREL_DTYPE_F16, &[1, 4]);
    args.out_tokens = env.view(out, KESTREL_DTYPE_UINT32, &[1]);
    args.temperatures = temperatures.as_ptr();
    args.top_p = top_p.as_ptr();
    args.top_k = top_k.as_ptr();
    args.seeds = seeds.as_ptr();
    args.min_p = min_p.as_ptr();
    args.num_rows = 1;
    assert_eq!(unsafe { sample(env.ctx, env.stream, &args) }, KESTREL_OK);
    assert_eq!(read_u32s(&env, out, 1), vec![1]);

    let logits = env.upload_f32(&[0.0; 4], KESTREL_DTYPE_F32);
    let out2 = env.alloc_buffer(4);
    let mut base = args;
    base.logits = env.view(logits, KESTREL_DTYPE_F32, &[1, 4]);
    base.out_tokens = env.view(out2, KESTREL_DTYPE_UINT32, &[1]);
    base.temperatures = temperatures.as_ptr();
    base.top_p = top_p.as_ptr();
    base.top_k = top_k.as_ptr();
    base.seeds = seeds.as_ptr();
    base.min_p = min_p.as_ptr();
    base.num_rows = 1;

    macro_rules! reject_with {
        ($field:ident, $value:expr, $expected:expr) => {{
            let mut bad = base;
            bad.$field = $value;
            assert_eq!(unsafe { sample(env.ctx, env.stream, &bad) }, $expected);
        }};
    }
    reject_with!(flags, 1, KESTREL_ERR_UNSUPPORTED);
    reject_with!(num_rows, 0, KESTREL_ERR_INVALID_ARG);
    reject_with!(num_rows, 2, KESTREL_ERR_INVALID_ARG);
    reject_with!(logits, empty_tensor_view(), KESTREL_ERR_INVALID_ARG);
    reject_with!(out_tokens, empty_tensor_view(), KESTREL_ERR_INVALID_ARG);
    reject_with!(temperatures, core::ptr::null(), KESTREL_ERR_INVALID_ARG);
    reject_with!(top_p, core::ptr::null(), KESTREL_ERR_INVALID_ARG);
    reject_with!(top_k, core::ptr::null(), KESTREL_ERR_INVALID_ARG);
    reject_with!(seeds, core::ptr::null(), KESTREL_ERR_INVALID_ARG);
    reject_with!(min_p, core::ptr::null(), KESTREL_ERR_INVALID_ARG);

    let invalid_logits = env.view(logits, KESTREL_DTYPE_F32, &[1, 0]);
    reject_with!(logits, invalid_logits, KESTREL_ERR_INVALID_ARG);
    let wrong_out_dtype = env.view(out2, KESTREL_DTYPE_F32, &[1]);
    reject_with!(out_tokens, wrong_out_dtype, KESTREL_ERR_INVALID_ARG);
    let int_logits = env.upload_u32(&[0, 1, 2, 3]);
    let int_logits_view = env.view(int_logits, KESTREL_DTYPE_UINT32, &[1, 4]);
    reject_with!(logits, int_logits_view, KESTREL_ERR_UNSUPPORTED);

    let bad_temperature = [f32::NAN];
    let mut bad = base;
    bad.temperatures = bad_temperature.as_ptr();
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let negative_temperature = [-0.5f32];
    bad.temperatures = negative_temperature.as_ptr();
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let infinite_temperature = [f32::INFINITY];
    bad.temperatures = infinite_temperature.as_ptr();
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );

    let zero_p = [0.0f32];
    let mut bad = base;
    bad.top_p = zero_p.as_ptr();
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let large_p = [1.1f32];
    bad.top_p = large_p.as_ptr();
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let nan_p = [f32::NAN];
    bad.top_p = nan_p.as_ptr();
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let infinite_p = [f32::INFINITY];
    bad.top_p = infinite_p.as_ptr();
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );

    let negative_min_p = [-0.1f32];
    let mut bad = base;
    bad.min_p = negative_min_p.as_ptr();
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let large_min_p = [1.1f32];
    bad.min_p = large_min_p.as_ptr();
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let nan_min_p = [f32::NAN];
    bad.min_p = nan_min_p.as_ptr();
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let infinite_min_p = [f32::INFINITY];
    bad.min_p = infinite_min_p.as_ptr();
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
}

fn test_splitmix64(seed: u64) -> u64 {
    let mut value = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn test_uniform(seed: u64) -> f64 {
    ((test_splitmix64(seed) >> 11) as f64) / 9_007_199_254_740_992.0
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn sample_rows(
    env: &mut TestEnv,
    logits: &[f32],
    rows: usize,
    vocab: usize,
    temperatures: &[f32],
    top_p: &[f32],
    top_k: &[u32],
    seeds: &[u64],
    min_p: &[f32],
) -> Vec<u32> {
    assert_eq!(logits.len(), rows * vocab);
    let logits_buffer = env.upload_f32(logits, KESTREL_DTYPE_F32);
    let out_buffer = env.alloc_buffer((rows * 4) as u64);
    let sample = env.api.sample.expect("sample");
    let mut args = KestrelSampleArgs::new();
    args.logits = env.view(
        logits_buffer,
        KESTREL_DTYPE_F32,
        &[rows as u64, vocab as u64],
    );
    args.out_tokens = env.view(out_buffer, KESTREL_DTYPE_UINT32, &[rows as u64]);
    args.temperatures = temperatures.as_ptr();
    args.top_p = top_p.as_ptr();
    args.top_k = top_k.as_ptr();
    args.seeds = seeds.as_ptr();
    args.min_p = min_p.as_ptr();
    args.num_rows = rows as u32;
    assert_eq!(unsafe { sample(env.ctx, env.stream, &args) }, KESTREL_OK);
    read_u32s(env, out_buffer, rows)
}

#[test]
fn sample_top_p_retains_boundary_ties() {
    let mut env = TestEnv::new();
    let vocab = 8usize;
    let rows = 32usize;
    let logits = vec![1.5f32; rows * vocab];
    let temperatures = vec![1.0f32; rows];
    let top_p = vec![0.05f32; rows];
    let top_k = vec![0u32; rows];
    let seeds: Vec<u64> = (0..rows as u64).collect();
    let min_p = vec![0.0f32; rows];
    let tokens = sample_rows(
        &mut env,
        &logits,
        rows,
        vocab,
        &temperatures,
        &top_p,
        &top_k,
        &seeds,
        &min_p,
    );
    assert!(
        tokens.iter().all(|&token| (token as usize) < vocab),
        "tokens {tokens:?} escaped vocab {vocab}"
    );
    assert!(
        tokens.iter().any(|&token| token != 0),
        "all-equal logits with small top_p always selected token 0: {tokens:?}"
    );
}

#[test]
fn sample_top_k_tie_truncation_keeps_lowest_ids() {
    let mut env = TestEnv::new();
    let vocab = 6usize;
    let rows = 64usize;
    let logits = vec![2.0f32; rows * vocab];
    let temperatures = vec![1.0f32; rows];
    let top_p = vec![1.0f32; rows];
    let top_k = vec![2u32; rows];
    let seeds: Vec<u64> = (0..rows as u64).collect();
    let min_p = vec![0.0f32; rows];
    let tokens = sample_rows(
        &mut env,
        &logits,
        rows,
        vocab,
        &temperatures,
        &top_p,
        &top_k,
        &seeds,
        &min_p,
    );
    assert!(
        tokens.iter().all(|&token| token < 2),
        "top_k=2 all-equal logits produced tokens outside {{0,1}}: {tokens:?}"
    );
    assert!(
        tokens.contains(&0) && tokens.contains(&1),
        "expected both tied tokens {{0,1}} across seeds, got {tokens:?}"
    );
}

#[test]
fn sample_draws_in_token_id_order() {
    let mut env = TestEnv::new();
    let logits = [0.2f32.ln(), 0.5f32.ln(), 0.3f32.ln()];
    let seed = (0u64..1_000_000)
        .find(|&candidate| {
            let uniform = test_uniform(candidate);
            uniform > 0.52 && uniform < 0.68
        })
        .expect("a seed with uniform in (0.52, 0.68)");
    let tokens = sample_rows(
        &mut env,
        &logits,
        1,
        3,
        &[1.0f32],
        &[1.0f32],
        &[0u32],
        &[seed],
        &[0.0f32],
    );
    assert_eq!(tokens, vec![1]);
}

#[test]
fn sample_top_k_zero_matches_full_vocab() {
    let mut env = TestEnv::new();
    let row = [0.3f32, -0.2, 1.1, 0.9, -1.0, 0.5, 0.7];
    let vocab = row.len();
    let seeds = [0u64, 1, 7, 42, 12345, 999_999];
    let rows = seeds.len();
    let mut logits = Vec::with_capacity(rows * vocab);
    for _ in 0..rows {
        logits.extend_from_slice(&row);
    }
    let temperatures = vec![1.0f32; rows];
    let top_p = vec![1.0f32; rows];
    let top_k_zero = vec![0u32; rows];
    let top_k_full = vec![vocab as u32; rows];
    let min_p = vec![0.0f32; rows];
    let with_zero = sample_rows(
        &mut env,
        &logits,
        rows,
        vocab,
        &temperatures,
        &top_p,
        &top_k_zero,
        &seeds,
        &min_p,
    );
    let with_full = sample_rows(
        &mut env,
        &logits,
        rows,
        vocab,
        &temperatures,
        &top_p,
        &top_k_full,
        &seeds,
        &min_p,
    );
    assert_eq!(with_zero, with_full);
    assert!(with_zero.iter().all(|&token| (token as usize) < vocab));
}

#[test]
fn sample_min_p_filters_low_weight_tokens_and_keeps_max_ties() {
    let mut env = TestEnv::new();
    let vocab = 6usize;
    let logits = [f32::NAN, 2.0, 2.0, 1.0, 0.5, f32::NEG_INFINITY];
    let rows = 128usize;
    let repeated: Vec<f32> = logits.iter().copied().cycle().take(rows * vocab).collect();
    let temperatures = vec![1.0f32; rows];
    let top_p = vec![1.0f32; rows];
    let top_k = vec![0u32; rows];
    let seeds: Vec<u64> = (0..rows as u64).collect();

    let strict = vec![0.3f32; rows];
    let tokens = sample_rows(
        &mut env,
        &repeated,
        rows,
        vocab,
        &temperatures,
        &top_p,
        &top_k,
        &seeds,
        &strict,
    );
    assert!(
        tokens.iter().all(|&token| matches!(token, 1..=3)),
        "min_p=0.3 kept tokens outside {{1,2,3}}: {tokens:?}"
    );
    assert!(
        tokens.contains(&1) && tokens.contains(&2),
        "all max ties must stay eligible: {tokens:?}"
    );
    assert!(
        tokens.contains(&3),
        "weight >= min_p token never sampled: {tokens:?}"
    );

    let half = vec![0.5f32; rows];
    let tokens = sample_rows(
        &mut env,
        &repeated,
        rows,
        vocab,
        &temperatures,
        &top_p,
        &top_k,
        &seeds,
        &half,
    );
    assert!(
        tokens.iter().all(|&token| matches!(token, 1 | 2)),
        "min_p=0.5 must keep only max ties: {tokens:?}"
    );
    assert!(tokens.contains(&1) && tokens.contains(&2));

    let one = vec![1.0f32; rows];
    let tokens = sample_rows(
        &mut env,
        &repeated,
        rows,
        vocab,
        &temperatures,
        &top_p,
        &top_k,
        &seeds,
        &one,
    );
    assert!(
        tokens.iter().all(|&token| matches!(token, 1 | 2)),
        "min_p=1.0 must keep only max ties: {tokens:?}"
    );
    assert!(tokens.contains(&1) && tokens.contains(&2));

    let zero = vec![0.0f32; rows];
    let tokens = sample_rows(
        &mut env,
        &repeated,
        rows,
        vocab,
        &temperatures,
        &top_p,
        &top_k,
        &seeds,
        &zero,
    );
    assert!(
        tokens.iter().all(|&token| (1..=4).contains(&token)),
        "min_p=0 must never keep NaN or -inf logits: {tokens:?}"
    );

    let greedy_min_p = vec![1.0f32; rows];
    let greedy_temps = vec![0.0f32; rows];
    let greedy = sample_rows(
        &mut env,
        &repeated,
        rows,
        vocab,
        &greedy_temps,
        &top_p,
        &top_k,
        &seeds,
        &greedy_min_p,
    );
    assert!(
        greedy.iter().all(|&token| token == 1),
        "greedy ties choose lowest id and ignore min_p: {greedy:?}"
    );
}

#[test]
fn sample_min_p_composes_with_top_k_and_top_p() {
    let mut env = TestEnv::new();
    let vocab = 4usize;
    let logits = [f32::NAN, 2.0, 1.9, 1.0];
    let rows = 96usize;
    let repeated: Vec<f32> = logits.iter().copied().cycle().take(rows * vocab).collect();
    let temperatures = vec![1.0f32; rows];
    let seeds: Vec<u64> = (0..rows as u64).collect();
    let min_p = vec![0.05f32; rows];

    let top_p_one = vec![1.0f32; rows];
    let top_k_one = vec![1u32; rows];
    let tokens = sample_rows(
        &mut env,
        &repeated,
        rows,
        vocab,
        &temperatures,
        &top_p_one,
        &top_k_one,
        &seeds,
        &min_p,
    );
    assert!(
        tokens.iter().all(|&token| token == 1),
        "top_k=1 keeps only the highest surviving logit: {tokens:?}"
    );

    let top_k_two = vec![2u32; rows];
    let tokens = sample_rows(
        &mut env,
        &repeated,
        rows,
        vocab,
        &temperatures,
        &top_p_one,
        &top_k_two,
        &seeds,
        &min_p,
    );
    assert!(
        tokens.iter().all(|&token| matches!(token, 1 | 2)),
        "min_p filters before top_k=2: {tokens:?}"
    );
    assert!(tokens.contains(&1) && tokens.contains(&2));

    let tiny_top_p = vec![1.0e-9f32; rows];
    let top_k_zero = vec![0u32; rows];
    let tokens = sample_rows(
        &mut env,
        &repeated,
        rows,
        vocab,
        &temperatures,
        &tiny_top_p,
        &top_k_zero,
        &seeds,
        &min_p,
    );
    assert!(
        tokens.iter().all(|&token| token == 1),
        "top_p boundary over survivors keeps only the max: {tokens:?}"
    );

    let exact_weights = [0.0f32, 0.2f32.ln(), 0.1f32.ln(), 0.05f32.ln()];
    let repeated_weights: Vec<f32> = exact_weights
        .iter()
        .copied()
        .cycle()
        .take(rows * vocab)
        .collect();
    let min_p_15 = vec![0.15f32; rows];
    let top_p_80 = vec![0.8f32; rows];
    let top_k_zero = vec![0u32; rows];
    let tokens = sample_rows(
        &mut env,
        &repeated_weights,
        rows,
        vocab,
        &temperatures,
        &top_p_80,
        &top_k_zero,
        &seeds,
        &min_p_15,
    );
    assert!(
        tokens.iter().all(|&token| token == 0),
        "top_p must sum surviving probabilities only: {tokens:?}"
    );

    let all_nan = vec![f32::NAN; rows * vocab];
    let min_p_zero = vec![0.0f32; rows];
    let tokens = sample_rows(
        &mut env,
        &all_nan,
        rows,
        vocab,
        &temperatures,
        &top_p_one,
        &top_k_zero,
        &seeds,
        &min_p_zero,
    );
    assert!(
        tokens.iter().all(|&token| token == 0),
        "all-NaN rows never keep NaN tokens and fall back to token 0: {tokens:?}"
    );
}
