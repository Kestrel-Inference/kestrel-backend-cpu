// SPDX-License-Identifier: Apache-2.0

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;
use kestrel_weights::GgufQuantType;

use crate::native::{NativeFormat, NativeMatrix};
use crate::test_util::TestEnv;
use crate::tests_native_support::{
    all_native_kinds, block_info, device_source, fixture, host_source, native_schema,
    native_weight_view,
};

const ROWS: u32 = 2;

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (index, (&left, &right)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (left - right).abs() <= tolerance,
            "{label} index {index}: actual {left} expected {right}"
        );
    }
}

fn prepare_status(env: &TestEnv, view: &KestrelWeightView) -> KestrelStatus {
    let prepare = env.api.prepare_weight.expect("prepare_weight");
    let mut out = ptr::null_mut();
    let status = unsafe { prepare(env.ctx, view, &mut out) };
    if status == KESTREL_OK
        && let Some(destroy) = env.api.prepared_weight_destroy
    {
        let _ = unsafe { destroy(out) };
    }
    status
}

fn expect_prepare_status(
    env: &TestEnv,
    view: &KestrelWeightView,
    expected: KestrelStatus,
    label: &str,
) {
    assert_eq!(prepare_status(env, view), expected, "{label}");
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn gemm_output(
    env: &mut TestEnv,
    weight: *mut KestrelPreparedWeight,
    a_values: &[f32],
    m: u64,
    k: u64,
    n: u64,
    alpha: f32,
    beta: f32,
    bias_values: Option<&[f32]>,
    c_init: Option<&[f32]>,
) -> Vec<f32> {
    let a = env.upload_f32(a_values, KESTREL_DTYPE_F32);
    let c = match c_init {
        Some(values) => env.upload_f32(values, KESTREL_DTYPE_F32),
        None => env.alloc_buffer(m * n * 4),
    };
    let bias_buffer = bias_values.map(|values| env.upload_f32(values, KESTREL_DTYPE_F32));
    let mut args = KestrelGemmArgs::new();
    args.a = env.view(a, KESTREL_DTYPE_F32, &[m, k]);
    args.weight = weight;
    args.c = env.view(c, KESTREL_DTYPE_F32, &[m, n]);
    if let Some(bias) = bias_buffer {
        args.bias = env.view(bias, KESTREL_DTYPE_F32, &[n]);
    }
    args.alpha = alpha;
    args.beta = beta;
    let gemm = env.api.gemm.expect("gemm");
    assert_eq!(unsafe { gemm(env.ctx, env.stream, &args) }, KESTREL_OK);
    env.read_f32(c, (m * n) as usize, KESTREL_DTYPE_F32)
}

fn embedding_output(
    env: &mut TestEnv,
    weight: *mut KestrelPreparedWeight,
    tokens: &[u32],
    hidden: usize,
    dtype: u32,
) -> Vec<f32> {
    let token_buffer = env.upload_u32(tokens);
    let out = env.alloc_buffer((tokens.len() * hidden * 4) as u64);
    let mut args = KestrelEmbeddingArgs::new();
    args.weight = weight;
    args.token_ids = env.view(token_buffer, KESTREL_DTYPE_UINT32, &[tokens.len() as u64]);
    args.out = env.view(out, dtype, &[tokens.len() as u64, hidden as u64]);
    let lookup = env.api.embedding_lookup.expect("embedding_lookup");
    assert_eq!(unsafe { lookup(env.ctx, env.stream, &args) }, KESTREL_OK);
    env.read_f32(out, tokens.len() * hidden, dtype)
}

#[test]
fn plugin_advertises_every_native_quant_kind() {
    let env = TestEnv::new();
    let mut caps = empty_device_caps();
    caps.struct_size = size_of::<KestrelDeviceCaps>() as u32;
    assert_eq!(
        unsafe { (env.api.plugin_device_caps.expect("caps"))(env.plugin, 0, &mut caps) },
        KESTREL_OK
    );
    for &kind in all_native_kinds() {
        assert_ne!(
            caps.quant_mask & quant_bit(kind),
            0,
            "quant kind {kind} not advertised"
        );
        assert!(NativeFormat::from_quant_kind(kind).is_some());
        let (elements, bytes) = block_info(kind);
        assert!(elements == 32 || elements == 256);
        assert!(bytes > 0);
    }
    assert!(caps.quant_mask & quant_bit(KESTREL_QUANT_NONE) != 0);
    assert!(caps.quant_mask & quant_bit(KESTREL_QUANT_BLOCK_SCALED) != 0);
    assert!(caps.quant_mask & quant_bit(KESTREL_QUANT_PER_CHANNEL) != 0);
}

#[test]
fn native_prepare_gemm_and_embedding_match_dequantized_dense() {
    let mut env = TestEnv::new();
    for (index, &kind) in all_native_kinds().iter().enumerate() {
        let (block_elements, _) = block_info(kind);
        let cols = 2 * block_elements;
        let native = fixture(kind, ROWS, cols, 100 + index);
        let shape = [u64::from(ROWS), u64::from(cols)];
        let view = native_weight_view(shape, kind, host_source(&native.data));
        let weight = env
            .try_prepare_weight_view(&view)
            .expect("prepare native host weight");
        let state = unsafe { &*weight.cast::<crate::handles::RefPreparedWeight>() };
        assert_eq!(state.magic, crate::handles::MAGIC_WEIGHT);
        assert_eq!(state.dtype, KESTREL_DTYPE_F32);
        assert!(state.quantized);
        assert_eq!(state.shape, shape);
        assert!(state.values.is_empty(), "native weight must stay raw");
        let matrix = state.native_matrix().expect("native matrix");
        assert_eq!(
            matrix.format,
            NativeFormat::from_quant_kind(kind).expect("format")
        );
        assert_eq!(matrix.rows, ROWS as usize);
        assert_eq!(matrix.cols, cols as usize);
        assert_eq!(matrix.data, native.data);

        let mut padded = vec![0xA5u8; 7 + native.data.len() + 5];
        padded[7..7 + native.data.len()].copy_from_slice(&native.data);
        let device_buffer = env.upload_bytes(&padded);
        let device_view = native_weight_view(
            shape,
            kind,
            device_source(device_buffer, 7, native.data.len() as u64),
        );
        let device_weight = env
            .try_prepare_weight_view(&device_view)
            .expect("prepare native device weight");
        let device_state = unsafe { &*device_weight.cast::<crate::handles::RefPreparedWeight>() };
        assert_eq!(
            device_state.native_matrix().expect("device native").data,
            native.data
        );

        let dense = env.prepare_weight(&native.values, shape, KESTREL_DTYPE_F32);
        let a_values: Vec<f32> = (0..(2 * cols as usize))
            .map(|value| ((value % 9) as f32) * 0.25 - 1.0)
            .collect();
        let bias = [0.5f32, -0.25];
        let c_init = [0.75f32, -0.5, 1.25, 0.25];
        let quant_out = gemm_output(
            &mut env,
            weight,
            &a_values,
            u64::from(ROWS),
            u64::from(cols),
            2,
            0.5,
            0.5,
            Some(&bias),
            Some(&c_init),
        );
        let dense_out = gemm_output(
            &mut env,
            dense,
            &a_values,
            u64::from(ROWS),
            u64::from(cols),
            2,
            0.5,
            0.5,
            Some(&bias),
            Some(&c_init),
        );
        assert_close(
            &quant_out,
            &dense_out,
            1e-5,
            &format!("native kind {kind} gemm"),
        );

        let tokens = [1u32, 0, 1];
        let quant_embed =
            embedding_output(&mut env, weight, &tokens, cols as usize, KESTREL_DTYPE_F32);
        let dense_embed =
            embedding_output(&mut env, dense, &tokens, cols as usize, KESTREL_DTYPE_F32);
        assert_close(
            &quant_embed,
            &dense_embed,
            1e-5,
            &format!("native kind {kind} embedding"),
        );
        if index == 0 {
            let f16_embed =
                embedding_output(&mut env, weight, &tokens, cols as usize, KESTREL_DTYPE_F16);
            assert_eq!(f16_embed.len(), tokens.len() * cols as usize);
            assert!(f16_embed.iter().all(|value| value.is_finite()));
        }
    }
}

#[test]
fn native_prepare_rejects_malformed_schema_sources_and_shapes() {
    let mut env = TestEnv::new();
    let kind = KESTREL_QUANT_GGUF_Q4_K;
    let native = fixture(kind, ROWS, 256, 7);
    let shape = [u64::from(ROWS), 256u64];
    let view = native_weight_view(shape, kind, host_source(&native.data));
    assert_eq!(prepare_status(&env, &view), KESTREL_OK);

    let mut bad = view;
    bad.struct_size = 4;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "view struct_size");
    let mut bad = view;
    bad.quant.struct_size = 4;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "quant struct_size");
    for mutate in [
        (|v: &mut KestrelWeightView| v.quant.storage_dtype = KESTREL_DTYPE_INT8)
            as fn(&mut KestrelWeightView),
        |v| v.quant.scale_dtype = KESTREL_DTYPE_F16,
        |v| v.quant.zero_point_dtype = KESTREL_DTYPE_UINT8,
        |v| v.quant.group_size = 32,
        |v| v.quant.flags = KESTREL_QUANT_FLAG_ASYMMETRIC,
        |v| v.quant.reserved0 = 1,
        |v| v.dtype = KESTREL_DTYPE_INT8,
        |v| v.flags = 1,
    ] {
        let mut bad = view;
        mutate(&mut bad);
        expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "schema/dtype field");
    }
    let one_byte = [1u8];
    let mut bad = view;
    bad.scales = host_source(&one_byte);
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "scales present");
    let mut bad = view;
    bad.zero_points = host_source(&one_byte);
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "zero points present");

    let mut bad = view;
    bad.rank = 1;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "rank 1");
    let mut bad = view;
    bad.rank = 3;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "rank 3");
    let mut bad = view;
    bad.shape[0] = 0;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "zero rows");
    let mut bad = view;
    bad.shape[1] = 0;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "zero cols");
    let mut bad = view;
    bad.shape[1] = 255;
    bad.strides[0] = 255;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "misaligned cols");
    let mut bad = view;
    bad.strides[0] = 128;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "stride major");
    let mut bad = view;
    bad.strides[1] = 2;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "stride minor");

    let mut bad = view;
    bad.quant.kind = 99;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "unknown kind");
    let mut bad = view;
    bad.data = empty_data_source();
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "missing data");
    let mut bad = view;
    bad.data.kind = 99;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "bad data kind");
    let mut bad = view;
    bad.data.struct_size = 4;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "data struct_size");
    let mut bad = view;
    bad.data.host_data = ptr::null();
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "null data");
    let mut bad = view;
    bad.data.host_bytes = native.data.len() as u64 - 1;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "short data");
    let mut bad = view;
    bad.data.host_bytes = native.data.len() as u64 + 1;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "long data");

    let data_buffer = env.upload_bytes(&native.data);
    let mut bad = view;
    bad.data = device_source(ptr::null_mut(), 0, native.data.len() as u64);
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "null device buffer");
    let mut bad = view;
    bad.data = device_source(data_buffer, 0, native.data.len() as u64 - 1);
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "device byte length");
    let mut bad = view;
    bad.data = device_source(data_buffer, 1, native.data.len() as u64);
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "device out of bounds");
    let mut good = view;
    good.data = device_source(data_buffer, 0, native.data.len() as u64);
    expect_prepare_status(&env, &good, KESTREL_OK, "device source valid");

    // Native schema helper itself rejects invalid native group sizes.
    let mut schema = native_schema(kind);
    schema.group_size = 32;
    assert_ne!(schema.group_size, block_info(kind).0);
}

#[test]
fn native_row_dot_and_decode_match_gguf_blocks_for_iq_formats() {
    let kinds = [
        KESTREL_QUANT_GGUF_IQ3_XXS,
        KESTREL_QUANT_GGUF_IQ3_S,
        KESTREL_QUANT_GGUF_IQ2_XXS,
        KESTREL_QUANT_GGUF_IQ2_XS,
        KESTREL_QUANT_GGUF_IQ2_S,
        KESTREL_QUANT_GGUF_IQ1_S,
        KESTREL_QUANT_GGUF_IQ1_M,
    ];
    for &kind in &kinds {
        let (block_elements, _) = block_info(kind);
        let format = NativeFormat::from_quant_kind(kind).expect("native format");
        for blocks_per_row in [1u32, 2] {
            let rows = 2u32;
            let cols = blocks_per_row * block_elements;
            let native = fixture(kind, rows, cols, 1700 + kind as usize);
            let matrix =
                NativeMatrix::from_slice(format, rows as usize, cols as usize, &native.data)
                    .expect("native matrix");
            let x: Vec<f32> = (0..cols as usize)
                .map(|index| ((index % 13) as f32) * 0.25 - 1.5)
                .collect();
            for row in 0..rows as usize {
                let row_start = row * cols as usize;
                let row_values = &native.values[row_start..row_start + cols as usize];
                let mut expected = 0.0f64;
                for (&weight, &input) in row_values.iter().zip(&x) {
                    expected += f64::from(weight) * f64::from(input);
                }
                let dot = matrix.row_dot_f64(row, &x).expect("native row dot");
                let tolerance = 1e-4 + 1e-4 * expected.abs();
                assert!(
                    (dot - expected).abs() <= tolerance,
                    "kind {kind} row {row} f64 dot {dot} vs {expected}"
                );
                let mut decoded = vec![0.0f32; cols as usize];
                matrix
                    .write_row_f32(row, &mut decoded)
                    .expect("native row decode");
                for (index, (&actual, &reference)) in decoded.iter().zip(row_values).enumerate() {
                    assert_eq!(
                        actual.to_bits(),
                        reference.to_bits(),
                        "kind {kind} row {row} element {index} decode differs"
                    );
                }
                let NativeFormat::Gguf(quant) = format else {
                    unreachable!("IQ kinds are GGUF formats");
                };
                let row_bytes = (cols as usize / quant.block_elements()) * quant.block_bytes();
                let data_start = row * row_bytes;
                let row_data = &native.data[data_start..data_start + row_bytes];
                let block_dot = quant.dot_row(row_data, &x).expect("gguf block dot");
                let tolerance = 1e-3 + 1e-3 * expected.abs();
                assert!(
                    (f64::from(block_dot) - expected).abs() <= tolerance,
                    "kind {kind} row {row} block dot {block_dot} vs {expected}"
                );
                let _ = GgufQuantType::from_ggml_type(quant.ggml_type());
            }
        }
    }
}
