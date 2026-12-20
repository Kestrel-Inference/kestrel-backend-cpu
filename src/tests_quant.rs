// SPDX-License-Identifier: Apache-2.0

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;
use kestrel_model_qwen4_ext::KestrelPleForwardArgs;

use crate::dtype::f32_to_f16_bits;
use crate::handles::{MAGIC_WEIGHT, RefPreparedWeight};
use crate::test_util::{TestEnv, decode_f32, encode_f32};

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (index, (&left, &right)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (left - right).abs() <= tolerance,
            "{label} index {index}: actual {left} expected {right}"
        );
    }
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for &value in values {
        bytes.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes());
    }
    bytes
}

fn quant_schema(kind: u32, storage_dtype: u32, group_size: u32) -> KestrelQuantSchema {
    KestrelQuantSchema {
        struct_size: size_of::<KestrelQuantSchema>() as u32,
        kind,
        storage_dtype,
        scale_dtype: KESTREL_DTYPE_F16,
        zero_point_dtype: KESTREL_DTYPE_UNKNOWN,
        group_size,
        flags: 0,
        reserved0: 0,
    }
}

fn host_source(data: &[u8]) -> KestrelDataSource {
    KestrelDataSource {
        struct_size: size_of::<KestrelDataSource>() as u32,
        kind: KESTREL_SOURCE_HOST,
        host_data: if data.is_empty() {
            ptr::null()
        } else {
            data.as_ptr().cast()
        },
        host_bytes: data.len() as u64,
        buffer: ptr::null_mut(),
        byte_offset: 0,
        byte_length: 0,
    }
}

fn device_source(buffer: *mut KestrelBuffer, offset: u64, length: u64) -> KestrelDataSource {
    KestrelDataSource {
        struct_size: size_of::<KestrelDataSource>() as u32,
        kind: KESTREL_SOURCE_DEVICE,
        host_data: ptr::null(),
        host_bytes: 0,
        buffer,
        byte_offset: offset,
        byte_length: length,
    }
}

fn storage_layout(kind: u32) -> (u32, u32) {
    match kind {
        KESTREL_QUANT_BLOCK_SCALED => (KESTREL_DTYPE_INT4, 32),
        KESTREL_QUANT_PER_CHANNEL => (KESTREL_DTYPE_INT8, 0),
        _ => panic!("unsupported test quant kind"),
    }
}

fn host_quantized_view(
    shape: [u64; 2],
    kind: u32,
    data: &[u8],
    scales: &[u8],
) -> KestrelWeightView {
    let (storage_dtype, group_size) = storage_layout(kind);
    let mut view = empty_weight_view();
    view.dtype = storage_dtype;
    view.quant = quant_schema(kind, storage_dtype, group_size);
    view.rank = 2;
    view.flags = 0;
    view.shape[0] = shape[0];
    view.shape[1] = shape[1];
    view.strides[0] = shape[1];
    view.strides[1] = 1;
    view.data = host_source(data);
    view.scales = host_source(scales);
    view.zero_points = empty_data_source();
    view
}

fn device_quantized_view(
    shape: [u64; 2],
    kind: u32,
    data: KestrelDataSource,
    scales: KestrelDataSource,
) -> KestrelWeightView {
    let (storage_dtype, group_size) = storage_layout(kind);
    let mut view = empty_weight_view();
    view.dtype = storage_dtype;
    view.quant = quant_schema(kind, storage_dtype, group_size);
    view.rank = 2;
    view.flags = 0;
    view.shape[0] = shape[0];
    view.shape[1] = shape[1];
    view.strides[0] = shape[1];
    view.strides[1] = 1;
    view.data = data;
    view.scales = scales;
    view.zero_points = empty_data_source();
    view
}

fn pack_int4(q: &[i32]) -> Vec<u8> {
    assert!(q.len().is_multiple_of(2));
    q.as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let low = (pair[0] & 0x0F) as u8;
            let high = (pair[1] & 0x0F) as u8;
            low | (high << 4)
        })
        .collect()
}

fn block_scaled_parts(shape: [u64; 2], q: &[i32], scales: &[f32]) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let rows = shape[0] as usize;
    let cols = shape[1] as usize;
    assert_eq!(q.len(), rows * cols);
    assert!(cols.is_multiple_of(32));
    let groups = cols / 32;
    assert_eq!(scales.len(), rows * groups);
    let data = pack_int4(q);
    let scale_bytes = f16_bytes(scales);
    let decoded_scales = decode_f32(&scale_bytes, KESTREL_DTYPE_F16);
    let mut expected = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            let scale = decoded_scales[row * groups + col / 32];
            let value = if scale == 0.0 {
                0.0
            } else {
                q[row * cols + col] as f32 * scale
            };
            expected.push(value);
        }
    }
    (data, scale_bytes, expected)
}

fn per_channel_parts(shape: [u64; 2], q: &[i8], scales: &[f32]) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let rows = shape[0] as usize;
    let cols = shape[1] as usize;
    assert_eq!(q.len(), rows * cols);
    assert_eq!(scales.len(), rows);
    let data: Vec<u8> = q.iter().map(|&value| value as u8).collect();
    let scale_bytes = f16_bytes(scales);
    let decoded_scales = decode_f32(&scale_bytes, KESTREL_DTYPE_F16);
    let mut expected = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        let scale = decoded_scales[row];
        for col in 0..cols {
            let value = if scale == 0.0 {
                0.0
            } else {
                q[row * cols + col] as f32 * scale
            };
            expected.push(value);
        }
    }
    (data, scale_bytes, expected)
}

fn i4_pattern(len: usize, seed: usize) -> Vec<i32> {
    (0..len)
        .map(|index| (((index * 7 + seed * 5) % 16) as i32) - 8)
        .collect()
}

fn i8_pattern(len: usize, seed: usize) -> Vec<i8> {
    (0..len)
        .map(|index| (((index * 37 + seed * 19) % 256) as u8) as i8)
        .collect()
}

fn scale_values(count: usize, seed: usize) -> Vec<f32> {
    const PALETTE: [f32; 8] = [-2.0, -1.25, -0.5, -0.25, 0.0, 0.25, 0.5, 1.5];
    (0..count)
        .map(|index| PALETTE[(index * 3 + seed) % PALETTE.len()])
        .collect()
}

fn upload_padded(env: &mut TestEnv, prefix: u64, data: &[u8], suffix: u64) -> *mut KestrelBuffer {
    let mut bytes = vec![0xA5u8; (prefix + suffix) as usize + data.len()];
    bytes[prefix as usize..prefix as usize + data.len()].copy_from_slice(data);
    env.upload_bytes(&bytes)
}

fn prepared_values(weight: *mut KestrelPreparedWeight) -> Vec<f32> {
    let state = unsafe { &*weight.cast::<RefPreparedWeight>() };
    assert_eq!(state.magic, MAGIC_WEIGHT);
    state.values.clone()
}

fn prepare_block_scaled_pair(
    env: &mut TestEnv,
    shape: [u64; 2],
    q: &[i32],
    scales: &[f32],
) -> (*mut KestrelPreparedWeight, *mut KestrelPreparedWeight) {
    let (data, scale_bytes, expected) = block_scaled_parts(shape, q, scales);
    let view = host_quantized_view(shape, KESTREL_QUANT_BLOCK_SCALED, &data, &scale_bytes);
    let quantized = env
        .try_prepare_weight_view(&view)
        .expect("prepare block scaled");
    let dense = env.prepare_weight(&expected, shape, KESTREL_DTYPE_F32);
    (quantized, dense)
}

fn prepare_per_channel_pair(
    env: &mut TestEnv,
    shape: [u64; 2],
    q: &[i8],
    scales: &[f32],
) -> (*mut KestrelPreparedWeight, *mut KestrelPreparedWeight) {
    let (data, scale_bytes, expected) = per_channel_parts(shape, q, scales);
    let view = host_quantized_view(shape, KESTREL_QUANT_PER_CHANNEL, &data, &scale_bytes);
    let quantized = env
        .try_prepare_weight_view(&view)
        .expect("prepare per channel");
    let dense = env.prepare_weight(&expected, shape, KESTREL_DTYPE_F32);
    (quantized, dense)
}

#[test]
fn block_scaled_prepare_decodes_host_and_device_sources() {
    let mut env = TestEnv::new();
    let shape = [2u64, 64];
    let q: Vec<i32> = (0..128i32)
        .map(|index| ((index * 5 + 3) % 16) - 8)
        .collect();
    assert!(q.contains(&-8) && q.contains(&7) && q.contains(&-1));
    let scales = [0.5f32, 0.0, -1.25, 0.25];
    let (data, scale_bytes, expected) = block_scaled_parts(shape, &q, &scales);
    assert_eq!(data.len(), 64);
    assert_eq!(scale_bytes.len(), 8);
    let view = host_quantized_view(shape, KESTREL_QUANT_BLOCK_SCALED, &data, &scale_bytes);
    let host_weight = env
        .try_prepare_weight_view(&view)
        .expect("host block scaled prepare");
    let state = unsafe { &*host_weight.cast::<RefPreparedWeight>() };
    assert_eq!(state.magic, MAGIC_WEIGHT);
    assert_eq!(state.dtype, KESTREL_DTYPE_F32);
    assert!(state.quantized);
    assert_eq!(state.shape, shape);
    assert_eq!(state.values, expected);

    let data_buffer = upload_padded(&mut env, 3, &data, 5);
    let scales_buffer = upload_padded(&mut env, 2, &scale_bytes, 4);
    let device_view = device_quantized_view(
        shape,
        KESTREL_QUANT_BLOCK_SCALED,
        device_source(data_buffer, 3, data.len() as u64),
        device_source(scales_buffer, 2, scale_bytes.len() as u64),
    );
    let device_weight = env
        .try_prepare_weight_view(&device_view)
        .expect("device block scaled prepare");
    assert_eq!(prepared_values(device_weight), expected);
}

#[test]
fn per_channel_prepare_decodes_host_and_device_sources() {
    let mut env = TestEnv::new();
    let shape = [3u64, 5];
    let q = [-128i8, 127, -1, 0, 42, 7, -7, 64, -64, 3, 1, -2, 5, -5, 100];
    let scales = [0.5f32, -2.0, 0.0];
    let (data, scale_bytes, expected) = per_channel_parts(shape, &q, &scales);
    assert_eq!(data.len(), 15);
    assert_eq!(scale_bytes.len(), 6);
    let view = host_quantized_view(shape, KESTREL_QUANT_PER_CHANNEL, &data, &scale_bytes);
    let host_weight = env
        .try_prepare_weight_view(&view)
        .expect("host per channel prepare");
    let state = unsafe { &*host_weight.cast::<RefPreparedWeight>() };
    assert_eq!(state.magic, MAGIC_WEIGHT);
    assert_eq!(state.dtype, KESTREL_DTYPE_F32);
    assert!(state.quantized);
    assert_eq!(state.shape, shape);
    assert_eq!(state.values, expected);

    let data_buffer = upload_padded(&mut env, 1, &data, 2);
    let scales_buffer = upload_padded(&mut env, 4, &scale_bytes, 1);
    let device_view = device_quantized_view(
        shape,
        KESTREL_QUANT_PER_CHANNEL,
        device_source(data_buffer, 1, data.len() as u64),
        device_source(scales_buffer, 4, scale_bytes.len() as u64),
    );
    let device_weight = env
        .try_prepare_weight_view(&device_view)
        .expect("device per channel prepare");
    assert_eq!(prepared_values(device_weight), expected);
}

fn gemm_output(
    env: &mut TestEnv,
    weight: *mut KestrelPreparedWeight,
    a_values: &[f32],
    m: u64,
    k: u64,
    n: u64,
    bias_values: &[f32],
) -> Vec<f32> {
    let a = env.upload_f32(a_values, KESTREL_DTYPE_F32);
    let c = env.alloc_buffer(m * n * 4);
    let bias = env.upload_f32(bias_values, KESTREL_DTYPE_F32);
    let mut args = KestrelGemmArgs::new();
    args.a = env.view(a, KESTREL_DTYPE_F32, &[m, k]);
    args.weight = weight;
    args.c = env.view(c, KESTREL_DTYPE_F32, &[m, n]);
    args.bias = env.view(bias, KESTREL_DTYPE_F32, &[n]);
    args.alpha = 1.25;
    args.beta = 0.0;
    let gemm = env.api.gemm.expect("gemm");
    assert_eq!(unsafe { gemm(env.ctx, env.stream, &args) }, KESTREL_OK);
    env.read_f32(c, (m * n) as usize, KESTREL_DTYPE_F32)
}

#[test]
fn quantized_gemm_matches_explicitly_dequantized_dense_weights() {
    let mut env = TestEnv::new();
    let block_shape = [2u64, 32];
    let block_q = i4_pattern(64, 3);
    let block_scales = scale_values(2, 1);
    let (block_qw, block_dw) =
        prepare_block_scaled_pair(&mut env, block_shape, &block_q, &block_scales);
    let block_a: Vec<f32> = (0..96)
        .map(|index| ((index % 11) as f32) * 0.25 - 1.0)
        .collect();
    let block_bias = [0.5f32, -0.25];
    let block_quant_out = gemm_output(&mut env, block_qw, &block_a, 3, 32, 2, &block_bias);
    let block_dense_out = gemm_output(&mut env, block_dw, &block_a, 3, 32, 2, &block_bias);
    assert_close(
        &block_quant_out,
        &block_dense_out,
        1e-6,
        "block scaled gemm",
    );

    let per_shape = [3u64, 5];
    let per_q = i8_pattern(15, 4);
    let per_scales = scale_values(3, 2);
    let (per_qw, per_dw) = prepare_per_channel_pair(&mut env, per_shape, &per_q, &per_scales);
    let per_a: Vec<f32> = (0..10)
        .map(|index| ((index % 7) as f32) * 0.5 - 1.5)
        .collect();
    let per_bias = [0.25f32, -0.5, 1.0];
    let per_quant_out = gemm_output(&mut env, per_qw, &per_a, 2, 5, 3, &per_bias);
    let per_dense_out = gemm_output(&mut env, per_dw, &per_a, 2, 5, 3, &per_bias);
    assert_close(&per_quant_out, &per_dense_out, 1e-6, "per channel gemm");
}

fn embedding_output(
    env: &mut TestEnv,
    weight: *mut KestrelPreparedWeight,
    tokens: &[u32],
    vocab: usize,
    hidden: usize,
    dtype: u32,
) -> Result<Vec<f32>, KestrelStatus> {
    let token_buffer = env.upload_u32(tokens);
    let out = env.alloc_buffer((tokens.len() * hidden * 4) as u64);
    let mut args = KestrelEmbeddingArgs::new();
    args.weight = weight;
    args.token_ids = env.view(token_buffer, KESTREL_DTYPE_UINT32, &[tokens.len() as u64]);
    args.out = env.view(out, dtype, &[tokens.len() as u64, hidden as u64]);
    let _ = vocab;
    let lookup = env.api.embedding_lookup.expect("embedding_lookup");
    let status = unsafe { lookup(env.ctx, env.stream, &args) };
    if status != KESTREL_OK {
        return Err(status);
    }
    Ok(env.read_f32(out, tokens.len() * hidden, dtype))
}

#[test]
fn quantized_embedding_matches_dense_and_accepts_float_output_dtypes() {
    let mut env = TestEnv::new();
    let shape = [3u64, 4];
    let q = i8_pattern(12, 5);
    let scales = scale_values(3, 3);
    let (data, scale_bytes, expected_values) = per_channel_parts(shape, &q, &scales);
    let view = host_quantized_view(shape, KESTREL_QUANT_PER_CHANNEL, &data, &scale_bytes);
    let quantized = env
        .try_prepare_weight_view(&view)
        .expect("prepare quantized embedding");
    let dense = env.prepare_weight(&expected_values, shape, KESTREL_DTYPE_F32);
    let tokens = [2u32, 0, 1, 2];
    let expected_logical: Vec<f32> = tokens
        .iter()
        .flat_map(|&token| {
            let start = token as usize * 4;
            expected_values[start..start + 4].iter().copied()
        })
        .collect();
    for (dtype, tolerance) in [
        (KESTREL_DTYPE_F32, 1e-6f32),
        (KESTREL_DTYPE_F16, 1e-4f32),
        (KESTREL_DTYPE_BF16, 1e-3f32),
    ] {
        let expected = decode_f32(&encode_f32(&expected_logical, dtype), dtype);
        let actual =
            embedding_output(&mut env, quantized, &tokens, 3, 4, dtype).expect("embedding");
        assert_close(&actual, &expected, tolerance, "quantized embedding");
    }
    let dense_f32 =
        embedding_output(&mut env, dense, &tokens, 3, 4, KESTREL_DTYPE_F32).expect("dense");
    assert_close(&dense_f32, &expected_logical, 1e-6, "dense embedding");
    assert_eq!(
        embedding_output(&mut env, dense, &tokens, 3, 4, KESTREL_DTYPE_F16),
        Err(KESTREL_ERR_INVALID_ARG)
    );

    let block_shape = [2u64, 32];
    let block_q = i4_pattern(64, 6);
    let block_scales = scale_values(2, 5);
    let (block_qw, block_dw) =
        prepare_block_scaled_pair(&mut env, block_shape, &block_q, &block_scales);
    let block_tokens = [1u32, 0, 1];
    let block_quant = embedding_output(&mut env, block_qw, &block_tokens, 2, 32, KESTREL_DTYPE_F32)
        .expect("block quantized embedding");
    let block_dense = embedding_output(&mut env, block_dw, &block_tokens, 2, 32, KESTREL_DTYPE_F32)
        .expect("block dense embedding");
    assert_close(&block_quant, &block_dense, 1e-6, "block embedding");
}

#[test]
fn quantized_moe_matches_explicitly_dequantized_dense_weights() {
    let mut env = TestEnv::new();
    let hidden = 4usize;
    let intermediate = 4usize;
    let make_pair = |env: &mut TestEnv, shape: [u64; 2], seed: usize| {
        let len = (shape[0] * shape[1]) as usize;
        let q = i8_pattern(len, seed);
        let scales = scale_values(shape[0] as usize, seed + 1);
        prepare_per_channel_pair(env, shape, &q, &scales)
    };
    let (router_q, router_d) = make_pair(&mut env, [2, hidden as u64], 20);
    let (gate0_q, gate0_d) = make_pair(&mut env, [2 * intermediate as u64, hidden as u64], 21);
    let (gate1_q, gate1_d) = make_pair(&mut env, [2 * intermediate as u64, hidden as u64], 22);
    let (down0_q, down0_d) = make_pair(&mut env, [hidden as u64, intermediate as u64], 23);
    let (down1_q, down1_d) = make_pair(&mut env, [hidden as u64, intermediate as u64], 24);
    let (shared_up_q, shared_up_d) =
        make_pair(&mut env, [2 * intermediate as u64, hidden as u64], 25);
    let (shared_down_q, shared_down_d) =
        make_pair(&mut env, [hidden as u64, intermediate as u64], 26);
    let (shared_gate_q, shared_gate_d) = make_pair(&mut env, [1, hidden as u64], 27);

    let hidden_values: Vec<f32> = (0..2 * hidden)
        .map(|index| ((index % 9) as f32) * 0.25 - 1.0)
        .collect();
    let run = |env: &mut TestEnv,
               router: *mut KestrelPreparedWeight,
               gate0: *mut KestrelPreparedWeight,
               gate1: *mut KestrelPreparedWeight,
               down0: *mut KestrelPreparedWeight,
               down1: *mut KestrelPreparedWeight,
               shared_up: *mut KestrelPreparedWeight,
               shared_down: *mut KestrelPreparedWeight,
               shared_gate: *mut KestrelPreparedWeight| {
        let hidden_buf = env.upload_f32(&hidden_values, KESTREL_DTYPE_F32);
        let out_buf = env.alloc_buffer((2 * hidden * 4) as u64);
        let gates = [gate0, gate1];
        let downs = [down0, down1];
        let mut args = KestrelMoeForwardArgs::new();
        args.hidden = env.view(hidden_buf, KESTREL_DTYPE_F32, &[2, hidden as u64]);
        args.out = env.view(out_buf, KESTREL_DTYPE_F32, &[2, hidden as u64]);
        args.router_weight = router;
        args.expert_gate_up = gates.as_ptr();
        args.expert_down = downs.as_ptr();
        args.shared_gate_up = shared_up;
        args.shared_down = shared_down;
        args.shared_gate_weight = shared_gate;
        args.num_experts = 2;
        args.top_k = 1;
        args.moe_intermediate_size = intermediate as u32;
        args.shared_intermediate_size = intermediate as u32;
        args.hidden_size = hidden as u32;
        let moe = env.api.moe_forward.expect("moe_forward");
        assert_eq!(unsafe { moe(env.ctx, env.stream, &args) }, KESTREL_OK);
        env.read_f32(out_buf, 2 * hidden, KESTREL_DTYPE_F32)
    };
    let quantized = run(
        &mut env,
        router_q,
        gate0_q,
        gate1_q,
        down0_q,
        down1_q,
        shared_up_q,
        shared_down_q,
        shared_gate_q,
    );
    let dense = run(
        &mut env,
        router_d,
        gate0_d,
        gate1_d,
        down0_d,
        down1_d,
        shared_up_d,
        shared_down_d,
        shared_gate_d,
    );
    assert_close(&quantized, &dense, 1e-5, "quantized moe");
}

#[test]
fn quantized_ple_matches_explicitly_dequantized_dense_weights() {
    let mut env = TestEnv::new();
    let hc = 1usize;
    let hidden = 2usize;
    let channel = hc * hidden;
    let ngram_heads = 1usize;
    let head_dim = 4usize;
    let embed_dim = ngram_heads * head_dim;
    let tokens = 2usize;
    let num_slots = 1usize;
    let kernel = 2usize;
    let history = 1usize;
    let make_pair = |env: &mut TestEnv, shape: [u64; 2], seed: usize| {
        let len = (shape[0] * shape[1]) as usize;
        let q = i8_pattern(len, seed);
        let scales = scale_values(shape[0] as usize, seed + 1);
        prepare_per_channel_pair(env, shape, &q, &scales)
    };
    let (key_q, key_d) = make_pair(&mut env, [channel as u64, embed_dim as u64], 30);
    let (value_q, value_d) = make_pair(&mut env, [hidden as u64, embed_dim as u64], 31);
    let (table_q, table_d) = make_pair(&mut env, [3, head_dim as u64], 32);

    let pattern = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|index| (((index * 5 + seed) % 13) as f32) * 0.25 - 1.0)
            .collect()
    };
    let hyper = pattern(tokens * channel, 40);
    let norm_key = pattern(channel, 41);
    let norm_query = pattern(channel, 42);
    let norm_conv = pattern(channel, 43);
    let conv_weight = pattern(channel * kernel, 44);
    let state_init = pattern(num_slots * channel * history, 45);
    let run = |env: &mut TestEnv,
               key_weight: *mut KestrelPreparedWeight,
               value_weight: *mut KestrelPreparedWeight,
               table_weight: *mut KestrelPreparedWeight| {
        let hyper_buf = env.upload_f32(&hyper, KESTREL_DTYPE_F32);
        let ngram_buf = env.upload_u32(&[1u32, 2]);
        let out_buf = env.alloc_buffer((tokens * channel * 4) as u64);
        let state_buf = env.upload_f32(&state_init, KESTREL_DTYPE_F32);
        let slots_buf = env.upload_u32(&[0]);
        let lens_buf = env.upload_u32(&[2]);
        let norm_key_buf = env.upload_f32(&norm_key, KESTREL_DTYPE_F32);
        let norm_query_buf = env.upload_f32(&norm_query, KESTREL_DTYPE_F32);
        let norm_conv_buf = env.upload_f32(&norm_conv, KESTREL_DTYPE_F32);
        let conv_weight_buf = env.upload_f32(&conv_weight, KESTREL_DTYPE_F32);
        let mut args = KestrelPleForwardArgs::new();
        args.hyper = env.view(
            hyper_buf,
            KESTREL_DTYPE_F32,
            &[tokens as u64, channel as u64],
        );
        args.ngram_rows = env.view(
            ngram_buf,
            KESTREL_DTYPE_UINT32,
            &[tokens as u64, ngram_heads as u64],
        );
        args.key_weight = key_weight;
        args.value_weight = value_weight;
        args.table_weight = table_weight;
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
        args.ngram_heads = ngram_heads as u32;
        args.head_dim_per_ngram = head_dim as u32;
        args.ple_conv_kernel = kernel as u32;
        args.conv_dilation = 1;
        let ple = env.qwen4_ops().ple_forward.expect("ple_forward");
        assert_eq!(unsafe { ple(env.ctx, env.stream, &args) }, KESTREL_OK);
        (
            env.read_f32(out_buf, tokens * channel, KESTREL_DTYPE_F32),
            env.read_f32(state_buf, num_slots * channel * history, KESTREL_DTYPE_F32),
        )
    };
    let (quant_out, quant_state) = run(&mut env, key_q, value_q, table_q);
    let (dense_out, dense_state) = run(&mut env, key_d, value_d, table_d);
    assert_close(&quant_out, &dense_out, 1e-5, "quantized ple out");
    assert_close(&quant_state, &dense_state, 1e-5, "quantized ple state");
}
