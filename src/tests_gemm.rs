use core::mem::size_of;

use kestrel_backend_abi::*;

use crate::handles::{MAGIC_WEIGHT, RefPreparedWeight};
use crate::test_util::{TestEnv, decode_f32, encode_f32, host_weight};

fn prepared_state(weight: *mut KestrelPreparedWeight) -> (u32, [u64; 2], Vec<f32>) {
    let state = unsafe { &*weight.cast::<RefPreparedWeight>() };
    assert_eq!(state.magic, MAGIC_WEIGHT);
    (state.dtype, state.shape, state.values.clone())
}

#[test]
fn prepare_weight_accepts_host_and_device_sources() {
    let mut env = TestEnv::new();
    let prepare = env.api.prepare_weight.expect("prepare_weight");
    let destroy = env
        .api
        .prepared_weight_destroy
        .expect("prepared_weight_destroy");

    let f32_values = [1.5f32, -2.0, 3.25, 4.0];
    let f32_bytes = encode_f32(&f32_values, KESTREL_DTYPE_F32);
    let view = host_weight(KESTREL_DTYPE_F32, [2, 2], &f32_bytes);
    let mut prepared = core::ptr::null_mut();
    assert_eq!(
        unsafe { prepare(env.ctx, &view, &mut prepared) },
        KESTREL_OK
    );
    let (dtype, shape, values) = prepared_state(prepared);
    assert_eq!(dtype, KESTREL_DTYPE_F32);
    assert_eq!(shape, [2, 2]);
    assert_eq!(values, f32_values);
    assert_eq!(unsafe { destroy(prepared) }, KESTREL_OK);

    let half_values = [0.5f32, 2.0, -3.0, 8.0];
    let half_bytes = encode_f32(&half_values, KESTREL_DTYPE_F16);
    let half_view = host_weight(KESTREL_DTYPE_F16, [2, 2], &half_bytes);
    let mut prepared_half = core::ptr::null_mut();
    assert_eq!(
        unsafe { prepare(env.ctx, &half_view, &mut prepared_half) },
        KESTREL_OK
    );
    let (dtype, shape, values) = prepared_state(prepared_half);
    assert_eq!(dtype, KESTREL_DTYPE_F16);
    assert_eq!(shape, [2, 2]);
    assert_eq!(values, decode_f32(&half_bytes, KESTREL_DTYPE_F16));
    assert_eq!(unsafe { destroy(prepared_half) }, KESTREL_OK);

    let bf16_bytes = encode_f32(&half_values, KESTREL_DTYPE_BF16);
    let bf16_view = host_weight(KESTREL_DTYPE_BF16, [2, 2], &bf16_bytes);
    let mut prepared_bf16 = core::ptr::null_mut();
    assert_eq!(
        unsafe { prepare(env.ctx, &bf16_view, &mut prepared_bf16) },
        KESTREL_OK
    );
    let (dtype, _, values) = prepared_state(prepared_bf16);
    assert_eq!(dtype, KESTREL_DTYPE_BF16);
    assert_eq!(values, decode_f32(&bf16_bytes, KESTREL_DTYPE_BF16));
    assert_eq!(unsafe { destroy(prepared_bf16) }, KESTREL_OK);

    let mut device_bytes = vec![0xFFu8; 16];
    device_bytes.extend_from_slice(&f32_bytes);
    let device_buffer = env.upload_bytes(&device_bytes);
    let mut device_view = empty_weight_view();
    device_view.dtype = KESTREL_DTYPE_F32;
    device_view.quant = quant_schema_plain(KESTREL_DTYPE_F32);
    device_view.rank = 2;
    device_view.shape[0] = 2;
    device_view.shape[1] = 2;
    device_view.strides[0] = 2;
    device_view.strides[1] = 1;
    device_view.data = KestrelDataSource {
        struct_size: size_of::<KestrelDataSource>() as u32,
        kind: KESTREL_SOURCE_DEVICE,
        host_data: core::ptr::null(),
        host_bytes: 0,
        buffer: device_buffer,
        byte_offset: 16,
        byte_length: f32_bytes.len() as u64,
    };
    let mut prepared_device = core::ptr::null_mut();
    assert_eq!(
        unsafe { prepare(env.ctx, &device_view, &mut prepared_device) },
        KESTREL_OK
    );
    let (_, _, values) = prepared_state(prepared_device);
    assert_eq!(values, f32_values);
    assert_eq!(unsafe { destroy(prepared_device) }, KESTREL_OK);
}

#[test]
fn prepare_weight_rejects_invalid_views_and_sources() {
    let mut env = TestEnv::new();
    let prepare = env.api.prepare_weight.expect("prepare_weight");
    let bytes = encode_f32(&[1.0, 2.0, 3.0, 4.0], KESTREL_DTYPE_F32);
    let good = host_weight(KESTREL_DTYPE_F32, [2, 2], &bytes);
    let mut out = core::ptr::null_mut();
    assert_eq!(
        unsafe { prepare(core::ptr::null_mut(), &good, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { prepare(env.ctx, core::ptr::null(), &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { prepare(env.ctx, &good, core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut bad = good;
    bad.struct_size = 4;
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = good;
    bad.quant.struct_size = 4;
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = good;
    bad.quant.kind = KESTREL_QUANT_PER_CHANNEL;
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut bad = good;
    bad.flags = 1;
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut bad = good;
    bad.dtype = KESTREL_DTYPE_INT8;
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut bad = good;
    bad.dtype = KESTREL_DTYPE_UINT32;
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut bad = good;
    bad.rank = 1;
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = good;
    bad.strides[0] = 3;
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut bad = good;
    bad.scales.kind = KESTREL_QUANT_PER_TENSOR;
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut bad = good;
    bad.zero_points.kind = KESTREL_QUANT_PER_TENSOR;
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut bad = good;
    bad.data.struct_size = 4;
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = good;
    bad.data.kind = KESTREL_SOURCE_NONE;
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = good;
    bad.data.kind = 99;
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut bad = good;
    bad.data.host_data = core::ptr::null();
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = good;
    bad.data.host_bytes = 4;
    assert_eq!(
        unsafe { prepare(env.ctx, &bad, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut empty = host_weight(KESTREL_DTYPE_F32, [0, 2], &[]);
    empty.data.host_bytes = 0;
    assert_eq!(unsafe { prepare(env.ctx, &empty, &mut out) }, KESTREL_OK);
    let destroy = env
        .api
        .prepared_weight_destroy
        .expect("prepared_weight_destroy");
    assert_eq!(unsafe { destroy(out) }, KESTREL_OK);
    assert_eq!(
        unsafe { destroy(core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );

    let buffer = env.upload_bytes(&bytes);
    let mut device = good;
    device.data = KestrelDataSource {
        struct_size: size_of::<KestrelDataSource>() as u32,
        kind: KESTREL_SOURCE_DEVICE,
        host_data: core::ptr::null(),
        host_bytes: 0,
        buffer: core::ptr::null_mut(),
        byte_offset: 0,
        byte_length: bytes.len() as u64,
    };
    assert_eq!(
        unsafe { prepare(env.ctx, &device, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    device.data.buffer = buffer;
    device.data.byte_length = 4;
    assert_eq!(
        unsafe { prepare(env.ctx, &device, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    device.data.byte_length = bytes.len() as u64;
    device.data.byte_offset = 1;
    assert_eq!(
        unsafe { prepare(env.ctx, &device, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    device.data.byte_offset = 0;
    device.data.buffer = buffer;
    assert_eq!(unsafe { prepare(env.ctx, &device, &mut out) }, KESTREL_OK);
    assert_eq!(unsafe { destroy(out) }, KESTREL_OK);

    let mut shape_overflow = good;
    shape_overflow.shape = [u64::MAX, 4, 0, 0];
    shape_overflow.strides[0] = 4;
    assert_eq!(
        unsafe { prepare(env.ctx, &shape_overflow, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn gemm_matches_reference_with_bias_and_beta() {
    let mut env = TestEnv::new();
    let weight_values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let weight = env
        .prepare_weight(&weight_values, [3, 2], KESTREL_DTYPE_F32)
        .cast();
    let a_values = [1.0f32, 0.0, 0.0, 1.0];
    let a = env.upload_f32(&a_values, KESTREL_DTYPE_F32);
    let c = env.upload_f32(&[0.0; 6], KESTREL_DTYPE_F32);
    let bias = env.upload_f32(&[0.5, -0.5, 1.5], KESTREL_DTYPE_F32);
    let gemm = env.api.gemm.expect("gemm");

    let mut args = KestrelGemmArgs::new();
    args.a = env.view(a, KESTREL_DTYPE_F32, &[2, 2]);
    args.weight = weight;
    args.c = env.view(c, KESTREL_DTYPE_F32, &[2, 3]);
    args.bias = env.view(bias, KESTREL_DTYPE_F32, &[3]);
    args.alpha = 1.0;
    args.beta = 0.0;
    assert_eq!(unsafe { gemm(env.ctx, env.stream, &args) }, KESTREL_OK);
    assert_eq!(
        env.read_f32(c, 6, KESTREL_DTYPE_F32),
        vec![1.5, 2.5, 6.5, 2.5, 3.5, 7.5]
    );

    let c2 = env.upload_f32(&[1.0; 6], KESTREL_DTYPE_F32);
    let mut args2 = args;
    args2.c = env.view(c2, KESTREL_DTYPE_F32, &[2, 3]);
    args2.alpha = 2.0;
    args2.beta = 0.5;
    assert_eq!(unsafe { gemm(env.ctx, env.stream, &args2) }, KESTREL_OK);
    assert_eq!(
        env.read_f32(c2, 6, KESTREL_DTYPE_F32),
        vec![3.0, 6.0, 12.0, 5.0, 8.0, 14.0]
    );

    let c3 = env.upload_f32(&[f32::NAN; 6], KESTREL_DTYPE_F32);
    let mut args3 = args;
    args3.c = env.view(c3, KESTREL_DTYPE_F32, &[2, 3]);
    args3.bias = empty_tensor_view();
    args3.alpha = 1.0;
    args3.beta = 0.0;
    assert_eq!(unsafe { gemm(env.ctx, env.stream, &args3) }, KESTREL_OK);
    assert_eq!(
        env.read_f32(c3, 6, KESTREL_DTYPE_F32),
        vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
    );
}

#[test]
fn gemm_handles_zero_dimensions_and_f16_output() {
    let mut env = TestEnv::new();
    let gemm = env.api.gemm.expect("gemm");
    let weight = env
        .prepare_weight(&[1.0, 2.0, 3.0, 4.0], [2, 2], KESTREL_DTYPE_F32)
        .cast();
    let empty = env.alloc_buffer(0);

    let mut m_zero = KestrelGemmArgs::new();
    m_zero.weight = weight;
    m_zero.a = env.view(empty, KESTREL_DTYPE_F32, &[0, 2]);
    m_zero.c = env.view(empty, KESTREL_DTYPE_F32, &[0, 2]);
    m_zero.alpha = 1.0;
    m_zero.beta = 0.0;
    assert_eq!(unsafe { gemm(env.ctx, env.stream, &m_zero) }, KESTREL_OK);

    let zero_weight = env.prepare_weight(&[], [0, 2], KESTREL_DTYPE_F32).cast();
    let a = env.upload_f32(&[1.0, 2.0, 3.0, 4.0], KESTREL_DTYPE_F32);
    let mut n_zero = KestrelGemmArgs::new();
    n_zero.weight = zero_weight;
    n_zero.a = env.view(a, KESTREL_DTYPE_F32, &[2, 2]);
    n_zero.c = env.view(empty, KESTREL_DTYPE_F32, &[2, 0]);
    n_zero.alpha = 1.0;
    n_zero.beta = 0.0;
    assert_eq!(unsafe { gemm(env.ctx, env.stream, &n_zero) }, KESTREL_OK);

    let k_zero_weight = env.prepare_weight(&[], [2, 0], KESTREL_DTYPE_F32).cast();
    let c = env.upload_f32(&[10.0, 20.0, 30.0, 40.0], KESTREL_DTYPE_F32);
    let bias = env.upload_f32(&[1.0, -1.0], KESTREL_DTYPE_F32);
    let mut k_zero = KestrelGemmArgs::new();
    k_zero.weight = k_zero_weight;
    k_zero.a = env.view(empty, KESTREL_DTYPE_F32, &[2, 0]);
    k_zero.c = env.view(c, KESTREL_DTYPE_F32, &[2, 2]);
    k_zero.bias = env.view(bias, KESTREL_DTYPE_F32, &[2]);
    k_zero.alpha = 2.0;
    k_zero.beta = 0.5;
    assert_eq!(unsafe { gemm(env.ctx, env.stream, &k_zero) }, KESTREL_OK);
    assert_eq!(
        env.read_f32(c, 4, KESTREL_DTYPE_F32),
        vec![6.0, 9.0, 16.0, 19.0]
    );

    let f16_weight = env
        .prepare_weight(&[1.0, 2.0, 3.0, 4.0], [2, 2], KESTREL_DTYPE_F16)
        .cast();
    let a_f16 = env.upload_f32(&[1.0, 0.0, 0.0, 1.0], KESTREL_DTYPE_F16);
    let c_f16 = env.alloc_buffer(4 * 2);
    let mut f16_args = KestrelGemmArgs::new();
    f16_args.weight = f16_weight;
    f16_args.a = env.view(a_f16, KESTREL_DTYPE_F16, &[2, 2]);
    f16_args.c = env.view(c_f16, KESTREL_DTYPE_F16, &[2, 2]);
    f16_args.alpha = 1.0;
    f16_args.beta = 0.0;
    assert_eq!(unsafe { gemm(env.ctx, env.stream, &f16_args) }, KESTREL_OK);
    assert_eq!(
        env.read_f32(c_f16, 4, KESTREL_DTYPE_F16),
        vec![1.0, 3.0, 2.0, 4.0]
    );

    let alias_buffer = env.upload_f32(&[1.0, 2.0, 3.0, 4.0], KESTREL_DTYPE_F32);
    let identity = env
        .prepare_weight(&[1.0, 0.0, 0.0, 1.0], [2, 2], KESTREL_DTYPE_F32)
        .cast();
    let mut alias_args = KestrelGemmArgs::new();
    alias_args.weight = identity;
    alias_args.a = env.view(alias_buffer, KESTREL_DTYPE_F32, &[2, 2]);
    alias_args.c = alias_args.a;
    alias_args.alpha = 1.0;
    alias_args.beta = 0.0;
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &alias_args) },
        KESTREL_OK
    );
    assert_eq!(
        env.read_f32(alias_buffer, 4, KESTREL_DTYPE_F32),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn gemm_rejects_invalid_arguments() {
    let mut env = TestEnv::new();
    let gemm = env.api.gemm.expect("gemm");
    let weight = env
        .prepare_weight(&[1.0, 2.0, 3.0, 4.0], [2, 2], KESTREL_DTYPE_F32)
        .cast();
    let a = env.upload_f32(&[1.0, 2.0, 3.0, 4.0], KESTREL_DTYPE_F32);
    let c = env.upload_f32(&[0.0; 4], KESTREL_DTYPE_F32);
    let bias = env.upload_f32(&[1.0, 2.0], KESTREL_DTYPE_F32);
    let mut args = KestrelGemmArgs::new();
    args.weight = weight;
    args.a = env.view(a, KESTREL_DTYPE_F32, &[2, 2]);
    args.c = env.view(c, KESTREL_DTYPE_F32, &[2, 2]);
    args.alpha = 1.0;
    args.beta = 0.0;

    let mut bad = args;
    bad.alpha = f32::NAN;
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.beta = f32::INFINITY;
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.weight = core::ptr::null_mut();
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.a = empty_tensor_view();
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.c = empty_tensor_view();
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.flags = 1;
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut bad = args;
    bad.bias = env.view(bias, KESTREL_DTYPE_F32, &[3]);
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let bias_f16 = env.upload_f32(&[1.0, 2.0], KESTREL_DTYPE_F16);
    let mut bad = args;
    bad.bias = env.view(bias_f16, KESTREL_DTYPE_F16, &[2]);
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.a = env.view(a, KESTREL_DTYPE_F32, &[1, 4]);
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let c_f16 = env.upload_f32(&[0.0; 4], KESTREL_DTYPE_F16);
    let mut bad = args;
    bad.c = env.view(c_f16, KESTREL_DTYPE_F16, &[2, 2]);
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let int_weight = env
        .prepare_weight(&[1.0, 2.0, 3.0, 4.0], [4, 1], KESTREL_DTYPE_F32)
        .cast();
    let mut bad = args;
    bad.weight = int_weight;
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let int_buffer = env.upload_u32(&[1, 2, 3, 4]);
    let mut bad = args;
    bad.a = env.view(int_buffer, KESTREL_DTYPE_UINT32, &[2, 2]);
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut non_dense = env.view(a, KESTREL_DTYPE_F32, &[2, 2]);
    non_dense.strides[0] = 3;
    let mut bad = args;
    bad.a = non_dense;
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED
    );
}
