// SPDX-License-Identifier: Apache-2.0

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;

use crate::dtype::f32_to_f16_bits;
use crate::test_util::TestEnv;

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

fn host_quantized_view(
    shape: [u64; 2],
    kind: u32,
    data: &[u8],
    scales: &[u8],
) -> KestrelWeightView {
    let (storage_dtype, group_size) = match kind {
        KESTREL_QUANT_BLOCK_SCALED => (KESTREL_DTYPE_INT4, 32u32),
        KESTREL_QUANT_PER_CHANNEL => (KESTREL_DTYPE_INT8, 0u32),
        _ => panic!("unsupported test quant kind"),
    };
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

#[test]
fn quantized_prepare_rejects_malformed_schema_sources_and_shapes() {
    let mut env = TestEnv::new();
    let block_shape = [2u64, 32];
    let block_data = vec![0u8; 32];
    let block_scales = f16_bytes(&[0.5, 0.5]);
    let block = host_quantized_view(
        block_shape,
        KESTREL_QUANT_BLOCK_SCALED,
        &block_data,
        &block_scales,
    );
    let per_shape = [2u64, 3];
    let per_data = vec![0u8; 6];
    let per_scales = f16_bytes(&[0.5, 0.5]);
    let per = host_quantized_view(per_shape, KESTREL_QUANT_PER_CHANNEL, &per_data, &per_scales);
    assert_eq!(prepare_status(&env, &block), KESTREL_OK);
    assert_eq!(prepare_status(&env, &per), KESTREL_OK);

    let mut bad = block;
    bad.struct_size = 4;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "weight struct_size");
    let mut bad = block;
    bad.quant.struct_size = 4;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "quant struct_size");
    for kind in [KESTREL_QUANT_PER_TENSOR, KESTREL_QUANT_PER_GROUP, 99] {
        let mut bad = block;
        bad.quant.kind = kind;
        expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "unsupported kind");
    }
    let mut bad = block;
    bad.dtype = KESTREL_DTYPE_INT8;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "view dtype");
    let mut bad = block;
    bad.quant.storage_dtype = KESTREL_DTYPE_INT8;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "storage dtype");
    let mut bad = block;
    bad.quant.scale_dtype = KESTREL_DTYPE_F32;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "scale dtype");
    let mut bad = block;
    bad.quant.zero_point_dtype = KESTREL_DTYPE_UINT8;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "zero point dtype");
    let mut bad = block;
    bad.quant.group_size = 16;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "block group size");
    let mut bad = block;
    bad.quant.flags = KESTREL_QUANT_FLAG_ASYMMETRIC;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "quant flags");
    let mut bad = block;
    bad.quant.reserved0 = 1;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "reserved0");
    let mut bad = block;
    bad.flags = 1;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "view flags");
    let mut bad = per;
    bad.quant.group_size = 32;
    expect_prepare_status(
        &env,
        &bad,
        KESTREL_ERR_UNSUPPORTED,
        "per channel group size",
    );
    let mut bad = block;
    bad.zero_points = host_source(&[0u8]);
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "zero points present");
    let mut bad = per;
    bad.zero_points = host_source(&[0u8]);
    expect_prepare_status(
        &env,
        &bad,
        KESTREL_ERR_UNSUPPORTED,
        "per zero points present",
    );

    let mut bad = block;
    bad.rank = 1;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "rank 1");
    let mut bad = block;
    bad.rank = 3;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "rank 3");
    let mut bad = block;
    bad.shape[0] = 0;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "zero rows");
    let mut bad = block;
    bad.shape[1] = 0;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "zero cols");
    let mut bad = block;
    bad.shape[1] = 31;
    bad.strides[0] = 31;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "cols not divisible 32");
    let mut bad = block;
    bad.shape[1] = 16;
    bad.strides[0] = 16;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "cols 16");
    let mut bad = per;
    bad.shape[0] = 0;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "per zero rows");
    let mut bad = per;
    bad.shape[1] = 0;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "per zero cols");
    let mut bad = block;
    bad.strides[0] = 16;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "stride major");
    let mut bad = block;
    bad.strides[1] = 2;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "stride minor");

    let mut bad = block;
    bad.data = empty_data_source();
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "missing data");
    let mut bad = block;
    bad.data.kind = 99;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "bad data kind");
    let mut bad = block;
    bad.data.struct_size = 4;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "data struct_size");
    let mut bad = block;
    bad.data.host_data = ptr::null();
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "null data");
    let mut bad = block;
    bad.data.host_bytes = 31;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "short data");
    let mut bad = block;
    bad.data.host_bytes = 33;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "long data");
    let mut bad = block;
    bad.scales = empty_data_source();
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "missing scales");
    let mut bad = block;
    bad.scales.kind = 99;
    expect_prepare_status(&env, &bad, KESTREL_ERR_UNSUPPORTED, "bad scales kind");
    let mut bad = block;
    bad.scales.struct_size = 4;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "scales struct_size");
    let mut bad = block;
    bad.scales.host_data = ptr::null();
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "null scales");
    let mut bad = block;
    bad.scales.host_bytes = 2;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "short scales");
    let mut bad = block;
    bad.scales.host_bytes = 6;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "long scales");
    let mut bad = per;
    bad.data.host_bytes = 5;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "per short data");
    let mut bad = per;
    bad.scales.host_bytes = 6;
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "per long scales");

    let data_buffer = env.upload_bytes(&block_data);
    let scales_buffer = env.upload_bytes(&block_scales);
    let mut bad = block;
    bad.data = device_source(ptr::null_mut(), 0, 32);
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "null device buffer");
    let mut bad = block;
    bad.data = device_source(data_buffer, 0, 31);
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "device byte length");
    let mut bad = block;
    bad.data = device_source(data_buffer, 1, 32);
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "device out of bounds");
    let mut bad = block;
    bad.data = device_source(data_buffer, 0, 32);
    bad.scales = device_source(ptr::null_mut(), 0, 4);
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "null device scales");
    let mut bad = block;
    bad.data = device_source(data_buffer, 0, 32);
    bad.scales = device_source(scales_buffer, 0, 2);
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "device scales length");
    let mut bad = block;
    bad.data = device_source(data_buffer, 0, 32);
    bad.scales = device_source(scales_buffer, 1, 4);
    expect_prepare_status(&env, &bad, KESTREL_ERR_INVALID_ARG, "device scales bounds");
    let mut good = block;
    good.data = device_source(data_buffer, 0, 32);
    good.scales = device_source(scales_buffer, 0, 4);
    expect_prepare_status(&env, &good, KESTREL_OK, "device sources valid");
}
