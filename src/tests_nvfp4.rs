// SPDX-License-Identifier: Apache-2.0

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;
use kestrel_weights::{dequantize_nvfp4_canonical_f32, quantize_nvfp4_canonical};

use crate::handles::{MAGIC_WEIGHT, RefPreparedWeight};
use crate::test_util::{
    TestEnv, assert_close_values, create_expert_pool, destroy_expert_pool,
    empty_moe_forward_cached_test_args, empty_moe_route_test_args,
};
use crate::tests_expert_pool_support::model_values;

struct Nvfp4Fixture {
    codes: Vec<u8>,
    scales: Vec<u8>,
    values: Vec<f32>,
}

fn fixture(rows: u32, cols: u32, seed: u32, global_scale: f32) -> Nvfp4Fixture {
    let source: Vec<f32> = model_values(rows, cols, seed);
    let (codes, scales) =
        quantize_nvfp4_canonical(&source, rows as usize, cols as usize, global_scale, "nvfp4")
            .expect("quantize nvfp4");
    let values = dequantize_nvfp4_canonical_f32(&codes, &scales, rows as usize, cols as usize)
        .expect("dequantize nvfp4");
    Nvfp4Fixture {
        codes,
        scales,
        values,
    }
}

fn host_data_source(bytes: &[u8]) -> KestrelDataSource {
    KestrelDataSource {
        struct_size: size_of::<KestrelDataSource>() as u32,
        kind: KESTREL_SOURCE_HOST,
        host_data: bytes.as_ptr().cast(),
        host_bytes: bytes.len() as u64,
        buffer: ptr::null_mut(),
        byte_offset: 0,
        byte_length: 0,
    }
}

fn device_data_source(buffer: *mut KestrelBuffer, offset: u64, length: u64) -> KestrelDataSource {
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

fn nvfp4_schema() -> KestrelQuantSchema {
    KestrelQuantSchema {
        struct_size: size_of::<KestrelQuantSchema>() as u32,
        kind: KESTREL_QUANT_NVFP4,
        storage_dtype: KESTREL_DTYPE_UINT8,
        scale_dtype: KESTREL_DTYPE_UINT8,
        zero_point_dtype: KESTREL_DTYPE_UNKNOWN,
        group_size: 16,
        flags: 0,
        reserved0: 0,
    }
}

fn nvfp4_weight_view(
    shape: [u64; 2],
    data: KestrelDataSource,
    scales: KestrelDataSource,
) -> KestrelWeightView {
    let mut view = empty_weight_view();
    view.dtype = KESTREL_DTYPE_UINT8;
    view.quant = nvfp4_schema();
    view.rank = 2;
    view.flags = 0;
    view.shape[0] = shape[0];
    view.shape[1] = shape[1];
    view.strides[0] = shape[1];
    view.strides[1] = 1;
    view.data = data;
    view.scales = scales;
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

fn prepare_nvfp4_view(env: &mut TestEnv, view: &KestrelWeightView) -> *mut KestrelPreparedWeight {
    env.try_prepare_weight_view(view).expect("prepare nvfp4")
}

fn gemm_output(
    env: &mut TestEnv,
    weight: *mut KestrelPreparedWeight,
    a_values: &[f32],
    m: u64,
    k: u64,
    n: u64,
) -> Vec<f32> {
    let a = env.upload_f32(a_values, KESTREL_DTYPE_F32);
    let c = env.alloc_buffer(m * n * 4);
    let mut args = KestrelGemmArgs::new();
    args.a = env.view(a, KESTREL_DTYPE_F32, &[m, k]);
    args.weight = weight;
    args.c = env.view(c, KESTREL_DTYPE_F32, &[m, n]);
    args.alpha = 1.0;
    args.beta = 0.0;
    assert_eq!(
        unsafe { env.api.gemm.expect("gemm")(env.ctx, env.stream, &args) },
        KESTREL_OK
    );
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
    let elem_size = if dtype == KESTREL_DTYPE_F32 { 4 } else { 2 };
    let out = env.alloc_buffer((tokens.len() * hidden * elem_size) as u64);
    let mut args = KestrelEmbeddingArgs::new();
    args.weight = weight;
    args.token_ids = env.view(token_buffer, KESTREL_DTYPE_UINT32, &[tokens.len() as u64]);
    args.out = env.view(out, dtype, &[tokens.len() as u64, hidden as u64]);
    assert_eq!(
        unsafe { env.api.embedding_lookup.expect("embedding_lookup")(env.ctx, env.stream, &args) },
        KESTREL_OK
    );
    env.read_f32(out, tokens.len() * hidden, dtype)
}

#[test]
fn nvfp4_prepare_gemm_embedding_match_upstream_decoded_vectors() {
    let mut env = TestEnv::new();
    // Exact upstream pack_ops golden vector: 2 rows x 16 cols.
    let mut codes = vec![0u8; 16];
    for byte in &mut codes[0..8] {
        *byte = 2u8 | (4u8 << 4); // 1.0, 2.0
    }
    for byte in &mut codes[8..16] {
        *byte = 7u8 | (10u8 << 4); // 6.0, -1.0
    }
    let mut scales = vec![0x38u8, 0x40u8];
    scales.extend_from_slice(&0.5f32.to_le_bytes());
    let expected_golden = dequantize_nvfp4_canonical_f32(&codes, &scales, 2, 16).unwrap();
    let view = nvfp4_weight_view([2, 16], host_data_source(&codes), host_data_source(&scales));
    let weight = prepare_nvfp4_view(&mut env, &view);
    let state = unsafe { &*weight.cast::<RefPreparedWeight>() };
    assert_eq!(state.magic, MAGIC_WEIGHT);
    assert_eq!(state.dtype, KESTREL_DTYPE_F32);
    assert!(state.quantized);
    assert!(state.values.is_empty());
    assert_eq!(state.nvfp4_matrix().expect("nvfp4").rows, 2);
    let embedded = embedding_output(&mut env, weight, &[0, 1], 16, KESTREL_DTYPE_F32);
    assert_close_values(&embedded, &expected_golden, 1e-6, "golden embedding");

    // Device sources with padded offsets.
    let mut padded_codes = vec![0xA5u8; 5 + codes.len() + 3];
    padded_codes[5..5 + codes.len()].copy_from_slice(&codes);
    let codes_buffer = env.upload_bytes(&padded_codes);
    let mut padded_scales = vec![0x5Au8; 3 + scales.len() + 2];
    padded_scales[3..3 + scales.len()].copy_from_slice(&scales);
    let scales_buffer = env.upload_bytes(&padded_scales);
    let device_view = nvfp4_weight_view(
        [2, 16],
        device_data_source(codes_buffer, 5, codes.len() as u64),
        device_data_source(scales_buffer, 3, scales.len() as u64),
    );
    let device_weight = prepare_nvfp4_view(&mut env, &device_view);
    let device_embedded = embedding_output(&mut env, device_weight, &[0, 1], 16, KESTREL_DTYPE_F32);
    assert_close_values(&device_embedded, &expected_golden, 1e-6, "device embedding");

    // Larger fixture compares gemm/embedding against dequantized dense.
    for (index, (rows, cols, global_scale)) in
        [(2u32, 32u32, 0.5f32), (4, 48, 1.25), (3, 64, 0.125)]
            .into_iter()
            .enumerate()
    {
        let fixture = fixture(rows, cols, 50 + index as u32, global_scale);
        let shape = [u64::from(rows), u64::from(cols)];
        let view = nvfp4_weight_view(
            shape,
            host_data_source(&fixture.codes),
            host_data_source(&fixture.scales),
        );
        let weight = prepare_nvfp4_view(&mut env, &view);
        let dense_f32 = env.prepare_weight(&fixture.values, shape, KESTREL_DTYPE_F32);
        let a_values: Vec<f32> = (0..2 * cols as usize)
            .map(|value| ((value % 11) as f32) * 0.25 - 1.0)
            .collect();
        let quant_out = gemm_output(
            &mut env,
            weight,
            &a_values,
            2,
            u64::from(cols),
            u64::from(rows),
        );
        let dense_out = gemm_output(
            &mut env,
            dense_f32,
            &a_values,
            2,
            u64::from(cols),
            u64::from(rows),
        );
        assert_close_values(
            &quant_out,
            &dense_out,
            1e-5,
            &format!("nvfp4 gemm {rows}x{cols}"),
        );
        for dtype in [KESTREL_DTYPE_F32, KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16] {
            let tokens = [rows - 1, 0, rows / 2];
            let dense_dtype = if dtype == KESTREL_DTYPE_F32 {
                dense_f32
            } else {
                env.prepare_weight(&fixture.values, shape, dtype)
            };
            let quant_embed = embedding_output(&mut env, weight, &tokens, cols as usize, dtype);
            let dense_embed =
                embedding_output(&mut env, dense_dtype, &tokens, cols as usize, dtype);
            let tolerance = if dtype == KESTREL_DTYPE_F32 {
                1e-5
            } else {
                2e-2
            };
            assert_close_values(
                &quant_embed,
                &dense_embed,
                tolerance,
                &format!("nvfp4 embedding {rows}x{cols} dtype {dtype}"),
            );
        }
    }
}

#[test]
fn nvfp4_prepare_rejects_invalid_schema_sources_and_global_scale() {
    let env = TestEnv::new();
    let fixture = fixture(2, 32, 9, 0.5);
    let view = nvfp4_weight_view(
        [2, 32],
        host_data_source(&fixture.codes),
        host_data_source(&fixture.scales),
    );
    assert_eq!(prepare_status(&env, &view), KESTREL_OK);

    let mut bad = view;
    bad.struct_size = 4;
    assert_eq!(prepare_status(&env, &bad), KESTREL_ERR_INVALID_ARG);
    let mut bad = view;
    bad.quant.struct_size = 4;
    assert_eq!(prepare_status(&env, &bad), KESTREL_ERR_INVALID_ARG);
    for mutate in [
        (|v: &mut KestrelWeightView| v.quant.storage_dtype = KESTREL_DTYPE_F32)
            as fn(&mut KestrelWeightView),
        |v| v.quant.scale_dtype = KESTREL_DTYPE_F16,
        |v| v.quant.zero_point_dtype = KESTREL_DTYPE_UINT8,
        |v| v.quant.group_size = 32,
        |v| v.quant.flags = KESTREL_QUANT_FLAG_ASYMMETRIC,
        |v| v.quant.reserved0 = 1,
        |v| v.dtype = KESTREL_DTYPE_F32,
        |v| v.flags = 1,
    ] {
        let mut bad = view;
        mutate(&mut bad);
        assert_eq!(prepare_status(&env, &bad), KESTREL_ERR_UNSUPPORTED);
    }
    let mut zero_points = view;
    zero_points.zero_points = host_data_source(&fixture.scales);
    assert_eq!(prepare_status(&env, &zero_points), KESTREL_ERR_UNSUPPORTED);
    for mutate in [
        (|v: &mut KestrelWeightView| v.rank = 1) as fn(&mut KestrelWeightView),
        |v| v.shape[0] = 0,
        |v| v.shape[1] = 24,
    ] {
        let mut bad = view;
        mutate(&mut bad);
        assert_eq!(prepare_status(&env, &bad), KESTREL_ERR_INVALID_ARG);
    }
    for mutate in [
        (|v: &mut KestrelWeightView| v.strides[0] = 16) as fn(&mut KestrelWeightView),
        |v| v.strides[1] = 2,
    ] {
        let mut bad = view;
        mutate(&mut bad);
        assert_eq!(prepare_status(&env, &bad), KESTREL_ERR_UNSUPPORTED);
    }

    // Short data, short scales, and bad global scales fail closed.
    let short_data = nvfp4_weight_view(
        [2, 32],
        host_data_source(&fixture.codes[..fixture.codes.len() - 1]),
        host_data_source(&fixture.scales),
    );
    assert_eq!(prepare_status(&env, &short_data), KESTREL_ERR_INVALID_ARG);
    let short_scales = nvfp4_weight_view(
        [2, 32],
        host_data_source(&fixture.codes),
        host_data_source(&fixture.scales[..fixture.scales.len() - 1]),
    );
    assert_eq!(prepare_status(&env, &short_scales), KESTREL_ERR_INVALID_ARG);
    for global in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let mut scales = fixture.scales.clone();
        let tail = scales.len() - 4;
        scales[tail..].copy_from_slice(&global.to_le_bytes());
        let bad = nvfp4_weight_view(
            [2, 32],
            host_data_source(&fixture.codes),
            host_data_source(&scales),
        );
        assert_eq!(
            prepare_status(&env, &bad),
            KESTREL_ERR_INVALID_ARG,
            "global scale {global}"
        );
    }
}

#[test]
fn nvfp4_pool_upload_router_and_cached_forward_match_resident() {
    let hidden = 16usize;
    let intermediate = 16usize;
    let experts = 2usize;
    let top_k = 2usize;
    let tokens = 3usize;
    let mut env = TestEnv::new();
    let gate_ups: Vec<Nvfp4Fixture> = (0..experts)
        .map(|expert| {
            fixture(
                (2 * intermediate) as u32,
                hidden as u32,
                100 + expert as u32,
                0.5,
            )
        })
        .collect();
    let downs: Vec<Nvfp4Fixture> = (0..experts)
        .map(|expert| {
            fixture(
                hidden as u32,
                intermediate as u32,
                200 + expert as u32,
                0.75,
            )
        })
        .collect();
    let shared_up = fixture((2 * intermediate) as u32, hidden as u32, 300, 0.25);
    let shared_down = fixture(hidden as u32, intermediate as u32, 301, 1.5);
    let router = fixture(experts as u32, hidden as u32, 302, 0.5);
    let hidden_values: Vec<f32> = model_values(tokens as u32, hidden as u32, 400);

    let pool = create_expert_pool(
        &env,
        experts as u32,
        (2 * intermediate) as u32,
        hidden as u32,
        hidden as u32,
        intermediate as u32,
        KESTREL_QUANT_NVFP4,
        16,
    );
    for expert in 0..experts {
        let gate_up_desc = KestrelHostQuantMatrix {
            struct_size: size_of::<KestrelHostQuantMatrix>() as u32,
            quant_kind: KESTREL_QUANT_NVFP4,
            rows: (2 * intermediate) as u32,
            cols: hidden as u32,
            group_size: 16,
            reserved0: 0,
            cache_key: expert as u64,
            data: gate_ups[expert].codes.as_ptr().cast(),
            scales: gate_ups[expert].scales.as_ptr().cast(),
            data_bytes: gate_ups[expert].codes.len() as u64,
            scales_bytes: gate_ups[expert].scales.len() as u64,
        };
        let down_desc = KestrelHostQuantMatrix {
            struct_size: size_of::<KestrelHostQuantMatrix>() as u32,
            quant_kind: KESTREL_QUANT_NVFP4,
            rows: hidden as u32,
            cols: intermediate as u32,
            group_size: 16,
            reserved0: 0,
            cache_key: expert as u64,
            data: downs[expert].codes.as_ptr().cast(),
            scales: downs[expert].scales.as_ptr().cast(),
            data_bytes: downs[expert].codes.len() as u64,
            scales_bytes: downs[expert].scales.len() as u64,
        };
        assert_eq!(
            unsafe {
                env.api.expert_pool_upload.expect("expert_pool_upload")(
                    env.ctx,
                    env.stream,
                    pool,
                    expert as u32,
                    &gate_up_desc,
                    &down_desc,
                )
            },
            KESTREL_OK
        );
    }

    // Bad pool upload validation: truncate scales / corrupt global scale.
    if let Some(upload) = env.api.expert_pool_upload {
        let good = KestrelHostQuantMatrix {
            struct_size: size_of::<KestrelHostQuantMatrix>() as u32,
            quant_kind: KESTREL_QUANT_NVFP4,
            rows: (2 * intermediate) as u32,
            cols: hidden as u32,
            group_size: 16,
            reserved0: 0,
            cache_key: 0,
            data: gate_ups[0].codes.as_ptr().cast(),
            scales: gate_ups[0].scales.as_ptr().cast(),
            data_bytes: gate_ups[0].codes.len() as u64,
            scales_bytes: gate_ups[0].scales.len() as u64,
        };
        let down = KestrelHostQuantMatrix {
            struct_size: size_of::<KestrelHostQuantMatrix>() as u32,
            quant_kind: KESTREL_QUANT_NVFP4,
            rows: hidden as u32,
            cols: intermediate as u32,
            group_size: 16,
            reserved0: 0,
            cache_key: 0,
            data: downs[0].codes.as_ptr().cast(),
            scales: downs[0].scales.as_ptr().cast(),
            data_bytes: downs[0].codes.len() as u64,
            scales_bytes: downs[0].scales.len() as u64,
        };
        let mut bad = good;
        bad.scales_bytes -= 1;
        assert_eq!(
            unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &down) },
            KESTREL_ERR_INVALID_ARG
        );
        let mut bad_global = gate_ups[0].scales.clone();
        let tail = bad_global.len() - 4;
        bad_global[tail..].copy_from_slice(&f32::NAN.to_le_bytes());
        let bad = KestrelHostQuantMatrix {
            scales: bad_global.as_ptr().cast(),
            ..good
        };
        assert_eq!(
            unsafe { upload(env.ctx, env.stream, pool, 0, &bad, &down) },
            KESTREL_ERR_INVALID_ARG
        );
    }

    let shape = |rows: usize, cols: usize| [rows as u64, cols as u64];
    let router_view = nvfp4_weight_view(
        shape(experts, hidden),
        host_data_source(&router.codes),
        host_data_source(&router.scales),
    );
    let router_weight = prepare_nvfp4_view(&mut env, &router_view);
    let shared_up_view = nvfp4_weight_view(
        shape(2 * intermediate, hidden),
        host_data_source(&shared_up.codes),
        host_data_source(&shared_up.scales),
    );
    let shared_up_weight = prepare_nvfp4_view(&mut env, &shared_up_view);
    let shared_down_view = nvfp4_weight_view(
        shape(hidden, intermediate),
        host_data_source(&shared_down.codes),
        host_data_source(&shared_down.scales),
    );
    let shared_down_weight = prepare_nvfp4_view(&mut env, &shared_down_view);

    let dense_gate_ups: Vec<*mut KestrelPreparedWeight> = gate_ups
        .iter()
        .map(|f| {
            env.prepare_weight(
                &f.values,
                shape(2 * intermediate, hidden),
                KESTREL_DTYPE_F32,
            )
        })
        .collect();
    let dense_downs: Vec<*mut KestrelPreparedWeight> = downs
        .iter()
        .map(|f| env.prepare_weight(&f.values, shape(hidden, intermediate), KESTREL_DTYPE_F32))
        .collect();
    let dense_router =
        env.prepare_weight(&router.values, shape(experts, hidden), KESTREL_DTYPE_F32);
    let dense_shared_up = env.prepare_weight(
        &shared_up.values,
        shape(2 * intermediate, hidden),
        KESTREL_DTYPE_F32,
    );
    let dense_shared_down = env.prepare_weight(
        &shared_down.values,
        shape(hidden, intermediate),
        KESTREL_DTYPE_F32,
    );

    let hidden_buffer = env.upload_f32(&hidden_values, KESTREL_DTYPE_F32);
    let idx_buffer = env.alloc_buffer((tokens * top_k * 4) as u64);
    let prob_buffer = env.alloc_buffer((tokens * top_k * 4) as u64);
    let mut route_args = empty_moe_route_test_args();
    route_args.hidden = env.view(
        hidden_buffer,
        KESTREL_DTYPE_F32,
        &[tokens as u64, hidden as u64],
    );
    route_args.router_weight = router_weight;
    route_args.selected_idx = env.view(
        idx_buffer,
        KESTREL_DTYPE_UINT32,
        &[tokens as u64, top_k as u64],
    );
    route_args.selected_prob = env.view(
        prob_buffer,
        KESTREL_DTYPE_F32,
        &[tokens as u64, top_k as u64],
    );
    route_args.num_experts = experts as u32;
    route_args.top_k = top_k as u32;
    route_args.hidden_size = hidden as u32;
    assert_eq!(
        unsafe { env.api.moe_route.expect("moe_route")(env.ctx, env.stream, &route_args) },
        KESTREL_OK
    );
    let selected_idx = env.read_u32(idx_buffer, tokens * top_k);

    let slots_buffer = env.upload_u32(&[0, 1]);
    let cached_out = env.alloc_buffer((tokens * hidden * 4) as u64);
    let mut cached_args = empty_moe_forward_cached_test_args();
    cached_args.hidden = route_args.hidden;
    cached_args.out = env.view(
        cached_out,
        KESTREL_DTYPE_F32,
        &[tokens as u64, hidden as u64],
    );
    cached_args.selected_idx = route_args.selected_idx;
    cached_args.selected_prob = route_args.selected_prob;
    cached_args.expert_slots = env.view(slots_buffer, KESTREL_DTYPE_UINT32, &[experts as u64]);
    cached_args.pool = pool;
    cached_args.shared_gate_up = shared_up_weight;
    cached_args.shared_down = shared_down_weight;
    cached_args.num_experts = experts as u32;
    cached_args.top_k = top_k as u32;
    cached_args.moe_intermediate_size = intermediate as u32;
    cached_args.shared_intermediate_size = intermediate as u32;
    cached_args.hidden_size = hidden as u32;
    assert_eq!(
        unsafe {
            env.api.moe_forward_cached.expect("moe_forward_cached")(
                env.ctx,
                env.stream,
                &cached_args,
            )
        },
        KESTREL_OK
    );
    let cached_values = env.read_f32(cached_out, tokens * hidden, KESTREL_DTYPE_F32);

    // Resident path uses the same NVFP4 router and shared weights with dense
    // dequantized routed experts.
    let resident_out = env.alloc_buffer((tokens * hidden * 4) as u64);
    let idx_res_buffer = env.alloc_buffer((tokens * top_k * 4) as u64);
    let prob_res_buffer = env.alloc_buffer((tokens * top_k * 4) as u64);
    let mut route_res = empty_moe_route_test_args();
    route_res.hidden = route_args.hidden;
    route_res.router_weight = dense_router;
    route_res.selected_idx = env.view(
        idx_res_buffer,
        KESTREL_DTYPE_UINT32,
        &[tokens as u64, top_k as u64],
    );
    route_res.selected_prob = env.view(
        prob_res_buffer,
        KESTREL_DTYPE_F32,
        &[tokens as u64, top_k as u64],
    );
    route_res.num_experts = experts as u32;
    route_res.top_k = top_k as u32;
    route_res.hidden_size = hidden as u32;
    assert_eq!(
        unsafe { env.api.moe_route.expect("moe_route")(env.ctx, env.stream, &route_res) },
        KESTREL_OK
    );
    let mut forward_args = KestrelMoeForwardArgs::new();
    forward_args.hidden = route_args.hidden;
    forward_args.out = env.view(
        resident_out,
        KESTREL_DTYPE_F32,
        &[tokens as u64, hidden as u64],
    );
    forward_args.router_weight = dense_router;
    forward_args.expert_gate_up = dense_gate_ups.as_ptr();
    forward_args.expert_down = dense_downs.as_ptr();
    forward_args.shared_gate_up = dense_shared_up;
    forward_args.shared_down = dense_shared_down;
    forward_args.num_experts = experts as u32;
    forward_args.top_k = top_k as u32;
    forward_args.moe_intermediate_size = intermediate as u32;
    forward_args.shared_intermediate_size = intermediate as u32;
    forward_args.hidden_size = hidden as u32;
    assert_eq!(
        unsafe { env.api.moe_forward.expect("moe_forward")(env.ctx, env.stream, &forward_args) },
        KESTREL_OK
    );
    let resident_values = env.read_f32(resident_out, tokens * hidden, KESTREL_DTYPE_F32);

    // Compare cached with a dense reference computed from the same routing:
    // use resident output and accept small differences from cache key/router
    // accumulation ordering.
    assert_close_values(&cached_values, &resident_values, 1e-4, "cached vs resident");
    assert_eq!(selected_idx.len(), tokens * top_k);
    assert_eq!(destroy_expert_pool(&env, pool), KESTREL_OK);
}
