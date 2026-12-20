use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;

use crate::test_util::{TestEnv, encode_f32, host_weight};
use crate::view::parse_view;
use crate::{kestrel_plugin_open_v1, kestrel_plugin_query_v1};

fn assert_fixed_utf8(bytes: &[u8], label: &str) {
    let end = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or_else(|| panic!("{label} is not NUL-terminated"));
    let text = core::str::from_utf8(&bytes[..end])
        .unwrap_or_else(|error| panic!("{label} is not valid UTF-8: {error}"));
    assert!(!text.trim().is_empty(), "{label} is empty");
}

#[repr(C)]
struct ExtendedCaps {
    base: KestrelDeviceCaps,
    trailing: [u8; 32],
}

#[repr(C)]
struct ExtendedView {
    base: KestrelTensorView,
    trailing: [u8; 16],
}

#[repr(C)]
struct ExtendedWeight {
    base: KestrelWeightView,
    trailing: [u8; 16],
}

#[repr(C)]
struct ExtendedAddArgs {
    base: KestrelAddArgs,
    trailing: [u8; 16],
}

#[test]
fn out_struct_capacity_and_string_termination() {
    let env = TestEnv::new();
    let caps_fn = env.api.plugin_device_caps.expect("plugin_device_caps");

    let mut extended = ExtendedCaps {
        base: empty_device_caps(),
        trailing: [0x5A; 32],
    };
    extended.base.struct_size = size_of::<ExtendedCaps>() as u32;
    assert_eq!(
        unsafe { caps_fn(env.plugin, 0, &mut extended.base) },
        KESTREL_OK
    );
    assert_eq!(
        extended.base.struct_size as usize,
        size_of::<KestrelDeviceCaps>()
    );
    assert_eq!(
        extended.trailing, [0x5A; 32],
        "device_caps wrote trailing capacity"
    );
    assert_eq!(extended.base.caps_version, KESTREL_DEVICE_CAPS_VERSION);
    assert_fixed_utf8(&extended.base.vendor, "DeviceCaps.vendor");
    assert_fixed_utf8(&extended.base.device_name, "DeviceCaps.device_name");
    assert_fixed_utf8(&extended.base.arch, "DeviceCaps.arch");

    let mut small_caps = [0xCCu8; 16];
    small_caps[..4].copy_from_slice(&8u32.to_ne_bytes());
    assert_eq!(
        unsafe {
            caps_fn(
                env.plugin,
                0,
                small_caps.as_mut_ptr().cast::<KestrelDeviceCaps>(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(
        small_caps[8..].iter().all(|&byte| byte == 0xCC),
        "truncated device_caps wrote past caller capacity"
    );

    let mut small_info = [0xCCu8; 16];
    small_info[..4].copy_from_slice(&8u32.to_ne_bytes());
    assert_eq!(
        unsafe {
            kestrel_plugin_query_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                small_info.as_mut_ptr().cast::<KestrelPluginInfo>(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(
        small_info[8..].iter().all(|&byte| byte == 0xCC),
        "truncated query wrote past caller capacity"
    );

    let mut info = empty_plugin_info();
    assert_eq!(
        unsafe {
            kestrel_plugin_query_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &mut info,
            )
        },
        KESTREL_OK
    );
    assert_eq!(info.struct_size as usize, size_of::<KestrelPluginInfo>());
    assert_fixed_utf8(&info.name, "PluginInfo.name");
    assert_fixed_utf8(&info.plugin_version, "PluginInfo.plugin_version");
    assert_fixed_utf8(&info.vendor, "PluginInfo.vendor");
    assert_fixed_utf8(&info.arch, "PluginInfo.arch");

    assert_eq!(
        unsafe { kestrel_plugin_query_v1(0, KESTREL_BACKEND_ABI_MINOR, &mut info) },
        KESTREL_ERR_UNSUPPORTED
    );
    assert_eq!(
        unsafe { kestrel_plugin_query_v1(KESTREL_BACKEND_ABI_MAJOR, 1, &mut info) },
        KESTREL_ERR_UNSUPPORTED
    );
    assert_eq!(
        unsafe {
            kestrel_plugin_query_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR + 1,
                &mut info,
            )
        },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut plugin = ptr::null_mut();
    let mut api = ptr::null();
    assert_eq!(
        unsafe {
            kestrel_plugin_open_v1(0, KESTREL_BACKEND_ABI_MINOR, &info, &mut plugin, &mut api)
        },
        KESTREL_ERR_UNSUPPORTED
    );
    assert_eq!(
        unsafe {
            kestrel_plugin_open_v1(KESTREL_BACKEND_ABI_MAJOR, 1, &info, &mut plugin, &mut api)
        },
        KESTREL_ERR_UNSUPPORTED
    );
    assert_eq!(
        unsafe {
            kestrel_plugin_open_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR + 5,
                &info,
                &mut plugin,
                &mut api,
            )
        },
        KESTREL_ERR_UNSUPPORTED
    );
    assert!(plugin.is_null());
    assert!(api.is_null());
    assert_eq!(
        unsafe {
            kestrel_plugin_open_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &info,
                &mut plugin,
                &mut api,
            )
        },
        KESTREL_OK
    );
    assert!(!plugin.is_null());
    assert!(!api.is_null());
    let api_ref = unsafe { &*api };
    assert_eq!(
        unsafe { (api_ref.plugin_release.expect("plugin_release"))(plugin) },
        KESTREL_OK
    );
}

#[test]
fn view_truncation_extended_and_overflow_edges() {
    let mut env = TestEnv::new();
    let buffer = env.upload_bytes(&[0u8; 64]);
    let valid = env.view(buffer, KESTREL_DTYPE_F32, &[2, 2]);
    let parsed = unsafe { parse_view(&valid) }
        .expect("valid view")
        .expect("present view");
    assert_eq!(parsed.shape(), &[2, 2]);

    for bad in [
        0u32,
        (size_of::<KestrelTensorView>() - 1) as u32,
        (size_of::<KestrelTensorView>() - 4) as u32,
    ] {
        let mut view = valid;
        view.struct_size = bad;
        assert_eq!(
            unsafe { parse_view(&view) }.err(),
            Some(KESTREL_ERR_INVALID_ARG),
            "view struct_size {bad}"
        );
    }
    for bad in [
        0u32,
        (size_of::<KestrelQuantSchema>() - 1) as u32,
        (size_of::<KestrelQuantSchema>() - 4) as u32,
    ] {
        let mut view = valid;
        view.quant.struct_size = bad;
        assert_eq!(
            unsafe { parse_view(&view) }.err(),
            Some(KESTREL_ERR_INVALID_ARG),
            "quant struct_size {bad}"
        );
    }
    let mut extended = ExtendedView {
        base: valid,
        trailing: [0xA5; 16],
    };
    extended.base.struct_size = size_of::<ExtendedView>() as u32;
    let parsed = unsafe { parse_view(&extended.base) }
        .expect("extended view accepted")
        .expect("present view");
    assert_eq!(parsed.shape(), &[2, 2]);
    assert_eq!(extended.trailing, [0xA5; 16]);

    let mut overflow = valid;
    overflow.shape = [u64::MAX, 2, 0, 0];
    overflow.strides = [0; 4];
    assert_eq!(
        unsafe { parse_view(&overflow) }.err(),
        Some(KESTREL_ERR_INVALID_ARG)
    );
    let mut byte_overflow = valid;
    byte_overflow.byte_offset = u64::MAX;
    assert_eq!(
        unsafe { parse_view(&byte_overflow) }.err(),
        Some(KESTREL_ERR_INVALID_ARG)
    );
}

#[test]
fn weight_truncation_and_extended_struct_size() {
    let env = TestEnv::new();
    let prepare = env.api.prepare_weight.expect("prepare_weight");
    let destroy = env
        .api
        .prepared_weight_destroy
        .expect("prepared_weight_destroy");
    let bytes = encode_f32(&[1.0, 2.0, 3.0, 4.0], KESTREL_DTYPE_F32);
    let good = host_weight(KESTREL_DTYPE_F32, [2, 2], &bytes);
    let mut out = ptr::null_mut();

    for bad in [
        0u32,
        (size_of::<KestrelWeightView>() - 1) as u32,
        (size_of::<KestrelWeightView>() - 4) as u32,
    ] {
        let mut view = good;
        view.struct_size = bad;
        assert_eq!(
            unsafe { prepare(env.ctx, &view, &mut out) },
            KESTREL_ERR_INVALID_ARG,
            "weight struct_size {bad}"
        );
    }
    for bad in [
        0u32,
        (size_of::<KestrelQuantSchema>() - 1) as u32,
        (size_of::<KestrelQuantSchema>() - 4) as u32,
    ] {
        let mut view = good;
        view.quant.struct_size = bad;
        assert_eq!(
            unsafe { prepare(env.ctx, &view, &mut out) },
            KESTREL_ERR_INVALID_ARG,
            "weight quant struct_size {bad}"
        );
    }
    for bad in [
        0u32,
        (size_of::<KestrelDataSource>() - 1) as u32,
        (size_of::<KestrelDataSource>() - 4) as u32,
    ] {
        let mut view = good;
        view.data.struct_size = bad;
        assert_eq!(
            unsafe { prepare(env.ctx, &view, &mut out) },
            KESTREL_ERR_INVALID_ARG,
            "weight data struct_size {bad}"
        );
    }

    let mut extended = ExtendedWeight {
        base: good,
        trailing: [0x3C; 16],
    };
    extended.base.struct_size = size_of::<ExtendedWeight>() as u32;
    assert_eq!(
        unsafe { prepare(env.ctx, &extended.base, &mut out) },
        KESTREL_OK
    );
    assert_eq!(
        extended.trailing, [0x3C; 16],
        "prepare_weight wrote tied trailing weight capacity"
    );
    assert_eq!(unsafe { destroy(out) }, KESTREL_OK);
}

#[test]
fn all_op_args_reject_truncated_struct_size() {
    let mut env = TestEnv::new();
    let embedding = env.api.embedding_lookup.expect("embedding_lookup");
    let rms_norm = env.api.rms_norm.expect("rms_norm");
    let add = env.api.add.expect("add");
    let silu_and_mul = env.api.silu_and_mul.expect("silu_and_mul");
    let rope = env.api.rope.expect("rope");
    let kv_cache_write = env.api.kv_cache_write.expect("kv_cache_write");
    let prefill = env
        .api
        .paged_attention_prefill
        .expect("paged_attention_prefill");
    let decode = env
        .api
        .paged_attention_decode
        .expect("paged_attention_decode");
    let gemm = env.api.gemm.expect("gemm");
    let argmax = env.api.argmax.expect("argmax");
    let sample = env.api.sample.expect("sample");

    macro_rules! reject_truncated {
        ($args:expr, $call:expr, $label:expr) => {{
            let mut args = $args;
            args.struct_size = (size_of_val(&args) - 1) as u32;
            assert_eq!(
                unsafe { $call(env.ctx, env.stream, &args) },
                KESTREL_ERR_INVALID_ARG,
                $label
            );
        }};
    }
    reject_truncated!(KestrelEmbeddingArgs::new(), embedding, "embedding args");
    reject_truncated!(KestrelRmsNormArgs::new(), rms_norm, "rms_norm args");
    reject_truncated!(KestrelAddArgs::new(), add, "add args");
    reject_truncated!(KestrelSiluMulArgs::new(), silu_and_mul, "silu args");
    reject_truncated!(KestrelRopeArgs::new(), rope, "rope args");
    reject_truncated!(KestrelKvWriteArgs::new(), kv_cache_write, "kv args");
    reject_truncated!(KestrelAttentionArgs::new(), prefill, "prefill args");
    reject_truncated!(KestrelAttentionArgs::new(), decode, "decode args");
    reject_truncated!(KestrelGemmArgs::new(), gemm, "gemm args");
    reject_truncated!(KestrelArgmaxArgs::new(), argmax, "argmax args");
    reject_truncated!(KestrelSampleArgs::new(), sample, "sample args");

    let a = env.upload_f32(&[1.0, 2.0, 3.0, 4.0], KESTREL_DTYPE_F32);
    let b = env.upload_f32(&[10.0, 20.0, 30.0, 40.0], KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(16);
    let mut extended = ExtendedAddArgs {
        base: KestrelAddArgs::new(),
        trailing: [0xA5; 16],
    };
    extended.base.a = env.view(a, KESTREL_DTYPE_F32, &[2, 2]);
    extended.base.b = env.view(b, KESTREL_DTYPE_F32, &[2, 2]);
    extended.base.out = env.view(out, KESTREL_DTYPE_F32, &[2, 2]);
    extended.base.struct_size = size_of::<ExtendedAddArgs>() as u32;
    assert_eq!(
        unsafe { add(env.ctx, env.stream, &extended.base) },
        KESTREL_OK
    );
    assert_eq!(extended.trailing, [0xA5; 16]);
    assert_eq!(
        env.read_f32(out, 4, KESTREL_DTYPE_F32),
        vec![11.0, 22.0, 33.0, 44.0]
    );
}

#[test]
fn optional_views_absent_when_null_and_truncated_when_present() {
    let mut env = TestEnv::new();
    let weight = env.prepare_weight(&[1.0, 0.0, 0.0, 1.0], [2, 2], KESTREL_DTYPE_F32);
    let a = env.upload_f32(&[1.0, 2.0, 3.0, 4.0], KESTREL_DTYPE_F32);
    let c = env.alloc_buffer(16);
    let bias = env.upload_f32(&[0.5, -0.5], KESTREL_DTYPE_F32);
    let gemm = env.api.gemm.expect("gemm");
    let mut gemm_args = KestrelGemmArgs::new();
    gemm_args.weight = weight;
    gemm_args.a = env.view(a, KESTREL_DTYPE_F32, &[2, 2]);
    gemm_args.c = env.view(c, KESTREL_DTYPE_F32, &[2, 2]);
    gemm_args.bias = empty_tensor_view();
    gemm_args.alpha = 1.0;
    gemm_args.beta = 0.0;
    assert_eq!(unsafe { gemm(env.ctx, env.stream, &gemm_args) }, KESTREL_OK);
    let mut truncated_bias = gemm_args;
    truncated_bias.bias = env.view(bias, KESTREL_DTYPE_F32, &[2]);
    truncated_bias.bias.struct_size = 4;
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &truncated_bias) },
        KESTREL_ERR_INVALID_ARG
    );

    let q = env.upload_f32(&[1.0, 2.0], KESTREL_DTYPE_F32);
    let k = env.upload_f32(&[3.0, 4.0], KESTREL_DTYPE_F32);
    let positions = env.upload_u32(&[0]);
    let cache = env.upload_f32(&[1.0, 0.0, 0.0, 1.0], KESTREL_DTYPE_F32);
    let rope = env.api.rope.expect("rope");
    let mut rope_args = KestrelRopeArgs::new();
    rope_args.q = env.view(q, KESTREL_DTYPE_F32, &[1, 1, 2]);
    rope_args.positions = env.view(positions, KESTREL_DTYPE_UINT32, &[1]);
    rope_args.cos_sin_cache = env.view(cache, KESTREL_DTYPE_F32, &[1, 2]);
    rope_args.rotary_dim = 2;
    rope_args.k = env.view(k, KESTREL_DTYPE_F32, &[1, 1, 2]);
    rope_args.k.struct_size = 4;
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &rope_args) },
        KESTREL_ERR_INVALID_ARG
    );

    let logits = env.upload_f32(&[1.0, 2.0], KESTREL_DTYPE_F32);
    let indices = env.alloc_buffer(4);
    let values = env.alloc_buffer(4);
    let argmax = env.api.argmax.expect("argmax");
    let mut argmax_args = KestrelArgmaxArgs::new();
    argmax_args.logits = env.view(logits, KESTREL_DTYPE_F32, &[1, 2]);
    argmax_args.out_indices = env.view(indices, KESTREL_DTYPE_UINT32, &[1]);
    argmax_args.out_values = env.view(values, KESTREL_DTYPE_F32, &[1]);
    argmax_args.out_values.struct_size = 4;
    assert_eq!(
        unsafe { argmax(env.ctx, env.stream, &argmax_args) },
        KESTREL_ERR_INVALID_ARG
    );

    let cache_decode = env.upload_f32(&[1.0, 0.0, 0.0, 1.0], KESTREL_DTYPE_F32);
    let q_decode = env.upload_f32(&[1.0, 0.0], KESTREL_DTYPE_F32);
    let out_decode = env.alloc_buffer(8);
    let block_table = env.upload_i32(&[0]);
    let seq_lens = env.upload_u32(&[2]);
    let query_lens = env.upload_u32(&[1]);
    let mut attention = KestrelAttentionArgs::new();
    attention.q = env.view(q_decode, KESTREL_DTYPE_F32, &[1, 1, 2]);
    attention.k_cache = env.view(cache_decode, KESTREL_DTYPE_F32, &[1, 2, 1, 2]);
    attention.v_cache = env.view(cache_decode, KESTREL_DTYPE_F32, &[1, 2, 1, 2]);
    attention.out = env.view(out_decode, KESTREL_DTYPE_F32, &[1, 1, 2]);
    attention.block_table = env.view(block_table, KESTREL_DTYPE_INT32, &[1, 1]);
    attention.seq_lens = env.view(seq_lens, KESTREL_DTYPE_UINT32, &[1]);
    attention.query_lens = env.view(query_lens, KESTREL_DTYPE_UINT32, &[1]);
    attention.query_lens.struct_size = 4;
    attention.softmax_scale = 1.0;
    attention.num_q_heads = 1;
    attention.num_kv_heads = 1;
    attention.head_dim = 2;
    attention.block_size = 2;
    attention.flags = KESTREL_ATTENTION_FLAG_CAUSAL;
    let decode = env
        .api
        .paged_attention_decode
        .expect("paged_attention_decode");
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &attention) },
        KESTREL_OK,
        "decode ignores query_lens"
    );
    let prefill = env
        .api
        .paged_attention_prefill
        .expect("paged_attention_prefill");
    assert_eq!(
        unsafe { prefill(env.ctx, env.stream, &attention) },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn guard_catches_panics_as_internal_status() {
    let status = crate::util::guard(|| panic!("intentional test panic"));
    assert_eq!(status, KESTREL_ERR_INTERNAL);
}
