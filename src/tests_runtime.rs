use core::mem::size_of;

use kestrel_backend_abi::*;
use kestrel_model_dflash2_ext::{KESTREL_DFLASH2_EXT_NAME, KESTREL_DFLASH2_EXT_VERSION};
use kestrel_model_glimmer_ext::{KESTREL_GLIMMER_EXT_NAME, KESTREL_GLIMMER_EXT_VERSION};
use kestrel_model_mistral5_ext::{KESTREL_MISTRAL5_EXT_NAME, KESTREL_MISTRAL5_EXT_VERSION};
use kestrel_model_qwen4_ext::{
    KESTREL_QWEN4_OPS_EXT_NAME, KESTREL_QWEN4_OPS_EXT_VERSION, KESTREL_QWEN4_QSA_EXT_NAME,
    KESTREL_QWEN4_QSA_EXT_VERSION,
};
use kestrel_vision_ext::{KESTREL_VISION_EXT_NAME, KESTREL_VISION_EXT_VERSION};

use crate::test_util::TestEnv;
use crate::{kestrel_plugin_open_v1, kestrel_plugin_query_v1};

#[repr(C)]
struct ExtendedPluginInfo {
    base: KestrelPluginInfo,
    trailing: [u8; 16],
}

#[repr(C)]
struct ExtendedExtensionInfo {
    base: KestrelExtensionInfo,
    trailing: [u8; 16],
}

#[test]
fn query_extension_reports_known_tables_and_validates_arguments() {
    let env = TestEnv::new();
    let query = env.api.query_extension.expect("query_extension");

    assert_eq!(KESTREL_MISTRAL5_EXT_VERSION, 1);
    for (name, version, expected_size) in [
        (
            KESTREL_QWEN4_OPS_EXT_NAME,
            KESTREL_QWEN4_OPS_EXT_VERSION,
            48u32,
        ),
        (
            KESTREL_QWEN4_QSA_EXT_NAME,
            KESTREL_QWEN4_QSA_EXT_VERSION,
            24u32,
        ),
        (KESTREL_DFLASH2_EXT_NAME, KESTREL_DFLASH2_EXT_VERSION, 32u32),
        (
            KESTREL_MISTRAL5_EXT_NAME,
            KESTREL_MISTRAL5_EXT_VERSION,
            80u32,
        ),
        (KESTREL_GLIMMER_EXT_NAME, KESTREL_GLIMMER_EXT_VERSION, 32u32),
        (KESTREL_VISION_EXT_NAME, KESTREL_VISION_EXT_VERSION, 80u32),
    ] {
        let mut info = empty_extension_info();
        assert_eq!(
            unsafe { query(env.plugin, name.as_ptr(), version, &mut info) },
            KESTREL_OK
        );
        assert_eq!(info.struct_size, size_of::<KestrelExtensionInfo>() as u32);
        assert_eq!(info.struct_size, 24);
        assert_eq!(info.version, version);
        assert_eq!(info.vtable_size, expected_size);
        assert_eq!(info.reserved0, 0);
        assert!(!info.vtable.is_null());
    }

    let mut info = empty_extension_info();
    let unknown = c"qwen4.unknown";
    assert_eq!(
        unsafe { query(env.plugin, unknown.as_ptr(), 1, &mut info) },
        KESTREL_ERR_UNSUPPORTED
    );
    assert!(info.vtable.is_null());
    assert_eq!(
        unsafe {
            query(
                env.plugin,
                KESTREL_QWEN4_OPS_EXT_NAME.as_ptr(),
                0,
                &mut info,
            )
        },
        KESTREL_ERR_UNSUPPORTED
    );
    assert_eq!(
        unsafe {
            query(
                env.plugin,
                KESTREL_QWEN4_OPS_EXT_NAME.as_ptr(),
                2,
                &mut info,
            )
        },
        KESTREL_ERR_UNSUPPORTED
    );
    assert!(info.vtable.is_null());
    assert_eq!(
        unsafe {
            query(
                core::ptr::null_mut(),
                KESTREL_QWEN4_OPS_EXT_NAME.as_ptr(),
                1,
                &mut info,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { query(env.plugin, core::ptr::null(), 1, &mut info) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            query(
                env.plugin,
                KESTREL_QWEN4_OPS_EXT_NAME.as_ptr(),
                1,
                core::ptr::null_mut(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );

    for bad_size in [0u32, 4, 20] {
        let mut small = [0xCCu8; 24];
        small[..4].copy_from_slice(&bad_size.to_ne_bytes());
        assert_eq!(
            unsafe {
                query(
                    env.plugin,
                    KESTREL_QWEN4_OPS_EXT_NAME.as_ptr(),
                    1,
                    small.as_mut_ptr().cast::<KestrelExtensionInfo>(),
                )
            },
            KESTREL_ERR_INVALID_ARG,
            "extension struct_size {bad_size}"
        );
        assert!(
            small[4..].iter().all(|&byte| byte == 0xCC),
            "truncated extension query wrote past caller capacity"
        );
    }

    let mut extended = ExtendedExtensionInfo {
        base: empty_extension_info(),
        trailing: [0xAA; 16],
    };
    extended.base.struct_size = size_of::<ExtendedExtensionInfo>() as u32;
    assert_eq!(
        unsafe {
            query(
                env.plugin,
                KESTREL_DFLASH2_EXT_NAME.as_ptr(),
                KESTREL_DFLASH2_EXT_VERSION,
                &mut extended.base,
            )
        },
        KESTREL_OK
    );
    assert_eq!(
        extended.base.struct_size,
        size_of::<KestrelExtensionInfo>() as u32
    );
    assert_eq!(extended.base.version, KESTREL_DFLASH2_EXT_VERSION);
    assert_eq!(extended.base.vtable_size, 32);
    assert_eq!(extended.trailing, [0xAA; 16]);
}

#[test]
fn query_fills_plugin_info_and_rejects_bad_versions() {
    assert_eq!(KESTREL_BACKEND_ABI_MAJOR, 1);
    assert_eq!(KESTREL_BACKEND_ABI_MINOR, 0);
    let mut info = empty_plugin_info();
    let status = unsafe {
        kestrel_plugin_query_v1(
            KESTREL_BACKEND_ABI_MAJOR,
            KESTREL_BACKEND_ABI_MINOR,
            &mut info,
        )
    };
    assert_eq!(status, KESTREL_OK);
    assert_eq!(info.struct_size as usize, size_of::<KestrelPluginInfo>());
    assert_eq!(info.abi_major, KESTREL_BACKEND_ABI_MAJOR);
    assert_eq!(info.abi_minor, KESTREL_BACKEND_ABI_MINOR);
    assert_eq!(info.abi_major, 1);
    assert_eq!(info.abi_minor, 0);
    assert_eq!(info.device_count, 1);
    assert_eq!(info.feature_mask, KESTREL_FEATURE_PINNED_HOST);
    assert_eq!(fixed_str_bytes(&info.name), b"kestrel-backend-cpu");
    assert_eq!(
        fixed_str_bytes(&info.plugin_version),
        env!("CARGO_PKG_VERSION").as_bytes()
    );
    assert_eq!(fixed_str_bytes(&info.vendor), b"cpu");
    assert_eq!(fixed_str_bytes(&info.arch), b"cpu");

    let mut info = empty_plugin_info();
    for (major, minor) in [
        (0, KESTREL_BACKEND_ABI_MINOR),
        (KESTREL_BACKEND_ABI_MAJOR + 1, KESTREL_BACKEND_ABI_MINOR),
        (KESTREL_BACKEND_ABI_MAJOR, KESTREL_BACKEND_ABI_MINOR + 1),
        (KESTREL_BACKEND_ABI_MAJOR, KESTREL_BACKEND_ABI_MINOR + 2),
    ] {
        assert_eq!(
            unsafe { kestrel_plugin_query_v1(major, minor, &mut info) },
            KESTREL_ERR_UNSUPPORTED,
            "query({major}, {minor})"
        );
    }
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
    assert_eq!(info.abi_minor, 0);
    assert_eq!(
        unsafe {
            kestrel_plugin_query_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                core::ptr::null_mut(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    let mut small = empty_plugin_info();
    small.struct_size = 4;
    assert_eq!(
        unsafe {
            kestrel_plugin_query_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &mut small,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );

    let mut extended = ExtendedPluginInfo {
        base: empty_plugin_info(),
        trailing: [0xAA; 16],
    };
    extended.base.struct_size = (size_of::<KestrelPluginInfo>() + 16) as u32;
    let status = unsafe {
        kestrel_plugin_query_v1(
            KESTREL_BACKEND_ABI_MAJOR,
            KESTREL_BACKEND_ABI_MINOR,
            &mut extended.base as *mut KestrelPluginInfo,
        )
    };
    assert_eq!(status, KESTREL_OK);
    assert_eq!(
        extended.base.struct_size as usize,
        size_of::<KestrelPluginInfo>()
    );
    assert_eq!(extended.trailing, [0xAA; 16]);
}

#[test]
fn open_validates_arguments_and_exposes_complete_vtable() {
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
    let mut plugin = core::ptr::null_mut();
    let mut api = core::ptr::null();
    assert_eq!(
        unsafe {
            kestrel_plugin_open_v1(
                KESTREL_BACKEND_ABI_MAJOR + 1,
                KESTREL_BACKEND_ABI_MINOR,
                &info,
                &mut plugin,
                &mut api,
            )
        },
        KESTREL_ERR_UNSUPPORTED
    );
    assert_eq!(
        unsafe {
            kestrel_plugin_open_v1(KESTREL_BACKEND_ABI_MAJOR, 1, &info, &mut plugin, &mut api)
        },
        KESTREL_ERR_UNSUPPORTED,
        "v1.0 open rejects minor 1"
    );
    assert_eq!(
        unsafe {
            kestrel_plugin_open_v1(KESTREL_BACKEND_ABI_MAJOR, 2, &info, &mut plugin, &mut api)
        },
        KESTREL_ERR_UNSUPPORTED,
        "v1.0 open rejects minor 2"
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
        KESTREL_OK,
        "v1.0 open accepts version 1.0"
    );
    assert!(!plugin.is_null());
    assert!(!api.is_null());
    let accepted_api = unsafe { &*api };
    assert_eq!(accepted_api.abi_minor, 0);
    assert_eq!(
        unsafe { (accepted_api.plugin_release.expect("plugin_release"))(plugin) },
        KESTREL_OK
    );
    plugin = core::ptr::null_mut();
    api = core::ptr::null();
    assert_eq!(
        unsafe {
            kestrel_plugin_open_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR + 1,
                &info,
                &mut plugin,
                &mut api,
            )
        },
        KESTREL_ERR_UNSUPPORTED
    );
    assert_eq!(
        unsafe {
            kestrel_plugin_open_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                core::ptr::null(),
                &mut plugin,
                &mut api,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            kestrel_plugin_open_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &info,
                core::ptr::null_mut(),
                &mut api,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            kestrel_plugin_open_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &info,
                &mut plugin,
                core::ptr::null_mut(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad_info = empty_plugin_info();
    bad_info.struct_size = 4;
    assert_eq!(
        unsafe {
            kestrel_plugin_open_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &bad_info,
                &mut plugin,
                &mut api,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    let mut wrong_major = empty_plugin_info();
    wrong_major.abi_major = KESTREL_BACKEND_ABI_MAJOR + 1;
    assert_eq!(
        unsafe {
            kestrel_plugin_open_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &wrong_major,
                &mut plugin,
                &mut api,
            )
        },
        KESTREL_ERR_UNSUPPORTED
    );
    for wrong_minor in [KESTREL_BACKEND_ABI_MINOR + 1, KESTREL_BACKEND_ABI_MINOR + 2] {
        let mut info_with_wrong_minor = info;
        info_with_wrong_minor.abi_minor = wrong_minor;
        assert_eq!(
            unsafe {
                kestrel_plugin_open_v1(
                    KESTREL_BACKEND_ABI_MAJOR,
                    KESTREL_BACKEND_ABI_MINOR,
                    &info_with_wrong_minor,
                    &mut plugin,
                    &mut api,
                )
            },
            KESTREL_ERR_UNSUPPORTED,
            "open rejects info abi_minor {wrong_minor}"
        );
    }

    let status = unsafe {
        kestrel_plugin_open_v1(
            KESTREL_BACKEND_ABI_MAJOR,
            KESTREL_BACKEND_ABI_MINOR,
            &info,
            &mut plugin,
            &mut api,
        )
    };
    assert_eq!(status, KESTREL_OK);
    assert!(!plugin.is_null());
    assert!(!api.is_null());
    let api_ref = unsafe { &*api };
    assert_eq!(KESTREL_BACKEND_API_SIZE, 400);
    assert_eq!(
        size_of::<KestrelBackendApi>() as u32,
        KESTREL_BACKEND_API_SIZE
    );
    assert_eq!(api_ref.struct_size as usize, size_of::<KestrelBackendApi>());
    assert_eq!(api_ref.struct_size, 400);
    assert!(api_ref.struct_size as usize >= size_of::<KestrelBackendApi>());
    assert_eq!(api_ref.abi_major, KESTREL_BACKEND_ABI_MAJOR);
    assert_eq!(api_ref.abi_minor, KESTREL_BACKEND_ABI_MINOR);
    assert_eq!(api_ref.abi_major, 1);
    assert_eq!(api_ref.abi_minor, 0);

    macro_rules! assert_vtable_entry {
        ($($field:ident),+ $(,)?) => {
            $(assert!(api_ref.$field.is_some(), stringify!($field));)+
        };
    }
    assert_vtable_entry!(
        plugin_release,
        plugin_device_count,
        plugin_device_caps,
        context_create,
        context_destroy,
        buffer_alloc,
        buffer_free,
        pinned_host_alloc,
        pinned_host_free,
        stream_create,
        stream_destroy,
        stream_sync,
        event_create,
        event_destroy,
        event_record,
        stream_wait_event,
        event_elapsed_ns,
        copy_h2d,
        copy_d2h,
        copy_d2d,
        memset_bytes,
        prepare_weight,
        prepared_weight_destroy,
        embedding_lookup,
        rms_norm,
        add,
        silu_and_mul,
        rope,
        kv_cache_write,
        paged_attention_prefill,
        paged_attention_decode,
        gemm,
        argmax,
        sample,
        query_extension,
        sigmoid_mul,
        topk,
        moe_forward,
        moe_route,
        expert_pool_create,
        expert_pool_destroy,
        expert_pool_upload,
        moe_forward_cached,
        expert_pool_upload_batch,
    );
    assert!(api_ref.stream_begin_capture.is_none());
    assert!(api_ref.stream_end_capture.is_none());
    assert!(api_ref.graph_launch.is_none());
    assert!(api_ref.graph_destroy.is_none());

    let mut second_plugin = core::ptr::null_mut();
    let mut second_api = core::ptr::null();
    assert_eq!(
        unsafe {
            kestrel_plugin_open_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &info,
                &mut second_plugin,
                &mut second_api,
            )
        },
        KESTREL_OK
    );
    assert_ne!(plugin, second_plugin);
    assert_eq!(api, second_api);
    let release = api_ref.plugin_release.expect("plugin_release");
    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
    assert_eq!(unsafe { release(second_plugin) }, KESTREL_OK);
    assert_eq!(
        unsafe { release(core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn device_count_and_caps_report_cpu_reference() {
    let env = TestEnv::new();
    let plugin_count = env.api.plugin_device_count.expect("plugin_device_count");
    let mut count = 0u32;
    assert_eq!(unsafe { plugin_count(env.plugin, &mut count) }, KESTREL_OK);
    assert_eq!(count, 1);
    assert_eq!(
        unsafe { plugin_count(env.plugin, core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { plugin_count(core::ptr::null_mut(), &mut count) },
        KESTREL_ERR_INVALID_ARG
    );

    let caps_fn = env.api.plugin_device_caps.expect("plugin_device_caps");
    let mut caps = empty_device_caps();
    assert_eq!(unsafe { caps_fn(env.plugin, 0, &mut caps) }, KESTREL_OK);
    assert_eq!(caps.struct_size as usize, size_of::<KestrelDeviceCaps>());
    assert_eq!(caps.caps_version, KESTREL_DEVICE_CAPS_VERSION);
    assert_eq!(fixed_str_bytes(&caps.vendor), b"cpu");
    assert_eq!(
        fixed_str_bytes(&caps.device_name),
        b"Kestrel CPU Reference Device"
    );
    assert_eq!(fixed_str_bytes(&caps.arch), b"cpu");
    assert_eq!(caps.compute_major, 0);
    assert_eq!(caps.compute_minor, 0);
    assert_eq!(caps.vram_total_bytes, 0);
    assert_eq!(caps.vram_free_bytes, 0);
    assert_eq!(caps.memory_bandwidth_bytes_per_sec, 0);
    assert_eq!(caps.compute_units, 1);
    assert_eq!(caps.max_shared_mem_per_block, 0);
    assert_eq!(caps.warp_size, 1);
    assert_eq!(
        caps.concurrency_flags,
        KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE
    );
    assert_eq!(
        caps.dtype_mask,
        dtype_bit(KESTREL_DTYPE_F32) | dtype_bit(KESTREL_DTYPE_F16) | dtype_bit(KESTREL_DTYPE_BF16)
    );
    assert_eq!(
        caps.quant_mask,
        quant_bit(KESTREL_QUANT_NONE)
            | quant_bit(KESTREL_QUANT_PER_CHANNEL)
            | quant_bit(KESTREL_QUANT_BLOCK_SCALED)
            | quant_bit(KESTREL_QUANT_NVFP4)
            | crate::native::NATIVE_QUANT_MASK
    );
    assert_eq!(caps.feature_mask, KESTREL_FEATURE_PINNED_HOST);
    assert_eq!(caps.max_concurrency_hint, 8);

    assert_eq!(
        unsafe { caps_fn(env.plugin, 1, &mut caps) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { caps_fn(env.plugin, 0, core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut small = empty_device_caps();
    small.struct_size = 4;
    assert_eq!(
        unsafe { caps_fn(env.plugin, 0, &mut small) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { caps_fn(core::ptr::null_mut(), 0, &mut caps) },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn copy_and_memset_validate_ranges_and_overlap() {
    let mut env = TestEnv::new();
    let copy_h2d = env.api.copy_h2d.expect("copy_h2d");
    let copy_d2h = env.api.copy_d2h.expect("copy_d2h");
    let copy_d2d = env.api.copy_d2d.expect("copy_d2d");
    let memset = env.api.memset_bytes.expect("memset_bytes");
    let buffer = env.upload_bytes(b"abcdefgh");
    assert_eq!(env.read_bytes(buffer, 8), b"abcdefgh");

    let patch = b"XY";
    assert_eq!(
        unsafe { copy_h2d(env.stream, patch.as_ptr().cast(), buffer, 2, 2,) },
        KESTREL_OK
    );
    assert_eq!(env.read_bytes(buffer, 8), b"abXYefgh");
    assert_eq!(
        unsafe { copy_h2d(env.stream, patch.as_ptr().cast(), buffer, 7, 2,) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { copy_h2d(env.stream, core::ptr::null(), buffer, 0, 4,) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { copy_h2d(env.stream, core::ptr::null(), buffer, 8, 0) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { copy_h2d(env.stream, core::ptr::null(), buffer, 9, 0) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { copy_h2d(core::ptr::null_mut(), patch.as_ptr().cast(), buffer, 0, 2) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            copy_h2d(
                env.stream,
                patch.as_ptr().cast(),
                core::ptr::null_mut(),
                0,
                2,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );

    let mut out = [0u8; 8];
    assert_eq!(
        unsafe { copy_d2h(env.stream, buffer, 0, out.as_mut_ptr().cast(), 8,) },
        KESTREL_OK
    );
    assert_eq!(&out, b"abXYefgh");
    assert_eq!(
        unsafe { copy_d2h(env.stream, buffer, 0, core::ptr::null_mut(), 1) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { copy_d2h(env.stream, buffer, 0, core::ptr::null_mut(), 0) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { copy_d2h(env.stream, buffer, 8, out.as_mut_ptr().cast(), 0,) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { copy_d2h(env.stream, buffer, 9, out.as_mut_ptr().cast(), 0) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            copy_d2h(
                env.stream,
                core::ptr::null_mut(),
                0,
                out.as_mut_ptr().cast(),
                4,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );

    let overlap_buffer = env.upload_bytes(b"abcdefgh");
    assert_eq!(
        unsafe { copy_d2d(env.stream, overlap_buffer, 2, overlap_buffer, 0, 4,) },
        KESTREL_OK
    );
    assert_eq!(env.read_bytes(overlap_buffer, 8), b"ababcdgh");
    assert_eq!(
        unsafe { copy_d2d(env.stream, overlap_buffer, 0, overlap_buffer, 2, 4,) },
        KESTREL_OK
    );
    assert_eq!(env.read_bytes(overlap_buffer, 8), b"abcdcdgh");
    let other = env.alloc_buffer(4);
    assert_eq!(
        unsafe { copy_d2d(env.stream, other, 0, overlap_buffer, 0, 4) },
        KESTREL_OK
    );
    assert_eq!(env.read_bytes(other, 4), b"abcd");
    assert_eq!(
        unsafe { copy_d2d(env.stream, other, 2, overlap_buffer, 0, 4) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { copy_d2d(env.stream, other, 0, overlap_buffer, 6, 4) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { copy_d2d(env.stream, other, 4, overlap_buffer, 8, 0) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { copy_d2d(env.stream, core::ptr::null_mut(), 0, overlap_buffer, 0, 0) },
        KESTREL_ERR_INVALID_ARG
    );

    let zeros = env.alloc_buffer(8);
    assert_eq!(unsafe { memset(env.stream, zeros, 2, 0xAB, 3) }, KESTREL_OK);
    assert_eq!(env.read_bytes(zeros, 8), [0, 0, 0xAB, 0xAB, 0xAB, 0, 0, 0]);
    assert_eq!(
        unsafe { memset(env.stream, zeros, 0, 0x1234, 1) },
        KESTREL_OK
    );
    assert_eq!(env.read_bytes(zeros, 8)[0], 0x34);
    assert_eq!(
        unsafe { memset(env.stream, zeros, 7, 0xFF, 2) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(unsafe { memset(env.stream, zeros, 8, 0xFF, 0) }, KESTREL_OK);
    assert_eq!(
        unsafe { memset(env.stream, zeros, 9, 0xFF, 0) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { memset(core::ptr::null_mut(), zeros, 0, 0, 1) },
        KESTREL_ERR_INVALID_ARG
    );
}
