use core::ffi::{CStr, c_char, c_void};
use core::mem::size_of;

use kestrel_backend_abi::*;
use kestrel_model_dflash2_ext::{
    KESTREL_DFLASH2_EXT_NAME, KESTREL_DFLASH2_EXT_V1_SIZE, KESTREL_DFLASH2_EXT_VERSION,
    KestrelDflash2ExtensionV1,
};
use kestrel_model_glimmer_ext::{
    KESTREL_GLIMMER_EXT_NAME, KESTREL_GLIMMER_EXT_V1_SIZE, KESTREL_GLIMMER_EXT_VERSION,
    KestrelGlimmerExtensionV1,
};
use kestrel_model_mistral5_ext::{
    KESTREL_MISTRAL5_EXT_NAME, KESTREL_MISTRAL5_EXT_V1_SIZE, KESTREL_MISTRAL5_EXT_VERSION,
    KestrelMistral5ExtensionV1,
};
use kestrel_model_qwen4_ext::{
    KESTREL_QWEN4_OPS_EXT_NAME, KESTREL_QWEN4_OPS_EXT_V1_SIZE, KESTREL_QWEN4_OPS_EXT_VERSION,
    KESTREL_QWEN4_QSA_EXT_NAME, KESTREL_QWEN4_QSA_EXT_V1_SIZE, KESTREL_QWEN4_QSA_EXT_VERSION,
    KestrelQwen4OpsExtensionV1, KestrelQwen4QsaExtensionV1,
};
use kestrel_vision_ext::{
    KESTREL_VISION_EXT_ABI_MAJOR, KESTREL_VISION_EXT_ABI_MINOR, KESTREL_VISION_EXT_NAME,
    KESTREL_VISION_EXT_V1_SIZE, KESTREL_VISION_EXT_VERSION, KestrelVisionApi,
};

use crate::copy::{api_copy_d2d, api_copy_d2h, api_copy_h2d, api_memset_bytes};
use crate::handles::{
    MAGIC_PLUGIN, RefPlugin, api_buffer_alloc, api_buffer_free, api_context_create,
    api_context_destroy, api_event_create, api_event_destroy, api_event_elapsed_ns,
    api_event_record, api_pinned_host_alloc, api_pinned_host_free, api_plugin_device_caps,
    api_plugin_device_count, api_plugin_release, api_stream_create, api_stream_destroy,
    api_stream_sync, api_stream_wait_event, validate_magic,
};
use crate::ops_attention::{
    api_kv_cache_write, api_paged_attention_decode, api_paged_attention_prefill,
};
use crate::ops_basic::{api_add, api_rms_norm, api_silu_and_mul};
use crate::ops_dflash2::{api_dflash2_attention, api_dflash2_conv, api_dflash2_selector, api_topk};
use crate::ops_gemm::api_gemm;
use crate::ops_glimmer::{api_kv_write_quant, api_logit_softcap, api_paged_attention_quant};
use crate::ops_mistral5::{
    api_clamped_relu2, api_dsa_attention, api_dsa_indexer, api_gdp, api_latent_moe,
    api_latent_moe_cached, api_latent_moe_route, api_wide_read, api_wide_write,
};
use crate::ops_qwen4::{
    api_expert_pool_create, api_expert_pool_destroy, api_expert_pool_upload,
    api_expert_pool_upload_batch, api_gdn_core, api_hyper_connection_post,
    api_hyper_connection_pre, api_moe_forward, api_moe_forward_cached, api_moe_route,
    api_ple_forward, api_ple_forward_embedded, api_qsa_attention, api_qsa_indexer, api_sigmoid_mul,
};
use crate::ops_rope::api_rope;
use crate::ops_sample::{api_argmax, api_sample};
use crate::ops_vision::{
    api_vision_gelu, api_vision_layernorm, api_vision_normalize_patchify, api_vision_rope_2d,
    api_vision_row_gather, api_vision_scatter_embed, api_vision_spatial_merge,
    api_vision_varlen_sdpa,
};
use crate::util::{copy_out_bytes, guard};
use crate::weight::{api_embedding_lookup, api_prepare_weight, api_prepared_weight_destroy};

const _: () = assert!(size_of::<KestrelBackendApi>() as u32 == KESTREL_BACKEND_API_SIZE);

pub(crate) static QWEN4_OPS_EXTENSION: KestrelQwen4OpsExtensionV1 = KestrelQwen4OpsExtensionV1 {
    struct_size: KESTREL_QWEN4_OPS_EXT_V1_SIZE,
    version: KESTREL_QWEN4_OPS_EXT_VERSION,
    gdn_core: Some(api_gdn_core),
    hyper_connection_pre: Some(api_hyper_connection_pre),
    hyper_connection_post: Some(api_hyper_connection_post),
    ple_forward: Some(api_ple_forward),
    ple_forward_embedded: Some(api_ple_forward_embedded),
};

pub(crate) static QWEN4_QSA_EXTENSION: KestrelQwen4QsaExtensionV1 = KestrelQwen4QsaExtensionV1 {
    struct_size: KESTREL_QWEN4_QSA_EXT_V1_SIZE,
    version: KESTREL_QWEN4_QSA_EXT_VERSION,
    qsa_indexer: Some(api_qsa_indexer),
    qsa_attention: Some(api_qsa_attention),
};

pub(crate) static DFLASH2_EXTENSION: KestrelDflash2ExtensionV1 = KestrelDflash2ExtensionV1 {
    struct_size: KESTREL_DFLASH2_EXT_V1_SIZE,
    version: KESTREL_DFLASH2_EXT_VERSION,
    dflash2_conv: Some(api_dflash2_conv),
    dflash2_attention: Some(api_dflash2_attention),
    dflash2_selector: Some(api_dflash2_selector),
};

pub(crate) static MISTRAL5_EXTENSION: KestrelMistral5ExtensionV1 = KestrelMistral5ExtensionV1 {
    struct_size: KESTREL_MISTRAL5_EXT_V1_SIZE,
    version: KESTREL_MISTRAL5_EXT_VERSION,
    wide_read: Some(api_wide_read),
    wide_write: Some(api_wide_write),
    clamped_relu2: Some(api_clamped_relu2),
    gdp: Some(api_gdp),
    dsa_indexer: Some(api_dsa_indexer),
    dsa_attention: Some(api_dsa_attention),
    latent_moe: Some(api_latent_moe),
    latent_moe_route: Some(api_latent_moe_route),
    latent_moe_cached: Some(api_latent_moe_cached),
};

pub(crate) static GLIMMER_EXTENSION: KestrelGlimmerExtensionV1 = KestrelGlimmerExtensionV1 {
    struct_size: KESTREL_GLIMMER_EXT_V1_SIZE,
    version: KESTREL_GLIMMER_EXT_VERSION,
    logit_softcap: Some(api_logit_softcap),
    kv_write_quant: Some(api_kv_write_quant),
    paged_attention_quant: Some(api_paged_attention_quant),
};

pub(crate) static VISION_EXTENSION: KestrelVisionApi = KestrelVisionApi {
    struct_size: KESTREL_VISION_EXT_V1_SIZE,
    version: KESTREL_VISION_EXT_VERSION,
    abi_major: KESTREL_VISION_EXT_ABI_MAJOR,
    abi_minor: KESTREL_VISION_EXT_ABI_MINOR,
    normalize_patchify: Some(api_vision_normalize_patchify),
    layernorm: Some(api_vision_layernorm),
    gelu: Some(api_vision_gelu),
    rope_2d: Some(api_vision_rope_2d),
    varlen_sdpa: Some(api_vision_varlen_sdpa),
    spatial_merge: Some(api_vision_spatial_merge),
    row_gather: Some(api_vision_row_gather),
    scatter_embed: Some(api_vision_scatter_embed),
};

unsafe fn query_extension_impl(
    plugin: *mut KestrelPlugin,
    name: *const c_char,
    want_version: u32,
    out: *mut KestrelExtensionInfo,
) -> Result<(), KestrelStatus> {
    if plugin.is_null() || name.is_null() || out.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    unsafe { validate_magic(plugin.cast::<RefPlugin>(), MAGIC_PLUGIN)? };
    let capacity = unsafe { (*out).struct_size } as usize;
    if capacity < size_of::<KestrelExtensionInfo>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let name_bytes = unsafe { CStr::from_ptr(name) }.to_bytes();
    let (version, vtable, vtable_size): (u32, *const c_void, u32) =
        if name_bytes == KESTREL_QWEN4_OPS_EXT_NAME.to_bytes() {
            if want_version != KESTREL_QWEN4_OPS_EXT_VERSION {
                return Err(KESTREL_ERR_UNSUPPORTED);
            }
            (
                KESTREL_QWEN4_OPS_EXT_VERSION,
                (&QWEN4_OPS_EXTENSION as *const KestrelQwen4OpsExtensionV1).cast::<c_void>(),
                KESTREL_QWEN4_OPS_EXT_V1_SIZE,
            )
        } else if name_bytes == KESTREL_QWEN4_QSA_EXT_NAME.to_bytes() {
            if want_version != KESTREL_QWEN4_QSA_EXT_VERSION {
                return Err(KESTREL_ERR_UNSUPPORTED);
            }
            (
                KESTREL_QWEN4_QSA_EXT_VERSION,
                (&QWEN4_QSA_EXTENSION as *const KestrelQwen4QsaExtensionV1).cast::<c_void>(),
                KESTREL_QWEN4_QSA_EXT_V1_SIZE,
            )
        } else if name_bytes == KESTREL_DFLASH2_EXT_NAME.to_bytes() {
            if want_version != KESTREL_DFLASH2_EXT_VERSION {
                return Err(KESTREL_ERR_UNSUPPORTED);
            }
            (
                KESTREL_DFLASH2_EXT_VERSION,
                (&DFLASH2_EXTENSION as *const KestrelDflash2ExtensionV1).cast::<c_void>(),
                KESTREL_DFLASH2_EXT_V1_SIZE,
            )
        } else if name_bytes == KESTREL_MISTRAL5_EXT_NAME.to_bytes() {
            if want_version != KESTREL_MISTRAL5_EXT_VERSION {
                return Err(KESTREL_ERR_UNSUPPORTED);
            }
            (
                KESTREL_MISTRAL5_EXT_VERSION,
                (&MISTRAL5_EXTENSION as *const KestrelMistral5ExtensionV1).cast::<c_void>(),
                KESTREL_MISTRAL5_EXT_V1_SIZE,
            )
        } else if name_bytes == KESTREL_GLIMMER_EXT_NAME.to_bytes() {
            if want_version != KESTREL_GLIMMER_EXT_VERSION {
                return Err(KESTREL_ERR_UNSUPPORTED);
            }
            (
                KESTREL_GLIMMER_EXT_VERSION,
                (&GLIMMER_EXTENSION as *const KestrelGlimmerExtensionV1).cast::<c_void>(),
                KESTREL_GLIMMER_EXT_V1_SIZE,
            )
        } else if name_bytes == KESTREL_VISION_EXT_NAME.to_bytes() {
            if want_version != KESTREL_VISION_EXT_VERSION {
                return Err(KESTREL_ERR_UNSUPPORTED);
            }
            (
                KESTREL_VISION_EXT_VERSION,
                (&VISION_EXTENSION as *const KestrelVisionApi).cast::<c_void>(),
                KESTREL_VISION_EXT_V1_SIZE,
            )
        } else {
            return Err(KESTREL_ERR_UNSUPPORTED);
        };
    let mut info = empty_extension_info();
    info.struct_size = size_of::<KestrelExtensionInfo>() as u32;
    info.version = version;
    info.vtable = vtable;
    info.vtable_size = vtable_size;
    info.reserved0 = 0;
    unsafe {
        copy_out_bytes(out, capacity, &info);
        (*out).struct_size = size_of::<KestrelExtensionInfo>() as u32;
    }
    Ok(())
}

pub(crate) unsafe extern "C" fn api_query_extension(
    plugin: *mut KestrelPlugin,
    name: *const c_char,
    want_version: u32,
    out: *mut KestrelExtensionInfo,
) -> KestrelStatus {
    guard(
        || match unsafe { query_extension_impl(plugin, name, want_version, out) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}

pub(crate) static BACKEND_API: KestrelBackendApi = KestrelBackendApi {
    struct_size: size_of::<KestrelBackendApi>() as u32,
    abi_major: KESTREL_BACKEND_ABI_MAJOR,
    abi_minor: KESTREL_BACKEND_ABI_MINOR,
    reserved0: 0,
    plugin_release: Some(api_plugin_release),
    plugin_device_count: Some(api_plugin_device_count),
    plugin_device_caps: Some(api_plugin_device_caps),
    context_create: Some(api_context_create),
    context_destroy: Some(api_context_destroy),
    buffer_alloc: Some(api_buffer_alloc),
    buffer_free: Some(api_buffer_free),
    pinned_host_alloc: Some(api_pinned_host_alloc),
    pinned_host_free: Some(api_pinned_host_free),
    stream_create: Some(api_stream_create),
    stream_destroy: Some(api_stream_destroy),
    stream_sync: Some(api_stream_sync),
    event_create: Some(api_event_create),
    event_destroy: Some(api_event_destroy),
    event_record: Some(api_event_record),
    stream_wait_event: Some(api_stream_wait_event),
    event_elapsed_ns: Some(api_event_elapsed_ns),
    copy_h2d: Some(api_copy_h2d),
    copy_d2h: Some(api_copy_d2h),
    copy_d2d: Some(api_copy_d2d),
    memset_bytes: Some(api_memset_bytes),
    prepare_weight: Some(api_prepare_weight),
    prepared_weight_destroy: Some(api_prepared_weight_destroy),
    embedding_lookup: Some(api_embedding_lookup),
    rms_norm: Some(api_rms_norm),
    add: Some(api_add),
    silu_and_mul: Some(api_silu_and_mul),
    rope: Some(api_rope),
    kv_cache_write: Some(api_kv_cache_write),
    paged_attention_prefill: Some(api_paged_attention_prefill),
    paged_attention_decode: Some(api_paged_attention_decode),
    gemm: Some(api_gemm),
    argmax: Some(api_argmax),
    sample: Some(api_sample),
    query_extension: Some(api_query_extension),
    sigmoid_mul: Some(api_sigmoid_mul),
    topk: Some(api_topk),
    moe_forward: Some(api_moe_forward),
    moe_route: Some(api_moe_route),
    expert_pool_create: Some(api_expert_pool_create),
    expert_pool_destroy: Some(api_expert_pool_destroy),
    expert_pool_upload: Some(api_expert_pool_upload),
    moe_forward_cached: Some(api_moe_forward_cached),
    stream_begin_capture: None,
    stream_end_capture: None,
    graph_launch: None,
    graph_destroy: None,
    expert_pool_upload_batch: Some(api_expert_pool_upload_batch),
};
