// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust CPU reference backend plugin implementing Kestrel ABI v1.0.

mod activation;
mod api;
mod copy;
mod dtype;
mod handles;
mod matrix;
mod native;
mod nvfp4;
mod ops_attention;
mod ops_basic;
mod ops_dflash2;
mod ops_gemm;
mod ops_glimmer;
mod ops_mistral5;
mod ops_qwen4;
mod ops_rope;
mod ops_sample;
mod ops_vision;
mod util;
mod view;
mod weight;

#[cfg(test)]
mod test_util;
#[cfg(test)]
mod tests_attention;
#[cfg(test)]
mod tests_dflash2_ops;
#[cfg(test)]
mod tests_dtype;
#[cfg(test)]
mod tests_expert_pool;
#[cfg(test)]
mod tests_expert_pool_forward;
#[cfg(test)]
mod tests_expert_pool_forward_validation;
#[cfg(test)]
mod tests_expert_pool_support;
#[cfg(test)]
mod tests_gemm;
#[cfg(test)]
mod tests_glimmer;
#[cfg(test)]
mod tests_glimmer_attn;
#[cfg(test)]
mod tests_mistral5;
#[cfg(test)]
mod tests_mistral5_dsa_moe;
#[cfg(test)]
mod tests_mistral5_moe;
#[cfg(test)]
mod tests_mistral5_route_cached;
#[cfg(test)]
mod tests_native_quant;
#[cfg(test)]
mod tests_native_quant_moe;
#[cfg(test)]
mod tests_native_quant_qwen4;
#[cfg(test)]
mod tests_native_support;
#[cfg(test)]
mod tests_nvfp4;
#[cfg(test)]
mod tests_ops;
#[cfg(test)]
mod tests_ops_contract;
#[cfg(test)]
mod tests_quant;
#[cfg(test)]
mod tests_quant_validation;
#[cfg(test)]
mod tests_qwen4;
#[cfg(test)]
mod tests_qwen4_ple_embedded;
#[cfg(test)]
mod tests_qwen4_qsa;
#[cfg(test)]
mod tests_qwen4_seq;
#[cfg(test)]
mod tests_qwen4_validation;
#[cfg(test)]
mod tests_runtime;
#[cfg(test)]
mod tests_runtime_alloc;
#[cfg(test)]
mod tests_runtime_contract;
#[cfg(test)]
mod tests_runtime_events;
#[cfg(test)]
mod tests_sample;
#[cfg(test)]
mod tests_upload_batch;
#[cfg(test)]
mod tests_vision;
#[cfg(test)]
mod tests_vision_more;
#[cfg(test)]
mod tests_vision_patchify;

use kestrel_backend_abi::{
    KESTREL_OK, KestrelBackendApi, KestrelPlugin, KestrelPluginInfo, KestrelStatus,
};

use crate::util::guard;

/// Queries plugin identity and ABI version.
///
/// # Safety
/// `out` must point to writable storage whose first field is `struct_size`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_plugin_query_v1(
    want_major: u32,
    want_minor: u32,
    out: *mut KestrelPluginInfo,
) -> KestrelStatus {
    guard(
        || match unsafe { handles::query_impl(want_major, want_minor, out) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}

/// Opens a new plugin instance and returns its backend vtable.
///
/// # Safety
/// `info` must be a valid queried plugin info and output pointers must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_plugin_open_v1(
    abi_major: u32,
    abi_minor: u32,
    info: *const KestrelPluginInfo,
    plugin_out: *mut *mut KestrelPlugin,
    api_out: *mut *const KestrelBackendApi,
) -> KestrelStatus {
    guard(
        || match unsafe { handles::open_impl(abi_major, abi_minor, info, plugin_out, api_out) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
