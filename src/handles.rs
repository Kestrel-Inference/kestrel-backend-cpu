use core::ffi::c_void;
use core::mem::size_of;
use std::boxed::Box;
use std::time::Instant;

use kestrel_backend_abi::*;

use crate::api::BACKEND_API;
use crate::native::{NATIVE_QUANT_MASK, NativeMatrix};
use crate::nvfp4::Nvfp4Matrix;
use crate::util::{allocate_zeroed, copy_out_bytes, guard, write_c_str};

pub(crate) const MAGIC_PLUGIN: u64 = 0x504C_5547_494E_5631;
pub(crate) const MAGIC_CONTEXT: u64 = 0x4354_5854_5631_0002;
pub(crate) const MAGIC_BUFFER: u64 = 0x4255_4646_5631_0003;
pub(crate) const MAGIC_HOST_BUFFER: u64 = 0x484F_5354_5631_0004;
pub(crate) const MAGIC_STREAM: u64 = 0x5354_524D_5631_0005;
pub(crate) const MAGIC_EVENT: u64 = 0x4556_4E54_5631_0006;
pub(crate) const MAGIC_WEIGHT: u64 = 0x5745_4947_5631_0007;
pub(crate) const MAGIC_EXPERT_POOL: u64 = 0x4558_5054_5631_0008;

#[repr(C)]
pub(crate) struct RefPlugin {
    pub(crate) magic: u64,
}

#[repr(C)]
pub(crate) struct RefContext {
    pub(crate) magic: u64,
}

#[repr(C)]
pub(crate) struct RefBuffer {
    pub(crate) magic: u64,
    pub(crate) context: *mut KestrelContext,
    pub(crate) data: Box<[u8]>,
}

#[repr(C)]
pub(crate) struct RefHostBuffer {
    pub(crate) magic: u64,
    pub(crate) data: Box<[u8]>,
}

#[repr(C)]
pub(crate) struct RefStream {
    pub(crate) magic: u64,
    pub(crate) context: *mut KestrelContext,
}

#[repr(C)]
pub(crate) struct RefEvent {
    pub(crate) magic: u64,
    pub(crate) recorded: bool,
    pub(crate) stamp: Option<Instant>,
}

#[repr(C)]
pub(crate) struct RefPreparedWeight {
    pub(crate) magic: u64,
    pub(crate) dtype: u32,
    pub(crate) quantized: bool,
    pub(crate) shape: [u64; 2],
    pub(crate) values: Vec<f32>,
    pub(crate) native: Option<NativeMatrix>,
    pub(crate) nvfp4: Option<Nvfp4Matrix>,
}

pub(crate) unsafe fn validate_magic<T>(ptr: *const T, expected: u64) -> Result<(), KestrelStatus> {
    if ptr.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let magic = unsafe { ptr.cast::<u64>().read_unaligned() };
    if magic == expected {
        Ok(())
    } else {
        Err(KESTREL_ERR_INVALID_ARG)
    }
}

pub(crate) unsafe fn validate_context_stream_owned(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    let stream_state = unsafe { &*stream.cast::<RefStream>() };
    if stream_state.context != context {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(())
}

pub(crate) unsafe fn buffer_len(buf: *const RefBuffer) -> usize {
    let state = unsafe { &*buf };
    state.data.len()
}

pub(crate) unsafe fn buffer_mut_ptr(buf: *mut RefBuffer) -> *mut u8 {
    let state = unsafe { &mut *buf };
    state.data.as_mut_ptr()
}

pub(crate) unsafe fn query_impl(
    want_major: u32,
    want_minor: u32,
    out: *mut KestrelPluginInfo,
) -> Result<(), KestrelStatus> {
    if want_major != KESTREL_BACKEND_ABI_MAJOR || want_minor != KESTREL_BACKEND_ABI_MINOR {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    if out.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let capacity = unsafe { (*out).struct_size } as usize;
    let own = size_of::<KestrelPluginInfo>();
    if capacity < own {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut info = empty_plugin_info();
    info.abi_major = KESTREL_BACKEND_ABI_MAJOR;
    info.abi_minor = KESTREL_BACKEND_ABI_MINOR;
    info.device_count = 1;
    info.feature_mask = KESTREL_FEATURE_PINNED_HOST;
    write_c_str(&mut info.name, "kestrel-backend-cpu");
    write_c_str(&mut info.plugin_version, env!("CARGO_PKG_VERSION"));
    write_c_str(&mut info.vendor, "cpu");
    write_c_str(&mut info.arch, "cpu");
    info.struct_size = own as u32;
    unsafe {
        copy_out_bytes(out, capacity, &info);
        (*out).struct_size = own as u32;
    }
    Ok(())
}

pub(crate) unsafe fn open_impl(
    abi_major: u32,
    abi_minor: u32,
    info: *const KestrelPluginInfo,
    plugin_out: *mut *mut KestrelPlugin,
    api_out: *mut *const KestrelBackendApi,
) -> Result<(), KestrelStatus> {
    if abi_major != KESTREL_BACKEND_ABI_MAJOR || abi_minor != KESTREL_BACKEND_ABI_MINOR {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    if info.is_null() || plugin_out.is_null() || api_out.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let info_ref = unsafe { &*info };
    if (info_ref.struct_size as usize) < size_of::<KestrelPluginInfo>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if info_ref.abi_major != KESTREL_BACKEND_ABI_MAJOR
        || info_ref.abi_minor != KESTREL_BACKEND_ABI_MINOR
    {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let plugin = Box::into_raw(Box::new(RefPlugin {
        magic: MAGIC_PLUGIN,
    }));
    unsafe {
        *plugin_out = plugin.cast::<KestrelPlugin>();
        *api_out = &BACKEND_API;
    }
    Ok(())
}

pub(crate) unsafe fn plugin_release_impl(plugin: *mut KestrelPlugin) -> Result<(), KestrelStatus> {
    let ptr = plugin.cast::<RefPlugin>();
    unsafe { validate_magic(ptr, MAGIC_PLUGIN)? };
    unsafe {
        drop(Box::from_raw(ptr));
    }
    Ok(())
}

pub(crate) unsafe fn device_count_impl(
    plugin: *mut KestrelPlugin,
    out_count: *mut u32,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(plugin.cast::<RefPlugin>(), MAGIC_PLUGIN)? };
    if out_count.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    unsafe {
        *out_count = 1;
    }
    Ok(())
}

pub(crate) unsafe fn device_caps_impl(
    plugin: *mut KestrelPlugin,
    device_index: u32,
    out: *mut KestrelDeviceCaps,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(plugin.cast::<RefPlugin>(), MAGIC_PLUGIN)? };
    if device_index != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if out.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let capacity = unsafe { (*out).struct_size } as usize;
    let own = size_of::<KestrelDeviceCaps>();
    if capacity < own {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut caps = empty_device_caps();
    caps.caps_version = KESTREL_DEVICE_CAPS_VERSION;
    write_c_str(&mut caps.vendor, "cpu");
    write_c_str(&mut caps.device_name, "Kestrel CPU Reference Device");
    write_c_str(&mut caps.arch, "cpu");
    caps.compute_units = 1;
    caps.warp_size = 1;
    caps.concurrency_flags = KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE;
    caps.dtype_mask =
        dtype_bit(KESTREL_DTYPE_F32) | dtype_bit(KESTREL_DTYPE_F16) | dtype_bit(KESTREL_DTYPE_BF16);
    caps.quant_mask = quant_bit(KESTREL_QUANT_NONE)
        | quant_bit(KESTREL_QUANT_PER_CHANNEL)
        | quant_bit(KESTREL_QUANT_BLOCK_SCALED)
        | quant_bit(KESTREL_QUANT_NVFP4)
        | NATIVE_QUANT_MASK;
    caps.feature_mask = KESTREL_FEATURE_PINNED_HOST;
    caps.max_concurrency_hint = 8;
    caps.struct_size = own as u32;
    unsafe {
        copy_out_bytes(out, capacity, &caps);
        (*out).struct_size = own as u32;
    }
    Ok(())
}

pub(crate) unsafe fn context_create_impl(
    plugin: *mut KestrelPlugin,
    device_index: u32,
    out: *mut *mut KestrelContext,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(plugin.cast::<RefPlugin>(), MAGIC_PLUGIN)? };
    if device_index != 0 || out.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let context = Box::into_raw(Box::new(RefContext {
        magic: MAGIC_CONTEXT,
    }));
    unsafe {
        *out = context.cast::<KestrelContext>();
    }
    Ok(())
}

pub(crate) unsafe fn context_destroy_impl(
    context: *mut KestrelContext,
) -> Result<(), KestrelStatus> {
    let ptr = context.cast::<RefContext>();
    unsafe { validate_magic(ptr, MAGIC_CONTEXT)? };
    unsafe {
        drop(Box::from_raw(ptr));
    }
    Ok(())
}

pub(crate) unsafe fn buffer_alloc_impl(
    context: *mut KestrelContext,
    bytes: u64,
    out: *mut *mut KestrelBuffer,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    if out.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let data = allocate_zeroed(bytes)?;
    let buffer = Box::into_raw(Box::new(RefBuffer {
        magic: MAGIC_BUFFER,
        context,
        data,
    }));
    unsafe {
        *out = buffer.cast::<KestrelBuffer>();
    }
    Ok(())
}

pub(crate) unsafe fn buffer_free_impl(buffer: *mut KestrelBuffer) -> Result<(), KestrelStatus> {
    let ptr = buffer.cast::<RefBuffer>();
    unsafe { validate_magic(ptr, MAGIC_BUFFER)? };
    unsafe {
        drop(Box::from_raw(ptr));
    }
    Ok(())
}

pub(crate) unsafe fn pinned_host_alloc_impl(
    context: *mut KestrelContext,
    bytes: u64,
    out: *mut *mut KestrelHostBuffer,
    out_ptr: *mut *mut c_void,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    if out.is_null() || out_ptr.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut data = allocate_zeroed(bytes)?;
    let data_ptr = data.as_mut_ptr().cast::<c_void>();
    let handle = Box::into_raw(Box::new(RefHostBuffer {
        magic: MAGIC_HOST_BUFFER,
        data,
    }));
    unsafe {
        *out = handle.cast::<KestrelHostBuffer>();
        *out_ptr = data_ptr;
    }
    Ok(())
}

pub(crate) unsafe fn pinned_host_free_impl(
    buffer: *mut KestrelHostBuffer,
) -> Result<(), KestrelStatus> {
    let ptr = buffer.cast::<RefHostBuffer>();
    unsafe { validate_magic(ptr, MAGIC_HOST_BUFFER)? };
    unsafe {
        drop(Box::from_raw(ptr));
    }
    Ok(())
}

pub(crate) unsafe fn stream_create_impl(
    context: *mut KestrelContext,
    out: *mut *mut KestrelStream,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    if out.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let stream = Box::into_raw(Box::new(RefStream {
        magic: MAGIC_STREAM,
        context,
    }));
    unsafe {
        *out = stream.cast::<KestrelStream>();
    }
    Ok(())
}

pub(crate) unsafe fn stream_destroy_impl(stream: *mut KestrelStream) -> Result<(), KestrelStatus> {
    let ptr = stream.cast::<RefStream>();
    unsafe { validate_magic(ptr, MAGIC_STREAM)? };
    unsafe {
        drop(Box::from_raw(ptr));
    }
    Ok(())
}

pub(crate) unsafe fn stream_sync_impl(stream: *mut KestrelStream) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    Ok(())
}

pub(crate) unsafe fn event_create_impl(
    context: *mut KestrelContext,
    out: *mut *mut KestrelEvent,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    if out.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let event = Box::into_raw(Box::new(RefEvent {
        magic: MAGIC_EVENT,
        recorded: false,
        stamp: None,
    }));
    unsafe {
        *out = event.cast::<KestrelEvent>();
    }
    Ok(())
}

pub(crate) unsafe fn event_destroy_impl(event: *mut KestrelEvent) -> Result<(), KestrelStatus> {
    let ptr = event.cast::<RefEvent>();
    unsafe { validate_magic(ptr, MAGIC_EVENT)? };
    unsafe {
        drop(Box::from_raw(ptr));
    }
    Ok(())
}

pub(crate) unsafe fn event_record_impl(
    event: *mut KestrelEvent,
    stream: *mut KestrelStream,
) -> Result<(), KestrelStatus> {
    let event_ptr = event.cast::<RefEvent>();
    unsafe { validate_magic(event_ptr, MAGIC_EVENT)? };
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    let event_state = unsafe { &mut *event_ptr };
    event_state.recorded = true;
    event_state.stamp = Some(Instant::now());
    Ok(())
}

pub(crate) unsafe fn stream_wait_event_impl(
    stream: *mut KestrelStream,
    event: *mut KestrelEvent,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    let event_ptr = event.cast::<RefEvent>();
    unsafe { validate_magic(event_ptr, MAGIC_EVENT)? };
    if unsafe { (*event_ptr).recorded } {
        Ok(())
    } else {
        Err(KESTREL_ERR_INVALID_ARG)
    }
}

pub(crate) unsafe fn event_elapsed_impl(
    start: *mut KestrelEvent,
    end: *mut KestrelEvent,
    out_ns: *mut u64,
) -> Result<(), KestrelStatus> {
    let start_ptr = start.cast::<RefEvent>();
    let end_ptr = end.cast::<RefEvent>();
    unsafe { validate_magic(start_ptr, MAGIC_EVENT)? };
    unsafe { validate_magic(end_ptr, MAGIC_EVENT)? };
    if out_ns.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let start_state = unsafe { &*start_ptr };
    let end_state = unsafe { &*end_ptr };
    if !start_state.recorded || !end_state.recorded {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let (Some(start_stamp), Some(end_stamp)) = (start_state.stamp, end_state.stamp) else {
        return Err(KESTREL_ERR_INVALID_ARG);
    };
    if end_stamp < start_stamp {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let elapsed = end_stamp.duration_since(start_stamp);
    unsafe {
        *out_ns = elapsed.as_nanos() as u64;
    }
    Ok(())
}

pub(crate) unsafe extern "C" fn api_plugin_release(plugin: *mut KestrelPlugin) -> KestrelStatus {
    guard(|| match unsafe { plugin_release_impl(plugin) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_plugin_device_count(
    plugin: *mut KestrelPlugin,
    out_count: *mut u32,
) -> KestrelStatus {
    guard(|| match unsafe { device_count_impl(plugin, out_count) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_plugin_device_caps(
    plugin: *mut KestrelPlugin,
    device_index: u32,
    out: *mut KestrelDeviceCaps,
) -> KestrelStatus {
    guard(
        || match unsafe { device_caps_impl(plugin, device_index, out) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}

pub(crate) unsafe extern "C" fn api_context_create(
    plugin: *mut KestrelPlugin,
    device_index: u32,
    out: *mut *mut KestrelContext,
) -> KestrelStatus {
    guard(
        || match unsafe { context_create_impl(plugin, device_index, out) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}

pub(crate) unsafe extern "C" fn api_context_destroy(context: *mut KestrelContext) -> KestrelStatus {
    guard(|| match unsafe { context_destroy_impl(context) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_buffer_alloc(
    context: *mut KestrelContext,
    bytes: u64,
    out: *mut *mut KestrelBuffer,
) -> KestrelStatus {
    guard(|| match unsafe { buffer_alloc_impl(context, bytes, out) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_buffer_free(buffer: *mut KestrelBuffer) -> KestrelStatus {
    guard(|| match unsafe { buffer_free_impl(buffer) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_pinned_host_alloc(
    context: *mut KestrelContext,
    bytes: u64,
    out: *mut *mut KestrelHostBuffer,
    out_ptr: *mut *mut c_void,
) -> KestrelStatus {
    guard(
        || match unsafe { pinned_host_alloc_impl(context, bytes, out, out_ptr) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}

pub(crate) unsafe extern "C" fn api_pinned_host_free(
    buffer: *mut KestrelHostBuffer,
) -> KestrelStatus {
    guard(|| match unsafe { pinned_host_free_impl(buffer) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_stream_create(
    context: *mut KestrelContext,
    out: *mut *mut KestrelStream,
) -> KestrelStatus {
    guard(|| match unsafe { stream_create_impl(context, out) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_stream_destroy(stream: *mut KestrelStream) -> KestrelStatus {
    guard(|| match unsafe { stream_destroy_impl(stream) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_stream_sync(stream: *mut KestrelStream) -> KestrelStatus {
    guard(|| match unsafe { stream_sync_impl(stream) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_event_create(
    context: *mut KestrelContext,
    out: *mut *mut KestrelEvent,
) -> KestrelStatus {
    guard(|| match unsafe { event_create_impl(context, out) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_event_destroy(event: *mut KestrelEvent) -> KestrelStatus {
    guard(|| match unsafe { event_destroy_impl(event) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_event_record(
    event: *mut KestrelEvent,
    stream: *mut KestrelStream,
) -> KestrelStatus {
    guard(|| match unsafe { event_record_impl(event, stream) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_stream_wait_event(
    stream: *mut KestrelStream,
    event: *mut KestrelEvent,
) -> KestrelStatus {
    guard(|| match unsafe { stream_wait_event_impl(stream, event) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}

pub(crate) unsafe extern "C" fn api_event_elapsed_ns(
    start: *mut KestrelEvent,
    end: *mut KestrelEvent,
    out_ns: *mut u64,
) -> KestrelStatus {
    guard(|| match unsafe { event_elapsed_impl(start, end, out_ns) } {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}
