use core::ffi::c_void;
use core::ptr;

use kestrel_backend_abi::*;

use crate::handles::{
    MAGIC_BUFFER, MAGIC_STREAM, RefBuffer, RefStream, buffer_len, buffer_mut_ptr, validate_magic,
};
use crate::util::guard;

fn checked_range(
    buffer_len: usize,
    offset: u64,
    bytes: u64,
) -> Result<(usize, usize), KestrelStatus> {
    let end = offset.checked_add(bytes).ok_or(KESTREL_ERR_INVALID_ARG)?;
    if end > buffer_len as u64 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let offset_usize = usize::try_from(offset).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let byte_count = usize::try_from(bytes).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    Ok((offset_usize, byte_count))
}

pub(crate) unsafe fn copy_h2d_impl(
    stream: *mut KestrelStream,
    src: *const c_void,
    dst: *mut KestrelBuffer,
    dst_offset: u64,
    bytes: u64,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    let dst_handle = dst.cast::<RefBuffer>();
    unsafe { validate_magic(dst_handle, MAGIC_BUFFER)? };
    if bytes > 0 && src.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let length = unsafe { buffer_len(dst_handle) };
    let (offset, byte_count) = checked_range(length, dst_offset, bytes)?;
    if byte_count == 0 {
        return Ok(());
    }
    let dst_data = unsafe { buffer_mut_ptr(dst_handle).add(offset) };
    unsafe {
        ptr::copy_nonoverlapping(src.cast::<u8>(), dst_data, byte_count);
    }
    Ok(())
}

pub(crate) unsafe fn copy_d2h_impl(
    stream: *mut KestrelStream,
    src: *mut KestrelBuffer,
    src_offset: u64,
    dst: *mut c_void,
    bytes: u64,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    let src_handle = src.cast::<RefBuffer>();
    unsafe { validate_magic(src_handle, MAGIC_BUFFER)? };
    if bytes > 0 && dst.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let length = unsafe { buffer_len(src_handle) };
    let (offset, byte_count) = checked_range(length, src_offset, bytes)?;
    if byte_count == 0 {
        return Ok(());
    }
    let src_data = unsafe { buffer_mut_ptr(src_handle).add(offset) };
    unsafe {
        ptr::copy_nonoverlapping(src_data.cast_const(), dst.cast::<u8>(), byte_count);
    }
    Ok(())
}

pub(crate) unsafe fn copy_d2d_impl(
    stream: *mut KestrelStream,
    dst: *mut KestrelBuffer,
    dst_offset: u64,
    src: *mut KestrelBuffer,
    src_offset: u64,
    bytes: u64,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    let dst_handle = dst.cast::<RefBuffer>();
    let src_handle = src.cast::<RefBuffer>();
    unsafe { validate_magic(dst_handle, MAGIC_BUFFER)? };
    unsafe { validate_magic(src_handle, MAGIC_BUFFER)? };
    let dst_length = unsafe { buffer_len(dst_handle) };
    let src_length = unsafe { buffer_len(src_handle) };
    let (dst_off, dst_count) = checked_range(dst_length, dst_offset, bytes)?;
    let (src_off, src_count) = checked_range(src_length, src_offset, bytes)?;
    if dst_count != src_count {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if dst_count == 0 {
        return Ok(());
    }
    let dst_data = unsafe { buffer_mut_ptr(dst_handle).add(dst_off) };
    let src_data = unsafe { buffer_mut_ptr(src_handle).add(src_off) };
    unsafe {
        ptr::copy(src_data, dst_data, dst_count);
    }
    Ok(())
}

pub(crate) unsafe fn memset_bytes_impl(
    stream: *mut KestrelStream,
    dst: *mut KestrelBuffer,
    dst_offset: u64,
    value: u32,
    bytes: u64,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    let dst_handle = dst.cast::<RefBuffer>();
    unsafe { validate_magic(dst_handle, MAGIC_BUFFER)? };
    let length = unsafe { buffer_len(dst_handle) };
    let (offset, byte_count) = checked_range(length, dst_offset, bytes)?;
    if byte_count == 0 {
        return Ok(());
    }
    let dst_data = unsafe { buffer_mut_ptr(dst_handle).add(offset) };
    unsafe {
        ptr::write_bytes(dst_data, value.to_le_bytes()[0], byte_count);
    }
    Ok(())
}

pub(crate) unsafe extern "C" fn api_copy_h2d(
    stream: *mut KestrelStream,
    src: *const c_void,
    dst: *mut KestrelBuffer,
    dst_offset: u64,
    bytes: u64,
) -> KestrelStatus {
    guard(
        || match unsafe { copy_h2d_impl(stream, src, dst, dst_offset, bytes) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}

pub(crate) unsafe extern "C" fn api_copy_d2h(
    stream: *mut KestrelStream,
    src: *mut KestrelBuffer,
    src_offset: u64,
    dst: *mut c_void,
    bytes: u64,
) -> KestrelStatus {
    guard(
        || match unsafe { copy_d2h_impl(stream, src, src_offset, dst, bytes) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}

pub(crate) unsafe extern "C" fn api_copy_d2d(
    stream: *mut KestrelStream,
    dst: *mut KestrelBuffer,
    dst_offset: u64,
    src: *mut KestrelBuffer,
    src_offset: u64,
    bytes: u64,
) -> KestrelStatus {
    guard(
        || match unsafe { copy_d2d_impl(stream, dst, dst_offset, src, src_offset, bytes) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}

pub(crate) unsafe extern "C" fn api_memset_bytes(
    stream: *mut KestrelStream,
    dst: *mut KestrelBuffer,
    dst_offset: u64,
    value: u32,
    bytes: u64,
) -> KestrelStatus {
    guard(
        || match unsafe { memset_bytes_impl(stream, dst, dst_offset, value, bytes) } {
            Ok(()) => KESTREL_OK,
            Err(status) => status,
        },
    )
}
