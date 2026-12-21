use std::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use kestrel_backend_abi::{
    KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_ERR_OUT_OF_MEMORY, KestrelStatus,
};

pub(crate) fn guard<F: FnOnce() -> KestrelStatus>(body: F) -> KestrelStatus {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(status) => status,
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

pub(crate) fn to_usize_oom(value: u64) -> Result<usize, KestrelStatus> {
    usize::try_from(value).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)
}

pub(crate) fn allocate_zeroed(bytes: u64) -> Result<Box<[u8]>, KestrelStatus> {
    let len = to_usize_oom(bytes)?;
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    data.resize(len, 0);
    Ok(data.into_boxed_slice())
}

pub(crate) fn try_vec_f32(len: usize) -> Result<Vec<f32>, KestrelStatus> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    values.resize(len, 0.0);
    Ok(values)
}

pub(crate) fn try_vec_u32(len: usize) -> Result<Vec<u32>, KestrelStatus> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    values.resize(len, 0);
    Ok(values)
}

pub(crate) fn write_c_str<const N: usize>(dst: &mut [u8; N], value: &str) {
    if N == 0 {
        return;
    }
    let bytes = value.as_bytes();
    let copy_len = bytes.len().min(N - 1);
    dst[..copy_len].copy_from_slice(&bytes[..copy_len]);
    dst[copy_len..].fill(0);
}

pub(crate) unsafe fn copy_out_bytes<T>(out: *mut T, capacity: usize, value: &T) {
    let own = size_of::<T>();
    let copy_len = capacity.min(own);
    if copy_len > 0 {
        unsafe {
            ptr::copy_nonoverlapping(value as *const T as *const u8, out as *mut u8, copy_len);
        }
    }
}

pub(crate) unsafe fn read_host_slice<T: Copy>(
    ptr: *const T,
    len: usize,
) -> Result<Vec<T>, KestrelStatus> {
    if ptr.is_null() {
        return Err(kestrel_backend_abi::KESTREL_ERR_INVALID_ARG);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    for index in 0..len {
        let value = unsafe { ptr.add(index).read_unaligned() };
        values.push(value);
    }
    Ok(values)
}

pub(crate) fn to_usize(value: u64) -> Result<usize, KestrelStatus> {
    usize::try_from(value).map_err(|_| KESTREL_ERR_INVALID_ARG)
}

pub(crate) fn check_args_header<T>(
    args: *const T,
    struct_size: u32,
    flags: u32,
    allowed_flags: u32,
) -> Result<(), KestrelStatus> {
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if (struct_size as usize) < size_of::<T>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if flags & !allowed_flags != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(())
}
