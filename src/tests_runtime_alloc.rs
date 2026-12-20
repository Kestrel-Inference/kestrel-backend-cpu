use kestrel_backend_abi::*;

use crate::test_util::TestEnv;

#[test]
fn context_buffer_and_host_allocation_errors() {
    let mut env = TestEnv::new();
    let context_create = env.api.context_create.expect("context_create");
    let context_destroy = env.api.context_destroy.expect("context_destroy");
    let mut temp_context = core::ptr::null_mut();
    assert_eq!(
        unsafe { context_create(env.plugin, 1, &mut temp_context) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { context_create(env.plugin, 0, core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { context_create(core::ptr::null_mut(), 0, &mut temp_context) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { context_destroy(core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );

    assert!(!env.alloc_buffer(0).is_null());
    assert!(!env.alloc_buffer(64).is_null());
    let alloc = env.api.buffer_alloc.expect("buffer_alloc");
    let free = env.api.buffer_free.expect("buffer_free");
    assert_eq!(
        unsafe { alloc(env.ctx, 8, core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut null_buffer = core::ptr::null_mut();
    assert_eq!(
        unsafe { alloc(core::ptr::null_mut(), 8, &mut null_buffer) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut huge = core::ptr::null_mut();
    assert_eq!(
        unsafe { alloc(env.ctx, u64::MAX, &mut huge) },
        KESTREL_ERR_OUT_OF_MEMORY
    );
    let mut temp_buffer_ptr = core::ptr::null_mut();
    assert_eq!(
        unsafe { alloc(env.ctx, 16, &mut temp_buffer_ptr) },
        KESTREL_OK
    );
    assert_eq!(unsafe { free(temp_buffer_ptr) }, KESTREL_OK);
    assert_eq!(
        unsafe { free(core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );

    let (_, zero_ptr) = env.alloc_host(0);
    assert!(!zero_ptr.is_null());
    let (_, ptr) = env.alloc_host(8);
    assert!(!ptr.is_null());
    let input = [1u8, 2, 3, 4, 5, 6, 7, 8];
    unsafe {
        core::ptr::copy_nonoverlapping(input.as_ptr(), ptr.cast::<u8>(), input.len());
        let slice = core::slice::from_raw_parts(ptr.cast::<u8>(), input.len());
        assert_eq!(slice, input);
    }

    let host_alloc = env.api.pinned_host_alloc.expect("pinned_host_alloc");
    let mut handle = core::ptr::null_mut();
    let mut host_ptr = core::ptr::null_mut();
    assert_eq!(
        unsafe { host_alloc(env.ctx, 8, core::ptr::null_mut(), &mut host_ptr) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { host_alloc(env.ctx, 8, &mut handle, core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { host_alloc(core::ptr::null_mut(), 8, &mut handle, &mut host_ptr) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut null_host_handle = core::ptr::null_mut();
    let mut null_host_ptr = core::ptr::null_mut();
    assert_eq!(
        unsafe { host_alloc(env.ctx, u64::MAX, &mut null_host_handle, &mut null_host_ptr,) },
        KESTREL_ERR_OUT_OF_MEMORY
    );
    let host_free = env.api.pinned_host_free.expect("pinned_host_free");
    assert_eq!(
        unsafe { host_free(core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
}
