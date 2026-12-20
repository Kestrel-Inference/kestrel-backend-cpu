use std::time::Duration;

use kestrel_backend_abi::*;

use crate::test_util::TestEnv;

#[test]
fn stream_and_event_lifecycle() {
    let env = TestEnv::new();
    let stream_sync = env.api.stream_sync.expect("stream_sync");
    assert_eq!(unsafe { stream_sync(env.stream) }, KESTREL_OK);
    assert_eq!(
        unsafe { stream_sync(core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    let stream_create = env.api.stream_create.expect("stream_create");
    let stream_destroy = env.api.stream_destroy.expect("stream_destroy");
    let mut extra_stream = core::ptr::null_mut();
    assert_eq!(
        unsafe { stream_create(env.ctx, &mut extra_stream) },
        KESTREL_OK
    );
    assert_eq!(unsafe { stream_destroy(extra_stream) }, KESTREL_OK);
    assert_eq!(
        unsafe { stream_create(env.ctx, core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { stream_create(core::ptr::null_mut(), &mut extra_stream) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { stream_destroy(core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );

    let event_create = env.api.event_create.expect("event_create");
    let event_destroy = env.api.event_destroy.expect("event_destroy");
    let event_record = env.api.event_record.expect("event_record");
    let wait_event = env.api.stream_wait_event.expect("stream_wait_event");
    let elapsed = env.api.event_elapsed_ns.expect("event_elapsed_ns");
    let mut start = core::ptr::null_mut();
    let mut end = core::ptr::null_mut();
    assert_eq!(unsafe { event_create(env.ctx, &mut start) }, KESTREL_OK);
    assert_eq!(unsafe { event_create(env.ctx, &mut end) }, KESTREL_OK);
    assert!(!start.is_null());
    assert!(!end.is_null());

    assert_eq!(
        unsafe { wait_event(env.stream, start) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { event_record(start, core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { event_record(core::ptr::null_mut(), env.stream) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(unsafe { event_record(start, env.stream) }, KESTREL_OK);
    assert_eq!(unsafe { wait_event(env.stream, start) }, KESTREL_OK);
    let mut elapsed_ns = 0u64;
    assert_eq!(
        unsafe { elapsed(start, start, &mut elapsed_ns) },
        KESTREL_OK
    );
    assert_eq!(elapsed_ns, 0);
    assert_eq!(
        unsafe { elapsed(start, start, core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { elapsed(start, core::ptr::null_mut(), &mut elapsed_ns) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { elapsed(core::ptr::null_mut(), start, &mut elapsed_ns) },
        KESTREL_ERR_INVALID_ARG
    );

    std::thread::sleep(Duration::from_millis(1));
    assert_eq!(unsafe { event_record(end, env.stream) }, KESTREL_OK);
    assert_eq!(unsafe { wait_event(env.stream, end) }, KESTREL_OK);
    assert_eq!(unsafe { elapsed(start, end, &mut elapsed_ns) }, KESTREL_OK);
    assert!(elapsed_ns >= 1_000_000);
    assert_eq!(
        unsafe { elapsed(end, start, &mut elapsed_ns) },
        KESTREL_ERR_INVALID_ARG
    );

    assert_eq!(unsafe { event_destroy(start) }, KESTREL_OK);
    assert_eq!(unsafe { event_destroy(end) }, KESTREL_OK);
    assert_eq!(
        unsafe { event_destroy(core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut event = core::ptr::null_mut();
    assert_eq!(
        unsafe { event_create(env.ctx, core::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { event_create(core::ptr::null_mut(), &mut event) },
        KESTREL_ERR_INVALID_ARG
    );
}
