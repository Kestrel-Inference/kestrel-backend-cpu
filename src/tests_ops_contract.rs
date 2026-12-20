use core::ptr;

use kestrel_backend_abi::*;

use crate::test_util::TestEnv;

#[test]
fn embedding_shape_and_dtype_edges() {
    let mut env = TestEnv::new();
    let weight = env.prepare_weight(&[1.0, 2.0, 3.0, 4.0], [2, 2], KESTREL_DTYPE_F32);
    let lookup = env.api.embedding_lookup.expect("embedding_lookup");
    let tokens = env.upload_u32(&[0]);
    let out = env.alloc_buffer(8);
    let mut base = KestrelEmbeddingArgs::new();
    base.weight = weight;
    base.token_ids = env.view(tokens, KESTREL_DTYPE_UINT32, &[1]);
    base.out = env.view(out, KESTREL_DTYPE_F32, &[1, 2]);
    assert_eq!(unsafe { lookup(env.ctx, env.stream, &base) }, KESTREL_OK);

    let mut rank_two = base;
    rank_two.token_ids = env.view(tokens, KESTREL_DTYPE_UINT32, &[1, 1]);
    assert_eq!(
        unsafe { lookup(env.ctx, env.stream, &rank_two) },
        KESTREL_ERR_INVALID_ARG
    );
    let token_f16 = env.upload_f32(&[0.0], KESTREL_DTYPE_F16);
    let mut wrong_dtype = base;
    wrong_dtype.token_ids = env.view(token_f16, KESTREL_DTYPE_F16, &[1]);
    assert_eq!(
        unsafe { lookup(env.ctx, env.stream, &wrong_dtype) },
        KESTREL_ERR_INVALID_ARG
    );
    let tokens_two = env.upload_u32(&[0, 1]);
    let mut count_mismatch = base;
    count_mismatch.token_ids = env.view(tokens_two, KESTREL_DTYPE_UINT32, &[2]);
    assert_eq!(
        unsafe { lookup(env.ctx, env.stream, &count_mismatch) },
        KESTREL_ERR_INVALID_ARG
    );
    let out_rank3 = env.alloc_buffer(8);
    let mut rank_three = base;
    rank_three.out = env.view(out_rank3, KESTREL_DTYPE_F32, &[1, 1, 2]);
    assert_eq!(
        unsafe { lookup(env.ctx, env.stream, &rank_three) },
        KESTREL_ERR_INVALID_ARG
    );
    let out_three = env.alloc_buffer(12);
    let mut hidden_mismatch = base;
    hidden_mismatch.out = env.view(out_three, KESTREL_DTYPE_F32, &[1, 3]);
    assert_eq!(
        unsafe { lookup(env.ctx, env.stream, &hidden_mismatch) },
        KESTREL_ERR_INVALID_ARG
    );
    let tokens_oor = env.upload_u32(&[2]);
    let mut oor = base;
    oor.token_ids = env.view(tokens_oor, KESTREL_DTYPE_UINT32, &[1]);
    assert_eq!(
        unsafe { lookup(env.ctx, env.stream, &oor) },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn rope_shape_and_overflow_edges() {
    let mut env = TestEnv::new();
    let q_values: Vec<f32> = (0..16).map(|index| index as f32 * 0.25).collect();
    let cache_values: Vec<f32> = (0..16).map(|index| (index % 4) as f32 * 0.5).collect();
    let q = env.upload_f32(&q_values, KESTREL_DTYPE_F32);
    let cache = env.upload_f32(&cache_values, KESTREL_DTYPE_F32);
    let positions = env.upload_u32(&[0, 1]);
    let mut base = KestrelRopeArgs::new();
    base.q = env.view(q, KESTREL_DTYPE_F32, &[2, 2, 4]);
    base.positions = env.view(positions, KESTREL_DTYPE_UINT32, &[2]);
    base.cos_sin_cache = env.view(cache, KESTREL_DTYPE_F32, &[4, 4]);
    base.rotary_dim = 4;
    let rope = env.api.rope.expect("rope");
    assert_eq!(unsafe { rope(env.ctx, env.stream, &base) }, KESTREL_OK);

    let positions_one = env.upload_u32(&[0]);
    let mut pos_mismatch = base;
    pos_mismatch.positions = env.view(positions_one, KESTREL_DTYPE_UINT32, &[1]);
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &pos_mismatch) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut q_rank_two = base;
    q_rank_two.q = env.view(q, KESTREL_DTYPE_F32, &[4, 4]);
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &q_rank_two) },
        KESTREL_ERR_INVALID_ARG
    );
    let q_u32 = env.upload_u32(&[0; 16]);
    let mut q_int = base;
    q_int.q = env.view(q_u32, KESTREL_DTYPE_UINT32, &[2, 2, 4]);
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &q_int) },
        KESTREL_ERR_UNSUPPORTED
    );
    let k = env.upload_f32(&[0.0; 8], KESTREL_DTYPE_F32);
    let mut k_tokens = base;
    k_tokens.k = env.view(k, KESTREL_DTYPE_F32, &[1, 1, 4]);
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &k_tokens) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut k_dim = base;
    k_dim.k = env.view(k, KESTREL_DTYPE_F32, &[2, 1, 2]);
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &k_dim) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut k_rank_two = base;
    k_rank_two.k = env.view(k, KESTREL_DTYPE_F32, &[2, 4]);
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &k_rank_two) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut overflow = base;
    overflow.q.shape[0] = u64::MAX;
    assert_eq!(
        unsafe { rope(env.ctx, env.stream, &overflow) },
        KESTREL_ERR_INVALID_ARG
    );
}

fn minimal_decode_args(env: &mut TestEnv) -> KestrelAttentionArgs {
    let cache = env.upload_f32(&[1.0, 0.0, 0.0, 1.0], KESTREL_DTYPE_F32);
    let q = env.upload_f32(&[1.0, 0.0], KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(8);
    let block_table = env.upload_i32(&[0]);
    let seq_lens = env.upload_u32(&[2]);
    let mut args = KestrelAttentionArgs::new();
    args.q = env.view(q, KESTREL_DTYPE_F32, &[1, 1, 2]);
    args.k_cache = env.view(cache, KESTREL_DTYPE_F32, &[1, 2, 1, 2]);
    args.v_cache = env.view(cache, KESTREL_DTYPE_F32, &[1, 2, 1, 2]);
    args.out = env.view(out, KESTREL_DTYPE_F32, &[1, 1, 2]);
    args.block_table = env.view(block_table, KESTREL_DTYPE_INT32, &[1, 1]);
    args.seq_lens = env.view(seq_lens, KESTREL_DTYPE_UINT32, &[1]);
    args.softmax_scale = 1.0;
    args.num_q_heads = 1;
    args.num_kv_heads = 1;
    args.head_dim = 2;
    args.block_size = 2;
    args.flags = KESTREL_ATTENTION_FLAG_CAUSAL;
    args
}

#[test]
fn attention_shape_dtype_and_rank_edges() {
    let mut env = TestEnv::new();
    let decode = env
        .api
        .paged_attention_decode
        .expect("paged_attention_decode");
    let base = minimal_decode_args(&mut env);
    assert_eq!(unsafe { decode(env.ctx, env.stream, &base) }, KESTREL_OK);

    let q_u32 = env.upload_u32(&[0, 0]);
    let mut q_int = base;
    q_int.q = env.view(q_u32, KESTREL_DTYPE_UINT32, &[1, 1, 2]);
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &q_int) },
        KESTREL_ERR_UNSUPPORTED
    );
    let cache_f16 = env.upload_f32(&[0.0; 4], KESTREL_DTYPE_F16);
    let mut v_dtype = base;
    v_dtype.v_cache = env.view(cache_f16, KESTREL_DTYPE_F16, &[1, 2, 1, 2]);
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &v_dtype) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut cache_shape = base;
    cache_shape.k_cache = env.view(base.k_cache.buffer, KESTREL_DTYPE_F32, &[1, 2, 1, 1]);
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &cache_shape) },
        KESTREL_ERR_INVALID_ARG
    );
    let seq_two = env.upload_u32(&[2, 2]);
    let mut seq_rank_two = base;
    seq_rank_two.seq_lens = env.view(seq_two, KESTREL_DTYPE_UINT32, &[1, 1]);
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &seq_rank_two) },
        KESTREL_ERR_INVALID_ARG
    );
    let block_two = env.upload_i32(&[0, 0]);
    let mut block_rank_one = base;
    block_rank_one.block_table = env.view(block_two, KESTREL_DTYPE_INT32, &[1]);
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &block_rank_one) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut head_mismatch = base;
    head_mismatch.num_q_heads = 2;
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &head_mismatch) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut sum_mismatch = base;
    let query_two = env.upload_u32(&[2]);
    sum_mismatch.query_lens = env.view(query_two, KESTREL_DTYPE_UINT32, &[1]);
    let prefill = env
        .api
        .paged_attention_prefill
        .expect("paged_attention_prefill");
    assert_eq!(
        unsafe { prefill(env.ctx, env.stream, &sum_mismatch) },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn gemm_and_sample_overflow_shape_edges() {
    let mut env = TestEnv::new();
    let weight = env.prepare_weight(&[1.0, 0.0, 0.0, 1.0], [2, 2], KESTREL_DTYPE_F32);
    let a = env.upload_f32(&[1.0, 2.0, 3.0, 4.0], KESTREL_DTYPE_F32);
    let c = env.upload_f32(&[0.0; 4], KESTREL_DTYPE_F32);
    let gemm = env.api.gemm.expect("gemm");
    let mut gemm_base = KestrelGemmArgs::new();
    gemm_base.weight = weight;
    gemm_base.a = env.view(a, KESTREL_DTYPE_F32, &[2, 2]);
    gemm_base.c = env.view(c, KESTREL_DTYPE_F32, &[2, 2]);
    gemm_base.alpha = 1.0;
    gemm_base.beta = 0.0;
    assert_eq!(unsafe { gemm(env.ctx, env.stream, &gemm_base) }, KESTREL_OK);

    let mut overflow_a = gemm_base;
    overflow_a.a.shape[0] = u64::MAX;
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &overflow_a) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut overflow_c = gemm_base;
    overflow_c.c.shape[1] = u64::MAX;
    assert_eq!(
        unsafe { gemm(env.ctx, env.stream, &overflow_c) },
        KESTREL_ERR_INVALID_ARG
    );

    let sample = env.api.sample.expect("sample");
    let logits = env.upload_f32(&[0.0, 1.0], KESTREL_DTYPE_F32);
    let out = env.alloc_buffer(4);
    let temperatures = [1.0f32];
    let top_p = [1.0f32];
    let top_k = [0u32];
    let seeds = [1u64];
    let min_p = [0.0f32];
    let mut sample_base = KestrelSampleArgs::new();
    sample_base.logits = env.view(logits, KESTREL_DTYPE_F32, &[1, 2]);
    sample_base.out_tokens = env.view(out, KESTREL_DTYPE_UINT32, &[1]);
    sample_base.temperatures = temperatures.as_ptr();
    sample_base.top_p = top_p.as_ptr();
    sample_base.top_k = top_k.as_ptr();
    sample_base.seeds = seeds.as_ptr();
    sample_base.min_p = min_p.as_ptr();
    sample_base.num_rows = 1;
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &sample_base) },
        KESTREL_OK
    );
    let mut overflow_logits = sample_base;
    overflow_logits.logits.shape[1] = u64::MAX;
    overflow_logits.logits.strides[0] = u64::MAX;
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &overflow_logits) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut logits_rank_three = sample_base;
    logits_rank_three.logits = env.view(logits, KESTREL_DTYPE_F32, &[1, 1, 2]);
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &logits_rank_three) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut out_rank_two = sample_base;
    out_rank_two.out_tokens = env.view(out, KESTREL_DTYPE_UINT32, &[1, 1]);
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &out_rank_two) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut rows_mismatch = sample_base;
    rows_mismatch.num_rows = 2;
    assert_eq!(
        unsafe { sample(env.ctx, env.stream, &rows_mismatch) },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn multiple_contexts_streams_events_churn() {
    let mut env = TestEnv::new();
    let context_create = env.api.context_create.expect("context_create");
    let context_destroy = env.api.context_destroy.expect("context_destroy");
    let buffer_alloc = env.api.buffer_alloc.expect("buffer_alloc");
    let buffer_free = env.api.buffer_free.expect("buffer_free");
    let stream_create = env.api.stream_create.expect("stream_create");
    let stream_destroy = env.api.stream_destroy.expect("stream_destroy");
    let stream_sync = env.api.stream_sync.expect("stream_sync");
    let pinned_host_alloc = env.api.pinned_host_alloc.expect("pinned_host_alloc");
    let pinned_host_free = env.api.pinned_host_free.expect("pinned_host_free");
    let event_create = env.api.event_create.expect("event_create");
    let event_destroy = env.api.event_destroy.expect("event_destroy");
    let event_record = env.api.event_record.expect("event_record");
    let stream_wait_event = env.api.stream_wait_event.expect("stream_wait_event");
    let event_elapsed_ns = env.api.event_elapsed_ns.expect("event_elapsed_ns");
    let copy_h2d = env.api.copy_h2d.expect("copy_h2d");
    let copy_d2h = env.api.copy_d2h.expect("copy_d2h");

    for cycle in 0..4usize {
        let mut context = ptr::null_mut();
        assert_eq!(
            unsafe { context_create(env.plugin, 0, &mut context) },
            KESTREL_OK
        );
        let mut streams = [ptr::null_mut(); 2];
        for stream in &mut streams {
            assert_eq!(unsafe { stream_create(context, stream) }, KESTREL_OK);
            assert!(!stream.is_null());
        }
        let mut events = [ptr::null_mut(); 2];
        for event in &mut events {
            assert_eq!(unsafe { event_create(context, event) }, KESTREL_OK);
            assert!(!event.is_null());
        }
        let mut device = ptr::null_mut();
        assert_eq!(
            unsafe { buffer_alloc(context, 24, &mut device) },
            KESTREL_OK
        );
        let mut host_handles = [ptr::null_mut(); 2];
        let mut host_ptrs = [ptr::null_mut(); 2];
        for index in 0..2 {
            assert_eq!(
                unsafe {
                    pinned_host_alloc(context, 16, &mut host_handles[index], &mut host_ptrs[index])
                },
                KESTREL_OK
            );
            assert!(!host_handles[index].is_null());
            assert!(!host_ptrs[index].is_null());
        }
        let cycle_byte = u8::try_from(cycle).expect("cycle index");
        let pattern: [u8; 16] = core::array::from_fn(|index| {
            cycle_byte
                .wrapping_mul(11)
                .wrapping_add(u8::try_from(index).expect("pattern index"))
        });
        unsafe {
            ptr::copy_nonoverlapping(pattern.as_ptr(), host_ptrs[0].cast::<u8>(), pattern.len());
        }
        assert_eq!(
            unsafe { copy_h2d(streams[0], host_ptrs[0], device, 4, pattern.len() as u64) },
            KESTREL_OK
        );
        assert_eq!(
            unsafe { copy_d2h(streams[1], device, 4, host_ptrs[1], pattern.len() as u64) },
            KESTREL_OK
        );
        let read_back =
            unsafe { core::slice::from_raw_parts(host_ptrs[1].cast::<u8>(), pattern.len()) };
        assert_eq!(read_back, pattern, "cycle {cycle} offset copy");

        assert_eq!(unsafe { event_record(events[0], streams[0]) }, KESTREL_OK);
        assert_eq!(unsafe { stream_sync(streams[0]) }, KESTREL_OK);
        assert_eq!(unsafe { event_record(events[1], streams[0]) }, KESTREL_OK);
        assert_eq!(unsafe { stream_sync(streams[0]) }, KESTREL_OK);
        assert_eq!(
            unsafe { stream_wait_event(streams[1], events[1]) },
            KESTREL_OK
        );
        let mut elapsed_ns = 0u64;
        assert_eq!(
            unsafe { event_elapsed_ns(events[0], events[1], &mut elapsed_ns) },
            KESTREL_OK
        );

        for handle in host_handles.iter().rev() {
            assert_eq!(unsafe { pinned_host_free(*handle) }, KESTREL_OK);
        }
        assert_eq!(unsafe { buffer_free(device) }, KESTREL_OK);
        for event in events.iter().rev() {
            assert_eq!(unsafe { event_destroy(*event) }, KESTREL_OK);
        }
        for stream in streams.iter().rev() {
            assert_eq!(unsafe { stream_destroy(*stream) }, KESTREL_OK);
        }
        assert_eq!(unsafe { context_destroy(context) }, KESTREL_OK);
    }

    let payload = b"post-churn";
    let buffer = env.upload_bytes(payload);
    assert_eq!(env.read_bytes(buffer, payload.len()), payload);
}
