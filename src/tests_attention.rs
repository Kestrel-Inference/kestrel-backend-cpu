use kestrel_backend_abi::*;

use crate::test_util::TestEnv;

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&left, &right)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (left - right).abs() <= tolerance,
            "index {index}: actual {left} expected {right}"
        );
    }
}

fn make_cache(blocks: usize, block_size: usize, nkv: usize, hd: usize, offset: f32) -> Vec<f32> {
    (0..blocks * block_size * nkv * hd)
        .map(|index| offset + index as f32 * 0.125)
        .collect()
}

struct RefAttention<'a> {
    q: &'a [f32],
    k_cache: &'a [f32],
    v_cache: &'a [f32],
    block_table: &'a [i32],
    max_blocks: usize,
    nq: usize,
    nkv: usize,
    hd: usize,
    block_size: usize,
    scale: f64,
    causal: bool,
    sliding_window: i32,
}

impl RefAttention<'_> {
    fn expected(
        &self,
        num_tokens: usize,
        seq_lens: &[u32],
        query_lens: Option<&[u32]>,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; num_tokens * self.nq * self.hd];
        let group = self.nq / self.nkv;
        let mut token_cursor = 0usize;
        for (seq, &seq_len_u32) in seq_lens.iter().enumerate() {
            let seq_len = seq_len_u32 as u64;
            let (start, count) = match query_lens {
                Some(lens) => {
                    let count = lens[seq] as u64;
                    (seq_len - count, count)
                }
                None => (seq_len - 1, 1),
            };
            for offset in 0..count {
                let token = token_cursor;
                token_cursor += 1;
                let abs_pos = start + offset;
                for head in 0..self.nq {
                    let kvh = head / group;
                    let lower = if self.sliding_window > 0 {
                        abs_pos.saturating_sub(self.sliding_window as u64 - 1)
                    } else {
                        0
                    };
                    let upper = if self.causal { abs_pos } else { seq_len - 1 };
                    let mut positions = Vec::new();
                    let mut scores = Vec::new();
                    for position in lower..=upper {
                        let block_index = (position / self.block_size as u64) as usize;
                        let block_offset = (position % self.block_size as u64) as usize;
                        let block = self.block_table[seq * self.max_blocks + block_index] as usize;
                        let base =
                            ((block * self.block_size + block_offset) * self.nkv + kvh) * self.hd;
                        let q_base = (token * self.nq + head) * self.hd;
                        let mut dot = 0.0f64;
                        for dim in 0..self.hd {
                            dot += self.q[q_base + dim] as f64 * self.k_cache[base + dim] as f64;
                        }
                        positions.push(position);
                        scores.push(dot * self.scale);
                    }
                    let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<f64> = scores
                        .iter()
                        .map(|score| (score - max_score).exp())
                        .collect();
                    let sum: f64 = weights.iter().sum();
                    for dim in 0..self.hd {
                        let mut accumulator = 0.0f64;
                        for (index, &position) in positions.iter().enumerate() {
                            let block_index = (position / self.block_size as u64) as usize;
                            let block_offset = (position % self.block_size as u64) as usize;
                            let block =
                                self.block_table[seq * self.max_blocks + block_index] as usize;
                            let base = ((block * self.block_size + block_offset) * self.nkv + kvh)
                                * self.hd;
                            accumulator += (weights[index] / sum) * self.v_cache[base + dim] as f64;
                        }
                        let out_base = (token * self.nq + head) * self.hd;
                        out[out_base + dim] = accumulator as f32;
                    }
                }
            }
        }
        out
    }
}

#[test]
fn kv_cache_write_maps_slots_and_skips_negative() {
    let mut env = TestEnv::new();
    let num_blocks = 3usize;
    let block_size = 2usize;
    let nkv = 2usize;
    let hd = 2usize;
    let cache_elems = num_blocks * block_size * nkv * hd;
    let k_cache = env.upload_f32(&vec![0.0; cache_elems], KESTREL_DTYPE_F32);
    let v_cache = env.upload_f32(&vec![0.0; cache_elems], KESTREL_DTYPE_F32);
    let num_tokens = 4usize;
    let mut k_values = Vec::new();
    let mut v_values = Vec::new();
    for token in 0..num_tokens {
        for head in 0..nkv {
            for dim in 0..hd {
                let base = (token * 100 + head * 10 + dim + 1) as f32;
                k_values.push(base);
                v_values.push(-base);
            }
        }
    }
    let k = env.upload_f32(&k_values, KESTREL_DTYPE_F32);
    let v = env.upload_f32(&v_values, KESTREL_DTYPE_F32);
    let slots = env.upload_i32(&[5, -1, 0, 2]);

    let mut args = KestrelKvWriteArgs::new();
    args.k_cache = env.view(k_cache, KESTREL_DTYPE_F32, &[3, 2, 2, 2]);
    args.v_cache = env.view(v_cache, KESTREL_DTYPE_F32, &[3, 2, 2, 2]);
    args.k = env.view(k, KESTREL_DTYPE_F32, &[4, 2, 2]);
    args.v = env.view(v, KESTREL_DTYPE_F32, &[4, 2, 2]);
    args.slot_mapping = env.view(slots, KESTREL_DTYPE_INT32, &[4]);
    let write = env.api.kv_cache_write.expect("kv_cache_write");
    assert_eq!(unsafe { write(env.ctx, env.stream, &args) }, KESTREL_OK);

    let mut expected_k_cache = vec![0.0f32; cache_elems];
    let mut expected_v_cache = vec![0.0f32; cache_elems];
    let mapping = [(5usize, 0usize), (0, 2), (2, 3)];
    for &(slot, token) in &mapping {
        let cache_base = slot * nkv * hd;
        let token_base = token * nkv * hd;
        expected_k_cache[cache_base..cache_base + nkv * hd]
            .copy_from_slice(&k_values[token_base..token_base + nkv * hd]);
        expected_v_cache[cache_base..cache_base + nkv * hd]
            .copy_from_slice(&v_values[token_base..token_base + nkv * hd]);
    }
    assert_eq!(
        env.read_f32(k_cache, cache_elems, KESTREL_DTYPE_F32),
        expected_k_cache
    );
    assert_eq!(
        env.read_f32(v_cache, cache_elems, KESTREL_DTYPE_F32),
        expected_v_cache
    );

    let bad_cache_k = env.alloc_buffer((cache_elems * 4) as u64);
    let bad_cache_v = env.alloc_buffer((cache_elems * 4) as u64);
    let bad_slots = env.upload_i32(&[6]);
    let bad_k = env.upload_f32(&k_values[..4], KESTREL_DTYPE_F32);
    let bad_v = env.upload_f32(&v_values[..4], KESTREL_DTYPE_F32);
    let mut bad_args = KestrelKvWriteArgs::new();
    bad_args.k_cache = env.view(bad_cache_k, KESTREL_DTYPE_F32, &[3, 2, 2, 2]);
    bad_args.v_cache = env.view(bad_cache_v, KESTREL_DTYPE_F32, &[3, 2, 2, 2]);
    bad_args.k = env.view(bad_k, KESTREL_DTYPE_F32, &[1, 2, 2]);
    bad_args.v = env.view(bad_v, KESTREL_DTYPE_F32, &[1, 2, 2]);
    bad_args.slot_mapping = env.view(bad_slots, KESTREL_DTYPE_INT32, &[1]);
    assert_eq!(
        unsafe { write(env.ctx, env.stream, &bad_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        env.read_f32(bad_cache_k, cache_elems, KESTREL_DTYPE_F32),
        vec![0.0; cache_elems]
    );

    let empty = env.alloc_buffer(0);
    let mut empty_args = args;
    empty_args.k = env.view(empty, KESTREL_DTYPE_F32, &[0, 2, 2]);
    empty_args.v = env.view(empty, KESTREL_DTYPE_F32, &[0, 2, 2]);
    empty_args.slot_mapping = env.view(empty, KESTREL_DTYPE_INT32, &[0]);
    assert_eq!(
        unsafe { write(env.ctx, env.stream, &empty_args) },
        KESTREL_OK
    );

    let mut zero_block = args;
    zero_block.k_cache = env.view(k_cache, KESTREL_DTYPE_F32, &[0, 2, 2, 2]);
    assert_eq!(
        unsafe { write(env.ctx, env.stream, &zero_block) },
        KESTREL_ERR_INVALID_ARG
    );
    let zero_block_cache = env.alloc_buffer(0);
    let mut existing_cache = args;
    existing_cache.k_cache = env.view(zero_block_cache, KESTREL_DTYPE_F32, &[3, 0, 2, 2]);
    assert_eq!(
        unsafe { write(env.ctx, env.stream, &existing_cache) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad_dtype = args;
    bad_dtype.v = env.view(v, KESTREL_DTYPE_F16, &[4, 2, 2]);
    assert_eq!(
        unsafe { write(env.ctx, env.stream, &bad_dtype) },
        KESTREL_ERR_INVALID_ARG
    );
    let slots_u32 = env.upload_u32(&[0, 0, 0, 0]);
    let mut bad_slot_dtype = args;
    bad_slot_dtype.slot_mapping = env.view(slots_u32, KESTREL_DTYPE_UINT32, &[4]);
    assert_eq!(
        unsafe { write(env.ctx, env.stream, &bad_slot_dtype) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad_flags = args;
    bad_flags.flags = 1;
    assert_eq!(
        unsafe { write(env.ctx, env.stream, &bad_flags) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut missing = args;
    missing.k = empty_tensor_view();
    assert_eq!(
        unsafe { write(env.ctx, env.stream, &missing) },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn paged_attention_prefill_causal_gqa_and_non_causal_match_reference() {
    let mut env = TestEnv::new();
    let num_tokens = 3usize;
    let nq = 4usize;
    let nkv = 2usize;
    let hd = 2usize;
    let block_size = 2usize;
    let num_blocks = 4usize;
    let max_blocks = 2usize;
    let k_cache_values = make_cache(num_blocks, block_size, nkv, hd, 0.5);
    let v_cache_values = make_cache(num_blocks, block_size, nkv, hd, -0.25);
    let q_values: Vec<f32> = (0..num_tokens * nq * hd)
        .map(|index| ((index + 1) as f32) * 0.0625)
        .collect();
    let seq_lens_values = [3u32, 2];
    let query_lens_values = [1u32, 2];
    let block_table_values = [2i32, 0, 3, 1];

    let q = env.upload_f32(&q_values, KESTREL_DTYPE_F32);
    let k_cache = env.upload_f32(&k_cache_values, KESTREL_DTYPE_F32);
    let v_cache = env.upload_f32(&v_cache_values, KESTREL_DTYPE_F32);
    let block_table = env.upload_i32(&block_table_values);
    let seq_lens = env.upload_u32(&seq_lens_values);
    let query_lens = env.upload_u32(&query_lens_values);
    let out = env.alloc_buffer((num_tokens * nq * hd * 4) as u64);

    let mut args = KestrelAttentionArgs::new();
    args.q = env.view(q, KESTREL_DTYPE_F32, &[3, 4, 2]);
    args.k_cache = env.view(k_cache, KESTREL_DTYPE_F32, &[4, 2, 2, 2]);
    args.v_cache = env.view(v_cache, KESTREL_DTYPE_F32, &[4, 2, 2, 2]);
    args.out = env.view(out, KESTREL_DTYPE_F32, &[3, 4, 2]);
    args.block_table = env.view(block_table, KESTREL_DTYPE_INT32, &[2, 2]);
    args.seq_lens = env.view(seq_lens, KESTREL_DTYPE_UINT32, &[2]);
    args.query_lens = env.view(query_lens, KESTREL_DTYPE_UINT32, &[2]);
    args.softmax_scale = 0.5;
    args.sliding_window = 0;
    args.num_q_heads = 4;
    args.num_kv_heads = 2;
    args.head_dim = 2;
    args.block_size = 2;
    args.flags = KESTREL_ATTENTION_FLAG_CAUSAL;

    let prefill = env
        .api
        .paged_attention_prefill
        .expect("paged_attention_prefill");
    assert_eq!(unsafe { prefill(env.ctx, env.stream, &args) }, KESTREL_OK);
    let reference = RefAttention {
        q: &q_values,
        k_cache: &k_cache_values,
        v_cache: &v_cache_values,
        block_table: &block_table_values,
        max_blocks,
        nq,
        nkv,
        hd,
        block_size,
        scale: args.softmax_scale as f64,
        causal: true,
        sliding_window: 0,
    }
    .expected(num_tokens, &seq_lens_values, Some(&query_lens_values));
    assert_close(
        &env.read_f32(out, num_tokens * nq * hd, KESTREL_DTYPE_F32),
        &reference,
        1e-4,
    );

    let out_non_causal = env.alloc_buffer((num_tokens * nq * hd * 4) as u64);
    let mut non_causal_args = args;
    non_causal_args.out = env.view(out_non_causal, KESTREL_DTYPE_F32, &[3, 4, 2]);
    non_causal_args.flags = 0;
    assert_eq!(
        unsafe { prefill(env.ctx, env.stream, &non_causal_args) },
        KESTREL_OK
    );
    let reference_non_causal = RefAttention {
        causal: false,
        ..RefAttention {
            q: &q_values,
            k_cache: &k_cache_values,
            v_cache: &v_cache_values,
            block_table: &block_table_values,
            max_blocks,
            nq,
            nkv,
            hd,
            block_size,
            scale: args.softmax_scale as f64,
            causal: true,
            sliding_window: 0,
        }
    }
    .expected(num_tokens, &seq_lens_values, Some(&query_lens_values));
    assert_close(
        &env.read_f32(out_non_causal, num_tokens * nq * hd, KESTREL_DTYPE_F32),
        &reference_non_causal,
        1e-4,
    );
}

#[test]
fn paged_attention_decode_sliding_window_matches_reference() {
    let mut env = TestEnv::new();
    let num_seqs = 2usize;
    let nq = 2usize;
    let nkv = 1usize;
    let hd = 2usize;
    let block_size = 2usize;
    let num_blocks = 3usize;
    let max_blocks = 2usize;
    let k_cache_values = make_cache(num_blocks, block_size, nkv, hd, 0.25);
    let v_cache_values = make_cache(num_blocks, block_size, nkv, hd, -0.5);
    let q_values: Vec<f32> = (0..num_seqs * nq * hd)
        .map(|index| ((index + 2) as f32) * 0.125)
        .collect();
    let seq_lens_values = [4u32, 3];
    let block_table_values = [0i32, 2, 1, 0];

    let q = env.upload_f32(&q_values, KESTREL_DTYPE_F32);
    let k_cache = env.upload_f32(&k_cache_values, KESTREL_DTYPE_F32);
    let v_cache = env.upload_f32(&v_cache_values, KESTREL_DTYPE_F32);
    let block_table = env.upload_i32(&block_table_values);
    let seq_lens = env.upload_u32(&seq_lens_values);
    let out = env.alloc_buffer((num_seqs * nq * hd * 4) as u64);

    let mut args = KestrelAttentionArgs::new();
    args.q = env.view(q, KESTREL_DTYPE_F32, &[2, 2, 2]);
    args.k_cache = env.view(k_cache, KESTREL_DTYPE_F32, &[3, 2, 1, 2]);
    args.v_cache = env.view(v_cache, KESTREL_DTYPE_F32, &[3, 2, 1, 2]);
    args.out = env.view(out, KESTREL_DTYPE_F32, &[2, 2, 2]);
    args.block_table = env.view(block_table, KESTREL_DTYPE_INT32, &[2, 2]);
    args.seq_lens = env.view(seq_lens, KESTREL_DTYPE_UINT32, &[2]);
    args.query_lens = empty_tensor_view();
    args.softmax_scale = 0.75;
    args.sliding_window = 2;
    args.num_q_heads = 2;
    args.num_kv_heads = 1;
    args.head_dim = 2;
    args.block_size = 2;
    args.flags = KESTREL_ATTENTION_FLAG_CAUSAL;

    let decode = env
        .api
        .paged_attention_decode
        .expect("paged_attention_decode");
    assert_eq!(unsafe { decode(env.ctx, env.stream, &args) }, KESTREL_OK);
    let reference = RefAttention {
        q: &q_values,
        k_cache: &k_cache_values,
        v_cache: &v_cache_values,
        block_table: &block_table_values,
        max_blocks,
        nq,
        nkv,
        hd,
        block_size,
        scale: args.softmax_scale as f64,
        causal: true,
        sliding_window: args.sliding_window,
    }
    .expected(num_seqs, &seq_lens_values, None);
    assert_close(
        &env.read_f32(out, num_seqs * nq * hd, KESTREL_DTYPE_F32),
        &reference,
        1e-4,
    );

    let mut window_one = args;
    window_one.sliding_window = 1;
    let out_one = env.alloc_buffer((num_seqs * nq * hd * 4) as u64);
    window_one.out = env.view(out_one, KESTREL_DTYPE_F32, &[2, 2, 2]);
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &window_one) },
        KESTREL_OK
    );
    let reference_one = RefAttention {
        q: &q_values,
        k_cache: &k_cache_values,
        v_cache: &v_cache_values,
        block_table: &block_table_values,
        max_blocks,
        nq,
        nkv,
        hd,
        block_size,
        scale: args.softmax_scale as f64,
        causal: true,
        sliding_window: 1,
    }
    .expected(num_seqs, &seq_lens_values, None);
    assert_close(
        &env.read_f32(out_one, num_seqs * nq * hd, KESTREL_DTYPE_F32),
        &reference_one,
        1e-4,
    );
}

fn minimal_decode_args(env: &mut TestEnv) -> KestrelAttentionArgs {
    let q_values = [0.5f32, 1.0, -0.5, 0.25];
    let cache_values = [1.0f32, 2.0, 3.0, 4.0];
    let q = env.upload_f32(&q_values, KESTREL_DTYPE_F32);
    let k_cache = env.upload_f32(&cache_values, KESTREL_DTYPE_F32);
    let v_cache = env.upload_f32(&cache_values, KESTREL_DTYPE_F32);
    let block_table = env.upload_i32(&[0]);
    let seq_lens = env.upload_u32(&[2]);
    let out = env.alloc_buffer(16);
    let mut args = KestrelAttentionArgs::new();
    args.q = env.view(q, KESTREL_DTYPE_F32, &[1, 1, 2]);
    args.k_cache = env.view(k_cache, KESTREL_DTYPE_F32, &[1, 2, 1, 2]);
    args.v_cache = env.view(v_cache, KESTREL_DTYPE_F32, &[1, 2, 1, 2]);
    args.out = env.view(out, KESTREL_DTYPE_F32, &[1, 1, 2]);
    args.block_table = env.view(block_table, KESTREL_DTYPE_INT32, &[1, 1]);
    args.seq_lens = env.view(seq_lens, KESTREL_DTYPE_UINT32, &[1]);
    args.query_lens = empty_tensor_view();
    args.softmax_scale = 1.0;
    args.sliding_window = 0;
    args.num_q_heads = 1;
    args.num_kv_heads = 1;
    args.head_dim = 2;
    args.block_size = 2;
    args.flags = KESTREL_ATTENTION_FLAG_CAUSAL;
    args
}

#[test]
fn attention_rejects_invalid_arguments_and_overlap() {
    let mut env = TestEnv::new();
    let decode = env
        .api
        .paged_attention_decode
        .expect("paged_attention_decode");
    let prefill = env
        .api
        .paged_attention_prefill
        .expect("paged_attention_prefill");
    let args = minimal_decode_args(&mut env);
    assert_eq!(unsafe { decode(env.ctx, env.stream, &args) }, KESTREL_OK);

    let mut overlap = args;
    overlap.out = overlap.q;
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &overlap) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad_flags = args;
    bad_flags.flags = 1 << 2;
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &bad_flags) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut bad_scale = args;
    bad_scale.softmax_scale = f32::NAN;
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &bad_scale) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad_heads = args;
    bad_heads.num_q_heads = 2;
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &bad_heads) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad_divisibility = args;
    bad_divisibility.num_q_heads = 1;
    bad_divisibility.num_kv_heads = 2;
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &bad_divisibility) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut zero_kv = args;
    zero_kv.num_kv_heads = 0;
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &zero_kv) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad_dim = args;
    bad_dim.head_dim = 4;
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &bad_dim) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad_block = args;
    bad_block.block_size = 1;
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &bad_block) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut missing_seq_lens = args;
    missing_seq_lens.seq_lens = empty_tensor_view();
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &missing_seq_lens) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut missing_block_table = args;
    missing_block_table.block_table = empty_tensor_view();
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &missing_block_table) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut missing_q = args;
    missing_q.q = empty_tensor_view();
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &missing_q) },
        KESTREL_ERR_INVALID_ARG
    );

    let seq_zero = env.upload_u32(&[0]);
    let mut zero_len = args;
    zero_len.seq_lens = env.view(seq_zero, KESTREL_DTYPE_UINT32, &[1]);
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &zero_len) },
        KESTREL_ERR_INVALID_ARG
    );
    let seq_large = env.upload_u32(&[3]);
    let mut too_long = args;
    too_long.seq_lens = env.view(seq_large, KESTREL_DTYPE_UINT32, &[1]);
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &too_long) },
        KESTREL_ERR_INVALID_ARG
    );
    let block_negative = env.upload_i32(&[-1]);
    let mut bad_table = args;
    bad_table.block_table = env.view(block_negative, KESTREL_DTYPE_INT32, &[1, 1]);
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &bad_table) },
        KESTREL_ERR_INVALID_ARG
    );
    let block_out_of_range = env.upload_i32(&[1]);
    let mut bad_table_range = args;
    bad_table_range.block_table = env.view(block_out_of_range, KESTREL_DTYPE_INT32, &[1, 1]);
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &bad_table_range) },
        KESTREL_ERR_INVALID_ARG
    );

    let q_two = env.upload_f32(&[0.5; 8], KESTREL_DTYPE_F32);
    let out_two = env.alloc_buffer(32);
    let mut mismatched_tokens = args;
    mismatched_tokens.q = env.view(q_two, KESTREL_DTYPE_F32, &[2, 1, 2]);
    mismatched_tokens.out = env.view(out_two, KESTREL_DTYPE_F32, &[2, 1, 2]);
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &mismatched_tokens) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut bad_cache_dtype = args;
    bad_cache_dtype.k_cache = env.view(args.k_cache.buffer, KESTREL_DTYPE_F16, &[1, 2, 1, 2]);
    assert_eq!(
        unsafe { decode(env.ctx, env.stream, &bad_cache_dtype) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut prefill_missing_query_lens = args;
    prefill_missing_query_lens.query_lens = empty_tensor_view();
    assert_eq!(
        unsafe { prefill(env.ctx, env.stream, &prefill_missing_query_lens) },
        KESTREL_ERR_INVALID_ARG
    );
    let query_two = env.upload_u32(&[2]);
    let mut prefill_bad_sum = args;
    prefill_bad_sum.query_lens = env.view(query_two, KESTREL_DTYPE_UINT32, &[1]);
    assert_eq!(
        unsafe { prefill(env.ctx, env.stream, &prefill_bad_sum) },
        KESTREL_ERR_INVALID_ARG
    );
    let query_one = env.upload_u32(&[1]);
    let mut prefill_seq_too_small = args;
    prefill_seq_too_small.query_lens = env.view(query_one, KESTREL_DTYPE_UINT32, &[1]);
    prefill_seq_too_small.seq_lens = env.view(seq_zero, KESTREL_DTYPE_UINT32, &[1]);
    assert_eq!(
        unsafe { prefill(env.ctx, env.stream, &prefill_seq_too_small) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut prefill_valid = args;
    prefill_valid.query_lens = env.view(query_one, KESTREL_DTYPE_UINT32, &[1]);
    assert_eq!(
        unsafe { prefill(env.ctx, env.stream, &prefill_valid) },
        KESTREL_OK
    );
}
