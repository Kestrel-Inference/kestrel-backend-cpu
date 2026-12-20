// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::*;
use kestrel_model_glimmer_ext::*;

use crate::dtype::f16_bits_to_f32;
use crate::test_util::TestEnv;

fn row_bytes(head_dim: usize, quant_kind: u32) -> usize {
    let groups = head_dim / 32;
    let data = if quant_kind == KESTREL_GLIMMER_KV_QUANT_W4 {
        head_dim / 2
    } else {
        head_dim
    };
    groups * 2 + data
}

fn dequantize_row(row: &[u8], head_dim: usize, quant_kind: u32) -> Vec<f32> {
    let groups = head_dim / 32;
    let data_start = groups * 2;
    let mut out = vec![0.0f32; head_dim];
    for group in 0..groups {
        let scale = f16_bits_to_f32(u16::from_le_bytes([row[group * 2], row[group * 2 + 1]]));
        match quant_kind {
            KESTREL_GLIMMER_KV_QUANT_INT8 => {
                for i in 0..32 {
                    out[group * 32 + i] = (row[data_start + group * 32 + i] as i8) as f32 * scale;
                }
            }
            KESTREL_GLIMMER_KV_QUANT_FP8 => {
                for i in 0..32 {
                    out[group * 32 + i] =
                        crate::ops_mistral5::math::e4m3_decode(row[data_start + group * 32 + i])
                            * scale;
                }
            }
            KESTREL_GLIMMER_KV_QUANT_W4 => {
                for pair in 0..16 {
                    let byte = row[data_start + group * 16 + pair];
                    let low = ((byte & 0x0F) as i32 ^ 8) - 8;
                    let high = (((byte >> 4) & 0x0F) as i32 ^ 8) - 8;
                    out[group * 32 + pair * 2] = low as f32 * scale;
                    out[group * 32 + pair * 2 + 1] = high as f32 * scale;
                }
            }
            _ => unreachable!(),
        }
    }
    out
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (index, (&left, &right)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (left - right).abs() <= tolerance,
            "{label} index {index}: actual {left} expected {right}"
        );
    }
}

fn pattern(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 37 + seed * 19) % 41) as f32 / 8.0 - 2.5)
        .collect()
}
#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn naive_attention_quant(
    q: &[f32],
    k_cache: &[u8],
    v_cache: &[u8],
    quant_kind: u32,
    block_table: &[i32],
    seq_lens: &[u32],
    query_lens: Option<&[u32]>,
    num_tokens: usize,
    num_seqs: usize,
    max_blocks: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    scale: f32,
    sliding_window: i32,
) -> Vec<f32> {
    let rbytes = row_bytes(head_dim, quant_kind);
    let group = num_q_heads / num_kv_heads;
    let mut out = vec![0.0f32; num_tokens * num_q_heads * head_dim];
    let row_at = |cache: &[u8], seq_row: usize, kvh: usize, position: usize| -> Vec<f32> {
        let bp = position / block_size;
        let off = position % block_size;
        let block_id = block_table[seq_row + bp] as usize;
        let start = ((block_id * block_size + off) * num_kv_heads + kvh) * rbytes;
        dequantize_row(&cache[start..start + rbytes], head_dim, quant_kind)
    };
    let mut process = |token: usize, seq_row: usize, abs_pos: usize| {
        let lower = if sliding_window > 0 {
            (abs_pos + 1).saturating_sub(sliding_window as usize)
        } else {
            0
        };
        let upper = abs_pos + 1;
        for head in 0..num_q_heads {
            let kvh = head / group;
            let q_base = (token * num_q_heads + head) * head_dim;
            let out_base = q_base;
            let mut scores = Vec::new();
            for position in lower..upper {
                let k = row_at(k_cache, seq_row, kvh, position);
                let mut dot = 0.0f64;
                for dim in 0..head_dim {
                    dot += f64::from(q[q_base + dim]) * f64::from(k[dim]);
                }
                scores.push(dot * f64::from(scale));
            }
            let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0f64;
            for score in &mut scores {
                let w = (*score - max_score).exp();
                *score = w;
                sum += w;
            }
            let mut acc = vec![0.0f64; head_dim];
            for (offset, &raw) in scores.iter().enumerate() {
                let w = raw / sum;
                let v = row_at(v_cache, seq_row, kvh, lower + offset);
                for dim in 0..head_dim {
                    acc[dim] += w * f64::from(v[dim]);
                }
            }
            for dim in 0..head_dim {
                out[out_base + dim] = acc[dim] as f32;
            }
        }
    };
    if let Some(query_lens) = query_lens {
        let mut cursor = 0usize;
        for seq in 0..num_seqs {
            let qlen = query_lens[seq] as usize;
            let seq_len = seq_lens[seq] as usize;
            let seq_row = seq * max_blocks;
            for offset in 0..qlen {
                process(cursor, seq_row, seq_len - qlen + offset);
                cursor += 1;
            }
        }
    } else {
        for (seq, &seq_len_raw) in seq_lens.iter().enumerate().take(num_seqs) {
            let seq_len = seq_len_raw as usize;
            process(seq, seq * max_blocks, seq_len - 1);
        }
    }
    out
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn run_attention_case(
    env: &mut TestEnv,
    quant_kind: u32,
    q_values: &[f32],
    k_values: &[f32],
    v_values: &[f32],
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    blocks: usize,
    block_size: usize,
    slots: &[i32],
    tokens_written: usize,
    block_table: &[i32],
    max_blocks: usize,
    seq_lens: &[u32],
    query_lens: Option<&[u32]>,
    scale: f32,
    sliding_window: i32,
) -> Vec<f32> {
    let ops = env.glimmer_ops();
    let kv_write = ops.kv_write_quant.expect("kv_write_quant");
    let attention = ops.paged_attention_quant.expect("paged_attention_quant");
    let (ctx, stream) = (env.ctx, env.stream);
    let cache_bytes = blocks * block_size * num_kv_heads * row_bytes(head_dim, quant_kind);
    let k_cache = env.alloc_buffer(cache_bytes as u64);
    let v_cache = env.alloc_buffer(cache_bytes as u64);
    let k = env.upload_f32(k_values, KESTREL_DTYPE_F32);
    let v = env.upload_f32(v_values, KESTREL_DTYPE_F32);
    let slots_buf = env.upload_i32(slots);
    let mut write_args = KestrelGlimmerKvWriteQuantArgs::new();
    write_args.k = env.view(
        k,
        KESTREL_DTYPE_F32,
        &[tokens_written as u64, num_kv_heads as u64, head_dim as u64],
    );
    write_args.v = env.view(
        v,
        KESTREL_DTYPE_F32,
        &[tokens_written as u64, num_kv_heads as u64, head_dim as u64],
    );
    write_args.k_cache = env.view(k_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]);
    write_args.v_cache = env.view(v_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]);
    write_args.slot_mapping = env.view(slots_buf, KESTREL_DTYPE_INT32, &[tokens_written as u64]);
    write_args.num_tokens = tokens_written as u32;
    write_args.num_blocks = blocks as u32;
    write_args.block_size = block_size as u32;
    write_args.num_kv_heads = num_kv_heads as u32;
    write_args.head_dim = head_dim as u32;
    write_args.quant_kind = quant_kind;
    assert_eq!(unsafe { kv_write(ctx, stream, &write_args) }, KESTREL_OK);
    let cache_k_bytes = env.read_bytes(k_cache, cache_bytes);
    let cache_v_bytes = env.read_bytes(v_cache, cache_bytes);
    let num_tokens = query_lens.map_or(seq_lens.len(), |lens| {
        lens.iter().map(|&v| v as usize).sum()
    });
    let q = env.upload_f32(q_values, KESTREL_DTYPE_F32);
    let out = env.alloc_buffer((q_values.len() * 4) as u64);
    let table_buf = env.upload_i32(block_table);
    let seq_buf = env.upload_u32(seq_lens);
    let query_buf = query_lens.map(|lens| env.upload_u32(lens));
    let mut args = KestrelGlimmerPagedAttentionQuantArgs::new();
    args.flags = KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL;
    args.q = env.view(
        q,
        KESTREL_DTYPE_F32,
        &[num_tokens as u64, num_q_heads as u64, head_dim as u64],
    );
    args.k_cache = env.view(k_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]);
    args.v_cache = env.view(v_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]);
    args.out = env.view(
        out,
        KESTREL_DTYPE_F32,
        &[num_tokens as u64, num_q_heads as u64, head_dim as u64],
    );
    args.block_table = env.view(
        table_buf,
        KESTREL_DTYPE_INT32,
        &[seq_lens.len() as u64, max_blocks as u64],
    );
    args.seq_lens = env.view(seq_buf, KESTREL_DTYPE_UINT32, &[seq_lens.len() as u64]);
    if let Some(query_buf) = query_buf {
        args.query_lens = env.view(query_buf, KESTREL_DTYPE_UINT32, &[seq_lens.len() as u64]);
    }
    args.softmax_scale = scale;
    args.sliding_window = sliding_window;
    args.num_q_heads = num_q_heads as u32;
    args.num_kv_heads = num_kv_heads as u32;
    args.head_dim = head_dim as u32;
    args.block_size = block_size as u32;
    args.num_blocks = blocks as u32;
    args.quant_kind = quant_kind;
    assert_eq!(unsafe { attention(ctx, stream, &args) }, KESTREL_OK);
    let actual = env.read_f32(out, q_values.len(), KESTREL_DTYPE_F32);
    let expected = naive_attention_quant(
        q_values,
        &cache_k_bytes,
        &cache_v_bytes,
        quant_kind,
        block_table,
        seq_lens,
        query_lens,
        num_tokens,
        seq_lens.len(),
        max_blocks,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_size,
        scale,
        sliding_window,
    );
    assert_close(&actual, &expected, 1e-5, "paged_attention_quant");
    actual
}

#[test]
fn paged_attention_quant_matches_naive_for_decode_prefill_gqa_and_ring() {
    let head_dim = 32usize;
    let num_q_heads = 4usize;
    let num_kv_heads = 2usize;
    let tokens = 3usize;
    let k_values = pattern(tokens * num_kv_heads * head_dim, 5);
    let v_values = pattern(tokens * num_kv_heads * head_dim, 6);
    for quant_kind in [
        KESTREL_GLIMMER_KV_QUANT_INT8,
        KESTREL_GLIMMER_KV_QUANT_FP8,
        KESTREL_GLIMMER_KV_QUANT_W4,
    ] {
        let mut env = TestEnv::new();
        // Decode: single sequence len 3, block_table [1, 0], sliding_window 2.
        let slots = [0i32, 2, 3];
        let q_decode = pattern(num_q_heads * head_dim, 7);
        run_attention_case(
            &mut env,
            quant_kind,
            &q_decode,
            &k_values,
            &v_values,
            num_q_heads,
            num_kv_heads,
            head_dim,
            2,
            2,
            &slots,
            tokens,
            &[1, 0],
            2,
            &[3],
            None,
            0.25,
            2,
        );
        // Decode: two sequences, different lengths and table rows.
        let mut env = TestEnv::new();
        let k_multi = pattern(4 * num_kv_heads * head_dim, 8);
        let v_multi = pattern(4 * num_kv_heads * head_dim, 9);
        let slots_multi = [0i32, 1, 2, 3];
        let q_multi = pattern(2 * num_q_heads * head_dim, 10);
        run_attention_case(
            &mut env,
            quant_kind,
            &q_multi,
            &k_multi,
            &v_multi,
            num_q_heads,
            num_kv_heads,
            head_dim,
            2,
            2,
            &slots_multi,
            4,
            &[1, 0, 0, 1],
            2,
            &[3, 2],
            None,
            0.5,
            0,
        );
        // Prefill: packed two sequences with query_lens, full GQA attention.
        let k_prefill = pattern(5 * num_kv_heads * head_dim, 11);
        let v_prefill = pattern(5 * num_kv_heads * head_dim, 12);
        let slots_prefill = [0i32, 1, 2, 4, 5];
        let q_prefill = pattern(5 * num_q_heads * head_dim, 13);
        run_attention_case(
            &mut env,
            quant_kind,
            &q_prefill,
            &k_prefill,
            &v_prefill,
            num_q_heads,
            num_kv_heads,
            head_dim,
            3,
            2,
            &slots_prefill,
            5,
            &[0, 1, 0, 2, 0, 0],
            3,
            &[3, 2],
            Some(&[3, 2]),
            0.35355338,
            1,
        );
        // Ring-virtualized: seq_len=5 over a 2-block ring with sliding_window 2;
        // only positions 3 and 4 are read through block_table [1, 1, 0].
        let k_ring = pattern(2 * num_kv_heads * head_dim, 14);
        let v_ring = pattern(2 * num_kv_heads * head_dim, 15);
        let slots_ring = [3i32, 0];
        let q_ring = pattern(num_q_heads * head_dim, 16);
        run_attention_case(
            &mut env,
            quant_kind,
            &q_ring,
            &k_ring,
            &v_ring,
            num_q_heads,
            num_kv_heads,
            head_dim,
            2,
            2,
            &slots_ring,
            2,
            &[1, 1, 0],
            3,
            &[5],
            None,
            0.25,
            2,
        );
    }
}

#[test]
fn paged_attention_quant_and_kv_write_validation_fail_closed() {
    let mut env = TestEnv::new();
    let ops = env.glimmer_ops();
    let attention = ops.paged_attention_quant.expect("paged_attention_quant");
    let (ctx, stream) = (env.ctx, env.stream);
    let (heads, head_dim, blocks, block_size) = (1usize, 32usize, 2usize, 2usize);
    let cache_bytes =
        blocks * block_size * heads * row_bytes(head_dim, KESTREL_GLIMMER_KV_QUANT_INT8);
    let k_cache = env.alloc_buffer(cache_bytes as u64);
    let v_cache = env.alloc_buffer(cache_bytes as u64);
    let q = env.upload_f32(&pattern(2 * heads * head_dim, 17), KESTREL_DTYPE_F32);
    let out = env.alloc_buffer((2 * heads * head_dim * 4) as u64);
    let table = env.upload_i32(&[0, 1]);
    let seq_lens = env.upload_u32(&[2]);
    let mut args = KestrelGlimmerPagedAttentionQuantArgs::new();
    args.flags = KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL;
    args.q = env.view(q, KESTREL_DTYPE_F32, &[1, 1, 32]);
    args.k_cache = env.view(k_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]);
    args.v_cache = env.view(v_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]);
    args.out = env.view(out, KESTREL_DTYPE_F32, &[1, 1, 32]);
    args.block_table = env.view(table, KESTREL_DTYPE_INT32, &[1, 2]);
    args.seq_lens = env.view(seq_lens, KESTREL_DTYPE_UINT32, &[1]);
    args.softmax_scale = 0.25;
    args.num_q_heads = 1;
    args.num_kv_heads = 1;
    args.head_dim = 32;
    args.block_size = 2;
    args.num_blocks = 2;
    args.quant_kind = KESTREL_GLIMMER_KV_QUANT_INT8;
    // Note: the cache rows are all zero here, so the call succeeds.
    assert_eq!(unsafe { attention(ctx, stream, &args) }, KESTREL_OK);
    assert_eq!(
        unsafe { attention(ctx, stream, core::ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = args;
    bad.flags = 0;
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    bad = args;
    bad.flags = KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL | 2;
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    bad = args;
    bad.quant_kind = 0;
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    bad = args;
    bad.head_dim = 8;
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    bad = args;
    bad.softmax_scale = f32::NAN;
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    bad = args;
    bad.num_q_heads = 3;
    bad.num_kv_heads = 2;
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    bad = args;
    bad.k_cache = env.view(k_cache, KESTREL_DTYPE_UINT8, &[(cache_bytes - 1) as u64]);
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    bad = args;
    bad.k_cache = env.view(k_cache, KESTREL_DTYPE_F32, &[cache_bytes as u64 / 4]);
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    bad = args;
    bad.v_cache = bad.k_cache;
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    bad = args;
    bad.out = env.view(out, KESTREL_DTYPE_F32, &[1, 2, 32]);
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    bad = args;
    bad.block_table = env.view(table, KESTREL_DTYPE_UINT32, &[1, 2]);
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    bad = args;
    bad.seq_lens = env.view(seq_lens, KESTREL_DTYPE_INT32, &[1]);
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let bad_table = env.upload_i32(&[0, 4]);
    let seq_len_3 = env.upload_u32(&[3]);
    bad = args;
    bad.block_table = env.view(bad_table, KESTREL_DTYPE_INT32, &[1, 2]);
    bad.seq_lens = env.view(seq_len_3, KESTREL_DTYPE_UINT32, &[1]);
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let bad_len = env.upload_u32(&[5]);
    bad = args;
    bad.seq_lens = env.view(bad_len, KESTREL_DTYPE_UINT32, &[1]);
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    // Query length mismatch in prefill.
    let q_prefill = env.upload_f32(&pattern(3 * heads * head_dim, 18), KESTREL_DTYPE_F32);
    let out3 = env.alloc_buffer((3 * heads * head_dim * 4) as u64);
    let query_lens = env.upload_u32(&[2]);
    bad = args;
    bad.q = env.view(q_prefill, KESTREL_DTYPE_F32, &[3, 1, 32]);
    bad.out = env.view(out3, KESTREL_DTYPE_F32, &[3, 1, 32]);
    bad.query_lens = env.view(query_lens, KESTREL_DTYPE_UINT32, &[1]);
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    // Output alias with q.
    let mut alias = args;
    alias.out = env.view(q, KESTREL_DTYPE_F32, &[1, 1, 32]);
    assert_eq!(
        unsafe { attention(ctx, stream, &alias) },
        KESTREL_ERR_INVALID_ARG
    );
    // T == 0 succeeds after validation (decode with zero sequences).
    let empty = env.upload_bytes(&[]);
    let empty_out = env.alloc_buffer(0);
    let table_zero = env.upload_bytes(&[]);
    let mut zero = args;
    zero.q = env.view(empty, KESTREL_DTYPE_F32, &[0, 1, 32]);
    zero.out = env.view(empty_out, KESTREL_DTYPE_F32, &[0, 1, 32]);
    zero.block_table = env.view(table_zero, KESTREL_DTYPE_INT32, &[0, 2]);
    zero.seq_lens = env.view(empty, KESTREL_DTYPE_UINT32, &[0]);
    assert_eq!(unsafe { attention(ctx, stream, &zero) }, KESTREL_OK);
    // Mismatched dtype between q and out.
    bad = args;
    bad.q = env.view(q, KESTREL_DTYPE_F16, &[1, 1, 32]);
    assert_eq!(
        unsafe { attention(ctx, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
}
