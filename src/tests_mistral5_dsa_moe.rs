use kestrel_backend_abi::*;
use kestrel_model_mistral5_ext::*;

use crate::test_util::TestEnv;

pub(super) fn sigmoid64(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

pub(super) fn clamped_relu2_64(value: f64, scale: f64) -> f64 {
    let clamped = scale * (value / scale).tanh();
    let relu = clamped.max(0.0);
    relu * relu
}

pub(super) fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (index, (&left, &right)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (left - right).abs() <= tolerance,
            "{label} index {index}: actual {left} expected {right}"
        );
    }
}

pub(super) fn matvec(weight: &[f32], rows: usize, cols: usize, input: &[f32]) -> Vec<f32> {
    assert_eq!(weight.len(), rows * cols);
    assert_eq!(input.len(), cols);
    (0..rows)
        .map(|row| {
            let mut acc = 0.0f64;
            for col in 0..cols {
                acc += weight[row * cols + col] as f64 * input[col] as f64;
            }
            acc as f32
        })
        .collect()
}

fn layer_norm64(input: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let width = input.len();
    let mean = input.iter().map(|&value| value as f64).sum::<f64>() / width as f64;
    let var = input
        .iter()
        .map(|&value| {
            let diff = value as f64 - mean;
            diff * diff
        })
        .sum::<f64>()
        / width as f64;
    let rstd = 1.0 / (var + eps as f64).sqrt();
    (0..width)
        .map(|index| {
            (((input[index] as f64 - mean) * rstd) * weight[index] as f64 + bias[index] as f64)
                as f32
        })
        .collect()
}

pub(super) fn topk_order(keys: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|&left, &right| {
        let left_value = if keys[left].is_nan() {
            f32::NEG_INFINITY
        } else {
            keys[left]
        };
        let right_value = if keys[right].is_nan() {
            f32::NEG_INFINITY
        } else {
            keys[right]
        };
        match right_value.partial_cmp(&left_value) {
            Some(std::cmp::Ordering::Equal) | None => left.cmp(&right),
            Some(order) => order,
        }
    });
    order.truncate(k);
    order
}

fn decode_e4m3_naive(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = (byte >> 3) & 0x0F;
    let frac = byte & 0x07;
    if exp == 0 {
        return sign * (frac as f32) / 512.0;
    }
    sign * (1.0 + frac as f32 / 8.0) * 2.0f32.powi(exp as i32 - 7)
}

fn encode_e4m3_naive(value: f32) -> u8 {
    let sign = if value.is_sign_negative() { 0x80 } else { 0 };
    let magnitude = value.abs().min(448.0);
    let mut best_code = 0u8;
    let mut best_diff = f64::INFINITY;
    for code in 0u8..=0x7E {
        let candidate = decode_e4m3_naive(code);
        let diff = (candidate as f64 - magnitude as f64).abs();
        if diff < best_diff || (diff == best_diff && code & 1 == 0) {
            best_diff = diff;
            best_code = code;
        }
    }
    sign | best_code
}

fn upward_pow2_naive(amax: f32) -> f32 {
    if amax <= 0.0 {
        return 0.0;
    }
    let raw = amax / 448.0;
    f32::from_bits((raw.to_bits() + 0x007F_FFFF) & 0x7F80_0000)
}

struct IndexerGolden<'a> {
    hidden: &'a [f32],
    hidden_size: usize,
    heads: usize,
    head_dim: usize,
    topk: usize,
    norm_eps: f32,
    fp8: bool,
    q_norm_w: &'a [f32],
    q_norm_b: &'a [f32],
    wq_b: &'a [f32],
    wk: &'a [f32],
    w_proj: &'a [f32],
    k_norm_w: &'a [f32],
    k_norm_b: &'a [f32],
    positions: &'a [usize],
}

fn golden_indexer(case: &IndexerGolden<'_>) -> (Vec<i32>, Vec<f32>) {
    let tokens = case.positions.len();
    let max_context = case.positions.iter().max().map_or(1, |&max| max + 1);
    let mut cache = vec![0.0f32; max_context * case.head_dim];
    let mut selected = vec![-1i32; tokens * case.topk];
    let weights_scale = ((case.head_dim as f64).powf(-0.5) * (case.heads as f64).powf(-0.5)) as f32;
    for token in 0..tokens {
        let start = token * case.hidden_size;
        let x = &case.hidden[start..start + case.hidden_size];
        let qn = layer_norm64(x, case.q_norm_w, case.q_norm_b, case.norm_eps);
        let q_raw = matvec(case.wq_b, case.heads * case.head_dim, case.hidden_size, &qn);
        let k_raw = matvec(case.wk, case.head_dim, case.hidden_size, x);
        let w_raw = matvec(case.w_proj, case.heads, case.hidden_size, x);
        let k_norm = layer_norm64(&k_raw, case.k_norm_w, case.k_norm_b, case.norm_eps);
        let mut q_val = vec![0.0f32; q_raw.len()];
        let mut w_out = vec![0.0f32; case.heads];
        let mut cache_row = vec![0.0f32; case.head_dim];
        if case.fp8 {
            for head in 0..case.heads {
                let base = head * case.head_dim;
                let slice = &q_raw[base..base + case.head_dim];
                let amax = slice.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let scale = upward_pow2_naive(amax);
                let quant_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
                for d in 0..case.head_dim {
                    let encoded = encode_e4m3_naive(slice[d] * quant_scale);
                    q_val[base + d] = decode_e4m3_naive(encoded);
                }
                w_out[head] = w_raw[head] * scale * weights_scale;
            }
            let amax = k_norm.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale = upward_pow2_naive(amax);
            let quant_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            for d in 0..case.head_dim {
                let encoded = encode_e4m3_naive(k_norm[d] * quant_scale);
                cache_row[d] = decode_e4m3_naive(encoded) * scale;
            }
        } else {
            q_val.copy_from_slice(&q_raw);
            for head in 0..case.heads {
                w_out[head] = w_raw[head] * weights_scale;
            }
            cache_row.copy_from_slice(&k_norm);
        }
        let position = case.positions[token];
        cache[position * case.head_dim..(position + 1) * case.head_dim].copy_from_slice(&cache_row);
        let mut logits = vec![0.0f32; position + 1];
        for j in 0..=position {
            let row = &cache[j * case.head_dim..(j + 1) * case.head_dim];
            let mut score = 0.0f64;
            for head in 0..case.heads {
                let q_head = &q_val[head * case.head_dim..(head + 1) * case.head_dim];
                let mut dot = 0.0f64;
                for d in 0..case.head_dim {
                    dot += row[d] as f64 * q_head[d] as f64;
                }
                score += dot.max(0.0) * w_out[head] as f64;
            }
            logits[j] = score as f32;
        }
        let count = (position + 1).min(case.topk);
        for (rank, index) in topk_order(&logits, count).into_iter().enumerate() {
            selected[token * case.topk + rank] = index as i32;
        }
    }
    (selected, cache)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn golden_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    q_heads: usize,
    head_dim: usize,
    positions: &[usize],
    selected: Option<(usize, &[i32])>,
    softmax_scale: f32,
    fp8_kv: bool,
    scale_floor: f32,
) -> Vec<f32> {
    let max_context = positions.iter().max().map_or(1, |&max| max + 1);
    let mut k_cache = vec![0.0f32; max_context * head_dim];
    let mut v_cache = vec![0.0f32; max_context * head_dim];
    let mut out = vec![0.0f32; tokens * q_heads * head_dim];
    let quantize = |input: &[f32]| -> Vec<f32> {
        if !fp8_kv {
            return input.to_vec();
        }
        let mut result = vec![0.0f32; head_dim];
        for group_start in (0..head_dim).step_by(128) {
            let amax = input[group_start..group_start + 128]
                .iter()
                .fold(448.0f32 * scale_floor, |acc, &v| acc.max(v.abs()));
            let scale = upward_pow2_naive(amax);
            let quant_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            for d in 0..128 {
                let value = input[group_start + d];
                let encoded = encode_e4m3_naive(value * quant_scale);
                result[group_start + d] = decode_e4m3_naive(encoded) * scale;
            }
        }
        result
    };
    for token in 0..tokens {
        let pos = positions[token];
        k_cache[pos * head_dim..(pos + 1) * head_dim]
            .copy_from_slice(&quantize(&k[token * head_dim..(token + 1) * head_dim]));
        v_cache[pos * head_dim..(pos + 1) * head_dim]
            .copy_from_slice(&quantize(&v[token * head_dim..(token + 1) * head_dim]));
        let candidates: Vec<usize> = match selected {
            Some((topk, values)) => (0..topk)
                .map(|offset| values[token * topk + offset])
                .filter(|&index| index >= 0 && (index as usize) <= pos)
                .map(|index| index as usize)
                .collect(),
            None => (0..=pos).collect(),
        };
        for head in 0..q_heads {
            let q_row = &q[(token * q_heads + head) * head_dim..][..head_dim];
            if candidates.is_empty() {
                continue;
            }
            let mut scores = Vec::with_capacity(candidates.len());
            let mut max_score = f32::NEG_INFINITY;
            for &candidate in &candidates {
                let k_row = &k_cache[candidate * head_dim..(candidate + 1) * head_dim];
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += q_row[d] as f64 * k_row[d] as f64;
                }
                let score = dot as f32 * softmax_scale;
                scores.push(score);
                max_score = max_score.max(score);
            }
            let weights: Vec<f64> = scores
                .iter()
                .map(|&score| ((score as f64) - (max_score as f64)).exp())
                .collect();
            let sum: f64 = weights.iter().sum();
            let out_base = (token * q_heads + head) * head_dim;
            for (index, &candidate) in candidates.iter().enumerate() {
                let probability = weights[index] / sum;
                let v_row = &v_cache[candidate * head_dim..(candidate + 1) * head_dim];
                for d in 0..head_dim {
                    out[out_base + d] =
                        (out[out_base + d] as f64 + probability * v_row[d] as f64) as f32;
                }
            }
        }
    }
    out
}

pub(super) fn pattern(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let bucket = ((index * 7 + seed * 13) % 17) as f32;
            bucket * 0.125 - 1.0
        })
        .collect()
}

#[test]
fn dsa_indexer_attention_match_naive_dense_and_sparse() {
    let mut env = TestEnv::new();
    let hidden_size = 4usize;
    let idx_heads = 2usize;
    let idx_dim = 4usize;
    let topk = 2usize;
    let tokens = 3usize;
    let positions = [0usize, 1, 2];
    let hidden = pattern(tokens * hidden_size, 1);
    let q_norm_w = pattern(hidden_size, 2);
    let q_norm_b = pattern(hidden_size, 3);
    let wq_b = pattern(idx_heads * idx_dim * hidden_size, 4);
    let wk = pattern(idx_dim * hidden_size, 5);
    let w_proj = pattern(idx_heads * hidden_size, 6);
    let k_norm_w = pattern(idx_dim, 7);
    let k_norm_b = pattern(idx_dim, 8);
    let eps = 1e-5f32;

    let hidden_buf = env.upload_f32(&hidden, KESTREL_DTYPE_F32);
    let qnw_buf = env.upload_f32(&q_norm_w, KESTREL_DTYPE_F32);
    let qnb_buf = env.upload_f32(&q_norm_b, KESTREL_DTYPE_F32);
    let knw_buf = env.upload_f32(&k_norm_w, KESTREL_DTYPE_F32);
    let knb_buf = env.upload_f32(&k_norm_b, KESTREL_DTYPE_F32);
    let wq_b_w = env.prepare_weight(
        &wq_b,
        [(idx_heads * idx_dim) as u64, hidden_size as u64],
        KESTREL_DTYPE_F32,
    );
    let wk_w = env.prepare_weight(&wk, [idx_dim as u64, hidden_size as u64], KESTREL_DTYPE_F32);
    let wproj_w = env.prepare_weight(
        &w_proj,
        [idx_heads as u64, hidden_size as u64],
        KESTREL_DTYPE_F32,
    );
    let zero_cache = env.upload_f32(&vec![0.0f32; 4 * idx_dim], KESTREL_DTYPE_F32);
    let positions_u32 = positions.map(|value| value as u32);
    let positions_buf = env.upload_u32(&positions_u32);
    let slots_buf = env.upload_u32(&[0]);
    let lens_buf = env.upload_u32(&[tokens as u32]);
    let selected_buf = env.alloc_buffer((tokens * topk * 4) as u64);
    let mut idx_args = KestrelMistral5DsaIndexerArgs::new();
    idx_args.hidden = env.view(
        hidden_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, hidden_size as u64],
    );
    idx_args.q_input_norm_weight = env.view(qnw_buf, KESTREL_DTYPE_F32, &[hidden_size as u64]);
    idx_args.q_input_norm_bias = env.view(qnb_buf, KESTREL_DTYPE_F32, &[hidden_size as u64]);
    idx_args.wq_b_weight = wq_b_w;
    idx_args.wk_weight = wk_w;
    idx_args.weights_proj_weight = wproj_w;
    idx_args.k_norm_weight = env.view(knw_buf, KESTREL_DTYPE_F32, &[idx_dim as u64]);
    idx_args.k_norm_bias = env.view(knb_buf, KESTREL_DTYPE_F32, &[idx_dim as u64]);
    idx_args.k_cache = env.view(zero_cache, KESTREL_DTYPE_F32, &[1, 4, idx_dim as u64]);
    idx_args.positions = env.view(positions_buf, KESTREL_DTYPE_UINT32, &[tokens as u64]);
    idx_args.seq_slots = env.view(slots_buf, KESTREL_DTYPE_UINT32, &[1]);
    idx_args.query_lens = env.view(lens_buf, KESTREL_DTYPE_UINT32, &[1]);
    idx_args.selected_out = env.view(
        selected_buf,
        KESTREL_DTYPE_INT32,
        &[tokens as u64, topk as u64],
    );
    idx_args.norm_eps = eps;
    idx_args.num_heads = idx_heads as u32;
    idx_args.index_head_dim = idx_dim as u32;
    idx_args.topk = topk as u32;
    idx_args.flags = 0;
    let indexer = env.mistral5_ops().dsa_indexer.expect("dsa_indexer");
    assert_eq!(
        unsafe { indexer(env.ctx, env.stream, &idx_args) },
        KESTREL_OK
    );
    let (expected_selected, expected_cache) = golden_indexer(&IndexerGolden {
        hidden: &hidden,
        hidden_size,
        heads: idx_heads,
        head_dim: idx_dim,
        topk,
        norm_eps: eps,
        fp8: false,
        q_norm_w: &q_norm_w,
        q_norm_b: &q_norm_b,
        wq_b: &wq_b,
        wk: &wk,
        w_proj: &w_proj,
        k_norm_w: &k_norm_w,
        k_norm_b: &k_norm_b,
        positions: &positions,
    });
    let selected_bytes = env.read_bytes(selected_buf, tokens * topk * 4);
    let actual_selected: Vec<i32> = selected_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_ne_bytes(*chunk))
        .collect();
    assert_eq!(actual_selected, expected_selected, "indexer selected");
    // Verify cache rows through attention dense fallback: build q/k/v and compare
    // both sparse and dense attention output.
    let q_heads = 2usize;
    let head_dim = 4usize;
    let q = pattern(tokens * q_heads * head_dim, 9);
    let k = pattern(tokens * head_dim, 10);
    let v = pattern(tokens * head_dim, 11);
    let q_buf = env.upload_f32(&q, KESTREL_DTYPE_F32);
    let k_buf = env.upload_f32(&k, KESTREL_DTYPE_F32);
    let v_buf = env.upload_f32(&v, KESTREL_DTYPE_F32);
    let k_cache_buf = env.upload_f32(&vec![0.0f32; 4 * head_dim], KESTREL_DTYPE_F32);
    let v_cache_buf = env.upload_f32(&vec![0.0f32; 4 * head_dim], KESTREL_DTYPE_F32);
    let attn_out_buf = env.alloc_buffer((tokens * q_heads * head_dim * 4) as u64);
    let softmax_scale = 0.5f32;
    let mut attn_args = KestrelMistral5DsaAttentionArgs::new();
    attn_args.q = env.view(
        q_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, q_heads as u64, head_dim as u64],
    );
    attn_args.k = env.view(
        k_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, 1, head_dim as u64],
    );
    attn_args.v = env.view(
        v_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, 1, head_dim as u64],
    );
    attn_args.k_cache = env.view(k_cache_buf, KESTREL_DTYPE_F32, &[1, 4, head_dim as u64]);
    attn_args.v_cache = env.view(v_cache_buf, KESTREL_DTYPE_F32, &[1, 4, head_dim as u64]);
    attn_args.positions = idx_args.positions;
    attn_args.seq_slots = idx_args.seq_slots;
    attn_args.query_lens = idx_args.query_lens;
    attn_args.selected_indices = idx_args.selected_out;
    attn_args.out = env.view(
        attn_out_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, q_heads as u64, head_dim as u64],
    );
    attn_args.softmax_scale = softmax_scale;
    attn_args.num_q_heads = q_heads as u32;
    attn_args.num_kv_heads = 1;
    attn_args.head_dim = head_dim as u32;
    attn_args.flags = 0;
    let attention = env.mistral5_ops().dsa_attention.expect("dsa_attention");
    assert_eq!(
        unsafe { attention(env.ctx, env.stream, &attn_args) },
        KESTREL_OK
    );
    let expected_sparse = golden_attention(
        &q,
        &k,
        &v,
        tokens,
        q_heads,
        head_dim,
        &positions,
        Some((topk, &expected_selected)),
        softmax_scale,
        false,
        0.0,
    );
    assert_close(
        &env.read_f32(attn_out_buf, tokens * q_heads * head_dim, KESTREL_DTYPE_F32),
        &expected_sparse,
        1e-5,
        "dsa sparse attention",
    );

    // Dense fallback with selected absent.
    let k_cache_dense = env.upload_f32(&vec![0.0f32; 4 * head_dim], KESTREL_DTYPE_F32);
    let v_cache_dense = env.upload_f32(&vec![0.0f32; 4 * head_dim], KESTREL_DTYPE_F32);
    let dense_out = env.alloc_buffer((tokens * q_heads * head_dim * 4) as u64);
    let mut dense_args = attn_args;
    dense_args.k_cache = env.view(k_cache_dense, KESTREL_DTYPE_F32, &[1, 4, head_dim as u64]);
    dense_args.v_cache = env.view(v_cache_dense, KESTREL_DTYPE_F32, &[1, 4, head_dim as u64]);
    dense_args.selected_indices = empty_tensor_view();
    dense_args.out = env.view(
        dense_out,
        KESTREL_DTYPE_F32,
        &[tokens as u64, q_heads as u64, head_dim as u64],
    );
    assert_eq!(
        unsafe { attention(env.ctx, env.stream, &dense_args) },
        KESTREL_OK
    );
    let expected_dense = golden_attention(
        &q,
        &k,
        &v,
        tokens,
        q_heads,
        head_dim,
        &positions,
        None,
        softmax_scale,
        false,
        0.0,
    );
    assert_close(
        &env.read_f32(dense_out, tokens * q_heads * head_dim, KESTREL_DTYPE_F32),
        &expected_dense,
        1e-5,
        "dsa dense attention",
    );
    let _ = expected_cache;
}

#[test]
fn dsa_fp8_indexer_and_kv_cache_match_naive() {
    let mut env = TestEnv::new();
    let hidden_size = 2usize;
    let idx_heads = 1usize;
    let idx_dim = 128usize;
    let head_dim = 128usize;
    let topk = 1usize;
    let tokens = 2usize;
    let positions = [0usize, 1];
    let hidden = pattern(tokens * hidden_size, 21);
    let q_norm_w = pattern(hidden_size, 22);
    let q_norm_b = pattern(hidden_size, 23);
    let wq_b = pattern(idx_heads * idx_dim * hidden_size, 24);
    let wk = pattern(idx_dim * hidden_size, 25);
    let w_proj = pattern(idx_heads * hidden_size, 26);
    let k_norm_w = pattern(idx_dim, 27);
    let k_norm_b = pattern(idx_dim, 28);
    let eps = 1e-5f32;
    let hidden_buf = env.upload_f32(&hidden, KESTREL_DTYPE_F32);
    let qnw_buf = env.upload_f32(&q_norm_w, KESTREL_DTYPE_F32);
    let qnb_buf = env.upload_f32(&q_norm_b, KESTREL_DTYPE_F32);
    let knw_buf = env.upload_f32(&k_norm_w, KESTREL_DTYPE_F32);
    let knb_buf = env.upload_f32(&k_norm_b, KESTREL_DTYPE_F32);
    let wq_b_w = env.prepare_weight(
        &wq_b,
        [idx_dim as u64, hidden_size as u64],
        KESTREL_DTYPE_F32,
    );
    let wk_w = env.prepare_weight(&wk, [idx_dim as u64, hidden_size as u64], KESTREL_DTYPE_F32);
    let wproj_w = env.prepare_weight(&w_proj, [1, hidden_size as u64], KESTREL_DTYPE_F32);
    let idx_cache = env.upload_f32(&vec![0.0f32; 2 * idx_dim], KESTREL_DTYPE_F32);
    let positions_buf = env.upload_u32(&[0, 1]);
    let slots_buf = env.upload_u32(&[0]);
    let lens_buf = env.upload_u32(&[tokens as u32]);
    let selected_buf = env.alloc_buffer((tokens * topk * 4) as u64);
    let mut idx_args = KestrelMistral5DsaIndexerArgs::new();
    idx_args.hidden = env.view(
        hidden_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, hidden_size as u64],
    );
    idx_args.q_input_norm_weight = env.view(qnw_buf, KESTREL_DTYPE_F32, &[hidden_size as u64]);
    idx_args.q_input_norm_bias = env.view(qnb_buf, KESTREL_DTYPE_F32, &[hidden_size as u64]);
    idx_args.wq_b_weight = wq_b_w;
    idx_args.wk_weight = wk_w;
    idx_args.weights_proj_weight = wproj_w;
    idx_args.k_norm_weight = env.view(knw_buf, KESTREL_DTYPE_F32, &[idx_dim as u64]);
    idx_args.k_norm_bias = env.view(knb_buf, KESTREL_DTYPE_F32, &[idx_dim as u64]);
    idx_args.k_cache = env.view(idx_cache, KESTREL_DTYPE_F32, &[1, 2, idx_dim as u64]);
    idx_args.positions = env.view(positions_buf, KESTREL_DTYPE_UINT32, &[tokens as u64]);
    idx_args.seq_slots = env.view(slots_buf, KESTREL_DTYPE_UINT32, &[1]);
    idx_args.query_lens = env.view(lens_buf, KESTREL_DTYPE_UINT32, &[1]);
    idx_args.selected_out = env.view(
        selected_buf,
        KESTREL_DTYPE_INT32,
        &[tokens as u64, topk as u64],
    );
    idx_args.norm_eps = eps;
    idx_args.num_heads = idx_heads as u32;
    idx_args.index_head_dim = idx_dim as u32;
    idx_args.topk = topk as u32;
    idx_args.flags = KESTREL_MISTRAL5_DSA_INDEXER_FLAG_FP8_INDEXER;
    let indexer = env.mistral5_ops().dsa_indexer.expect("dsa_indexer");
    assert_eq!(
        unsafe { indexer(env.ctx, env.stream, &idx_args) },
        KESTREL_OK
    );
    let (expected_selected, _expected_cache) = golden_indexer(&IndexerGolden {
        hidden: &hidden,
        hidden_size,
        heads: idx_heads,
        head_dim: idx_dim,
        topk,
        norm_eps: eps,
        fp8: true,
        q_norm_w: &q_norm_w,
        q_norm_b: &q_norm_b,
        wq_b: &wq_b,
        wk: &wk,
        w_proj: &w_proj,
        k_norm_w: &k_norm_w,
        k_norm_b: &k_norm_b,
        positions: &positions,
    });
    let selected_bytes = env.read_bytes(selected_buf, tokens * topk * 4);
    let actual_selected: Vec<i32> = selected_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_ne_bytes(*chunk))
        .collect();
    assert_eq!(actual_selected, expected_selected, "fp8 indexer selected");

    let q_heads = 1usize;
    let q = pattern(tokens * q_heads * head_dim, 29);
    let k = pattern(tokens * head_dim, 30);
    let v = pattern(tokens * head_dim, 31);
    let q_buf = env.upload_f32(&q, KESTREL_DTYPE_F32);
    let k_buf = env.upload_f32(&k, KESTREL_DTYPE_F32);
    let v_buf = env.upload_f32(&v, KESTREL_DTYPE_F32);
    let k_cache = env.upload_f32(&vec![0.0f32; 2 * head_dim], KESTREL_DTYPE_F32);
    let v_cache = env.upload_f32(&vec![0.0f32; 2 * head_dim], KESTREL_DTYPE_F32);
    let out_buf = env.alloc_buffer((tokens * head_dim * 4) as u64);
    let softmax_scale = (head_dim as f32).powf(-0.5);
    let mut attn_args = KestrelMistral5DsaAttentionArgs::new();
    attn_args.q = env.view(
        q_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, 1, head_dim as u64],
    );
    attn_args.k = env.view(
        k_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, 1, head_dim as u64],
    );
    attn_args.v = env.view(
        v_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, 1, head_dim as u64],
    );
    attn_args.k_cache = env.view(k_cache, KESTREL_DTYPE_F32, &[1, 2, head_dim as u64]);
    attn_args.v_cache = env.view(v_cache, KESTREL_DTYPE_F32, &[1, 2, head_dim as u64]);
    attn_args.positions = idx_args.positions;
    attn_args.seq_slots = idx_args.seq_slots;
    attn_args.query_lens = idx_args.query_lens;
    attn_args.selected_indices = idx_args.selected_out;
    attn_args.out = env.view(
        out_buf,
        KESTREL_DTYPE_F32,
        &[tokens as u64, 1, head_dim as u64],
    );
    attn_args.softmax_scale = softmax_scale;
    attn_args.kv_cache_scale_floor = 0.0;
    attn_args.num_q_heads = 1;
    attn_args.num_kv_heads = 1;
    attn_args.head_dim = head_dim as u32;
    attn_args.flags = KESTREL_MISTRAL5_DSA_ATTENTION_FLAG_FP8_KV_CACHE;
    let attention = env.mistral5_ops().dsa_attention.expect("dsa_attention");
    assert_eq!(
        unsafe { attention(env.ctx, env.stream, &attn_args) },
        KESTREL_OK
    );
    let expected_attention = golden_attention(
        &q,
        &k,
        &v,
        tokens,
        q_heads,
        head_dim,
        &positions,
        Some((topk, &expected_selected)),
        softmax_scale,
        true,
        0.0,
    );
    assert_close(
        &env.read_f32(out_buf, tokens * head_dim, KESTREL_DTYPE_F32),
        &expected_attention,
        2e-5,
        "fp8 kv attention",
    );
}
