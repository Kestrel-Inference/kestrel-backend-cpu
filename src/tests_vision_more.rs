use kestrel_backend_abi::*;
use kestrel_vision_ext::*;

use crate::test_util::TestEnv;
use crate::tests_vision::{DTYPES, F16, F32, assert_close, expect_status, pattern, vision_ops};

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn sdpa_expected(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cu: &[i32],
    nq: usize,
    nkv: usize,
    head_dim: usize,
    scale: f32,
    causal: bool,
) -> Vec<f32> {
    let total = q.len() / (nq * head_dim);
    let group = nq / nkv;
    let mut out = vec![0.0_f32; total * nq * head_dim];
    for seq in 0..cu.len() - 1 {
        let start = cu[seq] as usize;
        let end = cu[seq + 1] as usize;
        for token in start..end {
            let visible_end = if causal { token + 1 } else { end };
            for head in 0..nq {
                let kvh = head / group;
                let q_base = (token * nq + head) * head_dim;
                let mut scores = Vec::new();
                let mut max_score = f64::NEG_INFINITY;
                for key in start..visible_end {
                    let kv_base = (key * nkv + kvh) * head_dim;
                    let mut dot = 0.0_f64;
                    for dim in 0..head_dim {
                        dot += f64::from(q[q_base + dim]) * f64::from(k[kv_base + dim]);
                    }
                    let score = dot * f64::from(scale);
                    scores.push(score);
                    if score > max_score {
                        max_score = score;
                    }
                }
                let weights: Vec<f64> = scores
                    .iter()
                    .map(|&score| (score - max_score).exp())
                    .collect();
                let sum: f64 = weights.iter().sum();
                for dim in 0..head_dim {
                    let mut acc = 0.0_f64;
                    for (offset, key) in (start..visible_end).enumerate() {
                        let kv_base = (key * nkv + kvh) * head_dim;
                        acc += weights[offset] * f64::from(v[kv_base + dim]);
                    }
                    out[q_base + dim] = (acc / sum) as f32;
                }
            }
        }
    }
    out
}

#[test]
fn varlen_sdpa_multi_image_non_causal_and_causal_across_dtypes() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.varlen_sdpa.expect("varlen_sdpa");
    let cu = vec![0i32, 3, 3, 5];
    let total = 5usize;
    let nq = 4usize;
    let nkv = 2usize;
    let head_dim = 4usize;
    let scale = 0.5_f32;
    let q_values = pattern(total * nq * head_dim, 1);
    let k_values = pattern(total * nkv * head_dim, 2);
    let v_values = pattern(total * nkv * head_dim, 3);
    for dtype in DTYPES {
        let q = env.upload_f32(&q_values, dtype);
        let k = env.upload_f32(&k_values, dtype);
        let v = env.upload_f32(&v_values, dtype);
        let cu_buffer = env.upload_i32(&cu);
        for causal in [false, true] {
            let out = env.alloc_buffer((total * nq * head_dim * 4) as u64);
            let mut args = KestrelVisionVarlenSdpaArgs::new();
            args.flags = if causal {
                KESTREL_VISION_SDPA_FLAG_CAUSAL
            } else {
                0
            };
            args.q = env.view(q, dtype, &[total as u64, (nq * head_dim) as u64]);
            args.k = env.view(k, dtype, &[total as u64, (nkv * head_dim) as u64]);
            args.v = env.view(v, dtype, &[total as u64, (nkv * head_dim) as u64]);
            args.out = env.view(out, dtype, &[total as u64, (nq * head_dim) as u64]);
            args.cu_seqlens = env.view(cu_buffer, KESTREL_DTYPE_INT32, &[cu.len() as u64]);
            args.softmax_scale = scale;
            args.num_seqs = (cu.len() - 1) as u32;
            args.num_q_heads = nq as u32;
            args.num_kv_heads = nkv as u32;
            args.head_dim = head_dim as u32;
            expect_status(
                unsafe { call(env.ctx, env.stream, &args) },
                KESTREL_OK,
                "varlen_sdpa",
            );
            let expected = sdpa_expected(
                &q_values, &k_values, &v_values, &cu, nq, nkv, head_dim, scale, causal,
            );
            let actual = env.read_f32(out, total * nq * head_dim, dtype);
            assert_close(
                &actual,
                &expected,
                dtype,
                &format!("varlen_sdpa causal={causal}"),
            );
        }
    }
}

#[test]
fn varlen_sdpa_validates_cu_seqlens_and_args() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.varlen_sdpa.expect("varlen_sdpa");
    let total = 3usize;
    let nq = 2usize;
    let nkv = 1usize;
    let head_dim = 4usize;
    let q = env.upload_f32(&pattern(total * nq * head_dim, 1), F32);
    let k = env.upload_f32(&pattern(total * nkv * head_dim, 2), F32);
    let v = env.upload_f32(&pattern(total * nkv * head_dim, 3), F32);
    let out = env.alloc_buffer((total * nq * head_dim * 4) as u64);
    let cu = env.upload_i32(&[0, 1, 1, 3]);
    let mut args = KestrelVisionVarlenSdpaArgs::new();
    args.q = env.view(q, F32, &[total as u64, (nq * head_dim) as u64]);
    args.k = env.view(k, F32, &[total as u64, (nkv * head_dim) as u64]);
    args.v = env.view(v, F32, &[total as u64, (nkv * head_dim) as u64]);
    args.out = env.view(out, F32, &[total as u64, (nq * head_dim) as u64]);
    args.cu_seqlens = env.view(cu, KESTREL_DTYPE_INT32, &[4]);
    args.softmax_scale = 0.5;
    args.num_seqs = 3;
    args.num_q_heads = nq as u32;
    args.num_kv_heads = nkv as u32;
    args.head_dim = head_dim as u32;
    expect_status(
        unsafe { call(env.ctx, env.stream, &args) },
        KESTREL_OK,
        "sdpa valid",
    );

    for (label, bad_cu) in [
        ("cu start nonzero", vec![1, 1, 1, 3]),
        ("cu non-monotonic", vec![0, 2, 1, 3]),
        ("cu wrong end", vec![0, 1, 1, 2]),
        ("cu negative", vec![0, -1, 1, 3]),
    ] {
        let bad_buffer = env.upload_i32(&bad_cu);
        let mut bad = args;
        bad.cu_seqlens = env.view(bad_buffer, KESTREL_DTYPE_INT32, &[4]);
        expect_status(
            unsafe { call(env.ctx, env.stream, &bad) },
            KESTREL_ERR_INVALID_ARG,
            label,
        );
    }
    let mut bad = args;
    bad.cu_seqlens = env.view(cu, KESTREL_DTYPE_UINT32, &[4]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "sdpa cu dtype",
    );
    let mut bad = args;
    bad.cu_seqlens = env.view(cu, KESTREL_DTYPE_INT32, &[3]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "sdpa cu shape",
    );
    let mut bad = args;
    bad.flags = 2;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "sdpa unknown flag",
    );
    let mut bad = args;
    bad.num_kv_heads = 3;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "sdpa gqa mismatch",
    );
    let mut bad = args;
    bad.softmax_scale = f32::NAN;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "sdpa nan scale",
    );
    let mut bad = args;
    bad.out = args.q;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "sdpa out alias",
    );
    let mut bad = args;
    bad.k = env.view(k, F16, &[total as u64, (nkv * head_dim) as u64]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "sdpa dtype mismatch",
    );
    let mut bad = args;
    bad.q = env.view(
        q,
        KESTREL_DTYPE_INT32,
        &[total as u64, (nq * head_dim) as u64],
    );
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED,
        "sdpa non-float q",
    );
    let empty_q = env.alloc_buffer(0);
    let empty_kv = env.alloc_buffer(0);
    let empty_out = env.alloc_buffer(0);
    let empty_cu = env.upload_i32(&[0]);
    let mut empty = args;
    empty.q = env.view(empty_q, F32, &[0, (nq * head_dim) as u64]);
    empty.k = env.view(empty_kv, F32, &[0, (nkv * head_dim) as u64]);
    empty.v = env.view(empty_kv, F32, &[0, (nkv * head_dim) as u64]);
    empty.out = env.view(empty_out, F32, &[0, (nq * head_dim) as u64]);
    empty.cu_seqlens = env.view(empty_cu, KESTREL_DTYPE_INT32, &[1]);
    empty.num_seqs = 0;
    expect_status(
        unsafe { call(env.ctx, env.stream, &empty) },
        KESTREL_OK,
        "sdpa zero tokens zero seqs",
    );
}

fn spatial_merge_expected(
    input: &[f32],
    grids: &[(i32, i32)],
    cu: &[i32],
    hidden: usize,
    merge: usize,
    pixel_shuffle: bool,
) -> Vec<f32> {
    let m2 = merge * merge;
    let total_merged: usize = grids
        .iter()
        .map(|&(gh, gw)| ((gh as usize) / merge) * ((gw as usize) / merge))
        .sum();
    let mut out = vec![0.0_f32; total_merged * hidden * m2];
    let mut out_row = 0usize;
    for (image, &(grid_h, grid_w)) in grids.iter().enumerate() {
        let grid_h = grid_h as usize;
        let grid_w = grid_w as usize;
        let img_start = cu[image] as usize;
        for bh in 0..grid_h / merge {
            for bw in 0..grid_w / merge {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let sub = mh * merge + mw;
                        let src_patch = img_start + (bh * merge + mh) * grid_w + (bw * merge + mw);
                        for channel in 0..hidden {
                            let value = input[src_patch * hidden + channel];
                            let dst_index = if pixel_shuffle {
                                out_row * hidden * m2 + channel * m2 + sub
                            } else {
                                out_row * hidden * m2 + sub * hidden + channel
                            };
                            out[dst_index] = value;
                        }
                    }
                }
                out_row += 1;
            }
        }
    }
    out
}

#[test]
fn spatial_merge_both_layouts_multi_image_across_dtypes() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.spatial_merge.expect("spatial_merge");
    let grids = vec![(4i32, 4i32), (2, 4)];
    let cu = vec![0i32, 16, 24];
    let num_patches = 24usize;
    let hidden = 3usize;
    let merge = 2usize;
    let m2 = merge * merge;
    let total_merged = num_patches / m2;
    let input_values = pattern(num_patches * hidden, 4);
    let grid_flat = vec![4i32, 4, 2, 4];
    for dtype in DTYPES {
        let input = env.upload_f32(&input_values, dtype);
        let grid = env.upload_i32(&grid_flat);
        let cu_buffer = env.upload_i32(&cu);
        for pixel_shuffle in [false, true] {
            let out = env.alloc_buffer((total_merged * hidden * m2 * 4) as u64);
            let mut args = KestrelVisionSpatialMergeArgs::new();
            args.flags = if pixel_shuffle {
                KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE
            } else {
                0
            };
            args.input = env.view(input, dtype, &[num_patches as u64, hidden as u64]);
            args.output = env.view(out, dtype, &[total_merged as u64, (hidden * m2) as u64]);
            args.grid_hw = env.view(grid, KESTREL_DTYPE_INT32, &[2, 2]);
            args.cu_seqlens = env.view(cu_buffer, KESTREL_DTYPE_INT32, &[3]);
            args.num_images = 2;
            args.num_patches = num_patches as u32;
            args.hidden_size = hidden as u32;
            args.merge_size = merge as u32;
            expect_status(
                unsafe { call(env.ctx, env.stream, &args) },
                KESTREL_OK,
                "spatial_merge",
            );
            let expected =
                spatial_merge_expected(&input_values, &grids, &cu, hidden, merge, pixel_shuffle);
            let actual = env.read_f32(out, total_merged * hidden * m2, dtype);
            assert_close(
                &actual,
                &expected,
                dtype,
                &format!("spatial_merge pixel_shuffle={pixel_shuffle}"),
            );
        }
    }
}

#[test]
fn spatial_merge_validates_metadata_and_args() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.spatial_merge.expect("spatial_merge");
    let input_values = pattern(8 * 2, 5);
    let input = env.upload_f32(&input_values, F32);
    let out = env.alloc_buffer(2 * 8 * 4);
    let grid = env.upload_i32(&[2, 4]);
    let cu = env.upload_i32(&[0, 8]);
    let mut args = KestrelVisionSpatialMergeArgs::new();
    args.input = env.view(input, F32, &[8, 2]);
    args.output = env.view(out, F32, &[2, 8]);
    args.grid_hw = env.view(grid, KESTREL_DTYPE_INT32, &[1, 2]);
    args.cu_seqlens = env.view(cu, KESTREL_DTYPE_INT32, &[2]);
    args.num_images = 1;
    args.num_patches = 8;
    args.hidden_size = 2;
    args.merge_size = 2;
    expect_status(
        unsafe { call(env.ctx, env.stream, &args) },
        KESTREL_OK,
        "spatial merge valid",
    );

    for (label, bad_grid, bad_cu) in [
        ("grid not divisible", vec![3i32, 4], vec![0i32, 8]),
        ("grid product mismatch", vec![2i32, 3], vec![0i32, 8]),
        ("grid negative", vec![-2i32, 4], vec![0i32, 8]),
        ("cu non-monotonic", vec![2i32, 2], vec![4i32, 8]),
        ("cu wrong total", vec![2i32, 2], vec![0i32, 7]),
        ("cu nonzero start", vec![2i32, 2], vec![1i32, 8]),
    ] {
        let grid_buf = env.upload_i32(&bad_grid);
        let cu_buf = env.upload_i32(&bad_cu);
        let mut bad = args;
        bad.grid_hw = env.view(grid_buf, KESTREL_DTYPE_INT32, &[1, 2]);
        bad.cu_seqlens = env.view(cu_buf, KESTREL_DTYPE_INT32, &[2]);
        expect_status(
            unsafe { call(env.ctx, env.stream, &bad) },
            KESTREL_ERR_INVALID_ARG,
            label,
        );
    }
    let mut bad = args;
    bad.flags = 2;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "spatial unknown flag",
    );
    let mut bad = args;
    bad.merge_size = 0;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "spatial zero merge",
    );
    let mut bad = args;
    bad.hidden_size = 0;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "spatial zero hidden",
    );
    let mut bad = args;
    bad.num_patches = 4;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "spatial num_patches mismatch",
    );
    let mut bad = args;
    bad.output = env.view(out, F32, &[4, 4]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "spatial output shape",
    );
    let mut bad = args;
    bad.grid_hw = env.view(grid, KESTREL_DTYPE_UINT32, &[1, 2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "spatial grid dtype",
    );
    let mut bad = args;
    bad.output = args.input;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "spatial output alias",
    );
    let mut bad = args;
    bad.output = env.view(out, F16, &[2, 8]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "spatial dtype mismatch",
    );
    let empty_input = env.alloc_buffer(0);
    let empty_out = env.alloc_buffer(0);
    let empty_grid = env.upload_i32(&[]);
    let empty_cu = env.upload_i32(&[0]);
    let mut empty = args;
    empty.input = env.view(empty_input, F32, &[0, 2]);
    empty.output = env.view(empty_out, F32, &[0, 8]);
    empty.grid_hw = env.view(empty_grid, KESTREL_DTYPE_INT32, &[0, 2]);
    empty.cu_seqlens = env.view(empty_cu, KESTREL_DTYPE_INT32, &[1]);
    empty.num_images = 0;
    empty.num_patches = 0;
    expect_status(
        unsafe { call(env.ctx, env.stream, &empty) },
        KESTREL_OK,
        "spatial zero images",
    );
}

#[test]
fn row_gather_covers_negative_zero_fill_and_dtypes() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.row_gather.expect("row_gather");
    let rows = 4usize;
    let cols = 3usize;
    let src_values = pattern(rows * cols, 6);
    let indices = vec![3i32, 0, 2, 1, 0, 3];
    for dtype in DTYPES {
        let src = env.upload_f32(&src_values, dtype);
        let idx = env.upload_i32(&indices);
        let dst = env.alloc_buffer((indices.len() * cols * 4) as u64);
        let mut args = KestrelVisionRowGatherArgs::new();
        args.src = env.view(src, dtype, &[rows as u64, cols as u64]);
        args.indices = env.view(idx, KESTREL_DTYPE_INT32, &[indices.len() as u64]);
        args.dst = env.view(dst, dtype, &[indices.len() as u64, cols as u64]);
        expect_status(
            unsafe { call(env.ctx, env.stream, &args) },
            KESTREL_OK,
            "row_gather",
        );
        let mut expected = Vec::new();
        for &index in &indices {
            let row = index as usize;
            expected.extend_from_slice(&src_values[row * cols..(row + 1) * cols]);
        }
        let actual = env.read_f32(dst, indices.len() * cols, dtype);
        assert_close(&actual, &expected, dtype, "row_gather");
    }
    // Negative indices require the zero-fill flag and then zero-fill.
    let src = env.upload_f32(&src_values, F32);
    let mixed = vec![1i32, -1, 0, -7];
    let idx = env.upload_i32(&mixed);
    let dst = env.alloc_buffer((mixed.len() * cols * 4) as u64);
    let mut args = KestrelVisionRowGatherArgs::new();
    args.src = env.view(src, F32, &[rows as u64, cols as u64]);
    args.indices = env.view(idx, KESTREL_DTYPE_INT32, &[mixed.len() as u64]);
    args.dst = env.view(dst, F32, &[mixed.len() as u64, cols as u64]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &args) },
        KESTREL_ERR_INVALID_ARG,
        "row_gather negative without flag",
    );
    args.flags = KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE;
    expect_status(
        unsafe { call(env.ctx, env.stream, &args) },
        KESTREL_OK,
        "row_gather negative zero fill",
    );
    let expected = vec![
        src_values[cols],
        src_values[cols + 1],
        src_values[cols + 2],
        0.0,
        0.0,
        0.0,
        src_values[0],
        src_values[1],
        src_values[2],
        0.0,
        0.0,
        0.0,
    ];
    let actual = env.read_f32(dst, mixed.len() * cols, F32);
    assert_close(&actual, &expected, F32, "row_gather zero fill");
}

#[test]
fn row_gather_validates_indices_shapes_and_aliases() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.row_gather.expect("row_gather");
    let src = env.upload_f32(&pattern(12, 1), F32);
    let idx = env.upload_i32(&[1, 0]);
    let dst = env.alloc_buffer(6 * 4);
    let mut args = KestrelVisionRowGatherArgs::new();
    args.src = env.view(src, F32, &[4, 3]);
    args.indices = env.view(idx, KESTREL_DTYPE_INT32, &[2]);
    args.dst = env.view(dst, F32, &[2, 3]);
    let bad_idx = env.upload_i32(&[4, 0]);
    let mut bad = args;
    bad.indices = env.view(bad_idx, KESTREL_DTYPE_INT32, &[2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "row_gather index out of range",
    );
    let bad_idx = env.upload_i32(&[4, 0]);
    let mut bad = args;
    bad.flags = KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE;
    bad.indices = env.view(bad_idx, KESTREL_DTYPE_INT32, &[2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "row_gather positive out of range with flag",
    );
    let mut bad = args;
    bad.flags = 2;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "row_gather unknown flag",
    );
    let mut bad = args;
    bad.indices = env.view(idx, KESTREL_DTYPE_UINT32, &[2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "row_gather index dtype",
    );
    let mut bad = args;
    bad.dst = env.view(dst, F32, &[3, 2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "row_gather dst shape",
    );
    let mut bad = args;
    bad.dst = args.src;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "row_gather dst alias",
    );
    let mut bad = args;
    bad.src = env.view(src, KESTREL_DTYPE_INT32, &[4, 3]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED,
        "row_gather non-float src",
    );
    let zero_idx = env.upload_i32(&[]);
    let zero_dst = env.alloc_buffer(0);
    let mut empty = args;
    empty.indices = env.view(zero_idx, KESTREL_DTYPE_INT32, &[0]);
    empty.dst = env.view(zero_dst, F32, &[0, 3]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &empty) },
        KESTREL_OK,
        "row_gather zero rows",
    );
}

#[test]
fn scatter_embed_skips_negative_and_preserves_untouched_rows() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.scatter_embed.expect("scatter_embed");
    let tokens = 5usize;
    let hidden = 3usize;
    let count = 3usize;
    let src_values = pattern(count * hidden, 7);
    let positions = vec![1i32, -1, 3];
    let sentinel: Vec<f32> = (0..tokens * hidden)
        .map(|i| (i as f32) * 0.25 + 100.0)
        .collect();
    for dtype in DTYPES {
        let src = env.upload_f32(&src_values, dtype);
        let pos = env.upload_i32(&positions);
        let dst = env.upload_f32(&sentinel, dtype);
        let mut args = KestrelVisionScatterEmbedArgs::new();
        args.src = env.view(src, dtype, &[count as u64, hidden as u64]);
        args.positions = env.view(pos, KESTREL_DTYPE_INT32, &[count as u64]);
        args.dst = env.view(dst, dtype, &[tokens as u64, hidden as u64]);
        args.count = count as u32;
        args.tokens = tokens as u32;
        args.hidden_size = hidden as u32;
        expect_status(
            unsafe { call(env.ctx, env.stream, &args) },
            KESTREL_OK,
            "scatter_embed",
        );
        let mut expected = sentinel.clone();
        for (source_row, &position) in positions.iter().enumerate() {
            if position < 0 {
                continue;
            }
            let dst_row = position as usize;
            for channel in 0..hidden {
                expected[dst_row * hidden + channel] = src_values[source_row * hidden + channel];
            }
        }
        let actual = env.read_f32(dst, tokens * hidden, dtype);
        assert_close(&actual, &expected, dtype, "scatter_embed");
    }
    // All-negative positions perform no write at all.
    let src = env.upload_f32(&src_values, F32);
    let all_neg = env.upload_i32(&[-1, -4, -9]);
    let dst = env.upload_f32(&sentinel, F32);
    let mut args = KestrelVisionScatterEmbedArgs::new();
    args.src = env.view(src, F32, &[count as u64, hidden as u64]);
    args.positions = env.view(all_neg, KESTREL_DTYPE_INT32, &[count as u64]);
    args.dst = env.view(dst, F32, &[tokens as u64, hidden as u64]);
    args.count = count as u32;
    args.tokens = tokens as u32;
    args.hidden_size = hidden as u32;
    expect_status(
        unsafe { call(env.ctx, env.stream, &args) },
        KESTREL_OK,
        "scatter all negative",
    );
    assert_close(
        &env.read_f32(dst, tokens * hidden, F32),
        &sentinel,
        F32,
        "scatter all negative",
    );
}

#[test]
fn scatter_embed_duplicate_semantics_and_validation() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.scatter_embed.expect("scatter_embed");
    let tokens = 4usize;
    let hidden = 2usize;
    let count = 3usize;
    let src_values = pattern(count * hidden, 8);
    let positions = vec![0i32, 2, 0];
    let sentinel = vec![-9.0f32; tokens * hidden];
    let src = env.upload_f32(&src_values, F32);
    let pos = env.upload_i32(&positions);
    let dst = env.upload_f32(&sentinel, F32);
    let mut args = KestrelVisionScatterEmbedArgs::new();
    args.src = env.view(src, F32, &[count as u64, hidden as u64]);
    args.positions = env.view(pos, KESTREL_DTYPE_INT32, &[count as u64]);
    args.dst = env.view(dst, F32, &[tokens as u64, hidden as u64]);
    args.count = count as u32;
    args.tokens = tokens as u32;
    args.hidden_size = hidden as u32;
    expect_status(
        unsafe { call(env.ctx, env.stream, &args) },
        KESTREL_ERR_INVALID_ARG,
        "scatter duplicate rejected",
    );
    args.flags = KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES;
    expect_status(
        unsafe { call(env.ctx, env.stream, &args) },
        KESTREL_OK,
        "scatter duplicate allowed",
    );
    let mut expected = sentinel.clone();
    expected[0..2].copy_from_slice(&src_values[2 * hidden..3 * hidden]);
    expected[2 * hidden..3 * hidden].copy_from_slice(&src_values[hidden..2 * hidden]);
    assert_close(
        &env.read_f32(dst, tokens * hidden, F32),
        &expected,
        F32,
        "scatter last write wins",
    );

    for (label, bad_positions) in [
        ("scatter out of range", vec![4i32, 0, 1]),
        ("scatter negative out of range", vec![-1i32, 4, 0]),
    ] {
        let bad_buf = env.upload_i32(&bad_positions);
        let bad_dst = env.upload_f32(&sentinel, F32);
        let mut bad = args;
        bad.flags = KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES;
        bad.positions = env.view(bad_buf, KESTREL_DTYPE_INT32, &[count as u64]);
        bad.dst = env.view(bad_dst, F32, &[tokens as u64, hidden as u64]);
        expect_status(
            unsafe { call(env.ctx, env.stream, &bad) },
            KESTREL_ERR_INVALID_ARG,
            label,
        );
    }
    let mut bad = args;
    bad.flags = 2;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "scatter unknown flag",
    );
    let mut bad = args;
    bad.positions = env.view(pos, KESTREL_DTYPE_UINT32, &[count as u64]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "scatter positions dtype",
    );
    let mut bad = args;
    bad.dst = env.view(dst, F32, &[3, 2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "scatter dst shape",
    );
    let mut bad = args;
    bad.count = 2;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "scatter count mismatch",
    );
    let mut bad = args;
    bad.hidden_size = 0;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "scatter zero hidden",
    );
    let mut bad = args;
    bad.dst = args.src;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "scatter dst alias",
    );
    let mut bad = args;
    bad.src = env.view(src, KESTREL_DTYPE_INT32, &[count as u64, hidden as u64]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED,
        "scatter non-float src",
    );
    let zero_src = env.upload_f32(&[], F32);
    let zero_pos = env.upload_i32(&[]);
    let zero_dst = env.upload_f32(&sentinel, F32);
    let mut empty = args;
    empty.count = 0;
    empty.flags = 0;
    empty.src = env.view(zero_src, F32, &[0, hidden as u64]);
    empty.positions = env.view(zero_pos, KESTREL_DTYPE_INT32, &[0]);
    empty.dst = env.view(zero_dst, F32, &[tokens as u64, hidden as u64]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &empty) },
        KESTREL_OK,
        "scatter zero count",
    );
}
