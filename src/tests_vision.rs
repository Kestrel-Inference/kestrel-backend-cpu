use core::mem::size_of;

use kestrel_backend_abi::*;
use kestrel_vision_ext::*;

use crate::dtype::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};
use crate::test_util::TestEnv;

pub(crate) const F32: u32 = KESTREL_DTYPE_F32;
pub(crate) const F16: u32 = KESTREL_DTYPE_F16;
pub(crate) const BF16: u32 = KESTREL_DTYPE_BF16;
pub(crate) const DTYPES: [u32; 3] = [F32, F16, BF16];

pub(crate) fn expect_status(actual: KestrelStatus, expected: KestrelStatus, label: &str) {
    assert_eq!(actual, expected, "{label}: status mismatch");
}

fn round_to_dtype(value: f32, dtype: u32) -> f32 {
    match dtype {
        F16 => f16_bits_to_f32(f32_to_f16_bits(value)),
        BF16 => bf16_bits_to_f32(f32_to_bf16_bits(value)),
        _ => value,
    }
}

pub(crate) fn assert_close(actual: &[f32], expected: &[f32], dtype: u32, label: &str) {
    let tolerance = match dtype {
        F32 => 1e-4,
        F16 => 5e-3,
        BF16 => 2e-2,
        _ => 1e-4,
    };
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (index, (&left, &right)) in actual.iter().zip(expected.iter()).enumerate() {
        let right = round_to_dtype(right, dtype);
        assert!(
            (left - right).abs() <= tolerance,
            "{label} index {index}: actual {left} expected {right} tolerance {tolerance}"
        );
    }
}

pub(crate) fn pattern(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let bucket = ((index * 7 + seed * 13) % 15) as f32;
            (bucket - 7.0) * 0.125
        })
        .collect()
}

fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

pub(crate) fn vision_ops(env: &TestEnv) -> &'static KestrelVisionApi {
    let ptr = env.extension_vtable(KESTREL_VISION_EXT_NAME, KESTREL_VISION_EXT_VERSION);
    let ops = unsafe { &*ptr.cast::<KestrelVisionApi>() };
    assert_eq!(ops.struct_size, KESTREL_VISION_EXT_V1_SIZE);
    assert_eq!(ops.version, KESTREL_VISION_EXT_VERSION);
    assert_eq!(ops.abi_major, KESTREL_VISION_EXT_ABI_MAJOR);
    assert_eq!(ops.abi_minor, KESTREL_VISION_EXT_ABI_MINOR);
    assert!(ops.normalize_patchify.is_some());
    assert!(ops.layernorm.is_some());
    assert!(ops.gelu.is_some());
    assert!(ops.rope_2d.is_some());
    assert!(ops.varlen_sdpa.is_some());
    assert!(ops.spatial_merge.is_some());
    assert!(ops.row_gather.is_some());
    assert!(ops.scatter_embed.is_some());
    ops
}

#[test]
fn vision_extension_table_is_registered_and_versioned() {
    let env = TestEnv::new();
    let _ops = vision_ops(&env);
    let query = env.api.query_extension.expect("query_extension");
    let mut info = empty_extension_info();
    info.struct_size = size_of::<KestrelExtensionInfo>() as u32;
    assert_eq!(
        unsafe {
            query(
                env.plugin,
                KESTREL_VISION_EXT_NAME.as_ptr(),
                KESTREL_VISION_EXT_VERSION + 1,
                &mut info,
            )
        },
        KESTREL_ERR_UNSUPPORTED
    );
    assert_eq!(info.version, 0);
    assert_eq!(info.vtable_size, 0);
    assert!(info.vtable.is_null());
    let name = c"kestrel.vision.unknown";
    assert_eq!(
        unsafe {
            query(
                env.plugin,
                name.as_ptr(),
                KESTREL_VISION_EXT_VERSION,
                &mut info,
            )
        },
        KESTREL_ERR_UNSUPPORTED
    );
}

fn layernorm_expected(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    for row in 0..rows {
        let start = row * cols;
        let mut sum = 0.0_f64;
        for value in &input[start..start + cols] {
            sum += f64::from(*value);
        }
        let mean = sum / cols as f64;
        let mut var = 0.0_f64;
        for value in &input[start..start + cols] {
            let diff = f64::from(*value) - mean;
            var += diff * diff;
        }
        let inv = 1.0 / (var / cols as f64 + f64::from(eps)).sqrt();
        for col in 0..cols {
            let x = f64::from(input[start + col]);
            let g = f64::from(weight[col]);
            let b = bias.map_or(0.0, |values| f64::from(values[col]));
            out[start + col] = ((x - mean) * inv * g + b) as f32;
        }
    }
    out
}

#[test]
fn layernorm_matches_reference_with_bias_absent_and_in_place() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.layernorm.expect("layernorm");
    let rows = 2usize;
    let cols = 4usize;
    let values = pattern(rows * cols, 3);
    let weight_values = pattern(cols, 5);
    let bias_values = pattern(cols, 7);
    let eps = 1e-5_f32;
    for dtype in DTYPES {
        for with_bias in [false, true] {
            let input = env.upload_f32(&values, dtype);
            let weight = env.upload_f32(&weight_values, dtype);
            let bias = env.upload_f32(&bias_values, dtype);
            let out = env.alloc_buffer((rows * cols * 4) as u64);
            let mut args = KestrelVisionLayernormArgs::new();
            args.input = env.view(input, dtype, &[rows as u64, cols as u64]);
            args.weight = env.view(weight, dtype, &[cols as u64]);
            if with_bias {
                args.bias = env.view(bias, dtype, &[cols as u64]);
            }
            args.out = env.view(out, dtype, &[rows as u64, cols as u64]);
            args.rows = rows as u32;
            args.cols = cols as u32;
            args.eps = eps;
            expect_status(
                unsafe { call(env.ctx, env.stream, &args) },
                KESTREL_OK,
                "layernorm",
            );
            let expected = layernorm_expected(
                &values,
                &weight_values,
                if with_bias { Some(&bias_values) } else { None },
                rows,
                cols,
                eps,
            );
            let actual = env.read_f32(out, rows * cols, dtype);
            assert_close(
                &actual,
                &expected,
                dtype,
                &format!("layernorm bias={with_bias}"),
            );
        }
    }
    // Exact in-place alias is allowed.
    for dtype in DTYPES {
        let buffer = env.upload_f32(&values, dtype);
        let weight = env.upload_f32(&weight_values, dtype);
        let bias = env.upload_f32(&bias_values, dtype);
        let mut args = KestrelVisionLayernormArgs::new();
        args.input = env.view(buffer, dtype, &[rows as u64, cols as u64]);
        args.weight = env.view(weight, dtype, &[cols as u64]);
        args.bias = env.view(bias, dtype, &[cols as u64]);
        args.out = env.view(buffer, dtype, &[rows as u64, cols as u64]);
        args.rows = rows as u32;
        args.cols = cols as u32;
        args.eps = eps;
        expect_status(
            unsafe { call(env.ctx, env.stream, &args) },
            KESTREL_OK,
            "layernorm in-place",
        );
        let expected =
            layernorm_expected(&values, &weight_values, Some(&bias_values), rows, cols, eps);
        let actual = env.read_f32(buffer, rows * cols, dtype);
        assert_close(&actual, &expected, dtype, "layernorm in-place");
    }
}

#[test]
fn layernorm_validates_args_aliases_and_dtypes() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.layernorm.expect("layernorm");
    let input = env.upload_f32(&pattern(8, 1), F32);
    let weight = env.upload_f32(&pattern(4, 2), F32);
    let out = env.alloc_buffer(8 * 4);
    let mut args = KestrelVisionLayernormArgs::new();
    args.input = env.view(input, F32, &[2, 4]);
    args.weight = env.view(weight, F32, &[4]);
    args.out = env.view(out, F32, &[2, 4]);
    args.rows = 2;
    args.cols = 4;
    args.eps = 1e-5;

    let mut bad = args;
    bad.flags = 1;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "layernorm flags",
    );
    let mut bad = args;
    bad.eps = -1.0;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "layernorm negative eps",
    );
    let mut bad = args;
    bad.eps = f32::NAN;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "layernorm nan eps",
    );
    let mut bad = args;
    bad.cols = 0;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "layernorm zero cols",
    );
    let mut bad = args;
    bad.bias = env.view(weight, F16, &[4]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "layernorm bias dtype mismatch",
    );
    let mut bad = args;
    bad.input = env.view(input, KESTREL_DTYPE_INT32, &[2, 4]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED,
        "layernorm non-float input",
    );
    let mut bad = args;
    bad.weight = env.view(weight, F32, &[2, 2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "layernorm weight shape",
    );
    let mut bad = args;
    bad.out = env.view(weight, F32, &[4]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "layernorm out overlaps weight",
    );
    let overlap_buffer = env.upload_f32(&pattern(12, 4), F32);
    let mut bad = args;
    bad.input = env.view_offset(overlap_buffer, F32, &[2, 4], 0);
    bad.out = env.view_offset(overlap_buffer, F32, &[2, 4], 4);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "layernorm partial alias",
    );
    let mut bad = args;
    bad.input = empty_tensor_view();
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "layernorm missing input",
    );
}

#[test]
fn gelu_matches_both_modes_and_supports_in_place() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.gelu.expect("gelu");
    let values = vec![
        -3.0f32, -1.5, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 1.5, 3.0, 6.0,
    ];
    for dtype in DTYPES {
        for tanh_mode in [false, true] {
            let input = env.upload_f32(&values, dtype);
            let out = env.alloc_buffer((values.len() * 4) as u64);
            let mut args = KestrelVisionGeluArgs::new();
            args.flags = if tanh_mode {
                KESTREL_VISION_GELU_FLAG_TANH
            } else {
                0
            };
            args.input = env.view(input, dtype, &[values.len() as u64]);
            args.out = env.view(out, dtype, &[values.len() as u64]);
            args.count = values.len() as u32;
            expect_status(
                unsafe { call(env.ctx, env.stream, &args) },
                KESTREL_OK,
                "gelu",
            );
            let expected: Vec<f32> = values
                .iter()
                .map(|&value| {
                    let x = f64::from(value);
                    if tanh_mode {
                        let inner =
                            (2.0 / core::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
                        (0.5 * x * (1.0 + inner.tanh())) as f32
                    } else {
                        (0.5 * x * (1.0 + erf_f64(x / core::f64::consts::SQRT_2))) as f32
                    }
                })
                .collect();
            let actual = env.read_f32(out, values.len(), dtype);
            assert_close(&actual, &expected, dtype, &format!("gelu tanh={tanh_mode}"));
        }
        // Exact in-place alias.
        let buffer = env.upload_f32(&values, dtype);
        let mut args = KestrelVisionGeluArgs::new();
        args.input = env.view(buffer, dtype, &[values.len() as u64]);
        args.out = env.view(buffer, dtype, &[values.len() as u64]);
        args.count = values.len() as u32;
        expect_status(
            unsafe { call(env.ctx, env.stream, &args) },
            KESTREL_OK,
            "gelu in-place",
        );
        let actual = env.read_f32(buffer, values.len(), dtype);
        let expected: Vec<f32> = values
            .iter()
            .map(|&value| {
                let x = f64::from(value);
                (0.5 * x * (1.0 + erf_f64(x / core::f64::consts::SQRT_2))) as f32
            })
            .collect();
        assert_close(&actual, &expected, dtype, "gelu in-place");
    }
}

#[test]
fn gelu_validates_args_shapes_and_overlap() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.gelu.expect("gelu");
    let input = env.upload_f32(&pattern(8, 1), F32);
    let out = env.alloc_buffer(8 * 4);
    let mut args = KestrelVisionGeluArgs::new();
    args.input = env.view(input, F32, &[2, 4]);
    args.out = env.view(out, F32, &[2, 4]);
    args.count = 8;
    let mut bad = args;
    bad.flags = 2;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gelu unknown flag",
    );
    let mut bad = args;
    bad.count = 7;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gelu count mismatch",
    );
    let mut bad = args;
    bad.out = env.view(out, F32, &[4, 2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gelu shape mismatch",
    );
    let mut bad = args;
    bad.input = env.view(input, KESTREL_DTYPE_INT32, &[2, 4]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED,
        "gelu non-float input",
    );
    let overlap = env.upload_f32(&pattern(12, 2), F32);
    let mut bad = args;
    bad.input = env.view_offset(overlap, F32, &[8], 0);
    bad.out = env.view_offset(overlap, F32, &[8], 4);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gelu partial alias",
    );
    let mut bad = args;
    bad.struct_size = (size_of::<KestrelVisionGeluArgs>() - 4) as u32;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "gelu short struct",
    );
}

fn rope_expected(
    values: &[f32],
    cos: &[f32],
    sin: &[f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    neox: bool,
) -> Vec<f32> {
    let mut out = values.to_vec();
    let half = head_dim / 2;
    for token in 0..tokens {
        for head in 0..heads {
            let base = (token * heads + head) * head_dim;
            for pair in 0..half {
                let c = f64::from(cos[token * half + pair]);
                let s = f64::from(sin[token * half + pair]);
                let (off0, off1) = if neox {
                    (base + pair, base + pair + half)
                } else {
                    (base + pair * 2, base + pair * 2 + 1)
                };
                let x0 = f64::from(values[off0]);
                let x1 = f64::from(values[off1]);
                out[off0] = (x0 * c - x1 * s) as f32;
                out[off1] = (x1 * c + x0 * s) as f32;
            }
        }
    }
    out
}

#[test]
fn rope_2d_rotates_q_and_k_for_both_styles_and_dtypes() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.rope_2d.expect("rope_2d");
    let tokens = 3usize;
    let q_heads = 2usize;
    let k_heads = 1usize;
    let head_dim = 4usize;
    let half = head_dim / 2;
    let q_values = pattern(tokens * q_heads * head_dim, 1);
    let k_values = pattern(tokens * k_heads * head_dim, 2);
    let cos_values: Vec<f32> = (0..tokens * half)
        .map(|index| ((index * 5 + 1) % 13) as f32 * 0.1 - 0.6)
        .collect();
    let sin_values: Vec<f32> = (0..tokens * half)
        .map(|index| ((index * 3 + 2) % 11) as f32 * 0.1 - 0.5)
        .collect();
    for dtype in DTYPES {
        for neox in [false, true] {
            let q = env.upload_f32(&q_values, dtype);
            let k = env.upload_f32(&k_values, dtype);
            let cos = env.upload_f32(&cos_values, F32);
            let sin = env.upload_f32(&sin_values, F32);
            let mut args = KestrelVisionRope2dArgs::new();
            args.flags = if neox {
                KESTREL_VISION_ROPE_FLAG_NEOX
            } else {
                0
            };
            args.q = env.view(q, dtype, &[tokens as u64, (q_heads * head_dim) as u64]);
            args.k = env.view(k, dtype, &[tokens as u64, (k_heads * head_dim) as u64]);
            args.cos = env.view(cos, F32, &[tokens as u64, half as u64]);
            args.sin = env.view(sin, F32, &[tokens as u64, half as u64]);
            args.tokens = tokens as u32;
            args.num_q_heads = q_heads as u32;
            args.num_kv_heads = k_heads as u32;
            args.head_dim = head_dim as u32;
            expect_status(
                unsafe { call(env.ctx, env.stream, &args) },
                KESTREL_OK,
                "rope_2d",
            );
            let expected_q = rope_expected(
                &q_values,
                &cos_values,
                &sin_values,
                tokens,
                q_heads,
                head_dim,
                neox,
            );
            let expected_k = rope_expected(
                &k_values,
                &cos_values,
                &sin_values,
                tokens,
                k_heads,
                head_dim,
                neox,
            );
            let actual_q = env.read_f32(q, q_values.len(), dtype);
            let actual_k = env.read_f32(k, k_values.len(), dtype);
            assert_close(
                &actual_q,
                &expected_q,
                dtype,
                &format!("rope q neox={neox}"),
            );
            assert_close(
                &actual_k,
                &expected_k,
                dtype,
                &format!("rope k neox={neox}"),
            );
        }
    }
}

#[test]
fn rope_2d_validates_args_and_tables() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.rope_2d.expect("rope_2d");
    let tokens = 2usize;
    let q_heads = 2usize;
    let k_heads = 1usize;
    let head_dim = 4usize;
    let q = env.upload_f32(&pattern(tokens * q_heads * head_dim, 1), F32);
    let k = env.upload_f32(&pattern(tokens * k_heads * head_dim, 2), F32);
    let cos = env.upload_f32(&vec![1.0; tokens * 2], F32);
    let sin = env.upload_f32(&vec![0.0; tokens * 2], F32);
    let mut args = KestrelVisionRope2dArgs::new();
    args.q = env.view(q, F32, &[tokens as u64, (q_heads * head_dim) as u64]);
    args.k = env.view(k, F32, &[tokens as u64, (k_heads * head_dim) as u64]);
    args.cos = env.view(cos, F32, &[tokens as u64, 2]);
    args.sin = env.view(sin, F32, &[tokens as u64, 2]);
    args.tokens = tokens as u32;
    args.num_q_heads = q_heads as u32;
    args.num_kv_heads = k_heads as u32;
    args.head_dim = head_dim as u32;

    let mut bad = args;
    bad.flags = 2;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "rope unknown flag",
    );
    let mut bad = args;
    bad.head_dim = 2;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "rope head_dim not multiple of 4",
    );
    let mut bad = args;
    bad.num_q_heads = 0;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "rope zero heads",
    );
    let mut bad = args;
    bad.cos = env.view(cos, F16, &[tokens as u64, 2]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "rope cos dtype",
    );
    let mut bad = args;
    bad.k = env.view(k, F16, &[tokens as u64, (k_heads * head_dim) as u64]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "rope q/k dtype mismatch",
    );
    let mut bad = args;
    bad.k = env.view(q, F32, &[tokens as u64, (k_heads * head_dim) as u64]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "rope q/k overlap",
    );
    let mut bad = args;
    bad.q = env.view(
        q,
        KESTREL_DTYPE_INT32,
        &[tokens as u64, (q_heads * head_dim) as u64],
    );
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED,
        "rope non-float q",
    );
    let mut bad = args;
    bad.tokens = 1;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "rope tokens mismatch",
    );
}
