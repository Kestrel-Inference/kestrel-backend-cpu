use crate::dtype::round_f32;
use kestrel_backend_abi::*;
use kestrel_vision_ext::*;

use crate::dtype::{require_dtype, require_float_dtype};
use crate::util::try_vec_f32;
use crate::view::{parse_required_view, parse_view};

use super::{
    check_header, erf_f64, exact_view_alias, expect_shape, guard_impl, require_float_compute_views,
    require_owned, to_usize, validate_session,
};

const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;

fn normalize_patchify_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionNormalizePatchifyArgs,
) -> Result<(), KestrelStatus> {
    validate_session(context, stream)?;
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_header::<KestrelVisionNormalizePatchifyArgs>(
        args_ref.struct_size,
        args_ref.flags,
        KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST | KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER,
    )?;
    let src = unsafe { parse_required_view(&args_ref.src)? };
    let dst = unsafe { parse_required_view(&args_ref.dst)? };
    require_owned(&src, context)?;
    require_owned(&dst, context)?;
    require_dtype(&src, KESTREL_DTYPE_UINT8)?;
    require_float_dtype(&dst)?;
    let num_patches = u64::from(args_ref.num_patches);
    let patch_size = u64::from(args_ref.patch_size);
    let temporal = u64::from(args_ref.temporal_patch_size);
    let patch_dim = u64::from(args_ref.patch_dim);
    if patch_size == 0 || temporal == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let expected_dim = temporal
        .checked_mul(patch_size)
        .and_then(|value| value.checked_mul(patch_size))
        .and_then(|value| value.checked_mul(3))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if patch_dim != expected_dim || patch_dim == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rows = [num_patches, patch_dim];
    expect_shape(&src, &rows)?;
    expect_shape(&dst, &rows)?;
    for channel in 0..3 {
        if !args_ref.mean[channel].is_finite()
            || !args_ref.std[channel].is_finite()
            || args_ref.std[channel] <= 0.0
        {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    if dst.overlaps(&src) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if num_patches == 0 {
        return Ok(());
    }
    let num_patches_usize = to_usize(num_patches)?;
    let patch_size_usize = to_usize(patch_size)?;
    let temporal_usize = to_usize(temporal)?;
    let patch_dim_usize = to_usize(patch_dim)?;
    let total = to_usize(
        num_patches
            .checked_mul(patch_dim)
            .ok_or(KESTREL_ERR_INVALID_ARG)?,
    )?;
    let src_bytes = src.u8_slice()?;
    if src_bytes.len() != total {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut out = try_vec_f32(total)?;
    let channel_first = args_ref.flags & KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST != 0;
    let temporal_inner = args_ref.flags & KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER != 0;
    let pixels_per_patch = temporal_usize
        .checked_mul(patch_size_usize)
        .and_then(|value| value.checked_mul(patch_size_usize))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let mean = args_ref.mean.map(f64::from);
    let std = args_ref.std.map(f64::from);
    for patch in 0..num_patches_usize {
        let patch_base = patch * patch_dim_usize;
        for t in 0..temporal_usize {
            for dy in 0..patch_size_usize {
                for dx in 0..patch_size_usize {
                    let spatial = dy * patch_size_usize + dx;
                    let pixel = t * patch_size_usize * patch_size_usize + spatial;
                    for channel in 0..3 {
                        let byte = src_bytes[patch_base + pixel * 3 + channel];
                        let normalized = (f64::from(byte) / 255.0 - mean[channel]) / std[channel];
                        let offset = match (channel_first, temporal_inner) {
                            (false, false) => pixel * 3 + channel,
                            (false, true) => (spatial * temporal_usize + t) * 3 + channel,
                            (true, false) => channel * pixels_per_patch + pixel,
                            (true, true) => {
                                channel * pixels_per_patch + spatial * temporal_usize + t
                            }
                        };
                        out[patch_base + offset] = round_f32(normalized);
                    }
                }
            }
        }
    }
    dst.write_f32(&out)
}

fn layernorm_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionLayernormArgs,
) -> Result<(), KestrelStatus> {
    validate_session(context, stream)?;
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_header::<KestrelVisionLayernormArgs>(args_ref.struct_size, args_ref.flags, 0)?;
    let input = unsafe { parse_required_view(&args_ref.input)? };
    let weight = unsafe { parse_required_view(&args_ref.weight)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    let bias = unsafe { parse_view(&args_ref.bias)? };
    require_owned(&input, context)?;
    require_owned(&weight, context)?;
    require_owned(&out, context)?;
    if let Some(bias) = bias.as_ref() {
        require_owned(bias, context)?;
    }
    let dtype = require_float_compute_views(&[&input, &weight, &out])?;
    if let Some(bias) = bias.as_ref() {
        require_float_dtype(bias)?;
        if bias.dtype() != dtype {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    let rows = u64::from(args_ref.rows);
    let cols = u64::from(args_ref.cols);
    if cols == 0
        || !args_ref.eps.is_finite()
        || args_ref.eps < 0.0
        || input.rank() != 2
        || weight.rank() != 1
        || out.rank() != 2
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    expect_shape(&input, &[rows, cols])?;
    expect_shape(&weight, &[cols])?;
    expect_shape(&out, &[rows, cols])?;
    if let Some(bias) = bias.as_ref() {
        if bias.rank() != 1 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        expect_shape(bias, &[cols])?;
    }
    if out.overlaps(&weight) || bias.as_ref().is_some_and(|bias| out.overlaps(bias)) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if out.overlaps(&input) && !exact_view_alias(&args_ref.input, &args_ref.out) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if rows == 0 {
        return Ok(());
    }
    let rows_usize = to_usize(rows)?;
    let cols_usize = to_usize(cols)?;
    let total = rows_usize
        .checked_mul(cols_usize)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let input_values = input.read_f32()?;
    let weight_values = weight.read_f32()?;
    let bias_values = match bias.as_ref() {
        Some(bias) => Some(bias.read_f32()?),
        None => None,
    };
    if input_values.len() != total || weight_values.len() != cols_usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if let Some(values) = bias_values.as_ref()
        && values.len() != cols_usize
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut out_values = try_vec_f32(total)?;
    let eps = f64::from(args_ref.eps);
    let cols_f = cols_usize as f64;
    for row in 0..rows_usize {
        let start = row * cols_usize;
        let input_row = &input_values[start..start + cols_usize];
        let mut sum = 0.0_f64;
        for &value in input_row {
            sum += f64::from(value);
        }
        let mean = sum / cols_f;
        let mut var_sum = 0.0_f64;
        for &value in input_row {
            let diff = f64::from(value) - mean;
            var_sum += diff * diff;
        }
        let inv_std = 1.0 / (var_sum / cols_f + eps).sqrt();
        let out_row = &mut out_values[start..start + cols_usize];
        for col in 0..cols_usize {
            let centered = (f64::from(input_row[col]) - mean) * inv_std;
            let beta = bias_values
                .as_ref()
                .map_or(0.0, |values| f64::from(values[col]));
            out_row[col] = round_f32(centered * f64::from(weight_values[col]) + beta);
        }
    }
    out.write_f32(&out_values)
}

fn gelu_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionGeluArgs,
) -> Result<(), KestrelStatus> {
    validate_session(context, stream)?;
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_header::<KestrelVisionGeluArgs>(
        args_ref.struct_size,
        args_ref.flags,
        KESTREL_VISION_GELU_FLAG_TANH,
    )?;
    let input = unsafe { parse_required_view(&args_ref.input)? };
    let out = unsafe { parse_required_view(&args_ref.out)? };
    require_owned(&input, context)?;
    require_owned(&out, context)?;
    require_float_compute_views(&[&input, &out])?;
    if input.rank() != out.rank() || input.shape() != out.shape() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let count = u64::from(args_ref.count);
    if input.numel() != count || out.numel() != count {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if out.overlaps(&input) && !exact_view_alias(&args_ref.input, &args_ref.out) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if count == 0 {
        return Ok(());
    }
    let mut values = input.read_f32()?;
    let tanh_approx = args_ref.flags & KESTREL_VISION_GELU_FLAG_TANH != 0;
    for value in &mut values {
        let x = f64::from(*value);
        *value = if tanh_approx {
            let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
            round_f32(0.5 * x * (1.0 + inner.tanh()))
        } else {
            round_f32(0.5 * x * (1.0 + erf_f64(x / std::f64::consts::SQRT_2)))
        };
    }
    out.write_f32(&values)
}

fn rope_2d_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionRope2dArgs,
) -> Result<(), KestrelStatus> {
    validate_session(context, stream)?;
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_header::<KestrelVisionRope2dArgs>(
        args_ref.struct_size,
        args_ref.flags,
        KESTREL_VISION_ROPE_FLAG_NEOX,
    )?;
    let q = unsafe { parse_required_view(&args_ref.q)? };
    let k = unsafe { parse_required_view(&args_ref.k)? };
    let cos = unsafe { parse_required_view(&args_ref.cos)? };
    let sin = unsafe { parse_required_view(&args_ref.sin)? };
    require_owned(&q, context)?;
    require_owned(&k, context)?;
    require_owned(&cos, context)?;
    require_owned(&sin, context)?;
    require_float_compute_views(&[&q, &k])?;
    require_dtype(&cos, KESTREL_DTYPE_F32)?;
    require_dtype(&sin, KESTREL_DTYPE_F32)?;
    let tokens = u64::from(args_ref.tokens);
    let num_q_heads = u64::from(args_ref.num_q_heads);
    let num_kv_heads = u64::from(args_ref.num_kv_heads);
    let head_dim = u64::from(args_ref.head_dim);
    if num_q_heads == 0 || num_kv_heads == 0 || head_dim < 4 || !head_dim.is_multiple_of(4) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let q_width = num_q_heads
        .checked_mul(head_dim)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let k_width = num_kv_heads
        .checked_mul(head_dim)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let half_dim = head_dim / 2;
    if q.rank() != 2 || k.rank() != 2 || cos.rank() != 2 || sin.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    expect_shape(&q, &[tokens, q_width])?;
    expect_shape(&k, &[tokens, k_width])?;
    expect_shape(&cos, &[tokens, half_dim])?;
    expect_shape(&sin, &[tokens, half_dim])?;
    if q.overlaps(&k) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    for table in [&cos, &sin] {
        if table.overlaps(&q) || table.overlaps(&k) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    if tokens == 0 {
        return Ok(());
    }
    let tokens_usize = to_usize(tokens)?;
    let q_heads_usize = to_usize(num_q_heads)?;
    let k_heads_usize = to_usize(num_kv_heads)?;
    let head_dim_usize = to_usize(head_dim)?;
    let half_dim_usize = to_usize(half_dim)?;
    let mut q_values = q.read_f32()?;
    let mut k_values = k.read_f32()?;
    let cos_values = cos.read_f32()?;
    let sin_values = sin.read_f32()?;
    let neox = args_ref.flags & KESTREL_VISION_ROPE_FLAG_NEOX != 0;
    let apply = |values: &mut [f32], heads: usize| -> Result<(), KestrelStatus> {
        for token in 0..tokens_usize {
            let cos_base = token * half_dim_usize;
            for head in 0..heads {
                let base = (token * heads + head) * head_dim_usize;
                for pair in 0..half_dim_usize {
                    let c = f64::from(cos_values[cos_base + pair]);
                    let s = f64::from(sin_values[cos_base + pair]);
                    let (off0, off1) = if neox {
                        (base + pair, base + pair + half_dim_usize)
                    } else {
                        (base + pair * 2, base + pair * 2 + 1)
                    };
                    let x0 = f64::from(values[off0]);
                    let x1 = f64::from(values[off1]);
                    values[off0] = round_f32(x0 * c - x1 * s);
                    values[off1] = round_f32(x1 * c + x0 * s);
                }
            }
        }
        Ok(())
    };
    apply(&mut q_values, q_heads_usize)?;
    apply(&mut k_values, k_heads_usize)?;
    q.write_f32(&q_values)?;
    k.write_f32(&k_values)
}

pub(crate) unsafe extern "C" fn api_vision_normalize_patchify(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionNormalizePatchifyArgs,
) -> KestrelStatus {
    guard_impl(|| normalize_patchify_impl(context, stream, args))
}

pub(crate) unsafe extern "C" fn api_vision_layernorm(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionLayernormArgs,
) -> KestrelStatus {
    guard_impl(|| layernorm_impl(context, stream, args))
}

pub(crate) unsafe extern "C" fn api_vision_gelu(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionGeluArgs,
) -> KestrelStatus {
    guard_impl(|| gelu_impl(context, stream, args))
}

pub(crate) unsafe extern "C" fn api_vision_rope_2d(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionRope2dArgs,
) -> KestrelStatus {
    guard_impl(|| rope_2d_impl(context, stream, args))
}
