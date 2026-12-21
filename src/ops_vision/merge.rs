use std::collections::HashSet;

use kestrel_backend_abi::*;
use kestrel_vision_ext::*;

use crate::dtype::require_dtype;
use crate::util::try_vec_f32;
use crate::view::parse_required_view;

use super::{
    check_header, expect_shape, guard_impl, require_float_compute_views, require_owned, to_usize,
    validate_session,
};

struct SpatialMergeDims {
    num_images: usize,
    num_patches: usize,
    hidden_size: usize,
    merge_size: usize,
    merge_squared: usize,
    total_merged: usize,
    cu_seqlens: Vec<i64>,
    grid_hw: Vec<i32>,
}

fn validate_spatial_merge(
    args: &KestrelVisionSpatialMergeArgs,
    input: &crate::view::ViewRef,
    output: &crate::view::ViewRef,
    grid_hw: &crate::view::ViewRef,
    cu_seqlens: &crate::view::ViewRef,
) -> Result<SpatialMergeDims, KestrelStatus> {
    let num_images = u64::from(args.num_images);
    let num_patches = u64::from(args.num_patches);
    let hidden_size = u64::from(args.hidden_size);
    let merge_size = u64::from(args.merge_size);
    if hidden_size == 0 || merge_size == 0 || num_images > u64::from(u32::MAX) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let merge_squared = merge_size
        .checked_mul(merge_size)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if !num_patches.is_multiple_of(merge_squared) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let total_merged = num_patches / merge_squared;
    let out_width = hidden_size
        .checked_mul(merge_squared)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if input.rank() != 2 || output.rank() != 2 || grid_hw.rank() != 2 || cu_seqlens.rank() != 1 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    expect_shape(input, &[num_patches, hidden_size])?;
    expect_shape(output, &[total_merged, out_width])?;
    expect_shape(grid_hw, &[num_images, 2])?;
    expect_shape(cu_seqlens, &[num_images + 1])?;
    let cu = cu_seqlens.read_i32()?;
    let grids = grid_hw.read_i32()?;
    if cu.len() != to_usize(num_images)? + 1 || grids.len() != to_usize(num_images)? * 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if cu[0] != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let num_patches_i64 =
        i64::from(i32::try_from(num_patches).map_err(|_| KESTREL_ERR_INVALID_ARG)?);
    if i64::from(cu[cu.len() - 1]) != num_patches_i64 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let merge_i64 = i64::from(i32::try_from(merge_size).map_err(|_| KESTREL_ERR_INVALID_ARG)?);
    let images = to_usize(num_images)?;
    for image in 0..images {
        let start = cu[image];
        let end = cu[image + 1];
        if end < start || start < 0 || i64::from(end) > num_patches_i64 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let height = i64::from(grids[image * 2]);
        let width = i64::from(grids[image * 2 + 1]);
        if height <= 0 || width <= 0 || height % merge_i64 != 0 || width % merge_i64 != 0 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let patch_count = height.checked_mul(width).ok_or(KESTREL_ERR_INVALID_ARG)?;
        if patch_count != i64::from(end - start) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    Ok(SpatialMergeDims {
        num_images: images,
        num_patches: to_usize(num_patches)?,
        hidden_size: to_usize(hidden_size)?,
        merge_size: to_usize(merge_size)?,
        merge_squared: to_usize(merge_squared)?,
        total_merged: to_usize(total_merged)?,
        cu_seqlens: cu.iter().map(|&value| i64::from(value)).collect(),
        grid_hw: grids,
    })
}

fn spatial_merge_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionSpatialMergeArgs,
) -> Result<(), KestrelStatus> {
    validate_session(context, stream)?;
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_header::<KestrelVisionSpatialMergeArgs>(
        args_ref.struct_size,
        args_ref.flags,
        KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE,
    )?;
    let input = unsafe { parse_required_view(&args_ref.input)? };
    let output = unsafe { parse_required_view(&args_ref.output)? };
    let grid_hw = unsafe { parse_required_view(&args_ref.grid_hw)? };
    let cu_seqlens = unsafe { parse_required_view(&args_ref.cu_seqlens)? };
    require_owned(&input, context)?;
    require_owned(&output, context)?;
    require_owned(&grid_hw, context)?;
    require_owned(&cu_seqlens, context)?;
    require_float_compute_views(&[&input, &output])?;
    require_dtype(&grid_hw, KESTREL_DTYPE_INT32)?;
    require_dtype(&cu_seqlens, KESTREL_DTYPE_INT32)?;
    let dims = validate_spatial_merge(args_ref, &input, &output, &grid_hw, &cu_seqlens)?;
    if output.overlaps(&input) || output.overlaps(&grid_hw) || output.overlaps(&cu_seqlens) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if dims.num_patches == 0 {
        return Ok(());
    }
    let input_values = input.read_f32()?;
    let out_width = dims
        .hidden_size
        .checked_mul(dims.merge_squared)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let out_total = dims
        .total_merged
        .checked_mul(out_width)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if input_values.len() != dims.num_patches * dims.hidden_size {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut out_values = try_vec_f32(out_total)?;
    let pixel_shuffle = args_ref.flags & KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE != 0;
    let merge = dims.merge_size;
    let mut out_row = 0usize;
    for image in 0..dims.num_images {
        let grid_h =
            to_usize(u64::try_from(dims.grid_hw[image * 2]).map_err(|_| KESTREL_ERR_INVALID_ARG)?)?;
        let grid_w = to_usize(
            u64::try_from(dims.grid_hw[image * 2 + 1]).map_err(|_| KESTREL_ERR_INVALID_ARG)?,
        )?;
        let img_start =
            to_usize(u64::try_from(dims.cu_seqlens[image]).map_err(|_| KESTREL_ERR_INVALID_ARG)?)?;
        for bh in 0..grid_h / merge {
            for bw in 0..grid_w / merge {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let sub = mh * merge + mw;
                        let src_patch = img_start + (bh * merge + mh) * grid_w + (bw * merge + mw);
                        let src_base = src_patch
                            .checked_mul(dims.hidden_size)
                            .ok_or(KESTREL_ERR_INVALID_ARG)?;
                        if src_base + dims.hidden_size > input_values.len()
                            || out_row >= dims.total_merged
                        {
                            return Err(KESTREL_ERR_INVALID_ARG);
                        }
                        for channel in 0..dims.hidden_size {
                            let value = input_values[src_base + channel];
                            let dst_index = if pixel_shuffle {
                                out_row * out_width + channel * dims.merge_squared + sub
                            } else {
                                out_row * out_width + sub * dims.hidden_size + channel
                            };
                            out_values[dst_index] = value;
                        }
                    }
                }
                out_row += 1;
            }
        }
    }
    if out_row != dims.total_merged {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    output.write_f32(&out_values)
}

fn row_gather_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionRowGatherArgs,
) -> Result<(), KestrelStatus> {
    validate_session(context, stream)?;
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_header::<KestrelVisionRowGatherArgs>(
        args_ref.struct_size,
        args_ref.flags,
        KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE,
    )?;
    let src = unsafe { parse_required_view(&args_ref.src)? };
    let indices = unsafe { parse_required_view(&args_ref.indices)? };
    let dst = unsafe { parse_required_view(&args_ref.dst)? };
    require_owned(&src, context)?;
    require_owned(&indices, context)?;
    require_owned(&dst, context)?;
    require_float_compute_views(&[&src, &dst])?;
    require_dtype(&indices, KESTREL_DTYPE_INT32)?;
    if src.rank() != 2 || indices.rank() != 1 || dst.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let rows = src.shape()[0];
    let cols = src.shape()[1];
    let out_rows = indices.shape()[0];
    if cols == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    expect_shape(&dst, &[out_rows, cols])?;
    if dst.overlaps(&src) || dst.overlaps(&indices) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let index_values = indices.read_i32()?;
    let zero_negative = args_ref.flags & KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE != 0;
    for &index in &index_values {
        if index < 0 {
            if !zero_negative {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            continue;
        }
        if u64::from(index as u32) >= rows {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    if out_rows == 0 {
        return Ok(());
    }
    let rows_usize = to_usize(rows)?;
    let cols_usize = to_usize(cols)?;
    let out_rows_usize = to_usize(out_rows)?;
    let total = out_rows_usize
        .checked_mul(cols_usize)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let src_values = src.read_f32()?;
    if src_values.len() != rows_usize * cols_usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut out_values = try_vec_f32(total)?;
    for (row, &index) in index_values.iter().enumerate() {
        if index < 0 {
            continue;
        }
        let src_row = to_usize(u64::from(index as u32))?;
        let src_base = src_row * cols_usize;
        let dst_base = row * cols_usize;
        out_values[dst_base..dst_base + cols_usize]
            .copy_from_slice(&src_values[src_base..src_base + cols_usize]);
    }
    dst.write_f32(&out_values)
}

fn scatter_embed_impl(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionScatterEmbedArgs,
) -> Result<(), KestrelStatus> {
    validate_session(context, stream)?;
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let args_ref = unsafe { &*args };
    check_header::<KestrelVisionScatterEmbedArgs>(
        args_ref.struct_size,
        args_ref.flags,
        KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES,
    )?;
    let src = unsafe { parse_required_view(&args_ref.src)? };
    let positions = unsafe { parse_required_view(&args_ref.positions)? };
    let dst = unsafe { parse_required_view(&args_ref.dst)? };
    require_owned(&src, context)?;
    require_owned(&positions, context)?;
    require_owned(&dst, context)?;
    require_float_compute_views(&[&src, &dst])?;
    require_dtype(&positions, KESTREL_DTYPE_INT32)?;
    let count = u64::from(args_ref.count);
    let tokens = u64::from(args_ref.tokens);
    let hidden = u64::from(args_ref.hidden_size);
    if hidden == 0 || src.rank() != 2 || positions.rank() != 1 || dst.rank() != 2 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    expect_shape(&src, &[count, hidden])?;
    expect_shape(&positions, &[count])?;
    expect_shape(&dst, &[tokens, hidden])?;
    if dst.overlaps(&src) || dst.overlaps(&positions) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let position_values = positions.read_i32()?;
    let allow_duplicates = args_ref.flags & KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES != 0;
    let mut seen: HashSet<usize> = HashSet::new();
    if !allow_duplicates {
        let count_usize = to_usize(count)?;
        seen.try_reserve(count_usize)
            .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
    }
    let mut has_valid_write = false;
    for &position in &position_values {
        if position < 0 {
            continue;
        }
        if u64::from(position as u32) >= tokens {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        has_valid_write = true;
        if !allow_duplicates && !seen.insert(position as usize) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    if count == 0 || !has_valid_write {
        return Ok(());
    }
    let count_usize = to_usize(count)?;
    let tokens_usize = to_usize(tokens)?;
    let hidden_usize = to_usize(hidden)?;
    let src_total = count_usize
        .checked_mul(hidden_usize)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let dst_total = tokens_usize
        .checked_mul(hidden_usize)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let src_values = src.read_f32()?;
    let mut out_values = dst.read_f32()?;
    if src_values.len() != src_total || out_values.len() != dst_total {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    for (source_row, &position) in position_values.iter().enumerate() {
        if position < 0 {
            continue;
        }
        let dst_row = to_usize(u64::from(position as u32))?;
        let src_base = source_row * hidden_usize;
        let dst_base = dst_row * hidden_usize;
        out_values[dst_base..dst_base + hidden_usize]
            .copy_from_slice(&src_values[src_base..src_base + hidden_usize]);
    }
    dst.write_f32(&out_values)
}

pub(crate) unsafe extern "C" fn api_vision_spatial_merge(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionSpatialMergeArgs,
) -> KestrelStatus {
    guard_impl(|| spatial_merge_impl(context, stream, args))
}

pub(crate) unsafe extern "C" fn api_vision_row_gather(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionRowGatherArgs,
) -> KestrelStatus {
    guard_impl(|| row_gather_impl(context, stream, args))
}

pub(crate) unsafe extern "C" fn api_vision_scatter_embed(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    args: *const KestrelVisionScatterEmbedArgs,
) -> KestrelStatus {
    guard_impl(|| scatter_embed_impl(context, stream, args))
}
