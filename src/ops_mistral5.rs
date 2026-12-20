use core::mem::size_of;

use kestrel_backend_abi::{
    KESTREL_ERR_INVALID_ARG, KESTREL_ERR_OUT_OF_MEMORY, KESTREL_OK, KestrelContext,
    KestrelPreparedWeight, KestrelStatus, KestrelStream,
};

use crate::util::{guard, try_vec_f32};

mod attention;
mod gdp;
mod indexer;
pub(crate) mod math;
mod moe;
mod moe_cached;
mod moe_route;
mod wide;

pub(crate) use attention::api_dsa_attention;
pub(crate) use gdp::api_gdp;
pub(crate) use indexer::api_dsa_indexer;
pub(crate) use moe::api_latent_moe;
pub(crate) use moe_cached::api_latent_moe_cached;
pub(crate) use moe_route::api_latent_moe_route;
pub(crate) use wide::{api_clamped_relu2, api_wide_read, api_wide_write};

use crate::view::ViewRef;

pub(super) unsafe fn validate_context_stream(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
) -> Result<(), KestrelStatus> {
    unsafe { crate::ops_qwen4::validate_context_stream(context, stream) }
}

pub(super) fn expect_view_shape(view: &ViewRef, expected: &[u64]) -> Result<(), KestrelStatus> {
    crate::ops_qwen4::expect_view_shape(view, expected)
}

pub(super) fn to_usize(value: u64) -> Result<usize, KestrelStatus> {
    crate::ops_qwen4::to_usize(value)
}

pub(super) struct M5WeightRef<'a> {
    pub(super) rows: usize,
    pub(super) cols: usize,
    weight: &'a crate::handles::RefPreparedWeight,
}

impl M5WeightRef<'_> {
    pub(super) fn dot_row_f64(&self, row: usize, x: &[f32]) -> Result<f64, KestrelStatus> {
        self.weight.dot_row_f64(row, x)
    }

    pub(super) fn matmul_rows(&self, a: &[f32], a_rows: usize) -> Result<Vec<f32>, KestrelStatus> {
        let k = self.cols;
        let a_len = a_rows.checked_mul(k).ok_or(KESTREL_ERR_INVALID_ARG)?;
        if a.len() != a_len {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let out_len = a_rows
            .checked_mul(self.rows)
            .ok_or(KESTREL_ERR_OUT_OF_MEMORY)?;
        let mut out = try_vec_f32(out_len)?;
        for row in 0..a_rows {
            let start = row.checked_mul(k).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let end = start.checked_add(k).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let a_row = a.get(start..end).ok_or(KESTREL_ERR_INVALID_ARG)?;
            for col in 0..self.rows {
                let value = self.dot_row_f64(col, a_row)? as f32;
                let out_index = row
                    .checked_mul(self.rows)
                    .and_then(|base| base.checked_add(col))
                    .ok_or(KESTREL_ERR_INVALID_ARG)?;
                *out.get_mut(out_index).ok_or(KESTREL_ERR_INVALID_ARG)? = value;
            }
        }
        Ok(out)
    }
}

pub(super) unsafe fn weight_ref<'a>(
    ptr: *mut KestrelPreparedWeight,
) -> Result<M5WeightRef<'a>, KestrelStatus> {
    if ptr.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let weight_ptr = ptr.cast::<crate::handles::RefPreparedWeight>();
    unsafe { crate::handles::validate_magic(weight_ptr, crate::handles::MAGIC_WEIGHT)? };
    let weight = unsafe { &*weight_ptr };
    let rows = to_usize(weight.shape[0])?;
    let cols = to_usize(weight.shape[1])?;
    if rows == 0 || cols == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if let Some(native) = weight.native_matrix() {
        if native.rows != rows || native.cols != cols {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    } else if let Some(nvfp4) = weight.nvfp4_matrix() {
        if nvfp4.rows != rows || nvfp4.cols != cols {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    } else {
        let expected = rows.checked_mul(cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
        if weight.values.len() != expected {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
    }
    Ok(M5WeightRef { rows, cols, weight })
}

pub(super) fn expect_weight_shape(
    weight: &M5WeightRef<'_>,
    rows: u64,
    cols: u64,
) -> Result<(), KestrelStatus> {
    if weight.rows != to_usize(rows)? || weight.cols != to_usize(cols)? {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(())
}

pub(super) fn check_args_header<T>(
    args: *const T,
    struct_size: u32,
    flags: u32,
    allowed_flags: u32,
) -> Result<(), KestrelStatus> {
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if (struct_size as usize) < size_of::<T>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if flags & !allowed_flags != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(())
}

pub(super) fn round_cache_value(value: f32, dtype: u32) -> f32 {
    math::round_to_dtype(value, dtype)
}

pub(super) fn api_guard<F>(body: F) -> KestrelStatus
where
    F: FnOnce() -> Result<(), KestrelStatus>,
{
    guard(|| match body() {
        Ok(()) => KESTREL_OK,
        Err(status) => status,
    })
}
