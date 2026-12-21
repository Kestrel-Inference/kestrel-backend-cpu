// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::*;

use crate::dtype::round_f32;
use crate::handles::{MAGIC_WEIGHT, RefPreparedWeight, validate_magic};
use crate::util::{to_usize, try_vec_f32};

pub(crate) fn dot_f64(a: &[f32], b: &[f32]) -> Result<f64, KestrelStatus> {
    if a.len() != b.len() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut sum = 0.0f64;
    for (&left, &right) in a.iter().zip(b.iter()) {
        sum += f64::from(left) * f64::from(right);
    }
    Ok(sum)
}

pub(crate) struct WeightRef<'a> {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    weight: &'a RefPreparedWeight,
}

/// A resident weight and an expert-pool slot expose the same projection.
/// Each output is accumulated in f64 and rounded once to the compute row.
pub(crate) trait RowProjection {
    fn dot_row(&self, row: usize, input: &[f32]) -> Result<f32, KestrelStatus>;
}

impl RowProjection for WeightRef<'_> {
    fn dot_row(&self, row: usize, x: &[f32]) -> Result<f32, KestrelStatus> {
        self.weight.dot_row_f64(row, x).map(round_f32)
    }
}

impl WeightRef<'_> {
    pub(crate) fn write_row_f32(&self, row: usize, out: &mut [f32]) -> Result<(), KestrelStatus> {
        self.weight.write_row_f32(row, out)
    }

    /// Computes `a [a_rows, cols] @ weight^T` where weight is [rows, cols].
    pub(crate) fn matmul_rows(&self, a: &[f32], a_rows: usize) -> Result<Vec<f32>, KestrelStatus> {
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
                let value = self.dot_row(col, a_row)?;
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

pub(crate) unsafe fn weight_ref<'a>(
    ptr: *mut KestrelPreparedWeight,
) -> Result<WeightRef<'a>, KestrelStatus> {
    if ptr.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let weight_ptr = ptr.cast::<RefPreparedWeight>();
    unsafe { validate_magic(weight_ptr, MAGIC_WEIGHT)? };
    let weight = unsafe { &*weight_ptr };
    let rows = to_usize(weight.shape[0])?;
    let cols = to_usize(weight.shape[1])?;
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
    Ok(WeightRef { rows, cols, weight })
}

pub(crate) fn expect_weight_shape(
    weight: &WeightRef<'_>,
    rows: u64,
    cols: u64,
) -> Result<(), KestrelStatus> {
    let rows_usize = to_usize(rows)?;
    let cols_usize = to_usize(cols)?;
    if weight.rows != rows_usize || weight.cols != cols_usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(())
}
