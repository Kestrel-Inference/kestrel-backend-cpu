use kestrel_backend_abi::*;

use crate::handles::{
    MAGIC_CONTEXT, MAGIC_STREAM, MAGIC_WEIGHT, RefContext, RefPreparedWeight, RefStream,
    validate_magic,
};
use crate::util::try_vec_f32;
use crate::view::ViewRef;

mod elementwise;
mod gdn;
mod hc;
mod math;
mod moe;
mod moe_offload;
mod ple;
mod qsa_attention;
mod qsa_indexer;
mod router;

pub(crate) use elementwise::api_sigmoid_mul;
pub(crate) use gdn::api_gdn_core;
pub(crate) use hc::{api_hyper_connection_post, api_hyper_connection_pre};
pub(crate) use moe::api_moe_forward;
#[cfg(test)]
pub(crate) use moe_offload::expert_pool_slot_snapshot;
pub(crate) use moe_offload::{
    RefExpertPool, api_expert_pool_create, api_expert_pool_destroy, api_expert_pool_upload,
    api_expert_pool_upload_batch, api_moe_forward_cached, api_moe_route, pool_ref,
};
pub(crate) use ple::{api_ple_forward, api_ple_forward_embedded};
pub(crate) use qsa_attention::api_qsa_attention;
pub(crate) use qsa_indexer::api_qsa_indexer;

pub(crate) struct WeightRef<'a> {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    weight: &'a RefPreparedWeight,
}

impl WeightRef<'_> {
    pub(crate) fn dot_row_f64(&self, row: usize, x: &[f32]) -> Result<f64, KestrelStatus> {
        self.weight.dot_row_f64(row, x)
    }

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

pub(crate) unsafe fn validate_context_stream(
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
) -> Result<(), KestrelStatus> {
    unsafe { validate_magic(context.cast::<RefContext>(), MAGIC_CONTEXT)? };
    unsafe { validate_magic(stream.cast::<RefStream>(), MAGIC_STREAM)? };
    Ok(())
}

pub(crate) fn expect_view_shape(view: &ViewRef, expected: &[u64]) -> Result<(), KestrelStatus> {
    if view.rank() != expected.len()
        || view
            .shape()
            .iter()
            .zip(expected.iter())
            .any(|(actual, wanted)| actual != wanted)
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(())
}

pub(crate) fn to_usize(value: u64) -> Result<usize, KestrelStatus> {
    usize::try_from(value).map_err(|_| KESTREL_ERR_INVALID_ARG)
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
