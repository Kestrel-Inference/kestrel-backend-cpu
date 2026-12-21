use crate::dtype::round_to_dtype as round_cache_value;
use crate::handles::validate_context_stream_owned as validate_context_stream;
use crate::matrix::{WeightRef, expect_weight_shape};
use crate::util::to_usize;
use crate::util::{check_args_header, guard};
use crate::view::expect_view_shape;
use kestrel_backend_abi::{
    KESTREL_ERR_INVALID_ARG, KESTREL_OK, KestrelPreparedWeight, KestrelStatus,
};

mod attention;
mod gdp;
mod indexer;
mod latent;
mod math;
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

unsafe fn weight_ref<'a>(ptr: *mut KestrelPreparedWeight) -> Result<WeightRef<'a>, KestrelStatus> {
    let matrix = unsafe { crate::matrix::weight_ref(ptr)? };
    if matrix.rows == 0 || matrix.cols == 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(matrix)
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
