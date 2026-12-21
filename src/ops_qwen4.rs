use crate::handles::validate_context_stream_owned as validate_context_stream;
use crate::matrix::{WeightRef, expect_weight_shape, weight_ref};
use crate::util::to_usize;
use crate::view::expect_view_shape;

mod elementwise;
mod expert;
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
