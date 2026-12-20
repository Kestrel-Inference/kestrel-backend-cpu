// SPDX-License-Identifier: Apache-2.0

//! Test-only snapshot helpers for reference expert pool slots.

#[cfg(test)]
use kestrel_backend_abi::*;

#[cfg(test)]
use crate::native::StoredMatrix;

#[cfg(test)]
pub(crate) type ExpertSlotSnapshot = Vec<Option<(Vec<u8>, Vec<u8>)>>;

#[cfg(test)]
pub(crate) fn expert_pool_slot_snapshot(
    pool: *mut KestrelExpertPool,
) -> Option<ExpertSlotSnapshot> {
    let pool_ref = unsafe { super::pool_ref(pool).ok()? };
    Some(
        pool_ref
            .slots
            .iter()
            .map(|slot| {
                slot.as_ref().map(|stored| {
                    (
                        stored_matrix_bytes(&stored.gate_up),
                        stored_matrix_bytes(&stored.down),
                    )
                })
            })
            .collect(),
    )
}

#[cfg(test)]
fn stored_matrix_bytes(matrix: &StoredMatrix) -> Vec<u8> {
    match matrix {
        StoredMatrix::Dense { values, .. } => values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect(),
        StoredMatrix::Native(native) => native.data.clone(),
        StoredMatrix::Nvfp4(matrix) => {
            let mut bytes = matrix.codes.clone();
            bytes.extend_from_slice(&matrix.scales);
            bytes.extend_from_slice(&matrix.global_scale.to_le_bytes());
            bytes
        }
    }
}
