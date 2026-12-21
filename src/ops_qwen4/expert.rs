// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::*;

use crate::activation::{sigmoid_f32, silu_f32};
use crate::matrix::{RowProjection, WeightRef, expect_weight_shape, weight_ref};

pub(super) fn accumulate<M: RowProjection>(
    gate_up: &M,
    down: &M,
    input: &[f32],
    mid: &mut [f32],
    output: &mut [f32],
    scale: f32,
) -> Result<(), KestrelStatus> {
    let width = mid.len();
    for (i, value) in mid.iter_mut().enumerate() {
        let gate = gate_up.dot_row(i, input)?;
        let up = gate_up.dot_row(i + width, input)?;
        *value = silu_f32(gate) * up;
    }
    for (i, value) in output.iter_mut().enumerate() {
        *value += scale * down.dot_row(i, mid)?;
    }
    Ok(())
}

pub(super) struct SharedExpert<'a> {
    gate_up: WeightRef<'a>,
    down: WeightRef<'a>,
    gate: Option<WeightRef<'a>>,
}

impl<'a> SharedExpert<'a> {
    pub(super) unsafe fn parse(
        gate_up_ptr: *mut KestrelPreparedWeight,
        down_ptr: *mut KestrelPreparedWeight,
        gate_ptr: *mut KestrelPreparedWeight,
        hidden: u32,
        intermediate: u32,
    ) -> Result<Option<Self>, KestrelStatus> {
        if gate_up_ptr.is_null() && down_ptr.is_null() && gate_ptr.is_null() {
            return Ok(None);
        }
        if gate_up_ptr.is_null() || down_ptr.is_null() || intermediate == 0 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let hidden = u64::from(hidden);
        let intermediate = u64::from(intermediate);
        let gate_up = unsafe { weight_ref(gate_up_ptr)? };
        expect_weight_shape(&gate_up, 2 * intermediate, hidden)?;
        let down = unsafe { weight_ref(down_ptr)? };
        expect_weight_shape(&down, hidden, intermediate)?;
        let gate = if gate_ptr.is_null() {
            None
        } else {
            let weight = unsafe { weight_ref(gate_ptr)? };
            expect_weight_shape(&weight, 1, hidden)?;
            Some(weight)
        };
        Ok(Some(Self {
            gate_up,
            down,
            gate,
        }))
    }

    pub(super) fn width(&self) -> usize {
        self.down.cols
    }

    pub(super) fn accumulate(
        &self,
        input: &[f32],
        mid: &mut [f32],
        output: &mut [f32],
    ) -> Result<(), KestrelStatus> {
        let scale = match &self.gate {
            Some(weight) => sigmoid_f32(weight.dot_row(0, input)?),
            None => 1.0,
        };
        let mid = mid.get_mut(..self.width()).ok_or(KESTREL_ERR_INVALID_ARG)?;
        accumulate(&self.gate_up, &self.down, input, mid, output, scale)
    }
}
