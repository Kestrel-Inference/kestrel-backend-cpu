// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::{KESTREL_ERR_INVALID_ARG, KestrelStatus};

use super::math::clamped_relu2_f32;
use crate::dtype::round_f32;
use crate::matrix::{RowProjection, WeightRef};
use crate::util::try_vec_f32;

/// The resident and cached routes differ only in how they select expert matrices.
pub(super) struct LatentStep<'a> {
    latent: Vec<f32>,
    acc: Vec<f32>,
    mid: Vec<f32>,
    expert_hidden: usize,
    clamp_scale: f32,
    eps: f32,
    norm: &'a [f32],
}

impl<'a> LatentStep<'a> {
    pub(super) fn new(
        norm: &'a [f32],
        expert_hidden: usize,
        shared_hidden: usize,
        clamp_scale: f32,
        eps: f32,
    ) -> Result<Self, KestrelStatus> {
        if norm.is_empty() {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        Ok(Self {
            latent: try_vec_f32(norm.len())?,
            acc: try_vec_f32(norm.len())?,
            mid: try_vec_f32(expert_hidden.max(shared_hidden))?,
            expert_hidden,
            clamp_scale,
            eps,
            norm,
        })
    }

    pub(super) fn begin(
        &mut self,
        down: &WeightRef<'_>,
        shortcut: &[f32],
    ) -> Result<(), KestrelStatus> {
        self.acc.fill(0.0);
        for (row, value) in self.latent.iter_mut().enumerate() {
            *value = down.dot_row(row, shortcut)?;
        }
        Ok(())
    }

    pub(super) fn accumulate<M: RowProjection>(
        &mut self,
        first: &M,
        second: &M,
        weight: f32,
    ) -> Result<(), KestrelStatus> {
        let mid = &mut self.mid[..self.expert_hidden];
        for (row, value) in mid.iter_mut().enumerate() {
            *value = clamped_relu2_f32(first.dot_row(row, &self.latent)?, self.clamp_scale);
        }
        for (row, value) in self.acc.iter_mut().enumerate() {
            let projected = second.dot_row(row, mid)?;
            *value = round_f32(f64::from(*value) + f64::from(weight) * f64::from(projected));
        }
        Ok(())
    }

    pub(super) fn finish(
        &mut self,
        up: &WeightRef<'_>,
        shared_w1: &WeightRef<'_>,
        shared_w2: &WeightRef<'_>,
        ffn: &[f32],
        out: &mut [f32],
    ) -> Result<(), KestrelStatus> {
        let mut sum = 0.0f64;
        for &value in &self.acc {
            sum += f64::from(value) * f64::from(value);
        }
        let rstd = 1.0 / (sum / self.acc.len() as f64 + f64::from(self.eps)).sqrt();
        for (value, &gamma) in self.acc.iter_mut().zip(self.norm) {
            *value = round_f32(f64::from(*value) * rstd * f64::from(gamma));
        }
        let mid = self
            .mid
            .get_mut(..shared_w1.rows)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        for (row, value) in mid.iter_mut().enumerate() {
            *value = clamped_relu2_f32(shared_w1.dot_row(row, ffn)?, self.clamp_scale);
        }
        for (row, value) in out.iter_mut().enumerate() {
            *value = up.dot_row(row, &self.acc)? + shared_w2.dot_row(row, mid)?;
        }
        Ok(())
    }
}
