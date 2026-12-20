// SPDX-License-Identifier: Apache-2.0

//! NVFP4 E2M1 group-16 matrix storage for the CPU reference plugin.

use kestrel_backend_abi::{
    KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_ERR_OUT_OF_MEMORY, KestrelStatus,
};
use kestrel_weights::{
    NVFP4_E2M1_LUT, NVFP4_GROUP_SIZE, fp8_e4m3_to_f32, split_nvfp4_scales_with_global,
};

/// Validated NVFP4 matrix with E4M3 group scales (global tail stripped into
/// `global_scale`).
#[derive(Debug, Clone)]
pub(crate) struct Nvfp4Matrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) codes: Vec<u8>,
    pub(crate) scales: Vec<u8>,
    pub(crate) global_scale: f32,
}

fn checked_mul(a: usize, b: usize) -> Result<usize, KestrelStatus> {
    a.checked_mul(b).ok_or(KESTREL_ERR_OUT_OF_MEMORY)
}

impl Nvfp4Matrix {
    pub(crate) fn from_slices(
        rows: usize,
        cols: usize,
        codes: &[u8],
        scales_with_global: &[u8],
    ) -> Result<Self, KestrelStatus> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_GROUP_SIZE) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let groups_per_row = cols / NVFP4_GROUP_SIZE;
        let code_bytes = checked_mul(rows, cols / 2)?;
        let scale_groups = checked_mul(rows, groups_per_row)?;
        if codes.len() != code_bytes || scales_with_global.len() != scale_groups + 4 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let (scales, global_scale) = split_nvfp4_scales_with_global(scales_with_global)
            .map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let mut owned_codes = Vec::new();
        owned_codes
            .try_reserve_exact(codes.len())
            .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        owned_codes.extend_from_slice(codes);
        let mut owned_scales = Vec::new();
        owned_scales
            .try_reserve_exact(scales.len())
            .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        owned_scales.extend_from_slice(scales);
        Ok(Self {
            rows,
            cols,
            codes: owned_codes,
            scales: owned_scales,
            global_scale,
        })
    }

    pub(crate) fn validate(&self) -> Result<(), KestrelStatus> {
        if self.rows == 0
            || self.cols == 0
            || !self.cols.is_multiple_of(NVFP4_GROUP_SIZE)
            || !self.global_scale.is_finite()
            || self.global_scale <= 0.0
        {
            return Err(KESTREL_ERR_INTERNAL);
        }
        let groups = self.cols / NVFP4_GROUP_SIZE;
        let code_bytes = checked_mul(self.rows, self.cols / 2)?;
        let scale_bytes = checked_mul(self.rows, groups)?;
        if self.codes.len() != code_bytes || self.scales.len() != scale_bytes {
            return Err(KESTREL_ERR_INTERNAL);
        }
        Ok(())
    }

    fn row_slices(&self, row: usize) -> Result<(&[u8], &[u8]), KestrelStatus> {
        if row >= self.rows {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let groups = self.cols / NVFP4_GROUP_SIZE;
        let code_row = self.cols / 2;
        let code_start = checked_mul(row, code_row)?;
        let scale_start = checked_mul(row, groups)?;
        let code_end = code_start
            .checked_add(code_row)
            .ok_or(KESTREL_ERR_INTERNAL)?;
        let scale_end = scale_start
            .checked_add(groups)
            .ok_or(KESTREL_ERR_INTERNAL)?;
        let codes = self
            .codes
            .get(code_start..code_end)
            .ok_or(KESTREL_ERR_INTERNAL)?;
        let scales = self
            .scales
            .get(scale_start..scale_end)
            .ok_or(KESTREL_ERR_INTERNAL)?;
        Ok((codes, scales))
    }

    pub(crate) fn row_dot_f64(&self, row: usize, x: &[f32]) -> Result<f64, KestrelStatus> {
        self.validate()?;
        if x.len() != self.cols {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let (codes, scales) = self.row_slices(row)?;
        let mut acc = 0.0f64;
        for (group, &scale_byte) in scales.iter().enumerate() {
            let sc = fp8_e4m3_to_f32(scale_byte);
            let code_base = group * 8;
            let x_base = group * NVFP4_GROUP_SIZE;
            for j in 0..8 {
                let byte = codes[code_base + j];
                let low = (NVFP4_E2M1_LUT[usize::from(byte & 0x0F)] * sc) * self.global_scale;
                let high = (NVFP4_E2M1_LUT[usize::from(byte >> 4)] * sc) * self.global_scale;
                acc += f64::from(low) * f64::from(x[x_base + j * 2]);
                acc += f64::from(high) * f64::from(x[x_base + j * 2 + 1]);
            }
        }
        Ok(acc)
    }

    pub(crate) fn write_row_f32(&self, row: usize, out: &mut [f32]) -> Result<(), KestrelStatus> {
        self.validate()?;
        if out.len() != self.cols {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let (codes, scales) = self.row_slices(row)?;
        for (group, &scale_byte) in scales.iter().enumerate() {
            let sc = fp8_e4m3_to_f32(scale_byte);
            let code_base = group * 8;
            let out_base = group * NVFP4_GROUP_SIZE;
            for j in 0..8 {
                let byte = codes[code_base + j];
                out[out_base + j * 2] =
                    (NVFP4_E2M1_LUT[usize::from(byte & 0x0F)] * sc) * self.global_scale;
                out[out_base + j * 2 + 1] =
                    (NVFP4_E2M1_LUT[usize::from(byte >> 4)] * sc) * self.global_scale;
            }
        }
        Ok(())
    }
}
