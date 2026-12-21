// SPDX-License-Identifier: Apache-2.0

//! Native GGUF/OCP MX block storage and direct block/row-dot helpers.

use kestrel_backend_abi::*;
use kestrel_weights::{GgufQuantType, MxFormat};

use crate::handles::RefPreparedWeight;
use crate::nvfp4::Nvfp4Matrix;

/// All native GGUF and OCP MX quant kinds implemented by this plugin.
pub(crate) const ALL_NATIVE_QUANT_KINDS: [u32; 24] = [
    KESTREL_QUANT_GGUF_Q4_0,
    KESTREL_QUANT_GGUF_Q4_1,
    KESTREL_QUANT_GGUF_Q5_0,
    KESTREL_QUANT_GGUF_Q5_1,
    KESTREL_QUANT_GGUF_Q8_0,
    KESTREL_QUANT_GGUF_Q8_1,
    KESTREL_QUANT_GGUF_Q2_K,
    KESTREL_QUANT_GGUF_Q3_K,
    KESTREL_QUANT_GGUF_Q4_K,
    KESTREL_QUANT_GGUF_Q5_K,
    KESTREL_QUANT_GGUF_Q6_K,
    KESTREL_QUANT_GGUF_Q8_K,
    KESTREL_QUANT_GGUF_IQ4_NL,
    KESTREL_QUANT_GGUF_IQ4_XS,
    KESTREL_QUANT_GGUF_IQ3_XXS,
    KESTREL_QUANT_GGUF_IQ3_S,
    KESTREL_QUANT_GGUF_IQ2_XXS,
    KESTREL_QUANT_GGUF_IQ2_XS,
    KESTREL_QUANT_GGUF_IQ2_S,
    KESTREL_QUANT_GGUF_IQ1_S,
    KESTREL_QUANT_GGUF_IQ1_M,
    KESTREL_QUANT_MXFP4,
    KESTREL_QUANT_MXFP8_E4M3,
    KESTREL_QUANT_MXFP8_E5M2,
];

const fn mask_for_kinds(kinds: &[u32]) -> u64 {
    let mut mask = 0u64;
    let mut index = 0usize;
    while index < kinds.len() {
        mask |= 1u64 << kinds[index];
        index += 1;
    }
    mask
}

pub(crate) const NATIVE_QUANT_MASK: u64 = mask_for_kinds(&ALL_NATIVE_QUANT_KINDS);

/// Native block codec selected by an ABI quant kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeFormat {
    Gguf(GgufQuantType),
    Mx(MxFormat),
}

impl NativeFormat {
    pub(crate) const fn from_quant_kind(kind: u32) -> Option<Self> {
        match kind {
            KESTREL_QUANT_GGUF_Q4_0 => Some(Self::Gguf(GgufQuantType::Q4_0)),
            KESTREL_QUANT_GGUF_Q4_1 => Some(Self::Gguf(GgufQuantType::Q4_1)),
            KESTREL_QUANT_GGUF_Q5_0 => Some(Self::Gguf(GgufQuantType::Q5_0)),
            KESTREL_QUANT_GGUF_Q5_1 => Some(Self::Gguf(GgufQuantType::Q5_1)),
            KESTREL_QUANT_GGUF_Q8_0 => Some(Self::Gguf(GgufQuantType::Q8_0)),
            KESTREL_QUANT_GGUF_Q8_1 => Some(Self::Gguf(GgufQuantType::Q8_1)),
            KESTREL_QUANT_GGUF_Q2_K => Some(Self::Gguf(GgufQuantType::Q2_K)),
            KESTREL_QUANT_GGUF_Q3_K => Some(Self::Gguf(GgufQuantType::Q3_K)),
            KESTREL_QUANT_GGUF_Q4_K => Some(Self::Gguf(GgufQuantType::Q4_K)),
            KESTREL_QUANT_GGUF_Q5_K => Some(Self::Gguf(GgufQuantType::Q5_K)),
            KESTREL_QUANT_GGUF_Q6_K => Some(Self::Gguf(GgufQuantType::Q6_K)),
            KESTREL_QUANT_GGUF_Q8_K => Some(Self::Gguf(GgufQuantType::Q8_K)),
            KESTREL_QUANT_GGUF_IQ4_NL => Some(Self::Gguf(GgufQuantType::IQ4_NL)),
            KESTREL_QUANT_GGUF_IQ4_XS => Some(Self::Gguf(GgufQuantType::IQ4_XS)),
            KESTREL_QUANT_GGUF_IQ3_XXS => Some(Self::Gguf(GgufQuantType::IQ3_XXS)),
            KESTREL_QUANT_GGUF_IQ3_S => Some(Self::Gguf(GgufQuantType::IQ3_S)),
            KESTREL_QUANT_GGUF_IQ2_XXS => Some(Self::Gguf(GgufQuantType::IQ2_XXS)),
            KESTREL_QUANT_GGUF_IQ2_XS => Some(Self::Gguf(GgufQuantType::IQ2_XS)),
            KESTREL_QUANT_GGUF_IQ2_S => Some(Self::Gguf(GgufQuantType::IQ2_S)),
            KESTREL_QUANT_GGUF_IQ1_S => Some(Self::Gguf(GgufQuantType::IQ1_S)),
            KESTREL_QUANT_GGUF_IQ1_M => Some(Self::Gguf(GgufQuantType::IQ1_M)),
            KESTREL_QUANT_MXFP4 => Some(Self::Mx(MxFormat::MxFp4E2M1)),
            KESTREL_QUANT_MXFP8_E4M3 => Some(Self::Mx(MxFormat::MxFp8E4M3)),
            KESTREL_QUANT_MXFP8_E5M2 => Some(Self::Mx(MxFormat::MxFp8E5M2)),
            _ => None,
        }
    }

    pub(crate) const fn block_elements(self) -> usize {
        match self {
            Self::Gguf(quant) => quant.block_elements(),
            Self::Mx(format) => format.block_elements(),
        }
    }

    pub(crate) const fn block_bytes(self) -> usize {
        match self {
            Self::Gguf(quant) => quant.block_bytes(),
            Self::Mx(format) => format.block_bytes(),
        }
    }

    pub(crate) fn matrix_bytes(self, rows: u64, cols: u64) -> Result<u64, KestrelStatus> {
        if rows == 0 || cols == 0 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let block_elements = self.block_elements() as u64;
        if !cols.is_multiple_of(block_elements) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let blocks = rows
            .checked_mul(cols / block_elements)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        blocks
            .checked_mul(self.block_bytes() as u64)
            .ok_or(KESTREL_ERR_INVALID_ARG)
    }

    fn decode_block(self, block: &[u8], out: &mut [f32]) -> Result<(), KestrelStatus> {
        match self {
            Self::Gguf(quant) => quant
                .decode_block(block, out)
                .map_err(|_| KESTREL_ERR_INTERNAL),
            Self::Mx(format) => format
                .decode_block(block, out)
                .map_err(|_| KESTREL_ERR_INTERNAL),
        }
    }
}

/// Validated raw native block matrix stored row-major (`rows` rows of `cols`
/// block-aligned elements, no separate scales).
#[derive(Debug, Clone)]
pub(crate) struct NativeMatrix {
    pub(crate) format: NativeFormat,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) data: Vec<u8>,
}

impl NativeMatrix {
    pub(crate) fn from_slice(
        format: NativeFormat,
        rows: usize,
        cols: usize,
        data: &[u8],
    ) -> Result<Self, KestrelStatus> {
        let expected = matrix_bytes_usize(format, rows, cols)?;
        if data.len() != expected {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(data.len())
            .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        owned.extend_from_slice(data);
        Ok(Self {
            format,
            rows,
            cols,
            data: owned,
        })
    }

    pub(crate) fn validate(&self) -> Result<(), KestrelStatus> {
        let expected = matrix_bytes_usize(self.format, self.rows, self.cols)?;
        if self.data.len() != expected {
            return Err(KESTREL_ERR_INTERNAL);
        }
        Ok(())
    }

    fn row_bytes(&self) -> usize {
        (self.cols / self.format.block_elements()) * self.format.block_bytes()
    }

    fn row_data(&self, row: usize) -> Result<&[u8], KestrelStatus> {
        if row >= self.rows {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let row_bytes = self.row_bytes();
        let start = row.checked_mul(row_bytes).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let end = start
            .checked_add(row_bytes)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        self.data.get(start..end).ok_or(KESTREL_ERR_INTERNAL)
    }

    /// Computes row dot `weight[row] . x` in f64 by decoding native blocks
    /// directly without materializing a row.
    pub(crate) fn row_dot_f64(&self, row: usize, x: &[f32]) -> Result<f64, KestrelStatus> {
        self.validate()?;
        if x.len() != self.cols {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let row_data = self.row_data(row)?;
        let block_elements = self.format.block_elements();
        let block_bytes = self.format.block_bytes();
        let mut decoded = [0.0f32; 256];
        let mut acc = 0.0f64;
        for (block, x_block) in row_data
            .chunks_exact(block_bytes)
            .zip(x.chunks_exact(block_elements))
        {
            self.format
                .decode_block(block, &mut decoded[..block_elements])?;
            for (&value, &x_value) in decoded[..block_elements].iter().zip(x_block) {
                acc += f64::from(value) * f64::from(x_value);
            }
        }
        Ok(acc)
    }

    /// Decodes row `row` into `out` (length `cols`).
    pub(crate) fn write_row_f32(&self, row: usize, out: &mut [f32]) -> Result<(), KestrelStatus> {
        self.validate()?;
        if out.len() != self.cols {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let row_data = self.row_data(row)?;
        let block_elements = self.format.block_elements();
        let block_bytes = self.format.block_bytes();
        for (block, out_block) in row_data
            .chunks_exact(block_bytes)
            .zip(out.chunks_exact_mut(block_elements))
        {
            self.format.decode_block(block, out_block)?;
        }
        Ok(())
    }
}

fn matrix_bytes_usize(
    format: NativeFormat,
    rows: usize,
    cols: usize,
) -> Result<usize, KestrelStatus> {
    let rows_u64 = u64::try_from(rows).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let cols_u64 = u64::try_from(cols).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let bytes = format.matrix_bytes(rows_u64, cols_u64)?;
    usize::try_from(bytes).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)
}

/// Storage for a cached expert matrix: canonical W4/W8 is decoded to dense
/// f32, native GGUF/MX keeps raw blocks and decodes block-wise on demand.
#[derive(Debug, Clone)]
pub(crate) enum StoredMatrix {
    Dense {
        rows: usize,
        cols: usize,
        values: Vec<f32>,
    },
    Native(NativeMatrix),
    Nvfp4(Nvfp4Matrix),
}

impl StoredMatrix {
    pub(crate) fn dense(rows: usize, cols: usize, values: Vec<f32>) -> Result<Self, KestrelStatus> {
        if rows == 0 || cols == 0 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let expected = rows.checked_mul(cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
        if values.len() != expected {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        Ok(Self::Dense { rows, cols, values })
    }

    pub(crate) fn native(matrix: NativeMatrix) -> Self {
        Self::Native(matrix)
    }

    pub(crate) fn nvfp4(matrix: Nvfp4Matrix) -> Self {
        Self::Nvfp4(matrix)
    }
}

impl crate::matrix::RowProjection for StoredMatrix {
    fn dot_row(&self, row: usize, x: &[f32]) -> Result<f32, KestrelStatus> {
        let sum = match self {
            Self::Dense { rows, cols, values } => {
                if row >= *rows || x.len() != *cols {
                    return Err(KESTREL_ERR_INVALID_ARG);
                }
                let start = row.checked_mul(*cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let end = start.checked_add(*cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let row_values = values.get(start..end).ok_or(KESTREL_ERR_INVALID_ARG)?;
                let mut sum = 0.0f64;
                for (&weight, &input) in row_values.iter().zip(x) {
                    sum += f64::from(weight) * f64::from(input);
                }
                Ok(sum)
            }
            Self::Native(matrix) => matrix.row_dot_f64(row, x),
            Self::Nvfp4(matrix) => matrix.row_dot_f64(row, x),
        }?;
        Ok(crate::dtype::round_f32(sum))
    }
}

impl RefPreparedWeight {
    pub(crate) fn native_matrix(&self) -> Option<&NativeMatrix> {
        self.native.as_ref()
    }

    pub(crate) fn nvfp4_matrix(&self) -> Option<&Nvfp4Matrix> {
        self.nvfp4.as_ref()
    }

    pub(crate) fn validate_storage(&self, rows: usize, cols: usize) -> Result<(), KestrelStatus> {
        if let Some(native) = &self.native {
            if native.rows != rows
                || native.cols != cols
                || !self.values.is_empty()
                || self.nvfp4.is_some()
            {
                return Err(KESTREL_ERR_INTERNAL);
            }
            native.validate()
        } else if let Some(nvfp4) = &self.nvfp4 {
            if nvfp4.rows != rows
                || nvfp4.cols != cols
                || !self.values.is_empty()
                || self.native.is_some()
            {
                return Err(KESTREL_ERR_INTERNAL);
            }
            nvfp4.validate()
        } else {
            let expected = rows.checked_mul(cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
            if self.values.len() != expected {
                return Err(KESTREL_ERR_INTERNAL);
            }
            Ok(())
        }
    }

    pub(crate) fn dot_row_f64(&self, row: usize, x: &[f32]) -> Result<f64, KestrelStatus> {
        if let Some(native) = &self.native {
            return native.row_dot_f64(row, x);
        }
        if let Some(nvfp4) = &self.nvfp4 {
            return nvfp4.row_dot_f64(row, x);
        }
        let rows = usize::try_from(self.shape[0]).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let cols = usize::try_from(self.shape[1]).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        if row >= rows || x.len() != cols {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let start = row.checked_mul(cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let end = start.checked_add(cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let row_values = self.values.get(start..end).ok_or(KESTREL_ERR_INTERNAL)?;
        let mut sum = 0.0f64;
        for (&weight, &input) in row_values.iter().zip(x) {
            sum += f64::from(weight) * f64::from(input);
        }
        Ok(sum)
    }

    pub(crate) fn write_row_f32(&self, row: usize, out: &mut [f32]) -> Result<(), KestrelStatus> {
        if let Some(native) = &self.native {
            return native.write_row_f32(row, out);
        }
        if let Some(nvfp4) = &self.nvfp4 {
            return nvfp4.write_row_f32(row, out);
        }
        let rows = usize::try_from(self.shape[0]).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let cols = usize::try_from(self.shape[1]).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        if row >= rows || out.len() != cols {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let start = row.checked_mul(cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let end = start.checked_add(cols).ok_or(KESTREL_ERR_INVALID_ARG)?;
        let row_values = self.values.get(start..end).ok_or(KESTREL_ERR_INTERNAL)?;
        out.copy_from_slice(row_values);
        Ok(())
    }
}
