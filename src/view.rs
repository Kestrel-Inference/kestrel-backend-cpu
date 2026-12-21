use core::mem::size_of;

use kestrel_backend_abi::*;

use crate::dtype::{
    bf16_bits_to_f32, dtype_size, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits,
    is_float_dtype,
};
use crate::handles::{MAGIC_BUFFER, RefBuffer, validate_magic};

pub(crate) const MAX_RANK: usize = KESTREL_MAX_TENSOR_RANK as usize;

#[derive(Clone, Copy)]
pub(crate) struct ViewRef {
    data: *mut u8,
    dtype: u32,
    rank: usize,
    shape: [u64; MAX_RANK],
    numel: u64,
    buffer_context: *mut KestrelContext,
}

pub(crate) fn dense_strides(shape: &[u64]) -> Option<[u64; MAX_RANK]> {
    let rank = shape.len();
    if rank == 0 || rank > MAX_RANK {
        return None;
    }
    let mut strides = [0u64; MAX_RANK];
    let mut accumulated = 1u64;
    for index in (0..rank).rev() {
        strides[index] = accumulated;
        accumulated = accumulated.checked_mul(shape[index])?;
    }
    Some(strides)
}

pub(crate) unsafe fn parse_view(
    view: &KestrelTensorView,
) -> Result<Option<ViewRef>, KestrelStatus> {
    if view.buffer.is_null() {
        return Ok(None);
    }
    if (view.struct_size as usize) < size_of::<KestrelTensorView>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if (view.quant.struct_size as usize) < size_of::<KestrelQuantSchema>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if view.quant.kind != KESTREL_QUANT_NONE {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    if view.flags != KESTREL_TENSOR_FLAG_NONE {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let element_size = dtype_size(view.dtype).ok_or(KESTREL_ERR_UNSUPPORTED)?;
    let rank = view.rank as usize;
    if rank == 0 || rank > MAX_RANK {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut shape = [0u64; MAX_RANK];
    shape[..rank].copy_from_slice(&view.shape[..rank]);
    let expected = dense_strides(&shape[..rank]).ok_or(KESTREL_ERR_INVALID_ARG)?;
    if view.strides[..rank] != expected[..rank] {
        return Err(KESTREL_ERR_UNSUPPORTED);
    }
    let numel = shape[..rank]
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let byte_size = numel
        .checked_mul(element_size)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    let buffer_ptr = view.buffer.cast::<RefBuffer>();
    unsafe { validate_magic(buffer_ptr, MAGIC_BUFFER)? };
    let buffer_state = unsafe { &mut *buffer_ptr };
    let buffer_context = buffer_state.context;
    let buffer_len = buffer_state.data.len() as u64;
    let end = view
        .byte_offset
        .checked_add(byte_size)
        .ok_or(KESTREL_ERR_INVALID_ARG)?;
    if end > buffer_len {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let offset = usize::try_from(view.byte_offset).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    let data = unsafe { buffer_state.data.as_mut_ptr().add(offset) };
    Ok(Some(ViewRef {
        data,
        dtype: view.dtype,
        rank,
        shape,
        numel,
        buffer_context,
    }))
}

pub(crate) unsafe fn parse_required_view(
    view: &KestrelTensorView,
) -> Result<ViewRef, KestrelStatus> {
    unsafe { parse_view(view)?.ok_or(KESTREL_ERR_INVALID_ARG) }
}

impl ViewRef {
    pub(crate) fn dtype(&self) -> u32 {
        self.dtype
    }

    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    pub(crate) fn shape(&self) -> &[u64] {
        &self.shape[..self.rank]
    }

    pub(crate) fn numel(&self) -> u64 {
        self.numel
    }

    pub(crate) fn belongs_to(&self, context: *mut KestrelContext) -> bool {
        self.buffer_context == context
    }

    /// Borrows the raw bytes of a UINT8 view. The primary buffer stays alive
    /// for the duration of the extension call, and the view extent was checked
    /// against the buffer at parse time.
    pub(crate) fn u8_slice(&self) -> Result<&[u8], KestrelStatus> {
        if self.dtype != KESTREL_DTYPE_UINT8 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let len = usize::try_from(self.numel).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        // SAFETY: parse_view validated the view before constructing it, checked
        // that byte_offset + numel*1 stays within the live buffer allocation,
        // and the caller keeps the buffer alive for the duration of this call.
        Ok(unsafe { core::slice::from_raw_parts(self.data.cast_const(), len) })
    }

    /// Mutably borrows the raw bytes of a UINT8 view. Callers must ensure the
    /// view does not alias any other live view for the duration of the borrow.
    pub(crate) fn u8_slice_mut(&mut self) -> Result<&mut [u8], KestrelStatus> {
        if self.dtype != KESTREL_DTYPE_UINT8 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let len = usize::try_from(self.numel).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        // SAFETY: parse_view validated the view extent against the live buffer;
        // callers validate non-overlap before creating mutable slices.
        Ok(unsafe { core::slice::from_raw_parts_mut(self.data, len) })
    }

    fn byte_span(&self) -> Option<(usize, usize)> {
        let element_size = dtype_size(self.dtype)?;
        let bytes = self.numel.checked_mul(element_size)?;
        let bytes_usize = usize::try_from(bytes).ok()?;
        let start = self.data as usize;
        let end = start.checked_add(bytes_usize)?;
        Some((start, end))
    }

    pub(crate) fn overlaps(&self, other: &ViewRef) -> bool {
        let (Some((self_start, self_end)), Some((other_start, other_end))) =
            (self.byte_span(), other.byte_span())
        else {
            return true;
        };
        if self_start == self_end || other_start == other_end {
            return false;
        }
        self_start < other_end && other_start < self_end
    }

    pub(crate) fn read_f32(&self) -> Result<Vec<f32>, KestrelStatus> {
        if !is_float_dtype(self.dtype) {
            return Err(KESTREL_ERR_UNSUPPORTED);
        }
        let len = usize::try_from(self.numel).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        match self.dtype {
            KESTREL_DTYPE_F32 => {
                for index in 0..len {
                    let value = unsafe { self.data.add(index * 4).cast::<f32>().read_unaligned() };
                    values.push(value);
                }
            }
            KESTREL_DTYPE_F16 => {
                for index in 0..len {
                    let bits = unsafe { self.data.add(index * 2).cast::<u16>().read_unaligned() };
                    values.push(f16_bits_to_f32(bits));
                }
            }
            KESTREL_DTYPE_BF16 => {
                for index in 0..len {
                    let bits = unsafe { self.data.add(index * 2).cast::<u16>().read_unaligned() };
                    values.push(bf16_bits_to_f32(bits));
                }
            }
            _ => return Err(KESTREL_ERR_UNSUPPORTED),
        }
        Ok(values)
    }

    pub(crate) fn write_f32(&self, values: &[f32]) -> Result<(), KestrelStatus> {
        if !is_float_dtype(self.dtype) {
            return Err(KESTREL_ERR_UNSUPPORTED);
        }
        let len = usize::try_from(self.numel).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        if values.len() != len {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        for (index, &value) in values.iter().enumerate() {
            match self.dtype {
                KESTREL_DTYPE_F32 => unsafe {
                    self.data
                        .add(index * 4)
                        .cast::<f32>()
                        .write_unaligned(value);
                },
                KESTREL_DTYPE_F16 => unsafe {
                    let bits = f32_to_f16_bits(value);
                    self.data.add(index * 2).cast::<u16>().write_unaligned(bits);
                },
                KESTREL_DTYPE_BF16 => unsafe {
                    let bits = f32_to_bf16_bits(value);
                    self.data.add(index * 2).cast::<u16>().write_unaligned(bits);
                },
                _ => return Err(KESTREL_ERR_UNSUPPORTED),
            }
        }
        Ok(())
    }

    pub(crate) fn read_u32(&self) -> Result<Vec<u32>, KestrelStatus> {
        if self.dtype != KESTREL_DTYPE_UINT32 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let len = usize::try_from(self.numel).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        for index in 0..len {
            let value = unsafe { self.data.add(index * 4).cast::<u32>().read_unaligned() };
            values.push(value);
        }
        Ok(values)
    }

    pub(crate) fn write_u32(&self, values: &[u32]) -> Result<(), KestrelStatus> {
        if self.dtype != KESTREL_DTYPE_UINT32 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let len = usize::try_from(self.numel).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        if values.len() != len {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        for (index, &value) in values.iter().enumerate() {
            unsafe {
                self.data
                    .add(index * 4)
                    .cast::<u32>()
                    .write_unaligned(value);
            }
        }
        Ok(())
    }

    pub(crate) fn read_i32(&self) -> Result<Vec<i32>, KestrelStatus> {
        if self.dtype != KESTREL_DTYPE_INT32 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let len = usize::try_from(self.numel).map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        for index in 0..len {
            let value = unsafe { self.data.add(index * 4).cast::<i32>().read_unaligned() };
            values.push(value);
        }
        Ok(values)
    }

    pub(crate) fn write_i32(&self, values: &[i32]) -> Result<(), KestrelStatus> {
        if self.dtype != KESTREL_DTYPE_INT32 {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let len = usize::try_from(self.numel).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        if values.len() != len {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        for (index, &value) in values.iter().enumerate() {
            unsafe {
                self.data
                    .add(index * 4)
                    .cast::<i32>()
                    .write_unaligned(value);
            }
        }
        Ok(())
    }
}

pub(crate) fn expect_view_shape(view: &ViewRef, expected: &[u64]) -> Result<(), KestrelStatus> {
    if view.shape() != expected {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(())
}
