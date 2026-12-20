// SPDX-License-Identifier: Apache-2.0

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;
use kestrel_weights::GgufQuantType;

use crate::native::NativeFormat;

const F16_EIGHTH: u16 = 0x3000;
const F16_QUARTER: u16 = 0x3400;
const F16_HALF: u16 = 0x3800;
const F16_ONE: u16 = 0x3C00;
const F16_NEG_ONE_AND_HALF: u16 = 0xBE00;
const F16_SIXTEENTH: u16 = 0x2C00;
const F16_SIXTYFOURTH: u16 = 0x2400;

pub(crate) struct NativeFixture {
    pub(crate) kind: u32,
    pub(crate) rows: u32,
    pub(crate) cols: u32,
    pub(crate) data: Vec<u8>,
    pub(crate) values: Vec<f32>,
}

pub(crate) fn all_native_kinds() -> &'static [u32] {
    &crate::native::ALL_NATIVE_QUANT_KINDS
}

pub(crate) fn block_info(kind: u32) -> (u32, u32) {
    let format = NativeFormat::from_quant_kind(kind).expect("native format");
    (format.block_elements() as u32, format.block_bytes() as u32)
}

fn set_f16(bytes: &mut [u8], offset: usize, bits: u16) {
    bytes[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
}

fn set_f32(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn gguf_block(quant: GgufQuantType, seed: usize) -> Vec<u8> {
    let mut bytes: Vec<u8> = (0..quant.block_bytes())
        .map(|index| ((index * 29 + seed * 47 + 7) % 251) as u8)
        .collect();
    match quant {
        GgufQuantType::Q4_0 => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::Q4_1 => {
            set_f16(&mut bytes, 0, F16_QUARTER);
            set_f16(&mut bytes, 2, F16_NEG_ONE_AND_HALF);
        }
        GgufQuantType::Q5_0 => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::Q5_1 => {
            set_f16(&mut bytes, 0, F16_QUARTER);
            set_f16(&mut bytes, 2, F16_ONE);
        }
        GgufQuantType::Q8_0 => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::Q8_1 => {
            set_f16(&mut bytes, 0, F16_QUARTER);
            set_f16(&mut bytes, 2, F16_ONE);
        }
        GgufQuantType::Q2_K => {
            bytes[..16].fill(0x42);
            set_f16(&mut bytes, 80, F16_QUARTER);
            set_f16(&mut bytes, 82, F16_EIGHTH);
        }
        GgufQuantType::Q3_K => {
            bytes[96..108].fill(0x22);
            set_f16(&mut bytes, 108, F16_EIGHTH);
        }
        GgufQuantType::Q4_K => {
            set_f16(&mut bytes, 0, F16_EIGHTH);
            set_f16(&mut bytes, 2, F16_SIXTEENTH);
            bytes[4..16].fill(0x11);
        }
        GgufQuantType::Q5_K => {
            set_f16(&mut bytes, 0, F16_EIGHTH);
            set_f16(&mut bytes, 2, F16_SIXTEENTH);
            bytes[4..16].fill(0x11);
        }
        GgufQuantType::Q6_K => {
            for (index, slot) in bytes[192..208].iter_mut().enumerate() {
                *slot = ((index % 7) as i8 - 3) as u8;
            }
            set_f16(&mut bytes, 208, F16_EIGHTH);
        }
        GgufQuantType::Q8_K => set_f32(&mut bytes, 0, 0.125),
        GgufQuantType::IQ4_NL => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ4_XS => {
            set_f16(&mut bytes, 0, F16_SIXTYFOURTH);
            bytes[2..4].fill(0);
            bytes[4..8].fill(0xFE);
        }
        GgufQuantType::IQ1_S => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ1_M => {
            bytes[53] = (bytes[53] & 0x0F) | 0x80;
            bytes[55] = (bytes[55] & 0x0F) | 0x30;
        }
        GgufQuantType::IQ2_XXS => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ2_XS => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ2_S => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ3_XXS => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ3_S => set_f16(&mut bytes, 0, F16_HALF),
    }
    bytes
}

pub(crate) fn fixture(kind: u32, rows: u32, cols: u32, seed: usize) -> NativeFixture {
    let format = NativeFormat::from_quant_kind(kind).expect("native kind");
    let rows_usize = rows as usize;
    let cols_usize = cols as usize;
    assert!(rows_usize > 0 && cols_usize > 0);
    let (data, values) = match format {
        NativeFormat::Gguf(quant) => {
            let block_elements = quant.block_elements();
            let block_bytes = quant.block_bytes();
            assert!(cols_usize.is_multiple_of(block_elements));
            let blocks_per_row = cols_usize / block_elements;
            let mut data = Vec::with_capacity(rows_usize * blocks_per_row * block_bytes);
            for row in 0..rows_usize {
                for block in 0..blocks_per_row {
                    data.extend_from_slice(&gguf_block(quant, seed + row * blocks_per_row + block));
                }
            }
            let dec = kestrel_weights::dequantize_gguf_quant_f32(
                quant.ggml_type(),
                &data,
                (rows_usize * cols_usize) as u64,
                "ref-native-test",
            )
            .expect("dequantize gguf fixture");
            let values: Vec<f32> = dec
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect();
            (data, values)
        }
        NativeFormat::Mx(format) => {
            assert!(cols_usize.is_multiple_of(format.block_elements()));
            let source: Vec<f32> = (0..rows_usize * cols_usize)
                .map(|index| {
                    let bucket = ((index * 7 + seed * 11) % 41) as f32;
                    bucket * 0.25 - 5.0
                })
                .collect();
            let data = format.encode(&source).expect("encode mx fixture");
            let values = format.decode(&data).expect("decode mx fixture");
            (data, values)
        }
    };
    assert_eq!(values.len(), rows_usize * cols_usize);
    NativeFixture {
        kind,
        rows,
        cols,
        data,
        values,
    }
}

pub(crate) fn host_source(data: &[u8]) -> KestrelDataSource {
    KestrelDataSource {
        struct_size: size_of::<KestrelDataSource>() as u32,
        kind: KESTREL_SOURCE_HOST,
        host_data: if data.is_empty() {
            ptr::null()
        } else {
            data.as_ptr().cast()
        },
        host_bytes: data.len() as u64,
        buffer: ptr::null_mut(),
        byte_offset: 0,
        byte_length: 0,
    }
}

pub(crate) fn device_source(
    buffer: *mut KestrelBuffer,
    offset: u64,
    length: u64,
) -> KestrelDataSource {
    KestrelDataSource {
        struct_size: size_of::<KestrelDataSource>() as u32,
        kind: KESTREL_SOURCE_DEVICE,
        host_data: ptr::null(),
        host_bytes: 0,
        buffer,
        byte_offset: offset,
        byte_length: length,
    }
}

pub(crate) fn native_schema(kind: u32) -> KestrelQuantSchema {
    let (block_elements, _) = block_info(kind);
    KestrelQuantSchema {
        struct_size: size_of::<KestrelQuantSchema>() as u32,
        kind,
        storage_dtype: KESTREL_DTYPE_UINT8,
        scale_dtype: KESTREL_DTYPE_UNKNOWN,
        zero_point_dtype: KESTREL_DTYPE_UNKNOWN,
        group_size: block_elements,
        flags: 0,
        reserved0: 0,
    }
}

pub(crate) fn native_weight_view(
    shape: [u64; 2],
    kind: u32,
    data: KestrelDataSource,
) -> KestrelWeightView {
    let mut view = empty_weight_view();
    view.dtype = KESTREL_DTYPE_UINT8;
    view.quant = native_schema(kind);
    view.rank = 2;
    view.flags = 0;
    view.shape[0] = shape[0];
    view.shape[1] = shape[1];
    view.strides[0] = shape[1];
    view.strides[1] = 1;
    view.data = data;
    view.scales = empty_data_source();
    view.zero_points = empty_data_source();
    view
}

pub(crate) fn native_host_matrix(fixture: &NativeFixture) -> KestrelHostQuantMatrix {
    let (block_elements, _) = block_info(fixture.kind);
    KestrelHostQuantMatrix {
        struct_size: size_of::<KestrelHostQuantMatrix>() as u32,
        quant_kind: fixture.kind,
        rows: fixture.rows,
        cols: fixture.cols,
        group_size: block_elements,
        reserved0: 0,
        cache_key: 0,
        data: fixture.data.as_ptr().cast(),
        scales: ptr::null(),
        data_bytes: fixture.data.len() as u64,
        scales_bytes: 0,
    }
}
