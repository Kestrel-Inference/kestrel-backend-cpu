use core::ffi::{CStr, c_void};
use core::mem::size_of;

use kestrel_backend_abi::*;
use kestrel_model_dflash2_ext::{
    KESTREL_DFLASH2_EXT_NAME, KESTREL_DFLASH2_EXT_VERSION, KestrelDflash2ExtensionV1,
};
use kestrel_model_glimmer_ext::{
    KESTREL_GLIMMER_EXT_NAME, KESTREL_GLIMMER_EXT_VERSION, KestrelGlimmerExtensionV1,
};
use kestrel_model_mistral5_ext::{
    KESTREL_MISTRAL5_EXT_NAME, KESTREL_MISTRAL5_EXT_VERSION, KestrelMistral5ExtensionV1,
};
use kestrel_model_qwen4_ext::{
    KESTREL_QWEN4_OPS_EXT_NAME, KESTREL_QWEN4_OPS_EXT_VERSION, KESTREL_QWEN4_QSA_EXT_NAME,
    KESTREL_QWEN4_QSA_EXT_VERSION, KestrelQwen4OpsExtensionV1, KestrelQwen4QsaExtensionV1,
};

use crate::dtype::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};
use crate::{kestrel_plugin_open_v1, kestrel_plugin_query_v1};

pub(crate) fn encode_f32(values: &[f32], dtype: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    for &value in values {
        match dtype {
            KESTREL_DTYPE_F32 => bytes.extend_from_slice(&value.to_ne_bytes()),
            KESTREL_DTYPE_F16 => {
                bytes.extend_from_slice(&f32_to_f16_bits(value).to_ne_bytes());
            }
            KESTREL_DTYPE_BF16 => {
                bytes.extend_from_slice(&f32_to_bf16_bits(value).to_ne_bytes());
            }
            _ => panic!("unsupported test float dtype"),
        }
    }
    bytes
}

pub(crate) fn decode_f32(bytes: &[u8], dtype: u32) -> Vec<f32> {
    let size = match dtype {
        KESTREL_DTYPE_F32 => 4,
        KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => 2,
        _ => panic!("unsupported test float dtype"),
    };
    let mut values = Vec::new();
    for chunk in bytes.chunks_exact(size) {
        match dtype {
            KESTREL_DTYPE_F32 => {
                values.push(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            }
            KESTREL_DTYPE_F16 => {
                values.push(f16_bits_to_f32(u16::from_ne_bytes([chunk[0], chunk[1]])))
            }
            KESTREL_DTYPE_BF16 => {
                values.push(bf16_bits_to_f32(u16::from_ne_bytes([chunk[0], chunk[1]])))
            }
            _ => unreachable!(),
        }
    }
    values
}

pub(crate) fn host_weight(dtype: u32, shape: [u64; 2], bytes: &[u8]) -> KestrelWeightView {
    let mut view = empty_weight_view();
    view.dtype = dtype;
    view.quant = quant_schema_plain(dtype);
    view.rank = 2;
    view.shape[0] = shape[0];
    view.shape[1] = shape[1];
    view.strides[0] = shape[1];
    view.strides[1] = 1;
    view.data = KestrelDataSource {
        struct_size: size_of::<KestrelDataSource>() as u32,
        kind: KESTREL_SOURCE_HOST,
        host_data: bytes.as_ptr().cast(),
        host_bytes: bytes.len() as u64,
        buffer: core::ptr::null_mut(),
        byte_offset: 0,
        byte_length: 0,
    };
    view
}

pub(crate) struct TestEnv {
    pub(crate) api: &'static KestrelBackendApi,
    pub(crate) plugin: *mut KestrelPlugin,
    pub(crate) ctx: *mut KestrelContext,
    pub(crate) stream: *mut KestrelStream,
    buffers: Vec<*mut KestrelBuffer>,
    host_buffers: Vec<*mut KestrelHostBuffer>,
    weights: Vec<*mut KestrelPreparedWeight>,
}

impl TestEnv {
    pub(crate) fn new() -> Self {
        let mut info = empty_plugin_info();
        let status = unsafe {
            kestrel_plugin_query_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &mut info,
            )
        };
        assert_eq!(status, KESTREL_OK);
        let mut plugin = core::ptr::null_mut();
        let mut api = core::ptr::null();
        let status = unsafe {
            kestrel_plugin_open_v1(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &info,
                &mut plugin,
                &mut api,
            )
        };
        assert_eq!(status, KESTREL_OK);
        assert!(!plugin.is_null());
        assert!(!api.is_null());
        let api_ref: &'static KestrelBackendApi = unsafe { &*api };
        let mut ctx = core::ptr::null_mut();
        let status =
            unsafe { (api_ref.context_create.expect("context_create"))(plugin, 0, &mut ctx) };
        assert_eq!(status, KESTREL_OK);
        let mut stream = core::ptr::null_mut();
        let status = unsafe { (api_ref.stream_create.expect("stream_create"))(ctx, &mut stream) };
        assert_eq!(status, KESTREL_OK);
        Self {
            api: api_ref,
            plugin,
            ctx,
            stream,
            buffers: Vec::new(),
            host_buffers: Vec::new(),
            weights: Vec::new(),
        }
    }

    pub(crate) fn extension_vtable(&self, name: &CStr, version: u32) -> *const c_void {
        let query = self.api.query_extension.expect("query_extension");
        let mut info = empty_extension_info();
        info.struct_size = size_of::<KestrelExtensionInfo>() as u32;
        let status = unsafe { query(self.plugin, name.as_ptr(), version, &mut info) };
        assert_eq!(status, KESTREL_OK, "query_extension {:?}", name);
        assert_eq!(info.version, version);
        assert_eq!(info.reserved0, 0);
        assert!(!info.vtable.is_null());
        info.vtable
    }

    pub(crate) fn qwen4_ops(&self) -> &'static KestrelQwen4OpsExtensionV1 {
        let ptr = self
            .extension_vtable(KESTREL_QWEN4_OPS_EXT_NAME, KESTREL_QWEN4_OPS_EXT_VERSION)
            .cast::<KestrelQwen4OpsExtensionV1>();
        unsafe { &*ptr }
    }

    pub(crate) fn qwen4_qsa_ops(&self) -> &'static KestrelQwen4QsaExtensionV1 {
        let ptr = self
            .extension_vtable(KESTREL_QWEN4_QSA_EXT_NAME, KESTREL_QWEN4_QSA_EXT_VERSION)
            .cast::<KestrelQwen4QsaExtensionV1>();
        unsafe { &*ptr }
    }

    pub(crate) fn dflash2_ops(&self) -> &'static KestrelDflash2ExtensionV1 {
        let ptr = self
            .extension_vtable(KESTREL_DFLASH2_EXT_NAME, KESTREL_DFLASH2_EXT_VERSION)
            .cast::<KestrelDflash2ExtensionV1>();
        unsafe { &*ptr }
    }

    pub(crate) fn mistral5_ops(&self) -> &'static KestrelMistral5ExtensionV1 {
        let ptr = self
            .extension_vtable(KESTREL_MISTRAL5_EXT_NAME, KESTREL_MISTRAL5_EXT_VERSION)
            .cast::<KestrelMistral5ExtensionV1>();
        unsafe { &*ptr }
    }

    pub(crate) fn glimmer_ops(&self) -> &'static KestrelGlimmerExtensionV1 {
        let ptr = self
            .extension_vtable(KESTREL_GLIMMER_EXT_NAME, KESTREL_GLIMMER_EXT_VERSION)
            .cast::<KestrelGlimmerExtensionV1>();
        unsafe { &*ptr }
    }

    pub(crate) fn alloc_buffer(&mut self, bytes: u64) -> *mut KestrelBuffer {
        let mut buffer = core::ptr::null_mut();
        let status =
            unsafe { (self.api.buffer_alloc.expect("buffer_alloc"))(self.ctx, bytes, &mut buffer) };
        assert_eq!(status, KESTREL_OK);
        self.buffers.push(buffer);
        buffer
    }

    pub(crate) fn alloc_host(
        &mut self,
        bytes: u64,
    ) -> (*mut KestrelHostBuffer, *mut core::ffi::c_void) {
        let mut handle = core::ptr::null_mut();
        let mut ptr = core::ptr::null_mut();
        let status = unsafe {
            (self.api.pinned_host_alloc.expect("pinned_host_alloc"))(
                self.ctx,
                bytes,
                &mut handle,
                &mut ptr,
            )
        };
        assert_eq!(status, KESTREL_OK);
        self.host_buffers.push(handle);
        (handle, ptr)
    }

    pub(crate) fn upload_bytes(&mut self, bytes: &[u8]) -> *mut KestrelBuffer {
        let buffer = self.alloc_buffer(bytes.len() as u64);
        if !bytes.is_empty() {
            let status = unsafe {
                (self.api.copy_h2d.expect("copy_h2d"))(
                    self.stream,
                    bytes.as_ptr().cast(),
                    buffer,
                    0,
                    bytes.len() as u64,
                )
            };
            assert_eq!(status, KESTREL_OK);
        }
        buffer
    }

    pub(crate) fn upload_f32(&mut self, values: &[f32], dtype: u32) -> *mut KestrelBuffer {
        let bytes = encode_f32(values, dtype);
        self.upload_bytes(&bytes)
    }

    pub(crate) fn upload_u32(&mut self, values: &[u32]) -> *mut KestrelBuffer {
        let mut bytes = Vec::new();
        for &value in values {
            bytes.extend_from_slice(&value.to_ne_bytes());
        }
        self.upload_bytes(&bytes)
    }

    pub(crate) fn upload_i32(&mut self, values: &[i32]) -> *mut KestrelBuffer {
        let mut bytes = Vec::new();
        for &value in values {
            bytes.extend_from_slice(&value.to_ne_bytes());
        }
        self.upload_bytes(&bytes)
    }

    pub(crate) fn read_bytes(&self, buffer: *mut KestrelBuffer, len: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; len];
        if len > 0 {
            let status = unsafe {
                (self.api.copy_d2h.expect("copy_d2h"))(
                    self.stream,
                    buffer,
                    0,
                    bytes.as_mut_ptr().cast(),
                    len as u64,
                )
            };
            assert_eq!(status, KESTREL_OK);
        }
        bytes
    }

    pub(crate) fn read_f32(
        &self,
        buffer: *mut KestrelBuffer,
        count: usize,
        dtype: u32,
    ) -> Vec<f32> {
        let size = match dtype {
            KESTREL_DTYPE_F32 => 4,
            KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => 2,
            _ => panic!("unsupported test float dtype"),
        };
        let bytes = self.read_bytes(buffer, count * size);
        decode_f32(&bytes, dtype)
    }

    pub(crate) fn read_u32(&self, buffer: *mut KestrelBuffer, count: usize) -> Vec<u32> {
        let bytes = self.read_bytes(buffer, count * 4);
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| u32::from_ne_bytes(*chunk))
            .collect()
    }

    pub(crate) fn view(
        &self,
        buffer: *mut KestrelBuffer,
        dtype: u32,
        shape: &[u64],
    ) -> KestrelTensorView {
        self.view_offset(buffer, dtype, shape, 0)
    }

    pub(crate) fn view_offset(
        &self,
        buffer: *mut KestrelBuffer,
        dtype: u32,
        shape: &[u64],
        byte_offset: u64,
    ) -> KestrelTensorView {
        let mut view = empty_tensor_view();
        view.dtype = dtype;
        view.quant = quant_schema_plain(dtype);
        view.buffer = buffer;
        view.byte_offset = byte_offset;
        view.rank = shape.len() as u32;
        let mut strides = [0u64; KESTREL_MAX_TENSOR_RANK as usize];
        let mut accumulated = 1u64;
        for index in (0..shape.len()).rev() {
            strides[index] = accumulated;
            accumulated *= shape[index];
        }
        view.shape[..shape.len()].copy_from_slice(shape);
        view.strides[..shape.len()].copy_from_slice(&strides[..shape.len()]);
        view
    }

    pub(crate) fn try_prepare_weight_view(
        &mut self,
        view: &KestrelWeightView,
    ) -> Result<*mut KestrelPreparedWeight, KestrelStatus> {
        let mut weight = core::ptr::null_mut();
        let status = unsafe {
            (self.api.prepare_weight.expect("prepare_weight"))(self.ctx, view, &mut weight)
        };
        if status == KESTREL_OK {
            self.weights.push(weight);
            Ok(weight)
        } else {
            Err(status)
        }
    }

    pub(crate) fn prepare_weight(
        &mut self,
        values: &[f32],
        shape: [u64; 2],
        dtype: u32,
    ) -> *mut KestrelPreparedWeight {
        let bytes = encode_f32(values, dtype);
        let buffer = self.upload_bytes(&bytes);
        let mut weight_view = empty_weight_view();
        weight_view.dtype = dtype;
        weight_view.quant = quant_schema_plain(dtype);
        weight_view.rank = 2;
        weight_view.shape[0] = shape[0];
        weight_view.shape[1] = shape[1];
        weight_view.strides[0] = shape[1];
        weight_view.strides[1] = 1;
        weight_view.data = KestrelDataSource {
            struct_size: size_of::<KestrelDataSource>() as u32,
            kind: KESTREL_SOURCE_DEVICE,
            host_data: core::ptr::null(),
            host_bytes: 0,
            buffer,
            byte_offset: 0,
            byte_length: bytes.len() as u64,
        };
        let mut weight = core::ptr::null_mut();
        let status = unsafe {
            (self.api.prepare_weight.expect("prepare_weight"))(self.ctx, &weight_view, &mut weight)
        };
        assert_eq!(status, KESTREL_OK);
        self.weights.push(weight);
        weight
    }
}

impl Drop for TestEnv {
    fn drop(&mut self) {
        for &weight in self.weights.iter().rev() {
            if let Some(function) = self.api.prepared_weight_destroy {
                let _ = unsafe { function(weight) };
            }
        }
        for &host in self.host_buffers.iter().rev() {
            if let Some(function) = self.api.pinned_host_free {
                let _ = unsafe { function(host) };
            }
        }
        for &buffer in self.buffers.iter().rev() {
            if let Some(function) = self.api.buffer_free {
                let _ = unsafe { function(buffer) };
            }
        }
        if let Some(function) = self.api.stream_destroy {
            let _ = unsafe { function(self.stream) };
        }
        if let Some(function) = self.api.context_destroy {
            let _ = unsafe { function(self.ctx) };
        }
        if let Some(function) = self.api.plugin_release {
            let _ = unsafe { function(self.plugin) };
        }
    }
}

pub(crate) const TEST_W4_GROUP_SIZE: u32 = 32;

pub(crate) fn quant_group_size(kind: u32) -> u32 {
    match kind {
        KESTREL_QUANT_BLOCK_SCALED => TEST_W4_GROUP_SIZE,
        KESTREL_QUANT_PER_CHANNEL => 0,
        _ => panic!("unsupported test quant kind"),
    }
}

pub(crate) fn sample_values(rows: u32, cols: u32, seed: u32) -> Vec<f32> {
    let len = (rows as usize) * (cols as usize);
    (0..len)
        .map(|index| {
            let mixed = (index as u32)
                .wrapping_mul(17)
                .wrapping_add(seed.wrapping_mul(31));
            let bucket = (mixed % 21) as i32 - 10;
            (bucket as f32) * 0.125
        })
        .collect()
}

pub(crate) struct QuantizedMatrix {
    pub(crate) data: Vec<u8>,
    pub(crate) scales: Vec<u8>,
    pub(crate) rows: u32,
    pub(crate) cols: u32,
    pub(crate) kind: u32,
}

impl QuantizedMatrix {
    pub(crate) fn from_values(values: &[f32], rows: u32, cols: u32, kind: u32) -> Self {
        let (data, scales) = match kind {
            KESTREL_QUANT_BLOCK_SCALED => kestrel_weights::quantize_w4_group32(
                values,
                u64::from(rows),
                u64::from(cols),
                "test",
            )
            .expect("quantize w4"),
            KESTREL_QUANT_PER_CHANNEL => kestrel_weights::quantize_w8_per_channel(
                values,
                u64::from(rows),
                u64::from(cols),
                "test",
            )
            .expect("quantize w8"),
            _ => panic!("unsupported test quant kind"),
        };
        Self {
            data,
            scales,
            rows,
            cols,
            kind,
        }
    }

    pub(crate) fn dequantized(&self) -> Vec<f32> {
        match self.kind {
            KESTREL_QUANT_BLOCK_SCALED => kestrel_weights::dequantize_w4_group32(
                &self.data,
                &self.scales,
                u64::from(self.rows),
                u64::from(self.cols),
            )
            .expect("dequantize w4"),
            KESTREL_QUANT_PER_CHANNEL => kestrel_weights::dequantize_w8_per_channel(
                &self.data,
                &self.scales,
                u64::from(self.rows),
                u64::from(self.cols),
            )
            .expect("dequantize w8"),
            _ => panic!("unsupported test quant kind"),
        }
    }

    pub(crate) fn descriptor(&self) -> KestrelHostQuantMatrix {
        KestrelHostQuantMatrix {
            struct_size: size_of::<KestrelHostQuantMatrix>() as u32,
            quant_kind: self.kind,
            rows: self.rows,
            cols: self.cols,
            group_size: quant_group_size(self.kind),
            reserved0: 0,
            cache_key: 0,
            data: self.data.as_ptr().cast(),
            scales: self.scales.as_ptr().cast(),
            data_bytes: self.data.len() as u64,
            scales_bytes: self.scales.len() as u64,
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
pub(crate) fn create_expert_pool(
    env: &TestEnv,
    max_slots: u32,
    gate_up_rows: u32,
    gate_up_cols: u32,
    down_rows: u32,
    down_cols: u32,
    quant_kind: u32,
    group_size: u32,
) -> *mut KestrelExpertPool {
    let mut pool = core::ptr::null_mut();
    let status = unsafe {
        (env.api.expert_pool_create.expect("expert_pool_create"))(
            env.ctx,
            max_slots,
            gate_up_rows,
            gate_up_cols,
            down_rows,
            down_cols,
            quant_kind,
            group_size,
            &mut pool,
        )
    };
    assert_eq!(status, KESTREL_OK, "expert_pool_create");
    assert!(!pool.is_null());
    pool
}

pub(crate) fn upload_expert_pool_slot(
    env: &TestEnv,
    pool: *mut KestrelExpertPool,
    slot: u32,
    gate_up: &QuantizedMatrix,
    down: &QuantizedMatrix,
) -> KestrelStatus {
    let gate_desc = gate_up.descriptor();
    let down_desc = down.descriptor();
    unsafe {
        (env.api.expert_pool_upload.expect("expert_pool_upload"))(
            env.ctx, env.stream, pool, slot, &gate_desc, &down_desc,
        )
    }
}

pub(crate) fn destroy_expert_pool(env: &TestEnv, pool: *mut KestrelExpertPool) -> KestrelStatus {
    unsafe { (env.api.expert_pool_destroy.expect("expert_pool_destroy"))(pool) }
}

pub(crate) fn create_secondary_context_stream(
    env: &TestEnv,
) -> (*mut KestrelContext, *mut KestrelStream) {
    let mut context = core::ptr::null_mut();
    let status =
        unsafe { (env.api.context_create.expect("context_create"))(env.plugin, 0, &mut context) };
    assert_eq!(status, KESTREL_OK);
    let mut stream = core::ptr::null_mut();
    let status = unsafe { (env.api.stream_create.expect("stream_create"))(context, &mut stream) };
    assert_eq!(status, KESTREL_OK);
    (context, stream)
}

pub(crate) fn destroy_secondary_context_stream(
    env: &TestEnv,
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
) {
    assert_eq!(
        unsafe { (env.api.stream_destroy.expect("stream_destroy"))(stream) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { (env.api.context_destroy.expect("context_destroy"))(context) },
        KESTREL_OK
    );
}

pub(crate) fn assert_close_values(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (index, (&left, &right)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (left - right).abs() <= tolerance,
            "{label} index {index}: actual {left} expected {right} tolerance {tolerance}"
        );
    }
}

pub(crate) fn empty_moe_route_test_args() -> KestrelMoeRouteArgs {
    KestrelMoeRouteArgs {
        struct_size: size_of::<KestrelMoeRouteArgs>() as u32,
        flags: 0,
        hidden: empty_tensor_view(),
        router_weight: core::ptr::null_mut(),
        selected_idx: empty_tensor_view(),
        selected_prob: empty_tensor_view(),
        num_experts: 0,
        top_k: 0,
        hidden_size: 0,
        reserved0: 0,
    }
}

pub(crate) fn empty_moe_forward_cached_test_args() -> KestrelMoeForwardCachedArgs {
    KestrelMoeForwardCachedArgs {
        struct_size: size_of::<KestrelMoeForwardCachedArgs>() as u32,
        flags: 0,
        hidden: empty_tensor_view(),
        out: empty_tensor_view(),
        selected_idx: empty_tensor_view(),
        selected_prob: empty_tensor_view(),
        expert_slots: empty_tensor_view(),
        shared_gate_up: core::ptr::null_mut(),
        shared_down: core::ptr::null_mut(),
        shared_gate_weight: core::ptr::null_mut(),
        pool: core::ptr::null_mut(),
        num_experts: 0,
        top_k: 0,
        moe_intermediate_size: 0,
        shared_intermediate_size: 0,
        hidden_size: 0,
        reserved0: 0,
    }
}
