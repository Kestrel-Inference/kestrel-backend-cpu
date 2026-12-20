// SPDX-License-Identifier: Apache-2.0

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;

use crate::ops_qwen4::expert_pool_slot_snapshot;
use crate::test_util::{
    QuantizedMatrix, TestEnv, create_expert_pool, create_secondary_context_stream,
    destroy_expert_pool, destroy_secondary_context_stream, quant_group_size, sample_values,
    upload_expert_pool_slot,
};
use crate::tests_native_support::{all_native_kinds, block_info, fixture, native_host_matrix};

fn upload_entry(
    slot: u32,
    gate_up: KestrelHostQuantMatrix,
    down: KestrelHostQuantMatrix,
) -> KestrelExpertUpload {
    KestrelExpertUpload {
        struct_size: size_of::<KestrelExpertUpload>() as u32,
        slot,
        gate_up,
        down,
    }
}

unsafe fn call_upload_batch(
    env: &TestEnv,
    pool: *mut KestrelExpertPool,
    uploads: *const KestrelExpertUpload,
    count: u64,
) -> KestrelStatus {
    let upload = env
        .api
        .expert_pool_upload_batch
        .expect("expert_pool_upload_batch");
    unsafe { upload(env.ctx, env.stream, pool, uploads, count) }
}

#[test]
fn expert_pool_upload_batch_matches_repeated_uploads_for_canonical_and_native_kinds() {
    let env = TestEnv::new();
    let pool = create_expert_pool(&env, 0, 4, 4, 4, 2, KESTREL_QUANT_PER_CHANNEL, 0);
    assert_eq!(
        unsafe { call_upload_batch(&env, pool, ptr::null(), 0) },
        KESTREL_OK,
        "zero-count batch is a no-op"
    );
    assert_eq!(destroy_expert_pool(&env, pool), KESTREL_OK);

    for kind in [KESTREL_QUANT_BLOCK_SCALED, KESTREL_QUANT_PER_CHANNEL] {
        let group = quant_group_size(kind);
        let gate_rows = 8u32;
        let gate_cols = 32u32;
        let down_rows = 4u32;
        let down_cols = 32u32;
        let single_pool = create_expert_pool(
            &env, 2, gate_rows, gate_cols, down_rows, down_cols, kind, group,
        );
        let batch_pool = create_expert_pool(
            &env, 2, gate_rows, gate_cols, down_rows, down_cols, kind, group,
        );
        let gates: Vec<_> = (0..2)
            .map(|expert| {
                QuantizedMatrix::from_values(
                    &sample_values(gate_rows, gate_cols, 100 + expert),
                    gate_rows,
                    gate_cols,
                    kind,
                )
            })
            .collect();
        let downs: Vec<_> = (0..2)
            .map(|expert| {
                QuantizedMatrix::from_values(
                    &sample_values(down_rows, down_cols, 200 + expert),
                    down_rows,
                    down_cols,
                    kind,
                )
            })
            .collect();
        for expert in 0..2 {
            assert_eq!(
                upload_expert_pool_slot(
                    &env,
                    single_pool,
                    expert as u32,
                    &gates[expert],
                    &downs[expert]
                ),
                KESTREL_OK
            );
        }
        let entries = [
            upload_entry(1, gates[1].descriptor(), downs[1].descriptor()),
            upload_entry(0, gates[0].descriptor(), downs[0].descriptor()),
        ];
        assert_eq!(
            unsafe { call_upload_batch(&env, batch_pool, entries.as_ptr(), entries.len() as u64) },
            KESTREL_OK
        );
        assert_eq!(
            expert_pool_slot_snapshot(single_pool),
            expert_pool_slot_snapshot(batch_pool),
            "batch upload slot bytes must match repeated uploads for kind {kind}"
        );
        assert_eq!(destroy_expert_pool(&env, single_pool), KESTREL_OK);
        assert_eq!(destroy_expert_pool(&env, batch_pool), KESTREL_OK);
    }

    for &kind in all_native_kinds() {
        let (block_elements, _) = block_info(kind);
        let hidden = block_elements;
        let intermediate = block_elements;
        let gate_rows = 2 * intermediate;
        let single_pool = create_expert_pool(
            &env,
            2,
            gate_rows,
            hidden,
            hidden,
            intermediate,
            kind,
            block_elements,
        );
        let batch_pool = create_expert_pool(
            &env,
            2,
            gate_rows,
            hidden,
            hidden,
            intermediate,
            kind,
            block_elements,
        );
        let gates = [
            fixture(kind, gate_rows, hidden, 300),
            fixture(kind, gate_rows, hidden, 301),
        ];
        let downs = [
            fixture(kind, hidden, intermediate, 302),
            fixture(kind, hidden, intermediate, 303),
        ];
        for expert in 0..2 {
            let gate_desc = native_host_matrix(&gates[expert]);
            let down_desc = native_host_matrix(&downs[expert]);
            let upload = env.api.expert_pool_upload.expect("expert_pool_upload");
            assert_eq!(
                unsafe {
                    upload(
                        env.ctx,
                        env.stream,
                        single_pool,
                        expert as u32,
                        &gate_desc,
                        &down_desc,
                    )
                },
                KESTREL_OK
            );
        }
        let entries = [
            upload_entry(
                0,
                native_host_matrix(&gates[0]),
                native_host_matrix(&downs[0]),
            ),
            upload_entry(
                1,
                native_host_matrix(&gates[1]),
                native_host_matrix(&downs[1]),
            ),
        ];
        assert_eq!(
            unsafe { call_upload_batch(&env, batch_pool, entries.as_ptr(), entries.len() as u64) },
            KESTREL_OK
        );
        assert_eq!(
            expert_pool_slot_snapshot(single_pool),
            expert_pool_slot_snapshot(batch_pool),
            "native batch upload slot bytes must match repeated uploads for kind {kind}"
        );
        assert_eq!(destroy_expert_pool(&env, single_pool), KESTREL_OK);
        assert_eq!(destroy_expert_pool(&env, batch_pool), KESTREL_OK);
    }
}

#[test]
fn expert_pool_upload_batch_validation_is_all_or_nothing_and_rejects_duplicate_slots() {
    let env = TestEnv::new();
    let kind = KESTREL_QUANT_PER_CHANNEL;
    let gate = QuantizedMatrix::from_values(&sample_values(4, 4, 1), 4, 4, kind);
    let down = QuantizedMatrix::from_values(&sample_values(4, 2, 2), 4, 2, kind);
    let pool = create_expert_pool(&env, 2, 4, 4, 4, 2, kind, 0);
    let base_gate = gate.descriptor();
    let base_down = down.descriptor();
    let initial = [upload_entry(0, base_gate, base_down)];
    assert_eq!(
        unsafe { call_upload_batch(&env, pool, initial.as_ptr(), 1) },
        KESTREL_OK
    );
    let before = expert_pool_slot_snapshot(pool);

    let replacement_gate =
        QuantizedMatrix::from_values(&sample_values(4, 4, 3), 4, 4, kind).descriptor();
    let replacement_down =
        QuantizedMatrix::from_values(&sample_values(4, 2, 4), 4, 2, kind).descriptor();
    let mut bad = replacement_gate;
    bad.data_bytes -= 1;
    let entries = [
        upload_entry(1, replacement_gate, replacement_down),
        upload_entry(0, bad, replacement_down),
    ];
    assert_eq!(
        unsafe { call_upload_batch(&env, pool, entries.as_ptr(), 2) },
        KESTREL_ERR_INVALID_ARG,
        "second invalid entry must fail the whole batch"
    );
    assert_eq!(
        expert_pool_slot_snapshot(pool),
        before,
        "validation failure must leave slots unchanged"
    );

    let duplicate = [
        upload_entry(1, replacement_gate, replacement_down),
        upload_entry(1, base_gate, base_down),
    ];
    assert_eq!(
        unsafe { call_upload_batch(&env, pool, duplicate.as_ptr(), 2) },
        KESTREL_ERR_INVALID_ARG,
        "duplicate slots rejected"
    );
    assert_eq!(expert_pool_slot_snapshot(pool), before);

    let mut bad_struct = upload_entry(0, replacement_gate, replacement_down);
    bad_struct.slot = 1;
    bad_struct.struct_size = (size_of::<KestrelExpertUpload>() - 4) as u32;
    let bad_entries = [
        upload_entry(0, replacement_gate, replacement_down),
        bad_struct,
    ];
    assert_eq!(
        unsafe { call_upload_batch(&env, pool, bad_entries.as_ptr(), 2) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(expert_pool_slot_snapshot(pool), before);

    let valid = [upload_entry(1, replacement_gate, replacement_down)];
    assert_eq!(
        unsafe { call_upload_batch(&env, pool, valid.as_ptr(), 1) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { call_upload_batch(&env, ptr::null_mut(), valid.as_ptr(), 1) },
        KESTREL_ERR_INVALID_ARG,
        "null pool"
    );
    assert_eq!(
        unsafe { call_upload_batch(&env, pool, ptr::null(), 1) },
        KESTREL_ERR_INVALID_ARG,
        "null uploads with count > 0"
    );
    let out_of_range = [
        upload_entry(1, replacement_gate, replacement_down),
        upload_entry(2, replacement_gate, replacement_down),
    ];
    assert_eq!(
        unsafe { call_upload_batch(&env, pool, out_of_range.as_ptr(), 2) },
        KESTREL_ERR_INVALID_ARG,
        "slot out of range"
    );
    assert_eq!(
        unsafe { call_upload_batch(&env, pool, ptr::null(), 0) },
        KESTREL_OK,
        "null uploads with count == 0 is a no-op"
    );

    let (second_ctx, second_stream) = create_secondary_context_stream(&env);
    let upload_batch = env
        .api
        .expert_pool_upload_batch
        .expect("expert_pool_upload_batch");
    assert_eq!(
        unsafe { upload_batch(second_ctx, second_stream, pool, valid.as_ptr(), 1) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { upload_batch(env.ctx, second_stream, pool, valid.as_ptr(), 1) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { upload_batch(second_ctx, env.stream, pool, valid.as_ptr(), 1) },
        KESTREL_ERR_INVALID_ARG
    );
    destroy_secondary_context_stream(&env, second_ctx, second_stream);

    let zero_pool = create_expert_pool(&env, 0, 4, 4, 4, 2, kind, 0);
    assert_eq!(
        unsafe { call_upload_batch(&env, zero_pool, valid.as_ptr(), 1) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(destroy_expert_pool(&env, zero_pool), KESTREL_OK);
    assert_eq!(destroy_expert_pool(&env, pool), KESTREL_OK);
}
