use core::mem::size_of;

use kestrel_backend_abi::*;
use kestrel_vision_ext::*;

use crate::test_util::TestEnv;
use crate::tests_vision::{DTYPES, F32, assert_close, expect_status, vision_ops};

fn normalize_expected(
    bytes: &[u8],
    num_patches: usize,
    patch_size: usize,
    temporal: usize,
    mean: [f32; 3],
    std: [f32; 3],
    flags: u32,
) -> Vec<f32> {
    let pp = patch_size * patch_size;
    let pixels = temporal * pp;
    let patch_dim = pixels * 3;
    let channel_first = flags & KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST != 0;
    let temporal_inner = flags & KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER != 0;
    let mut out = vec![0.0_f32; num_patches * patch_dim];
    for patch in 0..num_patches {
        for t in 0..temporal {
            for dy in 0..patch_size {
                for dx in 0..patch_size {
                    let pixel = t * pp + dy * patch_size + dx;
                    let spatial = dy * patch_size + dx;
                    for c in 0..3 {
                        let byte = bytes[patch * patch_dim + pixel * 3 + c];
                        let value = ((f64::from(byte) / 255.0 - f64::from(mean[c]))
                            / f64::from(std[c])) as f32;
                        let offset = match (channel_first, temporal_inner) {
                            (false, false) => pixel * 3 + c,
                            (false, true) => (spatial * temporal + t) * 3 + c,
                            (true, false) => c * pixels + pixel,
                            (true, true) => c * pixels + spatial * temporal + t,
                        };
                        out[patch * patch_dim + offset] = value;
                    }
                }
            }
        }
    }
    out
}

#[test]
fn normalize_patchify_covers_all_layouts_and_dtypes() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.normalize_patchify.expect("normalize_patchify");
    let num_patches = 2usize;
    let patch_size = 2usize;
    let temporal = 2usize;
    let patch_dim = temporal * patch_size * patch_size * 3;
    let bytes: Vec<u8> = (0..num_patches * patch_dim)
        .map(|index| ((index * 37 + 11) % 256) as u8)
        .collect();
    let mean = [0.48145466f32, 0.4578275, 0.40821073];
    let std = [0.26862954f32, 0.261_302_6, 0.275_777_1];
    let src = env.upload_bytes(&bytes);
    for dtype in DTYPES {
        for flags in [
            0u32,
            KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST,
            KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER,
            KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST
                | KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER,
        ] {
            let dst = env.alloc_buffer((num_patches * patch_dim * 4) as u64);
            let mut args = KestrelVisionNormalizePatchifyArgs::new();
            args.flags = flags;
            args.src = env.view(
                src,
                KESTREL_DTYPE_UINT8,
                &[num_patches as u64, patch_dim as u64],
            );
            args.dst = env.view(dst, dtype, &[num_patches as u64, patch_dim as u64]);
            args.mean = mean;
            args.std = std;
            args.num_patches = num_patches as u32;
            args.patch_size = patch_size as u32;
            args.temporal_patch_size = temporal as u32;
            args.patch_dim = patch_dim as u32;
            expect_status(
                unsafe { call(env.ctx, env.stream, &args) },
                KESTREL_OK,
                "normalize patchify",
            );
            let actual = env.read_f32(dst, num_patches * patch_dim, dtype);
            let expected =
                normalize_expected(&bytes, num_patches, patch_size, temporal, mean, std, flags);
            assert_close(
                &actual,
                &expected,
                dtype,
                &format!("patchify flags {flags}"),
            );
        }
    }
}

#[test]
fn normalize_patchify_validates_args_and_shapes() {
    let mut env = TestEnv::new();
    let ops = vision_ops(&env);
    let call = ops.normalize_patchify.expect("normalize_patchify");
    let bytes = vec![0u8; 24];
    let src = env.upload_bytes(&bytes);
    let dst = env.alloc_buffer(24 * 4);
    let mut args = KestrelVisionNormalizePatchifyArgs::new();
    args.src = env.view(src, KESTREL_DTYPE_UINT8, &[1, 24]);
    args.dst = env.view(dst, F32, &[1, 24]);
    args.mean = [0.5, 0.5, 0.5];
    args.std = [0.5, 0.5, 0.5];
    args.num_patches = 1;
    args.patch_size = 2;
    args.temporal_patch_size = 2;
    args.patch_dim = 24;

    let mut bad = args;
    bad.flags = 4;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "patchify unknown flag",
    );
    let mut bad = args;
    bad.struct_size = (size_of::<KestrelVisionNormalizePatchifyArgs>() - 4) as u32;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "patchify short struct",
    );
    let mut bad = args;
    bad.patch_dim = 21;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "patchify patch_dim mismatch",
    );
    let mut bad = args;
    bad.patch_size = 0;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "patchify zero patch_size",
    );
    let mut bad = args;
    bad.std = [0.5, 0.0, 0.5];
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "patchify zero std",
    );
    let mut bad = args;
    bad.src = env.view(src, F32, &[2, 6]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "patchify src dtype",
    );
    let mut bad = args;
    bad.dst = env.view(dst, KESTREL_DTYPE_INT32, &[1, 24]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_UNSUPPORTED,
        "patchify non-float dst",
    );
    let mut bad = args;
    bad.src = env.view(src, KESTREL_DTYPE_UINT8, &[2, 12]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "patchify src shape",
    );
    let mut bad = args;
    bad.num_patches = 2;
    expect_status(
        unsafe { call(env.ctx, env.stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "patchify num_patches mismatch",
    );
    expect_status(
        unsafe { call(env.ctx, env.stream, core::ptr::null()) },
        KESTREL_ERR_INVALID_ARG,
        "patchify null args",
    );
    let empty_src = env.alloc_buffer(0);
    let empty_dst = env.alloc_buffer(0);
    let mut empty = args;
    empty.num_patches = 0;
    empty.src = env.view(empty_src, KESTREL_DTYPE_UINT8, &[0, 24]);
    empty.dst = env.view(empty_dst, F32, &[0, 24]);
    expect_status(
        unsafe { call(env.ctx, env.stream, &empty) },
        KESTREL_OK,
        "patchify zero patches",
    );
}
