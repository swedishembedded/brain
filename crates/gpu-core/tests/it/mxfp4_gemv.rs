// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The MXFP4 stored-format GEMV (`matmul_mxfp4_gemv`, every row-capacity build): rows `first .. first + count` of an
//! OCP MXFP4 weight (two E2M1 codes a byte, element `2i` in the low nibble, one E8M0 power-of-two scale byte per 32)
//! against activation rows `xr0 .. xr0 + m`, over several 4-row rounds a workgroup, equal an f64 oracle of the decoded
//! weights times the unquantised activations to f32 rounding of the running sum. The kernel shares its lane tables
//! through workgroup memory, so it runs where the device has workgroup reductions (not the CPU JIT).

use data::rng::{random_seed, Lcg};
use gpu_core::{Dispatch, Gpu};

fn kernels() -> &'static [(&'static str, &'static str)] {
    static LIST: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| kernels::template::GEMV_ROW_CAPACITIES.iter().map(|&cap| kernels::template::interned("matmul_mxfp4_gemv", kernels::MATMUL_MXFP4_GEMV, &[("MAXM", cap)]).expect("the GEMV declares MAXM")).collect())
}

/// The build for `m` rows: the first capacity that holds them.
fn k_gemv(m: usize) -> usize {
    kernels::template::GEMV_ROW_CAPACITIES.iter().position(|c| *c as usize >= m).expect("a capacity holds m")
}

fn e2m1(c: u8) -> f64 {
    let mag = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(c & 7)];
    if c & 8 != 0 { -mag } else { mag }
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks(4).map(|c| c.iter().enumerate().fold(0u32, |w, (i, b)| w | u32::from(*b) << (8 * i))).collect()
}

fn upload_u32(gpu: &Gpu, v: &[u32]) -> gpu_core::DeviceBuffer {
    let b = gpu.storage(v.len().max(1) as u64);
    gpu.write(&b, v);
    b
}

#[brain_testutil::test]
fn the_mxfp4_gemv_matches_the_decoded_reference_at_every_row_count() {
    let gpu = gpu_core::testgpu::dev(kernels());
    if !gpu.caps().workgroup_reductions {
        return brain_testutil::skip_unavailable("matmul_mxfp4_gemv needs workgroup reductions (not the CPU JIT)");
    }
    let seed = random_seed();
    let mut r = Lcg::new(seed);
    // 4-row rounds: 61 rows read from row 7 are 16 rounds, walked two a workgroup (rpw 2), the last one ragged
    let (k, n, first, count, xr0, rpw) = (640usize, 70usize, 7usize, 61usize, 2usize, 2u32);
    let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next_u32() as u8).collect();
    let scales: Vec<u8> = (0..n * k / 32).map(|_| (118 + r.next_u32() % 16) as u8).collect();
    let (wb, sb) = (upload_u32(&gpu, &words(&codes)), upload_u32(&gpu, &words(&scales)));
    let weight = |row: usize, i: usize| {
        let e = row * k + i;
        e2m1((codes[e / 2] >> (4 * (e % 2))) & 15) * 2f64.powi(i32::from(scales[e / 32]) - 127)
    };
    for m in [1usize, 2, 3, 5, 8] {
        let x = Lcg::new(seed + m as u64).vec_scaled((xr0 + m) * k, 1.0);
        let (xb, y) = (gpu.storage_init("x", &x), gpu.storage((m * count) as u64));
        gpu.write(&y, &vec![0x7fc0_dead; m * count]);
        let params = [m as u32, k as u32, count as u32, first as u32, xr0 as u32, 0, rpw, 0];
        gpu.submit(&[], &[gpu.dispatch(k_gemv(m), &[&xb, &wb, &sb, &y], &params, Dispatch::Workgroups((count as u32).div_ceil(4).div_ceil(rpw)))]);
        gpu.poll_wait();
        let got = gpu.read(&y, m * count);
        for row in 0..m {
            let xs = &x[(xr0 + row) * k..(xr0 + row + 1) * k];
            for c in 0..count {
                let terms = (0..k).map(|i| weight(first + c, i) * f64::from(xs[i]));
                let (want, sq) = terms.fold((0.0f64, 0.0f64), |(s, q), t| (s + t, q + t * t));
                let g = got[row * count + c];
                assert!(g.is_finite(), "m={m} row {row} col {c}: not written");
                assert!((f64::from(g) - want).abs() <= 2e-5 * sq.sqrt() + 1e-9, "m={m} row {row} col {c}: {g}, oracle {want}");
            }
        }
    }
}
