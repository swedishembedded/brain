// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The MXFP4 decode GEMV's slots ([`crate::native_upgrade::MXFP4_GEMV_SLOTS`], one per row capacity): a synthetic MXFP4
//! weight and f32 activation rows, every native candidate and the WGSL kernel itself ([`super::REFERENCE`]) run on it,
//! judged by [`super::admit`] against the f64 product of the activations and the stored weight, and timed launch by launch
//! with the weight copies cycled past the L2 as a decode step streams them.
//!
//! Every decoded weight is exact and the activations are read as f32, so the inputs cost no rounding: the bound is
//! [`super::ALPHA`] times the fp32 accumulation floor.

use super::{admit, mix, sample_positions, Errors, Verdict, F32_EPS, MAX_LAUNCHES, MIN_LAUNCHES};
use crate::native_upgrade::Active;
use crate::Gpu;

/// Launches of the WGSL reference timed per class.
const REFERENCE_LAUNCHES: usize = 15;

/// Distinct weight bytes cycled per timing: past the L2, as a decode step reads its weights from memory.
const FOOTPRINT_BYTES: u64 = 192 << 20;

/// The E2M1 values (bit 3 the sign).
const E2M1: [f64; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// The dispatch params of an `m`-row product with an `n x k` weight: `[m, k, count, first, xr0, pad, rpw, pad]` with the
/// rounds a workgroup walks as `model::ops::stored_gemv_step` picks them.
pub(super) fn params(m: u32, k: u32, n: u32) -> Vec<u32> {
    vec![m, k, n, 0, 0, 0, rounds(n), 0]
}

fn rounds(n: u32) -> u32 {
    (n.div_ceil(4) / 528).clamp(1, 16)
}

/// Run and time every candidate of an MXFP4 GEMV slot (`kind`, the handle's pipeline slot of it) and the WGSL kernel on an
/// `m`-row product with an `n x k` weight, each judged by [`admit`] first.
pub(super) fn time_class(gpu: &Gpu, kind: usize, cands: &[&Active], (m, k, n): (u32, u32, u32), timing: bool) -> Vec<(String, Verdict)> {
    let x: Vec<f32> = (0..u64::from(m) * u64::from(k)).map(|i| ((mix(i ^ (5 << 40)) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();
    let w = super::packed_i8((n as usize) * (k as usize) / 8, 6);
    let s: Vec<u32> = (0..(n as u64) * u64::from(k) / 128).map(|i| u32::from_le_bytes(std::array::from_fn(|b| 118 + (mix((i * 4 + b as u64) ^ (7 << 40)) % 10) as u8))).collect();
    let weight = |c: u32, idx: u32| -> f64 {
        let at = c as usize * k as usize + idx as usize;
        let code = (w[at / 8] >> (4 * (at % 8))) & 0xF;
        let blk = at / 32;
        let e = (s[blk / 4] >> (8 * (blk % 4))) & 0xFF;
        E2M1[code as usize] * 2f64.powi(e as i32 - 127)
    };
    let positions = sample_positions(m, n);
    let reference: Vec<(f64, f64)> = positions
        .iter()
        .map(|&(r, c)| {
            (0..k).fold((0.0f64, 0.0f64), |(sum, abs), i| {
                let t = f64::from(x[(r * k + i) as usize]) * weight(c, i);
                (sum + t, abs + t.abs())
            })
        })
        .collect();
    let floor = Errors {
        rms: F32_EPS * (reference.iter().map(|(_, abs)| abs * abs).sum::<f64>() / reference.len().max(1) as f64).sqrt(),
        max: F32_EPS * reference.iter().fold(0.0f64, |a, (_, abs)| a.max(*abs)),
    };
    let xb = gpu.storage(x.len() as u64);
    gpu.write_f32(&xb, &x);
    let wbytes = 4 * (w.len() + s.len()) as u64;
    let copies = if timing { FOOTPRINT_BYTES.div_ceil(wbytes).clamp(1, 128) as usize } else { 1 };
    let weights: Vec<_> = (0..copies)
        .map(|i| {
            let (wb, sb) = (gpu.storage(w.len() as u64), gpu.storage(s.len() as u64));
            if i == 0 {
                gpu.write(&wb, &w);
                gpu.write(&sb, &s);
            }
            (wb, sb)
        })
        .collect();
    let y = gpu.storage(u64::from(m) * u64::from(n));
    let poison = vec![f32::NAN; (m * n) as usize];
    let p = params(m, k, n);
    let judge = |step: crate::Step| -> Result<(), String> {
        gpu.write_f32(&y, &poison);
        gpu.submit(&[], &[step]);
        gpu.poll_wait();
        let got = gpu.read(&y, (m * n) as usize);
        let errors: Vec<f64> = positions.iter().zip(&reference).map(|(&(r, c), (truth, _))| (f64::from(got[(r * n + c) as usize]) - truth).abs()).collect();
        admit(Errors::of(&errors), Errors { rms: 0.0, max: 0.0 }, floor)
    };
    let launches = copies.clamp(MIN_LAUNCHES, MAX_LAUNCHES);
    let time = |steps: Vec<crate::Step>| match crate::launch_stats::measure(gpu, &steps) {
        Some(stats) => Verdict::timed(&stats, wbytes),
        None => Verdict::Rejected("no device timing".into()),
    };
    let mut results = Vec::new();
    for c in cands {
        let blocks = (c.blocks)(&p, c.tile);
        let step = |i: usize| gpu.native_step_raw(c.id, &[&xb, &weights[i % copies].0, &weights[i % copies].1, &y], &p, blocks);
        let verdict = match step(0).map(judge) {
            None => Verdict::Rejected("backend declined the launch".into()),
            Some(Err(why)) => Verdict::Rejected(why),
            Some(Ok(())) if !timing => Verdict::Timed { us: f64::NAN, gbs: 0.0, min_us: f64::NAN, stretched: 0.0 },
            Some(Ok(())) => time((0..launches).filter_map(step).collect()),
        };
        results.push((c.kernel.to_owned(), verdict));
    }
    let grid = crate::Dispatch::Workgroups(n.div_ceil(4).div_ceil(rounds(n)));
    let step = |i: usize| gpu.wgsl_step_raw(kind, &[&xb, &weights[i % copies].0, &weights[i % copies].1, &y], &p, grid);
    let verdict = match judge(step(0)) {
        Err(why) => Verdict::Rejected(why),
        Ok(()) if !timing => Verdict::Timed { us: f64::NAN, gbs: 0.0, min_us: f64::NAN, stretched: 0.0 },
        Ok(()) => time((0..REFERENCE_LAUNCHES.max(launches.min(MAX_LAUNCHES))).map(step).collect()),
    };
    results.push((super::REFERENCE.to_owned(), verdict));
    results
}

/// Every candidate of `gpu`'s MXFP4 GEMV slot holding `m` rows and the WGSL kernel on an `m`-row product with an `n x k`
/// weight, timed (`timing`) or only judged. For tests and the measurement tests.
pub fn time_mxfp4_gemv(gpu: &Gpu, m: u32, k: u32, n: u32, timing: bool) -> Vec<(String, Verdict)> {
    let Some(slot) = crate::native_upgrade::MXFP4_GEMV_SLOTS.iter().find(|s| s.ends_with(&format!("={}", [1, 2, 4, 8].into_iter().find(|c| *c >= m).unwrap_or(8)))) else { return Vec::new() };
    let Some(kind) = gpu.kernel_index(slot) else { return Vec::new() };
    let p = params(m, k, n);
    let cands: Vec<&Active> = crate::native_upgrade::candidates(gpu.native_rows(), kind, &p).collect();
    let timing = timing && gpu.set_kernel_timing(true);
    let out = time_class(gpu, kind, &cands, (m, k, n), timing);
    if timing {
        gpu.set_kernel_timing(false);
    }
    out
}
