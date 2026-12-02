// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The grouped expert GEMMs' tensor-core slots ([`crate::native_upgrade::GROUPED_TC_SLOTS`]): a synthetic round of experts
//! over compacted rows, every native candidate and the slot's own WGSL reference ([`super::REFERENCE`]) run on it, judged
//! by [`super::admit`] against the f64 product of the fp32 operands, and timed launch by launch.
//!
//! The admission bound is the error of rounding both operands to bf16 (what a bf16 tensor-core candidate consumes) times
//! [`super::ALPHA`], floored at the fp32 accumulation error: the WGSL reference, which consumes the operands as they are,
//! passes far inside it, and a candidate that addresses a wrong expert, row or tile moves an output by its own size.

use super::{admit, mix, round_bf16, Errors, Verdict, F32_EPS, MIN_LAUNCHES};
use crate::native_upgrade::Active;
use crate::{DeviceBuffer, Gpu};

/// Launches of the WGSL reference timed per class: it runs an order of magnitude slower than a tensor-core candidate
/// where one is offered, so a few launches decide the class; on a device without one it is the only alternative.
const REFERENCE_LAUNCHES: usize = 3;

/// The synthetic round of one class of a grouped slot: `e` experts of about `per` compacted rows each (one expert with
/// none, one with twice as many, two with a ragged tail, so the empty-expert, multi-tile and tail paths all run), a
/// contraction `k` and an output width `n` as the slot's params name them.
pub(super) struct Problem {
    /// The plain slot whose WGSL source the tensor-core slot carries.
    pub base: &'static str,
    pub e: u32,
    pub k: u32,
    pub n: u32,
    pub counts: Vec<u32>,
}

impl Problem {
    /// Compacted rows in the round at most (a real round of a top-8 model over 4096 tokens has 32768, one expert-parallel
    /// shard a quarter of that): a class is timed on a whole number of experts up to this.
    const ROWS: u32 = 8192;
    /// Experts in the round: few enough that a bank of the largest class stays a few hundred MB.
    const MIN_EXPERTS: u32 = 4;
    const MAX_EXPERTS: u32 = 8;
    /// Everything about the round a stored table depends on, for its store key.
    pub(super) const KEY: &'static str = "rows-8192-experts-4-8-skew-1";

    pub(super) fn new(base: &'static str, per: u32, k: u32, n: u32) -> Problem {
        let per = per.max(16);
        Self::with_experts(base, (Self::ROWS / per).clamp(Self::MIN_EXPERTS, Self::MAX_EXPERTS), per, k, n)
    }

    /// The round of [`Self::new`] over `e` (at least 4) experts.
    fn with_experts(base: &'static str, e: u32, per: u32, k: u32, n: u32) -> Problem {
        let (e, per) = (e.max(Self::MIN_EXPERTS), per.max(16));
        let mut counts = vec![per; e as usize];
        counts[0] += counts[1];
        counts[1] = 0;
        counts[2] -= 5;
        counts[3] += 5;
        Problem { base, e, k, n, counts }
    }

    pub(super) fn rows(&self) -> u32 {
        self.counts.iter().sum()
    }

    fn starts(&self) -> Vec<u32> {
        self.counts.iter().scan(0u32, |s, &c| { let at = *s; *s += c; Some(at) }).collect()
    }

    /// Each expert's first 128-row tile, as `moe_group_counts` and the scan leave it.
    fn tile_starts(&self) -> Vec<u32> {
        self.counts.iter().scan(0u32, |s, &c| { let at = *s; *s += c.div_ceil(128); Some(at) }).collect()
    }

    /// The dispatch's params, as `model::moe` builds them (the input gradient written, not accumulated).
    pub(super) fn params(&self) -> Vec<u32> {
        let mut p = vec![self.k, self.n, self.e, self.rows()];
        if self.base == "matmul_grouped_nn" {
            p.push(0);
        }
        p
    }

    /// The expert a compacted row belongs to.
    fn expert_of(&self, row: u32) -> usize {
        let starts = self.starts();
        (0..self.counts.len()).rev().find(|&i| starts[i] <= row && self.counts[i] > 0).unwrap_or(0)
    }

    /// Sampled outputs: `(row, col)` of the `[rows, n]` output for the forward and input gradient, `(expert, nn, kk)` folded
    /// into `(expert * n + nn, kk)` of the `[e * n, k]` gradient bank for the weight gradient. Tile and tail edges of the
    /// experts with rows, against the column edges.
    fn positions(&self) -> Vec<(u32, u32)> {
        let starts = self.starts();
        let mut out = Vec::new();
        let edge = |len: u32| [0, 1, 7, 8, 63, 64, 127, 128, len / 2, len.saturating_sub(1)];
        let experts = [0usize, 2, 3, self.counts.len() - 1];
        if self.base == "matmul_grouped_dw" {
            for &e in &experts {
                for nn in edge(self.n) {
                    for kk in edge(self.k) {
                        let p = (e as u32 * self.n + nn, kk);
                        if nn < self.n && kk < self.k && !out.contains(&p) {
                            out.push(p);
                        }
                    }
                }
            }
            return out;
        }
        let mut rows = Vec::new();
        for &e in &experts {
            let (s, c) = (starts[e], self.counts[e]);
            for off in [0, 127, 128, c / 2, c.saturating_sub(1)] {
                if off < c && !rows.contains(&(s + off)) {
                    rows.push(s + off);
                }
            }
        }
        for &r in &rows {
            for c in edge(self.n) {
                if c < self.n && !out.contains(&(r, c)) {
                    out.push((r, c));
                }
            }
        }
        out
    }
}

/// `count` values uniform in [-1, 1), deterministic in `salt`.
fn values(count: usize, salt: u64) -> Vec<f32> {
    (0..count as u64).map(|i| ((mix(i ^ (salt << 40)) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect()
}

/// The f64 dot product of `terms` pairs, exact or with both operands rounded to bf16; and the sum of the terms' sizes.
fn dot(terms: impl Iterator<Item = (f32, f32)>, bf16: bool) -> (f64, f64) {
    let (mut s, mut abs) = (0.0f64, 0.0f64);
    for (a, b) in terms {
        let (a, b) = if bf16 { (round_bf16(f64::from(a)), round_bf16(f64::from(b))) } else { (f64::from(a), f64::from(b)) };
        s += a * b;
        abs += (a * b).abs();
    }
    (s, abs)
}

/// The operands of one round and the f64 value of a sampled output.
struct Operands {
    a: Vec<f32>,
    b: Vec<f32>,
}

impl Operands {
    /// The forward reads `x [rows, k]` and the bank `[e, n, k]`; the input gradient `dy [rows, k]` and the bank `[e, k, n]`;
    /// the weight gradient `dy [rows, n]` and `x [rows, k]`.
    fn new(p: &Problem) -> Operands {
        let (rows, k, n, e) = (p.rows() as usize, p.k as usize, p.n as usize, p.e as usize);
        match p.base {
            "matmul_grouped_dw" => Operands { a: values(rows * n, 1), b: values(rows * k, 2) },
            _ => Operands { a: values(rows * k, 1), b: values(e * n * k, 2) },
        }
    }

    fn value(&self, p: &Problem, (r, c): (u32, u32), bf16: bool) -> (f64, f64) {
        let (k, n) = (p.k as usize, p.n as usize);
        let (r, c) = (r as usize, c as usize);
        match p.base {
            "matmul_reg3_grouped" => {
                let e = p.expert_of(r as u32);
                let w = &self.b[(e * n + c) * k..(e * n + c + 1) * k];
                dot(self.a[r * k..(r + 1) * k].iter().copied().zip(w.iter().copied()), bf16)
            }
            "matmul_grouped_nn" => {
                let e = p.expert_of(r as u32);
                dot((0..k).map(|kk| (self.a[r * k + kk], self.b[(e * k + kk) * n + c])), bf16)
            }
            _ => {
                let (e, nn) = (r / n, r % n);
                let start: u32 = p.counts[..e].iter().sum();
                let rows = start as usize..(start + p.counts[e]) as usize;
                dot(rows.map(|row| (self.a[row * n + nn], self.b[row * k + c])), bf16)
            }
        }
    }
}

/// Run and time every candidate of a grouped tensor-core slot (`kind`, the handle's pipeline slot of it) and its WGSL
/// reference on the round `p`, each judged by [`admit`] first.
pub(super) fn time_class(gpu: &Gpu, kind: usize, cands: &[&Active], p: &Problem, timing: bool) -> Vec<(String, Verdict)> {
    let ops = Operands::new(p);
    let upload_f32 = |v: &[f32]| {
        let b = gpu.storage(v.len().max(1) as u64);
        gpu.write_f32(&b, v);
        b
    };
    let upload_u32 = |v: &[u32]| {
        let b = gpu.storage(v.len().max(1) as u64);
        gpu.write(&b, v);
        b
    };
    let (a, b) = (upload_f32(&ops.a), upload_f32(&ops.b));
    let (starts, counts, tiles) = (upload_u32(&p.starts()), upload_u32(&p.counts), upload_u32(&p.tile_starts()));
    let dw = p.base == "matmul_grouped_dw";
    let out_len = if dw { p.e as usize * p.n as usize * p.k as usize } else { p.rows() as usize * p.n as usize };
    let out = gpu.storage(out_len as u64);
    // The weight gradient adds into its bank, which starts at zero for the checked launch; every other output starts as
    // NaN, so an element a candidate never stores is an error rather than what an earlier candidate left.
    let initial = vec![if dw { 0.0 } else { f32::NAN }; out_len];
    let bufs: Vec<&DeviceBuffer> = if dw { vec![&a, &b, &out, &starts, &counts] } else { vec![&a, &b, &out, &starts, &counts, &tiles] };
    let params = p.params();
    let positions = p.positions();
    let reference: Vec<(f64, f64)> = positions.iter().map(|&at| ops.value(p, at, false)).collect();
    let input = Errors::of(&positions.iter().zip(&reference).map(|(&at, (truth, _))| (ops.value(p, at, true).0 - truth).abs()).collect::<Vec<_>>());
    let floor = Errors {
        rms: F32_EPS * (reference.iter().map(|(_, abs)| abs * abs).sum::<f64>() / reference.len().max(1) as f64).sqrt(),
        max: F32_EPS * reference.iter().fold(0.0f64, |m, (_, abs)| m.max(*abs)),
    };
    let width = if dw { p.k } else { p.n };
    let judge = |step: Option<crate::Step>| -> Result<(), String> {
        let step = step.ok_or_else(|| "backend declined the launch".to_owned())?;
        gpu.write_f32(&out, &initial);
        gpu.submit(&[], &[step]);
        gpu.poll_wait();
        let got = gpu.read(&out, out_len);
        let errors: Vec<f64> = positions.iter().zip(&reference).map(|(&(r, c), (truth, _))| (f64::from(got[r as usize * width as usize + c as usize]) - truth).abs()).collect();
        admit(Errors::of(&errors), input, floor)
    };
    // The bytes one launch must move at least: both operands, the output written (and read, where it accumulates).
    let bytes = 4 * (ops.a.len() + ops.b.len() + out_len * if dw { 2 } else { 1 }) as u64;
    let time = |steps: Vec<crate::Step>| match crate::launch_stats::measure(gpu, &steps) {
        Some(stats) => Verdict::timed(&stats, bytes),
        None => Verdict::Rejected("no device timing".into()),
    };
    let mut results = Vec::new();
    for c in cands {
        let blocks = (c.blocks)(&params, c.tile);
        let step = || gpu.native_step_raw(c.id, &bufs, &params, blocks);
        let verdict = match judge(step()) {
            Err(why) => Verdict::Rejected(why),
            Ok(()) if !timing => Verdict::Timed { us: f64::NAN, gbs: 0.0, min_us: f64::NAN, stretched: 0.0 },
            Ok(()) => time((0..MIN_LAUNCHES).filter_map(|_| step()).collect()),
        };
        results.push((c.kernel.to_owned(), verdict));
    }
    let grid = crate::native_upgrade::grouped_reference_grid(p.base, &params);
    let step = || gpu.wgsl_step_raw(kind, &bufs, &params, grid);
    let verdict = match judge(Some(step())) {
        Err(why) => Verdict::Rejected(why),
        Ok(()) if !timing => Verdict::Timed { us: f64::NAN, gbs: 0.0, min_us: f64::NAN, stretched: 0.0 },
        Ok(()) => time((0..REFERENCE_LAUNCHES).map(|_| step()).collect()),
    };
    results.push((super::REFERENCE.to_owned(), verdict));
    results
}

/// The admission verdict (`Timed` with NaN time when admitted) of every candidate of `gpu`'s grouped tensor-core slot
/// `slot` and of its WGSL reference on a round of `per` rows an expert, contraction `k`, output width `n`. For tests.
pub fn check_grouped(gpu: &Gpu, slot: &str, per: u32, k: u32, n: u32) -> Vec<(String, Verdict)> {
    let Some(base) = crate::native_upgrade::grouped_tc_base(slot) else { return Vec::new() };
    let Some(kind) = gpu.kernel_index(slot) else { return Vec::new() };
    let p = Problem::new(base, per, k, n);
    let params = p.params();
    let cands: Vec<&Active> = crate::native_upgrade::candidates(gpu.native_rows(), kind, &params).collect();
    time_class(gpu, kind, &cands, &p, false)
}

/// [`check_grouped`] over `experts` experts with every admitted alternative timed: `(name, verdict, TFLOP/s at the median
/// launch)`. For the measurement tests.
pub fn time_grouped(gpu: &Gpu, slot: &str, experts: u32, per: u32, k: u32, n: u32) -> Vec<(String, Verdict, f64)> {
    let Some(base) = crate::native_upgrade::grouped_tc_base(slot) else { return Vec::new() };
    let Some(kind) = gpu.kernel_index(slot) else { return Vec::new() };
    let p = Problem::with_experts(base, experts, per, k, n);
    let params = p.params();
    let cands: Vec<&Active> = crate::native_upgrade::candidates(gpu.native_rows(), kind, &params).collect();
    let timing = gpu.set_kernel_timing(true);
    let flops = 2.0 * f64::from(p.rows()) * f64::from(k) * f64::from(n);
    let out = time_class(gpu, kind, &cands, &p, timing)
        .into_iter()
        .map(|(name, v)| {
            let tflops = match &v {
                Verdict::Timed { us, .. } => flops / (us * 1e-6) / 1e12,
                Verdict::Rejected(_) => f64::NAN,
            };
            (name, v, tflops)
        })
        .collect();
    gpu.set_kernel_timing(false);
    out
}
