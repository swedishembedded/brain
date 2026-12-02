// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The grouped expert GEMMs over banks held as stored ([`crate::native_upgrade::GROUPED_DQ_SLOTS`]): a synthetic round of
//! experts over compacted rows with an MXFP4 or FP8-tile bank, every native candidate and the slot's portable path
//! ([`super::PORTABLE`]: the bank decoded to f32 by `weight_decode`, then the tensor-core grouped slot's dispatch) run on it,
//! judged by [`super::admit`] against the f64 product of the bf16 rows and the stored weights, and timed launch by launch.
//!
//! The rows are bf16 values and the stored weights decode exactly to bf16, so rounding the inputs to the candidates' forms
//! costs nothing; the resolution a candidate is graded at is that of a bf16 tensor-core product, each term rounded to bf16
//! once (the f64 sum of the rounded terms against the exact one), as the other bf16 candidates are graded - the tensor cores'
//! fp32 accumulation is not round-to-nearest, so a bound at the fp32 floor refused correct candidates on large E4M3 weights.
//! A candidate that reads a wrong code, scale, expert or row moves an output by the size of a 32-weight block's terms, far
//! past it.

use super::{admit, mix, round_bf16, Errors, Verdict, F32_EPS, MIN_LAUNCHES};
use crate::native_upgrade::{Active, StoredBank};
use crate::{DeviceBuffer, Gpu};

/// Launches of the portable path timed per class: it decodes the whole bank each time, so a few launches decide.
const PORTABLE_LAUNCHES: usize = 5;

/// The synthetic round of one class: `e` experts of about `per` compacted rows each (one expert with none, one with twice as
/// many, a ragged tail), a bank of `e` weights of `n x k` in `bank`'s format, for the forward (`dir` 0) or the input gradient.
pub(super) struct Problem {
    pub dir: usize,
    pub bank: StoredBank,
    pub e: u32,
    pub k: u32,
    pub n: u32,
    pub counts: Vec<u32>,
}

impl Problem {
    /// Compacted rows in the round at most.
    const ROWS: u32 = 8192;
    const MIN_EXPERTS: u32 = 4;
    const MAX_EXPERTS: u32 = 32;
    /// The f32 bank the portable path decodes is held to this: few-row classes take more experts, up to it.
    const DECODED_BYTES: u64 = 512 << 20;
    /// Everything about the round a stored table depends on, for its store key.
    pub(super) const KEY: &'static str = "dq-rows-8192-experts-4-32-decoded-512m-skew-1";

    pub(super) fn new(dir: usize, bank: StoredBank, per: u32, k: u32, n: u32) -> Problem {
        let per = per.max(1);
        let by_bytes = (Self::DECODED_BYTES / (u64::from(n) * u64::from(k) * 4).max(1)) as u32;
        let e = (Self::ROWS / per).clamp(Self::MIN_EXPERTS, Self::MAX_EXPERTS.min(by_bytes.max(Self::MIN_EXPERTS)));
        Self::with_experts(dir, bank, e, per, k, n)
    }

    pub(super) fn with_experts(dir: usize, bank: StoredBank, e: u32, per: u32, k: u32, n: u32) -> Problem {
        let (e, per) = (e.max(Self::MIN_EXPERTS), per.max(1));
        let mut counts = vec![per; e as usize];
        counts[0] += counts[1];
        counts[1] = 0;
        if per > 5 {
            counts[2] -= 5;
            counts[3] += 5;
        } else {
            counts[3] += 1;
        }
        Problem { dir, bank, e, k, n, counts }
    }

    pub(super) fn rows(&self) -> u32 {
        self.counts.iter().sum()
    }

    fn starts(&self) -> Vec<u32> {
        self.counts.iter().scan(0u32, |s, &c| { let at = *s; *s += c; Some(at) }).collect()
    }

    fn tile_starts(&self) -> Vec<u32> {
        self.counts.iter().scan(0u32, |s, &c| { let at = *s; *s += c.div_ceil(128); Some(at) }).collect()
    }

    /// The width of the rows read (x: `k`, dy: `n`) and of the output (`n`, `k`).
    fn widths(&self) -> (u32, u32) {
        if self.dir == 0 { (self.k, self.n) } else { (self.n, self.k) }
    }

    pub(super) fn params(&self) -> Vec<u32> {
        crate::native_upgrade::grouped_dq_params(self.k, self.n, self.e, self.rows(), self.bank, false).to_vec()
    }

    fn expert_of(&self, row: u32) -> usize {
        let starts = self.starts();
        (0..self.counts.len()).rev().find(|&i| starts[i] <= row && self.counts[i] > 0).unwrap_or(0)
    }

    /// Sampled `(row, col)` outputs: tile and tail edges of the experts with rows against the column edges.
    fn positions(&self) -> Vec<(u32, u32)> {
        let starts = self.starts();
        let (_, width) = self.widths();
        let edge = [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, width / 2, width.saturating_sub(1)];
        let mut rows = Vec::new();
        for e in [0usize, 2, 3, self.counts.len() - 1] {
            let (s, c) = (starts[e], self.counts[e]);
            for off in [0, 1, 7, 8, 31, 32, 127, 128, c / 2, c.saturating_sub(1)] {
                if off < c && !rows.contains(&(s + off)) {
                    rows.push(s + off);
                }
            }
        }
        let mut out = Vec::new();
        for &r in &rows {
            for c in edge {
                if c < width && !out.contains(&(r, c)) {
                    out.push((r, c));
                }
            }
        }
        out
    }
}

/// The E2M1 values (bit 3 the sign).
const E2M1: [f64; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// The operands of one round, in the forms the candidates and the portable path read, and the f64 value of an output.
struct Operands {
    /// The rows (x or dy) as f32 values that are exact in bf16, and their bf16 words (two a word).
    rows_f32: Vec<f32>,
    rows_bf16: Vec<u32>,
    /// The bank's code words and its scale words (E8M0 bytes, or f32 tile scales as bits).
    w: Vec<u32>,
    s: Vec<u32>,
}

impl Operands {
    fn new(p: &Problem) -> Operands {
        let (width, _) = p.widths();
        let count = p.rows() as usize * width as usize;
        // Uniform in [-1, 1), truncated to bf16, so the f32 value is the bf16 one exactly.
        let rows_f32: Vec<f32> = (0..count as u64).map(|i| f32::from_bits(((((mix(i ^ (1 << 40)) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).to_bits()) & 0xFFFF_0000)).collect();
        let rows_bf16 = rows_f32.chunks(2).map(|c| (c[0].to_bits() >> 16) | (c.get(1).map_or(0, |v| v.to_bits()) & 0xFFFF_0000)).collect();
        let (e, n, k) = (p.e as u64, p.n as u64, p.k as u64);
        let (w, s) = match p.bank {
            StoredBank::Mxfp4 => {
                let words = e * n * k / 8;
                // Scale bytes 2^-9 .. 2^0, so the weights are of the size of a trained model's.
                let scales = (0..e * n * k / 128).map(|i| u32::from_le_bytes(std::array::from_fn(|b| 118 + (mix((i * 4 + b as u64) ^ (3 << 40)) % 10) as u8))).collect();
                (super::packed_i8(words as usize, 2), scales)
            }
            StoredBank::Fp8Tile32 => {
                let words = e * n * k / 4;
                let scales = (0..e * n / 32 * (k / 32)).map(|i| (2f32.powi(-((mix(i ^ (4 << 40)) % 9) as i32))).to_bits()).collect();
                (super::packed_e4m3(words as usize, 2), scales)
            }
        };
        Operands { rows_f32, rows_bf16, w, s }
    }

    /// Weight `(row, col)` of expert `e`'s `n x k` matrix as stored, exactly.
    fn weight(&self, p: &Problem, e: usize, row: u32, col: u32) -> f64 {
        let (n, k) = (p.n as usize, p.k as usize);
        let r = e * n + row as usize;
        let at = r * k + col as usize;
        match p.bank {
            StoredBank::Mxfp4 => {
                let code = (self.w[at / 8] >> (4 * (at % 8))) & 0xF;
                let sb = (self.s[(r * k / 32 + col as usize / 32) / 4] >> (8 * ((r * k / 32 + col as usize / 32) % 4))) & 0xFF;
                E2M1[code as usize] * 2f64.powi(sb as i32 - 127)
            }
            StoredBank::Fp8Tile32 => {
                let b = (self.w[at / 4] >> (8 * (at % 4))) as u8;
                super::e4m3(b) * f64::from(f32::from_bits(self.s[(r / 32) * (k / 32) + col as usize / 32]))
            }
        }
    }

    /// The f64 value of output `(r, c)`, the sum of its terms' sizes and the sum of its terms rounded to bf16.
    fn value(&self, p: &Problem, (r, c): (u32, u32)) -> (f64, f64, f64) {
        let e = p.expert_of(r);
        let (width, _) = p.widths();
        let row = &self.rows_f32[r as usize * width as usize..(r as usize + 1) * width as usize];
        let (mut sum, mut abs, mut rounded) = (0.0f64, 0.0f64, 0.0f64);
        for (i, &x) in row.iter().enumerate() {
            let w = if p.dir == 0 { self.weight(p, e, c, i as u32) } else { self.weight(p, e, i as u32, c) };
            let t = f64::from(x) * w;
            sum += t;
            abs += t.abs();
            rounded += round_bf16(t);
        }
        (sum, abs, rounded)
    }
}

/// The portable path's kernels on `gpu`: the `weight_decode` tier of `bank` and the tensor-core grouped slot of `dir`, each
/// where the model registered it.
fn portable_kinds(gpu: &Gpu, dir: usize, bank: StoredBank) -> Option<(usize, usize)> {
    let fmt = match bank {
        StoredBank::Mxfp4 => kernels::template::DecodeFormat::Mxfp4,
        StoredBank::Fp8Tile32 => kernels::template::DecodeFormat::Fp8E4m3,
    };
    let (name, _) = kernels::template::interned("weight_decode", kernels::WEIGHT_DECODE, &[("FMT", fmt as u32)]).ok()?;
    Some((gpu.kernel_index(name)?, gpu.kernel_index(crate::native_upgrade::GROUPED_TC_SLOTS[dir])?))
}

/// The params of the `weight_decode` dispatch that decodes a whole bank of `rows` rows of `k` to f32 (32-wide scale blocks).
pub(crate) fn decode_params(rows: u32, k: u32) -> [u32; 8] {
    [0, rows, k, 32, k.div_ceil(32), 0, 0, 0]
}

/// The grid of the tensor-core grouped slot's dispatch of direction `dir` over `p` (`model::moe`'s: the forward 128 x 128
/// workgroup tiles, the input gradient 128 x 64).
fn tc_grid(dir: usize, experts: u32, rows: u32, width: u32) -> crate::Dispatch {
    let worst = experts + rows.div_ceil(128);
    crate::Dispatch::Workgroups(worst * width.div_ceil(if dir == 0 { 128 } else { 64 }))
}

/// Run and time every candidate of a stored-bank grouped slot and its portable path on the round `p`, each judged by
/// [`admit`] first.
pub(super) fn time_class(gpu: &Gpu, cands: &[&Active], p: &Problem, timing: bool) -> Vec<(String, Verdict)> {
    let ops = Operands::new(p);
    let upload = |v: &[u32]| {
        let b = gpu.storage(v.len().max(1) as u64);
        gpu.write(&b, v);
        b
    };
    let rows_bf16 = upload(&ops.rows_bf16);
    let (w, s) = (upload(&ops.w), upload(&ops.s));
    let (starts, counts, tiles) = (upload(&p.starts()), upload(&p.counts), upload(&p.tile_starts()));
    let (_, width) = p.widths();
    let out_len = p.rows() as usize * width as usize;
    let out = gpu.storage(out_len.max(1) as u64);
    let initial = vec![f32::NAN; out_len];
    let params = p.params();
    let positions = p.positions();
    let values: Vec<(f64, f64, f64)> = positions.iter().map(|&at| ops.value(p, at)).collect();
    let input = Errors::of(&values.iter().map(|(truth, _, rounded)| (rounded - truth).abs()).collect::<Vec<_>>());
    let reference: Vec<(f64, f64)> = values.iter().map(|&(truth, abs, _)| (truth, abs)).collect();
    let floor = Errors {
        rms: F32_EPS * (reference.iter().map(|(_, abs)| abs * abs).sum::<f64>() / reference.len().max(1) as f64).sqrt(),
        max: F32_EPS * reference.iter().fold(0.0f64, |m, (_, abs)| m.max(*abs)),
    };
    let judge = |steps: Vec<crate::Step>| -> Result<(), String> {
        gpu.write_f32(&out, &initial);
        gpu.submit(&[], &steps);
        gpu.poll_wait();
        let got = gpu.read(&out, out_len);
        let errors: Vec<f64> = positions.iter().zip(&reference).map(|(&(r, c), (truth, _))| (f64::from(got[r as usize * width as usize + c as usize]) - truth).abs()).collect();
        admit(Errors::of(&errors), input, floor)
    };
    // The bytes one launch must move at least: the stored bank, the bf16 rows, the f32 output.
    let bytes = 4 * (ops.w.len() + ops.s.len() + ops.rows_bf16.len() + out_len) as u64;
    let mut results = Vec::new();
    let bufs: [&DeviceBuffer; 7] = [&rows_bf16, &w, &s, &out, &starts, &counts, &tiles];
    for c in cands {
        let blocks = (c.blocks)(&params, c.tile);
        let step = || gpu.native_step_raw(c.id, &bufs, &params, blocks);
        let verdict = match step().map(|st| judge(vec![st])) {
            None => Verdict::Rejected("backend declined the launch".into()),
            Some(Err(why)) => Verdict::Rejected(why),
            Some(Ok(())) if !timing => Verdict::Timed { us: f64::NAN, gbs: 0.0, min_us: f64::NAN, stretched: 0.0 },
            Some(Ok(())) => match crate::launch_stats::measure(gpu, &(0..MIN_LAUNCHES).filter_map(|_| step()).collect::<Vec<_>>()) {
                Some(stats) => Verdict::timed(&stats, bytes),
                None => Verdict::Rejected("no device timing".into()),
            },
        };
        results.push((c.kernel.to_owned(), verdict));
    }
    // The portable path, where the model registered its kernels: the bank decoded to f32, then the grouped GEMM over the f32
    // rows on the tensor-core slot (its own tuned candidate or its reference).
    if let Some((decode, gemm)) = portable_kinds(gpu, p.dir, p.bank) {
        let rows_f32 = gpu.storage(ops.rows_f32.len().max(1) as u64);
        gpu.write_f32(&rows_f32, &ops.rows_f32);
        let decoded = gpu.storage(u64::from(p.e) * u64::from(p.n) * u64::from(p.k));
        let gemm_params: Vec<u32> = if p.dir == 0 { vec![p.k, p.n, p.e, p.rows()] } else { vec![p.n, p.k, p.e, p.rows(), 0] };
        let path = || {
            vec![
                gpu.step(decode, &[&w, &s, &s, &s, &decoded], &decode_params(p.e * p.n, p.k), p.e * p.n * p.k),
                gpu.dispatch(gemm, &[&rows_f32, &decoded, &out, &starts, &counts, &tiles], &gemm_params, tc_grid(p.dir, p.e, p.rows(), width)),
            ]
        };
        let verdict = match judge(path()) {
            Err(why) => Verdict::Rejected(why),
            Ok(()) if !timing => Verdict::Timed { us: f64::NAN, gbs: 0.0, min_us: f64::NAN, stretched: 0.0 },
            Ok(()) => match crate::launch_stats::measure_groups(gpu, &(0..PORTABLE_LAUNCHES).map(|_| path()).collect::<Vec<_>>()) {
                Some(stats) => Verdict::timed(&stats, bytes),
                None => Verdict::Rejected("no device timing".into()),
            },
        };
        results.push((super::PORTABLE.to_owned(), verdict));
    }
    results
}

/// The admission verdict (`Timed` with NaN time when admitted) of every candidate of `gpu`'s stored-bank grouped slot `dir`
/// over `bank` and of its portable path, on a round of `experts` experts of about `per` rows, a bank of `n x k` weights. For
/// tests.
pub fn check_grouped_dq(gpu: &Gpu, dir: usize, bank: StoredBank, experts: u32, per: u32, k: u32, n: u32) -> Vec<(String, Verdict)> {
    let p = Problem::with_experts(dir, bank, experts, per, k, n);
    let params = p.params();
    let cands: Vec<&Active> = crate::native_upgrade::candidates(gpu.native_rows(), crate::native_upgrade::GROUPED_DQ_KINDS[dir], &params).collect();
    time_class(gpu, &cands, &p, false)
}

/// [`check_grouped_dq`] with every admitted alternative timed: `(name, verdict, TFLOP/s at the median launch)`. For the
/// measurement tests.
pub fn time_grouped_dq(gpu: &Gpu, dir: usize, bank: StoredBank, experts: u32, per: u32, k: u32, n: u32) -> Vec<(String, Verdict, f64)> {
    let p = Problem::with_experts(dir, bank, experts, per, k, n);
    let params = p.params();
    let cands: Vec<&Active> = crate::native_upgrade::candidates(gpu.native_rows(), crate::native_upgrade::GROUPED_DQ_KINDS[dir], &params).collect();
    let timing = gpu.set_kernel_timing(true);
    let flops = 2.0 * f64::from(p.rows()) * f64::from(k) * f64::from(n);
    let out = time_class(gpu, &cands, &p, timing)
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
