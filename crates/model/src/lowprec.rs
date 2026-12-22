// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training neural networks in FP8 and FP4 without losing track of
// what the reduced precision does to the result for its clients. If your team needs expertise in choosing and
// verifying a per-layer low-precision training recipe then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Emulated low-precision training GEMMs: what an FP8 or FP4 training recipe does to the three products of a linear
//! layer, expressed as quantize-dequantize of their operands ahead of an f32 product.
//!
//! A linear `y = x W^T` (`x: [m, k]`, `W: [n, k]`) trains through three GEMMs, each contracting a different axis:
//!
//! | pass | product | contraction | operands quantized along it |
//! |---|---|---|---|
//! | forward | `y = x W^T` | `k` | `x` rows, `W` rows |
//! | dgrad | `dx = dy W` | `n` | `dy` rows, `W` columns |
//! | wgrad | `dW = dy^T x` | `m` (tokens) | `dy` columns, `x` columns |
//!
//! Each pass takes its own [`PassPrecision`] or stays f32 ([`GemmPrecision`]): a format
//! ([`LowFormat`]), stochastic rounding of the pass's GRADIENT operand (`dy`; the forward has none), and an optional
//! Walsh-Hadamard rotation of both operands along the contraction axis with one shared set of signs, which leaves the
//! exact product unchanged and spreads outliers across a block before the block scale is taken. A
//! [`LowPrecisionPolicy`] assigns a [`GemmPrecision`] per layer by name ([`paramstore::precision::Matcher`], first
//! matching rule wins), and is carried by [`crate::TrainPrecision::gemm`].
//!
//! Every value here is **emulated**: the operands are decoded back to f32 and multiplied in f32
//! ([`crate::hostmath::lowp`] is the reference, `train_qdq_fp8_mxfp4_nvfp4.wgsl` and `hadamard_rows.wgsl` the device
//! form). It reproduces the rounding of a native low-precision GEMM's inputs, not its speed, its accumulator width or
//! its tensor-core accumulation order; [`GemmPrecision::describe`] says so in every report.

use crate::hostmath::lowp::{self, LowFormat, Rounding, Strided};
use crate::ops::{Ops, Weight};
use gpu_core::{DeviceBuffer, Dispatch, Gpu, Step};
use paramstore::precision::Matcher;

/// The pipelines [`qdq_step`] and [`hadamard_step`] dispatch, for a model's kernel list.
pub const KERNELS: [(&str, &str); 2] = [("train_qdq_fp8_mxfp4_nvfp4", kernels::TRAIN_QDQ_FP8_MXFP4_NVFP4), ("hadamard_rows", kernels::HADAMARD_ROWS)];

/// The Hadamard rotation a pass applies to both operands along its contraction axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HadamardSpec {
    /// Rotation block (a power of two dividing the contraction length).
    pub block: usize,
    /// Random signs (the randomized Hadamard transform), drawn per step from the step seed; `false` is the plain
    /// deterministic Walsh-Hadamard rotation.
    pub randomized: bool,
}

/// The numerics of one GEMM pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassPrecision {
    pub format: LowFormat,
    /// Round the pass's gradient operand stochastically (dgrad and wgrad only).
    pub stochastic_grad: bool,
    pub hadamard: Option<HadamardSpec>,
}

/// Which GEMM of a linear layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Forward,
    Dgrad,
    Wgrad,
}

impl Pass {
    pub const ALL: [Pass; 3] = [Pass::Forward, Pass::Dgrad, Pass::Wgrad];

    pub fn name(self) -> &'static str {
        match self {
            Pass::Forward => "fwd",
            Pass::Dgrad => "dgrad",
            Pass::Wgrad => "wgrad",
        }
    }

    /// Salt that keeps the passes' random streams (stochastic rounding, Hadamard signs) independent within a step.
    fn salt(self) -> u64 {
        match self {
            Pass::Forward => 0x6a09_e667_f3bc_c908,
            Pass::Dgrad => 0xbb67_ae85_84ca_a73b,
            Pass::Wgrad => 0x3c6e_f372_fe94_f82b,
        }
    }
}

/// The numerics of a linear layer's three GEMMs; `None` keeps a pass in f32.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GemmPrecision {
    pub forward: Option<PassPrecision>,
    pub dgrad: Option<PassPrecision>,
    pub wgrad: Option<PassPrecision>,
}

impl GemmPrecision {
    pub fn pass(&self, pass: Pass) -> Option<PassPrecision> {
        match pass {
            Pass::Forward => self.forward,
            Pass::Dgrad => self.dgrad,
            Pass::Wgrad => self.wgrad,
        }
    }

    fn pass_mut(&mut self, pass: Pass) -> &mut Option<PassPrecision> {
        match pass {
            Pass::Forward => &mut self.forward,
            Pass::Dgrad => &mut self.dgrad,
            Pass::Wgrad => &mut self.wgrad,
        }
    }

    /// Whether every pass is f32.
    pub fn is_f32(&self) -> bool {
        Pass::ALL.iter().all(|&p| self.pass(p).is_none())
    }

    /// Parse `off`, or `/`-separated `pass:format[+sr][+had<block>|+rht<block>]` items (`pass` one of `fwd`, `dgrad`,
    /// `wgrad`, `all`; `format` one of `e4m3`, `e5m2`, `mxfp4`, `nvfp4`, `f32`). Unnamed passes stay f32; `sr` on the
    /// forward is refused (it has no gradient operand).
    pub fn parse(spec: &str) -> Result<GemmPrecision, String> {
        let mut out = GemmPrecision::default();
        if spec == "off" {
            return Ok(out);
        }
        for item in spec.split('/').filter(|s| !s.is_empty()) {
            let (pass, rest) = item.split_once(':').ok_or_else(|| format!("gemm '{item}': expected pass:format (pass fwd, dgrad, wgrad or all)"))?;
            let passes: &[Pass] = match pass {
                "fwd" => &[Pass::Forward],
                "dgrad" => &[Pass::Dgrad],
                "wgrad" => &[Pass::Wgrad],
                "all" => &Pass::ALL,
                other => return Err(format!("gemm '{item}': '{other}' is not fwd, dgrad, wgrad or all")),
            };
            let mut parts = rest.split('+');
            let format = parts.next().unwrap_or_default();
            let mut stochastic_grad = false;
            let mut hadamard = None;
            for opt in parts {
                if opt == "sr" {
                    stochastic_grad = true;
                    continue;
                }
                let (randomized, digits) = match (opt.strip_prefix("rht"), opt.strip_prefix("had")) {
                    (Some(d), _) => (true, d),
                    (_, Some(d)) => (false, d),
                    _ => return Err(format!("gemm '{item}': '{opt}' is not sr, had<block> or rht<block>")),
                };
                let block = digits.parse::<usize>().ok().filter(|b| b.is_power_of_two() && *b >= 2).ok_or_else(|| format!("gemm '{item}': Hadamard block '{digits}' is not a power of two of at least 2"))?;
                hadamard = Some(HadamardSpec { block, randomized });
            }
            let precision = match format {
                "f32" if !stochastic_grad && hadamard.is_none() => None,
                "f32" => return Err(format!("gemm '{item}': an f32 pass takes no rounding or rotation")),
                name => Some(PassPrecision { format: LowFormat::parse(name).ok_or_else(|| format!("gemm '{item}': '{name}' is not e4m3, e5m2, mxfp4, nvfp4 or f32"))?, stochastic_grad, hadamard }),
            };
            for &p in passes {
                if p == Pass::Forward && stochastic_grad {
                    return Err(format!("gemm '{item}': 'sr' rounds a pass's gradient operand and the forward has none"));
                }
                *out.pass_mut(p) = precision;
            }
        }
        Ok(out)
    }

    /// The canonical text of [`Self::parse`].
    pub fn spec(&self) -> String {
        if self.is_f32() {
            return "off".into();
        }
        Pass::ALL
            .iter()
            .filter_map(|&p| {
                self.pass(p).map(|q| {
                    let mut s = format!("{}:{}", p.name(), q.format.name());
                    if q.stochastic_grad {
                        s.push_str("+sr");
                    }
                    if let Some(h) = q.hadamard {
                        s.push_str(&format!("+{}{}", if h.randomized { "rht" } else { "had" }, h.block));
                    }
                    s
                })
            })
            .collect::<Vec<_>>()
            .join("/")
    }

    /// The human-readable statement of these numerics for a report: each pass's format and options, and that the
    /// low-precision passes are emulated (f32 products over quantize-dequantized operands), never native.
    pub fn describe(&self) -> String {
        if self.is_f32() {
            return "f32 GEMMs".into();
        }
        let passes: Vec<String> = Pass::ALL
            .iter()
            .map(|&p| match self.pass(p) {
                None => format!("{} f32", p.name()),
                Some(q) => {
                    let mut s = format!("{} {}", p.name(), q.format.name());
                    if q.stochastic_grad {
                        s.push_str(" (stochastic gradient rounding)");
                    }
                    if let Some(h) = q.hadamard {
                        s.push_str(&format!(" ({} Hadamard {})", if h.randomized { "randomized" } else { "deterministic" }, h.block));
                    }
                    s
                }
            })
            .collect();
        format!("{}; emulated: f32 products over quantize-dequantized operands", passes.join(", "))
    }

    /// `y = x W^T` (`x: [m, k]`, `w: [n, k]`) under the forward pass's numerics. `step_seed` keys the step's random
    /// streams. `Err` when `k` is not whole blocks of the format or the rotation.
    pub fn forward(&self, x: &[f32], w: &[f32], m: usize, n: usize, k: usize, step_seed: u64) -> Result<Vec<f32>, String> {
        let (xq, wq) = self.staged_operands(Pass::Forward, (x, Strided::rows(m, k), false), (w, Strided::rows(n, k), false), step_seed)?;
        Ok(crate::hostmath::linear_rows(&xq, &wq, m, k, n))
    }

    /// `dx = dy W` (`dy: [m, n]`, `w: [n, k]`) under the dgrad pass's numerics.
    pub fn dgrad(&self, dy: &[f32], w: &[f32], m: usize, n: usize, k: usize, step_seed: u64) -> Result<Vec<f32>, String> {
        // `W` quantized along `n`: its columns, as the rows of `W^T` ([k, n]).
        let (dyq, wtq) = self.staged_operands(Pass::Dgrad, (dy, Strided::rows(m, n), true), (w, Strided::columns(k, n), false), step_seed)?;
        Ok(crate::hostmath::linear_rows(&dyq, &wtq, m, n, k))
    }

    /// `dW = dy^T x` (`dy: [m, n]`, `x: [m, k]`) under the wgrad pass's numerics.
    pub fn wgrad(&self, dy: &[f32], x: &[f32], m: usize, n: usize, k: usize, step_seed: u64) -> Result<Vec<f32>, String> {
        let (dytq, xtq) = self.staged_operands(Pass::Wgrad, (dy, Strided::columns(n, m), true), (x, Strided::columns(k, m), false), step_seed)?;
        Ok(crate::hostmath::linear_rows(&dytq, &xtq, n, m, k))
    }

    /// Both operands of `pass`, each a strided view whose rows run along the contraction axis, rotated and
    /// quantize-dequantized as the pass asks and returned as row-major `[rows, contraction]` copies. The bool marks
    /// the gradient operand (stochastic rounding applies to it alone). The device passes ([`Self::forward_steps`],
    /// [`Self::dgrad_steps`], [`Self::wgrad_steps`]) stage exactly these values.
    pub fn staged_operands(&self, pass: Pass, a: (&[f32], Strided, bool), b: (&[f32], Strided, bool), step_seed: u64) -> Result<(Vec<f32>, Vec<f32>), String> {
        let seed = pass_seed(pass, step_seed);
        let q = self.pass(pass);
        let prepare = |(x, view, is_grad): (&[f32], Strided, bool), operand: u64| -> Result<Vec<f32>, String> {
            let dense = Strided::rows(view.rows, view.k);
            let mut v = vec![0f32; view.rows * view.k];
            for r in 0..view.rows {
                for c in 0..view.k {
                    v[r * view.k + c] = x[r * view.row_stride + c * view.col_stride];
                }
            }
            let Some(q) = q else { return Ok(v) };
            if !view.k.is_multiple_of(q.format.block()) {
                return Err(format!("{} {}: the contraction axis has {} values, not whole blocks of {}", pass.name(), q.format.name(), view.k, q.format.block()));
            }
            if let Some(h) = q.hadamard {
                if !view.k.is_multiple_of(h.block) {
                    return Err(format!("{}: the contraction axis has {} values, not whole Hadamard blocks of {}", pass.name(), view.k, h.block));
                }
                let mut rotated = vec![0f32; v.len()];
                lowp::hadamard(&v, dense, h.block, h.randomized.then_some(seed), &mut rotated);
                v = rotated;
            }
            let rounding = operand_rounding(q, is_grad, seed, operand);
            let mut out = vec![0f32; v.len()];
            lowp::train_qdq(&v, dense, q.format, rounding, &mut out);
            Ok(out)
        };
        Ok((prepare(a, 1)?, prepare(b, 2)?))
    }

    /// Record `y = x W^T` (`x: [m, k]`, `w: [n, k]`, both row-major f32 on the device, `y` overwritten) under the
    /// forward pass's numerics: both operands staged in `scratch` as [`Self::staged_operands`] stages them, then the
    /// run's ordinary f32 product ([`Ops::matmul`]) over the staged values. `Ok(false)`, with nothing recorded, when the
    /// forward is f32: the caller dispatches its own product, unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_steps(&self, ops: &Ops, s: &mut Vec<Step>, scratch: &EmulatedScratch, x: &DeviceBuffer, w: &DeviceBuffer, y: &DeviceBuffer, (m, n, k): (usize, usize, usize), step_seed: u64) -> Result<bool, String> {
        let Some(q) = self.forward else { return Ok(false) };
        scratch.check(Pass::Forward, m, n, k)?;
        let seed = pass_seed(Pass::Forward, step_seed);
        let mut staged = Vec::new();
        stage(ops.gpu(), &mut staged, q, (x, Strided::rows(m, k), false), 1, seed, &scratch.a, &scratch.rotated)?;
        stage(ops.gpu(), &mut staged, q, (w, Strided::rows(n, k), false), 2, seed, &scratch.b, &scratch.rotated)?;
        s.extend(staged);
        ops.matmul(s, &Weight::dense_f32(scratch.b.clone(), n as u32, k as u32), &ops.act_f32(&scratch.a, 0, m as u32, k as u32), y, 0);
        Ok(true)
    }

    /// Record `dx (+)= dy W` (`dy: [m, n]`, `w: [n, k]`; `accumulate` adds onto `dx`) under the dgrad pass's numerics:
    /// `dy` staged along its rows, `W` along its columns (written back in its own `[n, k]` layout), then
    /// [`Ops::matmul_dx`]. `Ok(false)`, with nothing recorded, when the dgrad is f32.
    #[allow(clippy::too_many_arguments)]
    pub fn dgrad_steps(&self, ops: &Ops, s: &mut Vec<Step>, scratch: &EmulatedScratch, dy: &DeviceBuffer, w: &DeviceBuffer, dx: &DeviceBuffer, (m, n, k): (usize, usize, usize), accumulate: bool, step_seed: u64) -> Result<bool, String> {
        let Some(q) = self.dgrad else { return Ok(false) };
        scratch.check(Pass::Dgrad, m, n, k)?;
        let seed = pass_seed(Pass::Dgrad, step_seed);
        let mut staged = Vec::new();
        stage(ops.gpu(), &mut staged, q, (dy, Strided::rows(m, n), true), 1, seed, &scratch.a, &scratch.rotated)?;
        stage(ops.gpu(), &mut staged, q, (w, Strided::columns(k, n), false), 2, seed, &scratch.b, &scratch.rotated)?;
        s.extend(staged);
        ops.matmul_dx(s, &Weight::dense_f32(scratch.b.clone(), n as u32, k as u32), &scratch.a, m as u32, dx, accumulate);
        Ok(true)
    }

    /// Record `dW += dy^T x` (`dy: [m, n]`, `x: [m, k]`, `dw: [n, k]`, always accumulated as every weight gradient is)
    /// under the wgrad pass's numerics: both operands staged along their columns (the token axis), in their own
    /// layouts, then [`Ops::matmul_dw`]. `Ok(false)`, with nothing recorded, when the wgrad is f32.
    #[allow(clippy::too_many_arguments)]
    pub fn wgrad_steps(&self, ops: &Ops, s: &mut Vec<Step>, scratch: &EmulatedScratch, dy: &DeviceBuffer, x: &DeviceBuffer, dw: &DeviceBuffer, (m, n, k): (usize, usize, usize), step_seed: u64) -> Result<bool, String> {
        let Some(q) = self.wgrad else { return Ok(false) };
        scratch.check(Pass::Wgrad, m, n, k)?;
        let seed = pass_seed(Pass::Wgrad, step_seed);
        let mut staged = Vec::new();
        stage(ops.gpu(), &mut staged, q, (dy, Strided::columns(n, m), true), 1, seed, &scratch.a, &scratch.rotated)?;
        stage(ops.gpu(), &mut staged, q, (x, Strided::columns(k, m), false), 2, seed, &scratch.b, &scratch.rotated)?;
        s.extend(staged);
        ops.matmul_dw(s, &scratch.b, &scratch.a, m as u32, n as u32, k as u32, dw);
        Ok(true)
    }

    /// Whether any pass draws from the step's random streams (stochastic rounding or randomized Hadamard signs): only
    /// then do a model's recorded passes change with the step seed.
    pub fn is_seeded(&self) -> bool {
        Pass::ALL.iter().filter_map(|&p| self.pass(p)).any(|q| q.stochastic_grad || q.hadamard.is_some_and(|h| h.randomized))
    }

    /// `Ok` when a linear of `n` outputs and `k` inputs trained on `m` tokens can run these numerics: each low-precision
    /// pass's contraction axis (`k` forward, `n` dgrad, `m` wgrad) is whole blocks of its format and of its rotation.
    pub fn check_shape(&self, m: usize, n: usize, k: usize) -> Result<(), String> {
        for (pass, len) in [(Pass::Forward, k), (Pass::Dgrad, n), (Pass::Wgrad, m)] {
            let Some(q) = self.pass(pass) else { continue };
            if !len.is_multiple_of(q.format.block()) {
                return Err(format!("{} {}: the contraction axis has {len} values, not whole blocks of {}", pass.name(), q.format.name(), q.format.block()));
            }
            if let Some(h) = q.hadamard.filter(|h| !len.is_multiple_of(h.block)) {
                return Err(format!("{}: the contraction axis has {len} values, not whole Hadamard blocks of {}", pass.name(), h.block));
            }
        }
        Ok(())
    }
}

/// The seed of `pass`'s random streams within a step keyed by `step_seed`.
fn pass_seed(pass: Pass, step_seed: u64) -> u64 {
    step_seed ^ pass.salt()
}

/// How the operand numbered `operand` (1 or 2) of a pass seeded with `seed` rounds: stochastically for the gradient
/// operand of a pass that asks for it, nearest otherwise.
fn operand_rounding(q: PassPrecision, is_grad: bool, seed: u64, operand: u64) -> Rounding {
    if is_grad && q.stochastic_grad {
        Rounding::Stochastic { seed: seed.rotate_left(17) ^ operand }
    } else {
        Rounding::Nearest
    }
}

/// Steps leaving `qdq(rotate(src))` over `view` in `dst` at the view's own positions (`rotated` holds the rotation
/// when the pass asks for one): the device form of one operand of [`GemmPrecision::staged_operands`].
#[allow(clippy::too_many_arguments)]
fn stage(g: &Gpu, s: &mut Vec<Step>, q: PassPrecision, (src, view, is_grad): (&DeviceBuffer, Strided, bool), operand: u64, seed: u64, dst: &DeviceBuffer, rotated: &DeviceBuffer) -> Result<(), String> {
    let input = match q.hadamard {
        Some(h) => {
            s.push(hadamard_step(g, src, rotated, view, h.block, h.randomized.then_some(seed))?);
            rotated
        }
        None => src,
    };
    s.push(qdq_step(g, input, dst, view, q.format, operand_rounding(q, is_grad, seed, operand))?);
    Ok(())
}

/// The device scratch an emulated linear stages its two operands in (and the rotation between), reused by every
/// linear and every pass of a model: the passes run in recorded order, each product reading its staged operands
/// before the next pass writes them.
pub struct EmulatedScratch {
    a: DeviceBuffer,
    b: DeviceBuffer,
    rotated: DeviceBuffer,
    /// The largest `(tokens, outputs, inputs)` of a linear the scratch holds.
    rows: usize,
    n: usize,
    k: usize,
}

impl EmulatedScratch {
    /// Scratch for linears of at most `rows` tokens, `n` outputs and `k` inputs (each the largest over the linears
    /// that share it).
    pub fn new(g: &Gpu, rows: usize, n: usize, k: usize) -> EmulatedScratch {
        let a = rows * n.max(k);
        let b = (n * k).max(rows * k);
        EmulatedScratch { a: g.storage(a as u64), b: g.storage(b as u64), rotated: g.storage(a.max(b) as u64), rows, n, k }
    }

    fn check(&self, pass: Pass, m: usize, n: usize, k: usize) -> Result<(), String> {
        if m > self.rows || n > self.n || k > self.k {
            return Err(format!("{}: a [{m} x {k}] by [{n} x {k}] product does not fit scratch for [{} x {}] by [{} x {}]", pass.name(), self.rows, self.k, self.n, self.k));
        }
        Ok(())
    }
}

/// The step seed of the linear named `linear` in the step that feeds optimizer update `update` of a run seeded
/// `run_seed`: every linear and every update draws independent stochastic-rounding and Hadamard-sign streams, and a
/// resumed run draws what the uninterrupted one did.
pub fn linear_step_seed(run_seed: u64, update: u32, linear: &str) -> u64 {
    // FNV-1a over the name, then a SplitMix64 finalizer over the three keys.
    let name = linear.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3));
    let mut z = run_seed ^ name.rotate_left(29) ^ u64::from(update).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Per-layer GEMM numerics: the first rule whose matcher accepts the layer's name decides, else the default.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LowPrecisionPolicy {
    pub default: GemmPrecision,
    pub rules: Vec<(Matcher, GemmPrecision)>,
}

impl LowPrecisionPolicy {
    /// The numerics of the linear named `layer`.
    pub fn resolve(&self, layer: &str) -> GemmPrecision {
        self.rules.iter().find(|(m, _)| m.matches(layer, usize::MAX)).map_or(self.default, |(_, p)| *p)
    }

    /// One line per layer: its name and [`GemmPrecision::describe`] (every low-precision line says "emulated").
    pub fn report(&self, layers: &[&str]) -> String {
        layers.iter().map(|l| format!("{l}: {}\n", self.resolve(l).describe())).collect()
    }
}

/// `out = qdq(x)` over `view` (`train_qdq_fp8_mxfp4_nvfp4.wgsl`; host reference [`lowp::train_qdq`], bit for bit).
/// `x` and `out` are distinct; `view.k` must be whole blocks of `format` and the kernel registered ([`KERNELS`]).
pub fn qdq_step(g: &Gpu, x: &DeviceBuffer, out: &DeviceBuffer, view: Strided, format: LowFormat, rounding: Rounding) -> Result<Step, String> {
    if !view.k.is_multiple_of(format.block()) {
        return Err(format!("{format:?} needs rows of whole {}-value blocks, these have {}", format.block(), view.k));
    }
    let idx = g.kernel_index(KERNELS[0].0).ok_or("kernel 'train_qdq_fp8_mxfp4_nvfp4' is not registered on this Gpu: add model::lowprec::KERNELS to the kernel list")?;
    let (stochastic, seed) = match rounding {
        Rounding::Nearest => (0, 0u64),
        Rounding::Stochastic { seed } => (1, seed),
    };
    let params = [view.rows as u32, view.k as u32, view.row_stride as u32, view.col_stride as u32, format.kernel_code(), stochastic, seed as u32, (seed >> 32) as u32];
    Ok(g.dispatch(idx, &[x, out], &params, Dispatch::Workgroups(view.rows as u32)))
}

/// `out = hadamard(x)` over `view` in blocks of `block` (`hadamard_rows.wgsl`; host reference [`lowp::hadamard`],
/// bit for bit). `signs = Some(seed)` is the randomized transform.
pub fn hadamard_step(g: &Gpu, x: &DeviceBuffer, out: &DeviceBuffer, view: Strided, block: usize, signs: Option<u64>) -> Result<Step, String> {
    if !block.is_power_of_two() || !view.k.is_multiple_of(block) {
        return Err(format!("a Hadamard block of {block} must be a power of two dividing the row length {}", view.k));
    }
    let idx = g.kernel_index(KERNELS[1].0).ok_or("kernel 'hadamard_rows' is not registered on this Gpu: add model::lowprec::KERNELS to the kernel list")?;
    // An unrandomized rotation reads no seed.
    let (randomized, seed) = match signs {
        Some(seed) => (1, seed),
        None => (0, 0u64),
    };
    let params = [view.rows as u32, view.k as u32, view.row_stride as u32, view.col_stride as u32, block as u32, randomized, seed as u32, (seed >> 32) as u32, lowp::hadamard_norm(block).to_bits()];
    Ok(g.step(idx, &[x, out], &params, (view.rows * (view.k / block)) as u32))
}
