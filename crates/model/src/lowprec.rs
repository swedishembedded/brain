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
        let (xq, wq) = self.operands(Pass::Forward, (x, Strided::rows(m, k), false), (w, Strided::rows(n, k), false), step_seed)?;
        Ok(crate::hostmath::linear_rows(&xq, &wq, m, k, n))
    }

    /// `dx = dy W` (`dy: [m, n]`, `w: [n, k]`) under the dgrad pass's numerics.
    pub fn dgrad(&self, dy: &[f32], w: &[f32], m: usize, n: usize, k: usize, step_seed: u64) -> Result<Vec<f32>, String> {
        // `W` quantized along `n`: its columns, as the rows of `W^T` ([k, n]).
        let (dyq, wtq) = self.operands(Pass::Dgrad, (dy, Strided::rows(m, n), true), (w, Strided::columns(k, n), false), step_seed)?;
        Ok(crate::hostmath::linear_rows(&dyq, &wtq, m, n, k))
    }

    /// `dW = dy^T x` (`dy: [m, n]`, `x: [m, k]`) under the wgrad pass's numerics.
    pub fn wgrad(&self, dy: &[f32], x: &[f32], m: usize, n: usize, k: usize, step_seed: u64) -> Result<Vec<f32>, String> {
        let (dytq, xtq) = self.operands(Pass::Wgrad, (dy, Strided::columns(n, m), true), (x, Strided::columns(k, m), false), step_seed)?;
        Ok(crate::hostmath::linear_rows(&dytq, &xtq, n, m, k))
    }

    /// Both operands of `pass`, each a strided view whose rows run along the contraction axis, rotated and
    /// quantize-dequantized as the pass asks and returned as row-major `[rows, contraction]` copies. The bool marks
    /// the gradient operand (stochastic rounding applies to it alone).
    fn operands(&self, pass: Pass, a: (&[f32], Strided, bool), b: (&[f32], Strided, bool), step_seed: u64) -> Result<(Vec<f32>, Vec<f32>), String> {
        let seed = step_seed ^ pass.salt();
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
            let rounding = if is_grad && q.stochastic_grad { Rounding::Stochastic { seed: seed.rotate_left(17) ^ operand } } else { Rounding::Nearest };
            let mut out = vec![0f32; v.len()];
            lowp::train_qdq(&v, dense, q.format, rounding, &mut out);
            Ok(out)
        };
        Ok((prepare(a, 1)?, prepare(b, 2)?))
    }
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
