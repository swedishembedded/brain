// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training neural networks in FP8 and FP4 without losing track of
// what the reduced precision does to the result for its clients. If your team needs expertise in low-precision
// training numerics, stochastic rounding and block-scaled formats then you can procure our services by sending an
// email to info@swedishembedded.com.

//! The host reference of low-precision TRAINING numerics: block-scaled quantize-dequantize of a GEMM operand in an
//! FP8 or FP4 format, with round-to-nearest or stochastic rounding, and the blockwise Walsh-Hadamard rotation applied
//! to operands before they are quantized. `train_qdq_fp8_mxfp4_nvfp4.wgsl` and `hadamard_rows.wgsl` compute exactly
//! these values (bit for bit on the CPU backend; the kernels' own tests hold them to it).
//!
//! This is emulation: the decoded values are what a native low-precision GEMM would multiply, and the product is then
//! taken in f32. Nothing here runs a native FP8 or FP4 instruction.
//!
//! ## Formats ([`LowFormat`])
//!
//! | format | element | scale | block |
//! |---|---|---|---|
//! | `Fp8E4m3` | E4M3 (max 448, 3 mantissa bits, `emin = -6`) | power of two (UE8M0) | 32 |
//! | `Fp8E5m2` | E5M2 (max 57344, 2 mantissa bits, `emin = -14`) | power of two (UE8M0) | 32 |
//! | `Mxfp4` | E2M1 (max 6, 1 mantissa bit, `emin = 0`) | power of two (UE8M0) | 32 |
//! | `Nvfp4` | E2M1 | E4M3 per block, times a power-of-two per row | 16 |
//!
//! A power-of-two scale is the SMALLEST power of two `s` with `bmax <= fmax * s`, computed exactly from the exponent
//! of `bmax` (no division, no rounding), so a block's largest value lands at most at the element maximum and nothing
//! clips. That is the precondition of stochastic rounding being unbiased: a clipped value cannot round up. (The OCP MX
//! specification instead takes `floor(log2 bmax) - emax`, which clips the top of a block; the training recipes that
//! use stochastic rounding raise that scale for the same reason.) A block whose scale would fall below `2^-126` (an
//! all-zero block in practice) decodes to zeros.
//!
//! NVFP4's second-level scale `t` is the power of two above `rowmax / (6 * 448)` (the per-tensor f32 scale of the
//! NVFP4 training recipe, taken per row so one pass over a row computes it); its block scale is
//! `e4m3_ceil(bmax / t / 6)`, rounded UP on the E4M3 grid so the block maximum does not clip, and each element is
//! `e2m1(|x| / t / s)`. The two divisions are correctly rounded (the kernel's `div_rn`), so a quotient one rounding
//! above 6 is clamped to 6; that is the only clamp in this module.
//!
//! ## Rounding ([`Rounding`])
//!
//! An element `a = |x| / scale` (in `[0, fmax]`) lies between two neighbouring grid values `lo <= a < lo + ulp`, where
//! `ulp = 2^(max(e, emin) - mbits)` and `e` is `a`'s binary exponent (everything here is exact: a power-of-two
//! multiplication and a floor). Nearest takes the closer one, ties to an even mantissa. Stochastic takes `lo + ulp`
//! with probability `frac = (a - lo) / ulp`: it draws `u` uniform on `{0, 2^-24, ..., 1 - 2^-24}` from a counter hash
//! of `(seed, element index)` and rounds up when `u < frac`. For `a >= 2^emin` (`frac` then has at most 23 fractional
//! bits) that probability is exactly `frac`, so `E[q(a)] = a`; below `2^emin` the bias is under `2^-24` of an ulp.
//! The element index is the logical `row * k + col`, so a draw does not depend on how the operand is laid out.

/// A block-scaled low-precision training format ([module doc](self)).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LowFormat {
    Fp8E4m3,
    Fp8E5m2,
    Mxfp4,
    Nvfp4,
}

impl LowFormat {
    /// Every format, for tests and listings.
    pub const ALL: [LowFormat; 4] = [LowFormat::Fp8E4m3, LowFormat::Fp8E5m2, LowFormat::Mxfp4, LowFormat::Nvfp4];

    /// Elements per scale block along the quantized axis.
    pub fn block(self) -> usize {
        match self {
            LowFormat::Nvfp4 => 16,
            _ => 32,
        }
    }

    /// The element grid.
    pub fn grid(self) -> Grid {
        match self {
            LowFormat::Fp8E4m3 => Grid::E4M3,
            LowFormat::Fp8E5m2 => Grid::E5M2,
            LowFormat::Mxfp4 | LowFormat::Nvfp4 => Grid::E2M1,
        }
    }

    /// The name the precision grammar uses (`e4m3`, `e5m2`, `mxfp4`, `nvfp4`).
    pub fn name(self) -> &'static str {
        match self {
            LowFormat::Fp8E4m3 => "e4m3",
            LowFormat::Fp8E5m2 => "e5m2",
            LowFormat::Mxfp4 => "mxfp4",
            LowFormat::Nvfp4 => "nvfp4",
        }
    }

    /// The inverse of [`Self::name`].
    pub fn parse(s: &str) -> Option<LowFormat> {
        LowFormat::ALL.into_iter().find(|f| f.name() == s)
    }

    /// The format code of `train_qdq_fp8_mxfp4_nvfp4.wgsl`.
    pub fn kernel_code(self) -> u32 {
        match self {
            LowFormat::Fp8E4m3 => 0,
            LowFormat::Fp8E5m2 => 1,
            LowFormat::Mxfp4 => 2,
            LowFormat::Nvfp4 => 3,
        }
    }
}

/// A minifloat element grid with no infinities used: `mbits` explicit mantissa bits, smallest normal exponent `emin`
/// (subnormal spacing `2^(emin - mbits)`), largest finite value `max`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub mbits: u32,
    pub emin: i32,
    pub max: f32,
}

impl Grid {
    pub const E4M3: Grid = Grid { mbits: 3, emin: -6, max: 448.0 };
    pub const E5M2: Grid = Grid { mbits: 2, emin: -14, max: 57344.0 };
    pub const E2M1: Grid = Grid { mbits: 1, emin: 0, max: 6.0 };

    /// `(lo, ulp)`: the grid value at or below `a` (`0 <= a <= max`) and the spacing above it, exactly.
    pub fn bracket(self, a: f32) -> (f32, f32) {
        let e = exponent(a).max(self.emin);
        let ulp = pow2(e - self.mbits as i32);
        ((a * pow2(self.mbits as i32 - e)).floor() * ulp, ulp)
    }

    /// `a` (`>= 0`, clamped to `max` first) rounded onto the grid in `mode`.
    fn round(self, a: f32, mode: GridMode) -> f32 {
        let a = a.min(self.max);
        let e = exponent(a).max(self.emin);
        let scaled = a * pow2(self.mbits as i32 - e);
        let floor = scaled.floor();
        let frac = scaled - floor;
        let up = match mode {
            GridMode::Nearest => frac > 0.5 || (frac == 0.5 && (floor as u32) & 1 == 1),
            GridMode::Up => frac > 0.0,
            GridMode::Stochastic(u) => u < frac,
        };
        ((floor + if up { 1.0 } else { 0.0 }) * pow2(e - self.mbits as i32)).min(self.max)
    }
}

#[derive(Clone, Copy)]
enum GridMode {
    Nearest,
    Up,
    Stochastic(f32),
}

/// How an element is rounded onto its grid ([module doc](self)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// Round to nearest, ties to an even mantissa.
    Nearest,
    /// Unbiased stochastic rounding keyed by `seed` and the element's logical index.
    Stochastic { seed: u64 },
}

/// The binary exponent of a non-negative f32 (`floor(log2 a)`), read off its bits; `-127` for zero and subnormals
/// (every grid clamps it up to its `emin`).
fn exponent(a: f32) -> i32 {
    ((a.to_bits() >> 23) & 0xFF) as i32 - 127
}

/// `2^e` for `-126 <= e <= 127`, exactly.
fn pow2(e: i32) -> f32 {
    debug_assert!((-126..=127).contains(&e), "pow2({e})");
    f32::from_bits(((e + 127) as u32) << 23)
}

/// The smallest power-of-two exponent `e` with `amax <= fmax * 2^e`, or `None` when that power is below `2^-126`
/// (or `amax` is zero or subnormal): the block is then all zero. Exact: with `e0` the difference of the binary
/// exponents, `fmax * 2^e0` and `amax` share an exponent, so `amax` exceeds it exactly when its mantissa bits do.
fn pow2_scale_exponent(amax: f32, fmax: f32) -> Option<i32> {
    if amax < f32::MIN_POSITIVE {
        return None;
    }
    const MANTISSA: u32 = 0x7F_FFFF;
    let e = exponent(amax) - exponent(fmax);
    let e = if amax.to_bits() & MANTISSA > fmax.to_bits() & MANTISSA { e + 1 } else { e };
    (e >= -126).then_some(e)
}

/// One 32-bit avalanche round (Wellons' `lowbias32`), the mixing step of [`sr_uniform`].
fn mix32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// The stochastic-rounding draw for element `index` under `seed`: uniform on `{0, 2^-24, ..., 1 - 2^-24}`, a pure
/// function of its arguments (`train_qdq_fp8_mxfp4_nvfp4.wgsl` computes the same bits).
pub fn sr_uniform(seed: u64, index: u32) -> f32 {
    let h = mix32(mix32(index.wrapping_mul(0x9e37_79b9) ^ seed as u32) ^ (seed >> 32) as u32);
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// A strided view of a `[rows, k]` operand inside a flat buffer: element `(r, c)` is at `r * row_stride + c *
/// col_stride`. `row_stride = k, col_stride = 1` is a row-major matrix; `row_stride = 1, col_stride = rows` is the
/// transpose of a row-major `[k, rows]` matrix, which is how a GEMM operand is quantized along the contraction axis
/// without copying it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Strided {
    pub rows: usize,
    pub k: usize,
    pub row_stride: usize,
    pub col_stride: usize,
}

impl Strided {
    /// A row-major `[rows, k]` matrix.
    pub fn rows(rows: usize, k: usize) -> Strided {
        Strided { rows, k, row_stride: k, col_stride: 1 }
    }

    /// Rows that are the columns of a row-major `[k, rows]` matrix.
    pub fn columns(rows: usize, k: usize) -> Strided {
        Strided { rows, k, row_stride: 1, col_stride: rows }
    }

    fn at(&self, r: usize, c: usize) -> usize {
        r * self.row_stride + c * self.col_stride
    }

    /// One past the last element the view touches.
    pub fn extent(&self) -> usize {
        if self.rows == 0 || self.k == 0 {
            0
        } else {
            self.at(self.rows - 1, self.k - 1) + 1
        }
    }
}

/// Quantize-dequantize every row of `view` over `x` in `format` along the row (`view.k` a multiple of
/// [`LowFormat::block`]), writing the decoded values at the same positions of `out` (positions outside the view are
/// left as they are). The reference of `train_qdq_fp8_mxfp4_nvfp4.wgsl`, bit for bit.
pub fn train_qdq(x: &[f32], view: Strided, format: LowFormat, rounding: Rounding, out: &mut [f32]) {
    let block = format.block();
    assert!(view.k.is_multiple_of(block), "train_qdq: rows of {} values are not whole {format:?} blocks of {block}", view.k);
    assert!(x.len() >= view.extent() && out.len() >= view.extent(), "train_qdq: the view reaches past the buffer");
    let grid = format.grid();
    let mode = |r: usize, c: usize| match rounding {
        Rounding::Nearest => GridMode::Nearest,
        Rounding::Stochastic { seed } => GridMode::Stochastic(sr_uniform(seed, (r * view.k + c) as u32)),
    };
    for r in 0..view.rows {
        let row_scale = match format {
            LowFormat::Nvfp4 => {
                let amax = (0..view.k).fold(0f32, |m, c| m.max(x[view.at(r, c)].abs()));
                pow2_scale_exponent(amax, 6.0 * 448.0)
            }
            _ => Some(0),
        };
        for b in 0..view.k / block {
            let cols = b * block..(b + 1) * block;
            let bmax = cols.clone().fold(0f32, |m, c| m.max(x[view.at(r, c)].abs()));
            // (scale, divisor) of the elements: a power of two (multiply by its inverse) or NVFP4's E4M3 scale.
            let decode = match (format, row_scale) {
                (_, None) => None,
                (LowFormat::Nvfp4, Some(te)) => {
                    let s = Grid::E4M3.round((bmax * pow2(-te)) / 6.0, GridMode::Up);
                    (s > 0.0).then_some((s, te))
                }
                _ => pow2_scale_exponent(bmax, grid.max).map(|e| (1.0, e)),
            };
            for c in cols {
                let xv = x[view.at(r, c)];
                let q = match decode {
                    None => 0.0,
                    Some((s, e)) if format == LowFormat::Nvfp4 => grid.round(((xv.abs() * pow2(-e)) / s).min(grid.max), mode(r, c)) * s * pow2(e),
                    Some((_, e)) => grid.round(xv.abs() * pow2(-e), mode(r, c)) * pow2(e),
                };
                out[view.at(r, c)] = if xv < 0.0 { -q } else { q };
            }
        }
    }
}

/// [`train_qdq`] of a row-major `[rows, k]` matrix, returned.
pub fn train_qdq_rows(x: &[f32], k: usize, format: LowFormat, rounding: Rounding) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    train_qdq(x, Strided::rows(x.len() / k.max(1), k), format, rounding, &mut out);
    out
}

/// The sign `+1` or `-1` the randomized Hadamard transform under `seed` gives position `c` along the rotated axis.
pub fn hadamard_sign(seed: u64, c: u32) -> f32 {
    if mix32(mix32(c ^ 0x68ad_a3d1 ^ seed as u32) ^ (seed >> 32) as u32) & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

/// `1 / sqrt(block)` as the kernel receives it (correctly rounded on the host).
pub fn hadamard_norm(block: usize) -> f32 {
    1.0 / (block as f32).sqrt()
}

/// Rotate every row of `view` over `x` in consecutive blocks of `block` values (a power of two dividing `view.k`) by
/// the orthonormal Walsh-Hadamard matrix `H_block / sqrt(block)` (Sylvester order), after multiplying each value by
/// [`hadamard_sign`]`(seed, column)` when `signs` is `Some(seed)` (the randomized transform), writing `out` at the same
/// positions. The signs depend only on the position along the row, so two operands rotated with the same seed along
/// their shared contraction axis keep their product: `(Q a) . (Q b) = a . b`. The reference of `hadamard_rows.wgsl`,
/// bit for bit (the same butterfly order: strides 1, 2, 4, ...).
pub fn hadamard(x: &[f32], view: Strided, block: usize, signs: Option<u64>, out: &mut [f32]) {
    assert!(block.is_power_of_two() && view.k.is_multiple_of(block), "hadamard: block {block} must be a power of two dividing {}", view.k);
    assert!(x.len() >= view.extent() && out.len() >= view.extent(), "hadamard: the view reaches past the buffer");
    let norm = hadamard_norm(block);
    let mut v = vec![0f32; block];
    for r in 0..view.rows {
        for b in 0..view.k / block {
            for (i, slot) in v.iter_mut().enumerate() {
                let c = b * block + i;
                *slot = x[view.at(r, c)] * signs.map_or(1.0, |seed| hadamard_sign(seed, c as u32));
            }
            let mut h = 1;
            while h < block {
                for i in (0..block).step_by(2 * h) {
                    for j in i..i + h {
                        let (a, bb) = (v[j], v[j + h]);
                        v[j] = a + bb;
                        v[j + h] = a - bb;
                    }
                }
                h *= 2;
            }
            for (i, &value) in v.iter().enumerate() {
                out[view.at(r, b * block + i)] = value * norm;
            }
        }
    }
}

