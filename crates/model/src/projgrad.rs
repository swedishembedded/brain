// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded full-weight training of language models on small accelerators for
// its clients. If your team needs expertise in low-rank gradient formation and projected optimizer updates, then
// you can procure our services by sending an email to info@swedishembedded.com.

//! **Projected weight gradients**: the weight gradient of a linear `Y = X W^T` (`W` is `[d, k]`) formed only in a
//! low-rank basis, never as the dense `G = Gamma^T X`.
//!
//! With an orthonormal basis `Q` (`[k, r]`) the backward forms
//!
//! ```text
//!   S = Gamma^T (X Q)        [d, r]
//! ```
//!
//! from the upstream gradient `Gamma` (`[N, d]`) and the input activations `X` (`[N, k]`): one `[N, r]` product and
//! one `[d, r]` accumulation, so no `d x k` buffer exists. The input gradient `Gamma W` still reads the full `W`.
//! `S` is exactly the gradient with respect to `B` of the adapter `W + B Q^T` with `A = Q^T` frozen (LoRA-FA at
//! scale 1), which is the oracle the tests hold it to. An update in the basis is `dW = -eta c U Q^T` for some
//! `U [d, r]` an optimizer derives from `S`; [`Basis::apply_range`] adds it to a weight tile by tile.
//!
//! The pieces, each independent of objective, weight format, model family and backend:
//!
//! * [`WeightGrad`]: how a linear's gradient is represented, [`WeightGrad::Dense`] or
//!   [`WeightGrad::Projected`] by rank. The basis is data, fitted from activations after the weights exist, and
//!   installed with the tensors that read its input (`ResidentFullFt::set_basis`) and written to the device buffer
//!   the recorded backward reads, so a refresh does not re-record anything.
//! * [`Basis`]: the host basis, its seeded fit from sampled activations ([`BasisFit`]) and its exact byte form.
//! * [`DeviceBasis`]: the buffer a basis lives in on a device, and the projected gradient product
//!   ([`DeviceBasis::accumulate_grad`]).
//! * [`GradientProjection`]: the settings of a run that fits its bases to its own activations (rank, refresh
//!   interval), with the seeds and the activation rows of a fit.
//!
//! The optimizer in the basis (moments in `[d, rank]`, the rule and its checkpoint) is `optim::projected`;
//! [`Basis::overlap`] is what carries a first moment from one basis into the next at a refresh
//! (`ResidentFullFt::refresh_basis`).

use gpu_core::{DeviceBuffer, Step};

use crate::ops::{GradDtype, Ops, Weight};

/// How a linear's weight gradient is represented.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WeightGrad {
    /// The whole `[d, k]` gradient `Gamma^T X`.
    #[default]
    Dense,
    /// `S = Gamma^T X Q`, `[d, rank]`, in an orthonormal basis `Q` of `rank` columns of the input space.
    Projected { rank: u32 },
}

impl WeightGrad {
    /// The elements of the gradient of a `[n, k]` weight in this representation.
    pub fn numel(self, n: u32, k: u32) -> usize {
        match self {
            WeightGrad::Dense => n as usize * k as usize,
            WeightGrad::Projected { rank } => n as usize * rank as usize,
        }
    }
}

/// The settings of a run that forms its weight gradients in a basis fitted to the model's own activations
/// (`train_precision` `projected=RANK,refresh=STEPS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GradientProjection {
    /// Basis vectors per projected linear, capped at the width of the input the linear contracts over.
    pub rank: u32,
    /// Optimizer steps between two refits of the bases; each refit carries the first moments into the new basis.
    pub refresh_every: u32,
}

impl GradientProjection {
    /// The refresh interval of a run that names none: the largest of 1, 2, 4, 8, 16 and 32 steps whose refits kept
    /// at least 0.9 of the first moments' norm on average on a tiny Qwen3 full fine-tune (about 0.91 at 16, 0.89 at 32). An
    /// initial default, measured on a toy: a run's own `retained_momentum` per refit ([`RefreshEvent`]) is the figure
    /// to choose its interval by.
    pub const DEFAULT_REFRESH_EVERY: u32 = 16;
    /// Sketch columns beyond the rank ([`BasisFit::oversample`]) a fit uses where the input is wide enough.
    pub const OVERSAMPLE: usize = 4;
    /// Activation rows a fit samples per sketch column, at most; a fit needs at least two.
    pub const ROWS_PER_COLUMN: usize = 8;

    /// The basis fit of one input of width `k`: the rank capped at the width, the oversample capped by what is left.
    pub fn fit_for(self, k: usize, seed: u64) -> BasisFit {
        let rank = (self.rank as usize).min(k);
        BasisFit { rank, oversample: Self::OVERSAMPLE.min(k - rank), seed }
    }
}

/// The seed of the `refit`-th fit of input number `input` of a run seeded `run_seed`: equal across a resumed run and
/// the uninterrupted one, different for every input and every refit.
pub fn fit_seed(run_seed: u64, input: usize, refit: u32) -> u64 {
    fn mix(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    mix(run_seed ^ mix(input as u64) ^ mix((u64::from(refit) << 32) | 1))
}

/// The rows of a `rows`-row activation a fit of `fit` samples: evenly strided, at most
/// [`GradientProjection::ROWS_PER_COLUMN`] per sketch column, never all of a large batch. `Err` with the rows the
/// fit needs when the batch has fewer than two per sketch column.
pub fn calibration_rows(rows: usize, fit: &BasisFit) -> Result<Vec<usize>, usize> {
    let columns = fit.rank + fit.oversample;
    if rows < 2 * columns {
        return Err(2 * columns);
    }
    let wanted = (GradientProjection::ROWS_PER_COLUMN * columns).min(rows);
    Ok((0..wanted).map(|i| i * rows / wanted).collect())
}

/// One basis refit during a run.
#[derive(Clone, Debug, PartialEq)]
pub struct RefreshEvent {
    /// The optimizer steps taken when the basis was refit.
    pub step: u32,
    /// The input whose basis it is (the projections that read it share it).
    pub inputs: String,
    /// The fraction of the first moments' norm that survived the move to the new basis.
    pub retained_momentum: f64,
}

/// Why a basis was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum BasisError {
    /// A fit needs `samples >= 2 (rank + oversample)`: fewer rows than that cannot pin down the sketched subspace.
    TooFewSamples { samples: usize, needed: usize },
    /// `rank + oversample` columns do not fit in a space of dimension `k`.
    RankExceedsWidth { rank: usize, oversample: usize, k: usize },
    ZeroRank,
    /// The activations are not `samples * k` values.
    Shape { values: usize, samples: usize, k: usize },
    /// The sketch is rank deficient (the activations span fewer than `rank + oversample` directions).
    Degenerate(String),
    /// The columns are not orthonormal to [`ORTHONORMAL_TOLERANCE`].
    NotOrthonormal { error: f32 },
    /// A serialized basis is not a basis.
    Malformed(String),
}

impl std::fmt::Display for BasisError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BasisError::TooFewSamples { samples, needed } => {
                write!(f, "basis fit refused: {samples} activation rows, but a fit needs at least 2 (rank + oversample) = {needed}")
            }
            BasisError::RankExceedsWidth { rank, oversample, k } => write!(f, "basis fit refused: rank {rank} + oversample {oversample} exceeds the input width {k}"),
            BasisError::ZeroRank => write!(f, "basis fit refused: rank 0"),
            BasisError::Shape { values, samples, k } => write!(f, "basis fit refused: {values} activation values are not {samples} rows of width {k}"),
            BasisError::Degenerate(why) => write!(f, "basis fit refused: the activation sketch is rank deficient ({why})"),
            BasisError::NotOrthonormal { error } => write!(f, "basis refused: columns are not orthonormal (max deviation {error:e} > {ORTHONORMAL_TOLERANCE:e})"),
            BasisError::Malformed(why) => write!(f, "basis refused: {why}"),
        }
    }
}

impl std::error::Error for BasisError {}

/// The largest deviation of `Q^T Q` from the identity a basis may have.
pub const ORTHONORMAL_TOLERANCE: f32 = 1e-5;

/// A seeded randomized range fit of the activation space: the settings of [`Basis::fit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BasisFit {
    pub rank: usize,
    /// Extra sketch columns beyond `rank` (`p`): the first `rank` columns of the orthonormalized sketch are kept.
    pub oversample: usize,
    /// Seeds the Gaussian sketch: equal seeds and activations give the identical basis.
    pub seed: u64,
}

/// An orthonormal set of `rank` vectors in `R^k`, stored as `Q^T` (`[rank, k]`, row `j` is basis vector `j`): the
/// layout a `[n = rank, k]` weight has, so the device reads it as one.
#[derive(Clone, Debug, PartialEq)]
pub struct Basis {
    k: usize,
    rank: usize,
    qt: Vec<f32>,
}

const MAGIC: &[u8; 4] = b"BPGB";
const HEADER_BYTES: usize = 4 + 8 + 8;

impl Basis {
    /// Fit a basis to `samples` rows of activations `x` (`[samples, k]`): the sketch `Z = Omega X` with a seeded
    /// Gaussian `Omega` of `(rank + oversample) x samples`, the thin QR of `Z^T` on the host, the first `rank` columns
    /// kept. The cost is `samples * k * (rank + oversample)` multiply-adds and one `[k, rank + oversample]` matrix.
    pub fn fit(x: &[f32], samples: usize, k: usize, fit: &BasisFit) -> Result<Basis, BasisError> {
        let BasisFit { rank, oversample, seed } = *fit;
        if rank == 0 {
            return Err(BasisError::ZeroRank);
        }
        let cols = rank + oversample;
        if cols > k {
            return Err(BasisError::RankExceedsWidth { rank, oversample, k });
        }
        if x.len() != samples * k {
            return Err(BasisError::Shape { values: x.len(), samples, k });
        }
        let needed = 2 * cols;
        if samples < needed {
            return Err(BasisError::TooFewSamples { samples, needed });
        }
        let omega = crate::hostmath::gaussian(cols * samples, seed);
        // Z^T [k, cols]: row j holds column j of X contracted with every sketch row, accumulated in f64.
        let mut zt = vec![0f32; k * cols];
        backend_cpu::par::rows_mut(&mut zt, cols, |j, row| {
            for (c, slot) in row.iter_mut().enumerate() {
                let o = &omega[c * samples..(c + 1) * samples];
                *slot = (0..samples).map(|n| x[n * k + j] as f64 * o[n] as f64).sum::<f64>() as f32;
            }
        });
        let q = crate::hostmath::thin_qr_q(&zt, k, cols).map_err(BasisError::Degenerate)?;
        let mut qt = vec![0f32; rank * k];
        for j in 0..rank {
            for i in 0..k {
                qt[j * k + i] = q[i * cols + j];
            }
        }
        Basis::from_rows(qt, rank, k)
    }

    /// A basis from its `rank` vectors (`qt`, `[rank, k]`), checked orthonormal to [`ORTHONORMAL_TOLERANCE`].
    pub fn from_rows(qt: Vec<f32>, rank: usize, k: usize) -> Result<Basis, BasisError> {
        if rank == 0 || rank > k || qt.len() != rank * k {
            return Err(BasisError::Malformed(format!("{} values are not {rank} vectors of width {k}", qt.len())));
        }
        let basis = Basis { k, rank, qt };
        let error = basis.orthonormality_error();
        if error.is_nan() || error > ORTHONORMAL_TOLERANCE {
            return Err(BasisError::NotOrthonormal { error });
        }
        Ok(basis)
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn width(&self) -> usize {
        self.k
    }

    /// `Q^T`, `[rank, k]`: row `j` is basis vector `j`.
    pub fn rows(&self) -> &[f32] {
        &self.qt
    }

    /// Put the basis on `ops`' device, in a buffer of its own ([`DeviceBasis::empty`], then [`DeviceBasis::load`]).
    pub fn upload(&self, ops: &Ops) -> DeviceBasis {
        let device = DeviceBasis::empty(ops.gpu(), self.rank as u32, self.k as u32);
        device.load(ops.gpu(), self);
        device
    }

    /// The largest `|Q^T Q - I|` entry, accumulated in f64.
    pub fn orthonormality_error(&self) -> f32 {
        let mut worst = 0f64;
        for a in 0..self.rank {
            for b in 0..=a {
                let dot: f64 = (0..self.k).map(|i| self.qt[a * self.k + i] as f64 * self.qt[b * self.k + i] as f64).sum();
                worst = worst.max((dot - f64::from(u8::from(a == b))).abs());
            }
        }
        worst as f32
    }

    /// The exact byte form: a magic, `k` and `rank` as little-endian u64, then the f32 bits of `Q^T`. Reading it
    /// back gives the identical basis.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_BYTES + 4 * self.qt.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(self.k as u64).to_le_bytes());
        out.extend_from_slice(&(self.rank as u64).to_le_bytes());
        out.extend(self.qt.iter().flat_map(|v| v.to_bits().to_le_bytes()));
        out
    }

    /// The basis [`Self::to_bytes`] wrote. The bytes are untrusted: the header, the length and the orthonormality
    /// are all checked before anything is allocated from them.
    pub fn from_bytes(bytes: &[u8]) -> Result<Basis, BasisError> {
        let bad = |why: &str| BasisError::Malformed(why.to_string());
        if bytes.len() < HEADER_BYTES || &bytes[..4] != MAGIC {
            return Err(bad("not a projected-gradient basis (bad magic or truncated header)"));
        }
        let field = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
        let (k, rank) = (usize::try_from(field(4)).map_err(|_| bad("width overflows"))?, usize::try_from(field(12)).map_err(|_| bad("rank overflows"))?);
        let values = rank.checked_mul(k).filter(|v| v.checked_mul(4).is_some()).ok_or_else(|| bad("rank x width overflows"))?;
        if bytes.len() - HEADER_BYTES != 4 * values {
            return Err(BasisError::Malformed(format!("{} payload bytes for {rank} vectors of width {k}", bytes.len() - HEADER_BYTES)));
        }
        let qt = bytes[HEADER_BYTES..].as_chunks::<4>().0.iter().map(|c| f32::from_bits(u32::from_le_bytes(*c))).collect();
        Basis::from_rows(qt, rank, k)
    }

    /// `w += scale * U Q^T` on the elements `first .. first + w.len()` of a row-major `[d, k]` weight, where `u` is
    /// the whole `[d, rank]` coefficient matrix. A caller walks a weight (or its master) in tiles of any length and
    /// no `d x k` update ever exists: the tile itself is the only buffer. An optimizer in the basis supplies `u`
    /// (plain SGD: the projected gradient `S`) and `scale` (`-eta c`).
    pub fn apply_range(&self, w: &mut [f32], first: usize, u: &[f32], scale: f32) {
        assert!(u.len().is_multiple_of(self.rank), "Basis::apply_range: {} coefficients are not rows of rank {}", u.len(), self.rank);
        let rows = u.len() / self.rank;
        assert!(first + w.len() <= rows * self.k, "Basis::apply_range: elements {first}..{} exceed the [{rows}, {}] weight", first + w.len(), self.k);
        let (mut row, mut col) = (first / self.k, first % self.k);
        let mut done = 0;
        while done < w.len() {
            let span = (self.k - col).min(w.len() - done);
            let dst = &mut w[done..done + span];
            for (t, &coeff) in u[row * self.rank..(row + 1) * self.rank].iter().enumerate() {
                let c = scale * coeff;
                for (d, q) in dst.iter_mut().zip(&self.qt[t * self.k + col..t * self.k + col + span]) {
                    *d += c * q;
                }
            }
            done += span;
            (row, col) = (row + 1, 0);
        }
    }

    /// `Q_old^T Q_new` (`[rank, rank]`, row-major): entry `[a][b]` is the dot product of this basis's vector `a` with
    /// `new`'s vector `b`, accumulated in f64. What carries a first moment from this basis into `new`.
    pub fn overlap(&self, new: &Basis) -> Result<Vec<f32>, BasisError> {
        if (self.rank, self.k) != (new.rank, new.k) {
            return Err(BasisError::Malformed(format!("a basis of rank {} over width {} cannot be compared with one of rank {} over width {}", self.rank, self.k, new.rank, new.k)));
        }
        let mut out = vec![0f32; self.rank * self.rank];
        backend_cpu::par::rows_mut(&mut out, self.rank, |a, row| {
            let old = &self.qt[a * self.k..(a + 1) * self.k];
            for (b, slot) in row.iter_mut().enumerate() {
                *slot = old.iter().zip(&new.qt[b * self.k..(b + 1) * self.k]).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum::<f64>() as f32;
            }
        });
        Ok(out)
    }
}

/// The f32 `[rank, k]` buffer a basis is read from by the projected gradient product. It is allocated once and holds
/// no basis until [`DeviceBasis::load`]: a backward recorded against it stays valid when a refresh loads another.
pub struct DeviceBasis {
    weight: Weight,
}

impl DeviceBasis {
    /// An empty buffer for a basis of `rank` vectors over a space of width `k`.
    pub fn empty(gpu: &gpu_core::Gpu, rank: u32, k: u32) -> DeviceBasis {
        DeviceBasis { weight: Weight::F32 { w: gpu.storage(u64::from(rank) * u64::from(k)), n: rank, k } }
    }

    /// Write `basis` into the buffer, in place and flushed: the next product that reads it sees this basis.
    pub fn load(&self, gpu: &gpu_core::Gpu, basis: &Basis) {
        let Weight::F32 { w, n, k } = &self.weight else { unreachable!("a device basis is an f32 weight") };
        assert_eq!((*n as usize, *k as usize), (basis.rank, basis.k), "a basis of another shape than the buffer it is loaded into");
        gpu.write_f32(w, &basis.qt);
        gpu.flush();
    }

    /// Record `S[n, rank] += dY[m, n]^T (X[m, k] Q)` into `s_out`, accumulating like [`Ops::weight_grad`] (the caller
    /// zeroes it once per backward). The only buffer besides `s_out` is the `[m, rank]` product `X Q`.
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_grad(&self, ops: &Ops, steps: &mut Vec<Step>, x: &DeviceBuffer, dy: &DeviceBuffer, m: u32, n: u32, s_out: &DeviceBuffer) {
        let (rank, k) = (self.weight.n(), self.weight.k());
        let xq = ops.gpu().storage(m as u64 * rank as u64);
        let act = ops.act_f32(x, 0, m, k);
        ops.matmul(steps, &self.weight, &act, &xq, 0);
        ops.weight_grad_shape(steps, n, rank, &xq, dy, m, s_out, GradDtype::F32);
    }
}
