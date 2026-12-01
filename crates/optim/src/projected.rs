// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded full-weight training of language models on small accelerators for
// its clients. If your team needs expertise in optimizer state in a low-rank gradient basis, then you can procure
// our services by sending an email to info@swedishembedded.com.

//! AdamW in projected coordinates: the state and the rule. The tile-by-tile streaming over the weight lives in
//! `streamed`, the basis behind [`crate::streamed::ParamTiles::apply_projection`].
//!
//! A `[rows, width]` weight whose gradient is held as `S [rows, rank]` (`S = Gamma^T X Q`, `Q` orthonormal over
//! `rank` input directions) keeps a first moment `M [rows, rank]` and a row-wise second moment `v [rows]`:
//!
//! ```text
//!   M_t = b1 M_{t-1} + (1 - b1) S_t
//!   v_{t,i} = b2 v_{t-1,i} + (1 - b2) mean_j S_{t,ij}^2
//!   U_i = Mhat_i / (sqrt(vhat_i) + eps)
//!   dW = -eta c U Q^T,   c = sqrt(width / rank) by default
//! ```
//!
//! `c` makes a row's update norm equal dense Adam's. After a basis refresh `M` is carried into the new basis by
//! `M <- M Q_old^T Q_new` ([`ProjectedMoments::transport`]): the transport is a projection and loses norm, `v` is
//! kept, and the retained norm is reported so the refresh interval can be chosen from a measurement.

use std::io;

use crate::Adam;

/// The shape of a projected tensor: a `[rows, width]` weight whose gradient is held as `S [rows, rank]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectedShape {
    pub rows: usize,
    pub rank: usize,
}

/// The factor `c` of `dW = -eta c U Q^T`.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum ProjectionScale {
    /// `sqrt(width / rank)`: a row's update norm equals dense Adam's.
    #[default]
    SqrtWidthOverRank,
    Fixed(f32),
}

impl ProjectionScale {
    /// `c` for a weight of `width` columns projected to `rank`.
    pub fn value(self, width: usize, rank: usize) -> f32 {
        match self {
            ProjectionScale::SqrtWidthOverRank => (width as f64 / rank as f64).sqrt() as f32,
            ProjectionScale::Fixed(c) => c,
        }
    }
}

/// What a basis refresh does with the first moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MomentTransport {
    /// `M <- M Q_old^T Q_new`.
    Transport,
    /// `M <- 0`: the new basis starts without momentum.
    Reset,
}

/// The first and second moments of one projected tensor, in host memory (`rows * rank + rows` floats).
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectedMoments {
    /// `[rows, rank]`.
    pub m: Vec<f32>,
    /// `[rows]`.
    pub v: Vec<f32>,
    shape: ProjectedShape,
}

impl ProjectedMoments {
    pub fn new(shape: ProjectedShape) -> ProjectedMoments {
        ProjectedMoments { m: vec![0.0; shape.rows * shape.rank], v: vec![0.0; shape.rows], shape }
    }

    pub fn shape(&self) -> ProjectedShape {
        self.shape
    }

    /// Host bytes of the moments.
    pub fn bytes(&self) -> u64 {
        4 * (self.m.len() + self.v.len()) as u64
    }

    /// Fold the gradient `s` (`[rows, rank]`, already multiplied by the step's accumulation average and clip) into
    /// the moments at 1-based step `t` and overwrite it with `U`.
    pub fn precondition(&mut self, adam: &Adam, t: u32, s: &mut [f32]) {
        let ProjectedShape { rows, rank } = self.shape;
        assert_eq!(s.len(), rows * rank, "a projected gradient is [rows, rank]");
        let (bc1, bc2) = adam.bias_corrections(t);
        for (i, g) in s.chunks_mut(rank).enumerate() {
            let m = &mut self.m[i * rank..(i + 1) * rank];
            let mean_sq = g.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / rank as f64;
            self.v[i] = adam.beta2 * self.v[i] + (1.0 - adam.beta2) * mean_sq as f32;
            let denom = (self.v[i] / bc2).sqrt() + adam.eps;
            for (m, g) in m.iter_mut().zip(g.iter_mut()) {
                *m = adam.beta1 * *m + (1.0 - adam.beta1) * *g;
                *g = (*m / bc1) / denom;
            }
        }
    }

    /// Carry the first moment into a new basis: `M <- M T` for `overlap = T = Q_old^T Q_new` (`[rank, rank]`,
    /// row-major, `T[a][b]` the dot product of old vector `a` with new vector `b`), or zero it. The second moment is
    /// kept. Returns the fraction of the first moment's Frobenius norm that remains: 1 when the new basis spans the
    /// old one (and also for a moment that was zero), 0 for a reset or an orthogonal basis.
    pub fn transport(&mut self, overlap: &[f32], mode: MomentTransport) -> f64 {
        let rank = self.shape.rank;
        assert_eq!(overlap.len(), rank * rank, "the overlap of two bases is [rank, rank]");
        let norm = |m: &[f32]| m.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
        let before = norm(&self.m);
        if mode == MomentTransport::Reset {
            self.m.fill(0.0);
            return 0.0;
        }
        for row in self.m.chunks_mut(rank) {
            let old = row.to_vec();
            for (b, out) in row.iter_mut().enumerate() {
                *out = old.iter().enumerate().map(|(a, &m)| f64::from(m) * f64::from(overlap[a * rank + b])).sum::<f64>() as f32;
            }
        }
        if before == 0.0 {
            1.0
        } else {
            norm(&self.m) / before
        }
    }

    /// The exact byte form of the moments: `M` then `v`, little-endian f32 bits.
    pub fn write(&self, w: &mut dyn io::Write) -> io::Result<()> {
        self.m.iter().chain(&self.v).try_for_each(|v| w.write_all(&v.to_bits().to_le_bytes()))
    }

    /// Read back what [`Self::write`] wrote, over this shape.
    pub fn read(&mut self, r: &mut dyn io::Read) -> io::Result<()> {
        let mut word = [0u8; 4];
        for v in self.m.iter_mut().chain(self.v.iter_mut()) {
            r.read_exact(&mut word)?;
            *v = f32::from_bits(u32::from_le_bytes(word));
        }
        Ok(())
    }
}
