// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Re-export of the BN fold and the per-channel weight quantizer.
//!
//! `fold_bn`/`BN_EPS` and `quantize_weight_per_channel` moved to `crates/vision`: the fold is a property of the conv
//! block (it is what `Conv`'s eval path already does), not of quantization, and
//! ZipDepth's RepVGG reparameterization needs it without taking a dependency on
//! this crate's OpenVINO runtime. Re-exported here so `topology.rs`/`sim.rs` and
//! any out-of-tree caller keep working unchanged.

pub use vision::fold::{fold_bn, quantize_weight_per_channel, BN_EPS};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_bn_matches_pack_sb_formula() {
        // 1 out-channel, 2x1x1 weight. gamma=2, beta=1, mean=0.5, var=3.
        let (w, gamma, beta, rm, rv) = (vec![1.0f32, -2.0], vec![2.0], vec![1.0], vec![0.5], vec![3.0]);
        let (wp, bias) = fold_bn(&w, &gamma, &beta, &rm, &rv, 1);
        let scale = 2.0f32 / (3.0 + BN_EPS).sqrt();
        assert!((wp[0] - 1.0 * scale).abs() < 1e-6);
        assert!((wp[1] - (-2.0) * scale).abs() < 1e-6);
        assert!((bias[0] - (1.0 - 0.5 * scale)).abs() < 1e-6);
    }
}
