// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for proving that accelerated
// training computes what its reference does, for its clients. If your team
// needs expertise in GPU kernel verification then you can procure our services
// by sending an email to info@swedishembedded.com.

//! A training step on the card named on the command line computes the same
//! loss and the same gradient of every parameter as the CPU reference, for
//! each recognizer family at the geometry it is trained at (48 x 192): a
//! kernel wrong in part of the image (a tile edge, a partial patch) shows as a
//! parameter whose gradient drifts, where a small overfitting test still
//! learns. The bound, one percent of each gradient's norm, admits the rounding that
//! summation orders accumulate through a dozen normalised layers (measured
//! at most half a percent, in the first layers); a wrong kernel is off by its whole size.
//!
//! ```text
//! cargo test -p brain-textrec --test parity -- --device gpu0 --backend cuda
//! ```

use gpu_core::Gpu;
use textrec::model::{device, PIPELINES};
use textrec::{Arch, TextRec, TextRecConfig};

const CHARSET: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const BATCH: u32 = 4;

/// Deterministic, structured lines: bars of varying width and brightness.
fn images(cfg: &TextRecConfig) -> Vec<f32> {
    let (w, h) = (cfg.width as usize, cfg.height as usize);
    let mut rng = data::rng::Lcg::new(11);
    let mut out = Vec::with_capacity(BATCH as usize * 3 * w * h);
    for _ in 0..BATCH {
        let bars: Vec<f32> = (0..w).map(|_| rng.vec_scaled(1, 1.0)[0].abs().min(1.0)).collect();
        for c in 0..3 {
            for y in 0..h {
                for (x, &b) in bars.iter().enumerate() {
                    out.push((b * (0.6 + 0.1 * c as f32) + 0.2 * (y as f32 / h as f32)).min(1.0) + 0.0 * x as f32);
                }
            }
        }
    }
    out
}

fn norm(v: &mut dyn Iterator<Item = f32>) -> f64 {
    v.map(|x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt()
}

/// `||device - reference||` relative to the reference gradient's norm, or to
/// `floor` where that is smaller: the error relative to the gradient as a
/// whole (a per-element bound would flag the rounding of a near-zero sum of
/// opposite terms), and a gradient that is zero in exact arithmetic (a bias
/// feeding a normalisation, about 1e-9 here) is measured against the model's
/// scale, not its own rounding.
fn relative_gap(device: &[f32], reference: &[f32], floor: f64) -> f32 {
    let diff = norm(&mut device.iter().zip(reference).map(|(a, b)| a - b));
    (diff / norm(&mut reference.iter().copied()).max(floor).max(1e-30)) as f32
}

fn every_family_steps_like_the_cpu_at_its_training_geometry() {
    for arch in [Arch::Crnn, Arch::Lcnet, Arch::Mixer] {
        let cfg = TextRecConfig::new(arch, 48, 192, CHARSET).unwrap();
        let cpu = TextRec::new(Gpu::new_cpu(PIPELINES), cfg.clone(), BATCH, None, 5, true).unwrap();
        let weights: std::collections::HashMap<String, Vec<f32>> = cpu.ps.params.iter().map(|(n, _)| (n.clone(), cpu.ps.read_weight(&cpu.gpu, n))).collect();
        let card = TextRec::new(device(), cfg.clone(), BATCH, Some(&weights), 5, true).unwrap();
        let chw = images(&cfg);
        let labels: Vec<Vec<u32>> = ["ABC1234", "QRS5D67", "XYZ8090", "MNO2468"].iter().map(|t| data::vision::Charset::new(CHARSET).unwrap().encode(t).unwrap()).collect();
        let mut losses = Vec::new();
        for model in [&cpu, &card] {
            model.set_images(&chw).unwrap();
            losses.push(model.train_step(&model.ctx(), &labels, 1, 0.0, 0.0).unwrap());
        }
        let loss_gap = relative_gap(&losses[1], &losses[0], 0.0);
        // 1e-4 of the largest parameter gradient's norm.
        let floor = 1e-4 * cpu.ps.params.iter().map(|(n, _)| norm(&mut cpu.ps.read_grad(&cpu.gpu, n).into_iter())).fold(0.0, f64::max);
        assert!(loss_gap < 1e-3, "{arch:?}: losses {:?} on the card, {:?} on the CPU", losses[1], losses[0]);
        let mut worst: Vec<(f32, String)> = cpu
            .ps
            .params
            .iter()
            .map(|(name, _)| (relative_gap(&card.ps.read_grad(&card.gpu, name), &cpu.ps.read_grad(&cpu.gpu, name), floor), name.clone()))
            .collect();
        worst.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("{arch:?}: loss gap {loss_gap:.2e}, worst gradients {:?}", &worst[..3]);
        assert!(worst[0].0 < 1e-2, "{arch:?}: gradients drift from the CPU: {:?}", &worst[..5.min(worst.len())]);
    }
}

brain_testutil::card_tests!(every_family_steps_like_the_cpu_at_its_training_geometry);
