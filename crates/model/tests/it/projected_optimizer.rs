// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded full-weight training of language models on small accelerators for
// its clients. If your team needs expertise in low-rank gradient formation and projected optimizer updates, then
// you can procure our services by sending an email to info@swedishembedded.com.

//! Spec of the resident full fine-tune's projected optimizer (AdamW in the basis, `optim::projected`):
//!
//! * a build mixing dense and projected tensors takes optimizer steps (accumulation average, global clip, a
//!   learning-rate schedule) and trains: its loss falls;
//! * a basis refresh carries the first moment through `Q_old^T Q_new`, reports the norm retained (1 for a rotation
//!   of the same span, 0 for an orthogonal basis), keeps the second moment, and "reset" zeroes the first;
//! * a refit from new activations is deterministic under its seed;
//! * the optimizer state of a projected tensor is its host moments, not two dense slots;
//! * a run resumed from a commit reproduces an uninterrupted one bit for bit: weights, both moments, the basis, the
//!   optimizer step and the trainer's own RNG counter.

use std::collections::HashMap;
use std::path::PathBuf;

use data::rng::Lcg;
use gpu_core::DeviceBuffer;
use model::memplan::Category;
use model::ops::{training_kernel_list, Ops};
use model::projgrad::{Basis, BasisFit};
use model::resident_ft::{demands, BasisRefresh, ResidentFtConfig, ResidentFullFt, ResidentSpec, ResidentValue};
use model::train::LrSchedule;
use optim::checkpoint::CheckpointDir;
use optim::projected::MomentTransport;
use paramstore::precision::MasterPolicy;

use crate::projected_kit::{config, ops_on, roomy, subspace_activations, upload};

const D: usize = 16;
const K: usize = 32;
const RANK: usize = 4;
const M: usize = 16;

fn fit_cfg(seed: u64) -> BasisFit {
    BasisFit { rank: RANK, oversample: 4, seed }
}

/// Tensor 0 is projected to `RANK`, tensor 1 is dense: both `[D, K]` linears of a toy model.
fn specs() -> Vec<ResidentSpec> {
    vec![ResidentSpec::linear("a.weight", D as u32, K as u32, 0).projected(RANK as u32), ResidentSpec::linear("b.weight", D as u32, K as u32, 0)]
}

fn build(ops: &Ops, cfg: ResidentFtConfig, init: &HashMap<String, Vec<f32>>) -> ResidentFullFt {
    // 100 elements a tile: tiles straddle rows of 32, so the update is checked across row boundaries.
    ResidentFullFt::new(ops, cfg, specs(), init, &roomy()).unwrap()
}

fn initial(rng: &mut Lcg) -> HashMap<String, Vec<f32>> {
    HashMap::from([("a.weight".to_string(), rng.vec_scaled(D * K, 0.3)), ("b.weight".to_string(), rng.vec_scaled(D * K, 0.3))])
}

/// One backward of both heads on the shared input `x`: `S` for the projected tensor, `dW` for the dense one.
fn backward(ft: &ResidentFullFt, ops: &Ops, x: &DeviceBuffer, gamma: [&DeviceBuffer; 2]) {
    let mut steps = Vec::new();
    for (i, g) in gamma.iter().enumerate() {
        ft.weight_grad(ops, &mut steps, i, x, g, M as u32);
    }
    ops.gpu().submit(&[], &steps);
}

fn config_with(value: ResidentValue, master: MasterPolicy) -> ResidentFtConfig {
    ResidentFtConfig { value, master, ..config(100) }
}

fn assert_rotated(old: &[f32], new: &[f32], overlap: &[f32]) {
    for row in 0..D {
        for b in 0..RANK {
            let want: f32 = (0..RANK).map(|a| old[row * RANK + a] * overlap[a * RANK + b]).sum();
            assert!((new[row * RANK + b] - want).abs() < 1e-6, "M T at ({row}, {b}): {} vs {want}", new[row * RANK + b]);
        }
    }
}

/// The overlap of two bases in f64, from their vectors alone.
fn dots(old: &Basis, new: &Basis) -> Vec<f32> {
    (0..RANK * RANK).map(|p| (0..K).map(|i| old.rows()[(p / RANK) * K + i] as f64 * new.rows()[(p % RANK) * K + i] as f64).sum::<f64>() as f32).collect()
}

/// `old` with its first two vectors rotated by 45 degrees: the same span, a different basis.
fn rotated(old: &Basis) -> Basis {
    let mut rows = old.rows().to_vec();
    let h = std::f32::consts::FRAC_1_SQRT_2;
    for i in 0..K {
        let (a, b) = (old.rows()[i], old.rows()[K + i]);
        rows[i] = h * (a + b);
        rows[K + i] = h * (a - b);
    }
    Basis::from_rows(rows, RANK, K).unwrap()
}

/// `RANK` orthonormal vectors orthogonal to `old`'s span (Gram-Schmidt of random vectors against it).
fn orthogonal_to(old: &Basis, rng: &mut Lcg) -> Basis {
    let mut rows: Vec<Vec<f64>> = (0..old.rank()).map(|j| old.rows()[j * K..(j + 1) * K].iter().map(|&v| v as f64).collect()).collect();
    for _ in 0..RANK {
        let mut v: Vec<f64> = rng.vec_scaled(K, 1.0).iter().map(|&x| x as f64).collect();
        for _ in 0..2 {
            for q in &rows {
                let dot: f64 = v.iter().zip(q).map(|(a, b)| a * b).sum();
                v.iter_mut().zip(q).for_each(|(a, b)| *a -= dot * b);
            }
        }
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        rows.push(v.iter().map(|a| a / norm).collect());
    }
    Basis::from_rows(rows[RANK..].iter().flatten().map(|&v| v as f32).collect(), RANK, K).unwrap()
}

/// A build with its moments populated by a few optimizer steps on fixed gradients.
struct Rig {
    _gpu: gpu_core::testgpu::PrivateGpu,
    ops: Ops,
    ft: ResidentFullFt,
    x_host: Vec<f32>,
    gammas: [Vec<f32>; 2],
}

impl Rig {
    fn new(cfg: ResidentFtConfig, steps: usize) -> Rig {
        let gpu = gpu_core::testgpu::private(training_kernel_list());
        let ops = ops_on(gpu.share());
        let mut rng = Lcg::random();
        let init = initial(&mut rng);
        let x_host = subspace_activations(&mut rng, M, K, RANK);
        let gammas = [rng.vec_scaled(M * D, 1.0), rng.vec_scaled(M * D, 1.0)];
        let mut ft = build(&ops, cfg, &init);
        ft.set_basis(0, &Basis::fit(&x_host, M, K, &fit_cfg(7)).unwrap()).unwrap();
        let mut rig = Rig { _gpu: gpu, ops, ft, x_host, gammas };
        rig.run(steps);
        rig
    }

    fn run(&mut self, steps: usize) {
        let gpu = self.ops.gpu();
        let (x, g0, g1) = (upload(gpu, &self.x_host), upload(gpu, &self.gammas[0]), upload(gpu, &self.gammas[1]));
        for _ in 0..steps {
            backward(&self.ft, &self.ops, &x, [&g0, &g1]);
            self.ft.step(&self.ops, 0.02, None, 1.0).unwrap();
        }
    }

    fn moments(&self) -> (Vec<f32>, Vec<f32>) {
        moments(&self.ft)
    }
}

fn moments(ft: &ResidentFullFt) -> (Vec<f32>, Vec<f32>) {
    let m = ft.projected_moments(0).expect("projected moments");
    (m.m.clone(), m.v.clone())
}

/// Spec: a refresh to a rotation of the same span keeps the whole first moment and moves it by `Q_old^T Q_new`; to
/// an orthogonal basis it keeps none; the second moment is kept either way; reset zeroes the first moment.
#[brain_testutil::test]
fn a_refresh_transports_the_first_moment_and_reports_the_norm_it_keeps() {
    let mut rng = Lcg::random();

    let mut rig = Rig::new(config(100), 3);
    let old = rig.ft.basis(0).unwrap().clone();
    let (m0, v0) = rig.moments();
    assert!(m0.iter().any(|&m| m != 0.0), "the steps populated the first moment");

    let same_span = rotated(&old);
    let report = rig.ft.refresh_basis(0, &same_span, MomentTransport::Transport).unwrap();
    assert!((report.retained_momentum - 1.0).abs() < 1e-5, "a rotation of the span keeps the norm: {}", report.retained_momentum);
    let (m1, v1) = rig.moments();
    assert_rotated(&m0, &m1, &dots(&old, &same_span));
    assert_eq!(v1, v0, "the second moment is kept");
    assert_eq!(rig.ft.basis(0), Some(&same_span), "the new basis is the one the gradient is formed in");
    // One private device at a time.
    drop(rig);

    let mut rig = Rig::new(config(100), 3);
    let old = rig.ft.basis(0).unwrap().clone();
    let report = rig.ft.refresh_basis(0, &orthogonal_to(&old, &mut rng), MomentTransport::Transport).unwrap();
    assert!(report.retained_momentum < 1e-4, "an orthogonal basis keeps nothing: {}", report.retained_momentum);
    drop(rig);

    let mut rig = Rig::new(config(100), 3);
    let old = rig.ft.basis(0).unwrap().clone();
    let (_, v0) = rig.moments();
    let report = rig.ft.refresh_basis(0, &rotated(&old), MomentTransport::Reset).unwrap();
    assert_eq!(report, BasisRefresh { retained_momentum: 0.0 });
    let (m1, v1) = rig.moments();
    assert!(m1.iter().all(|&m| m == 0.0) && v1 == v0, "reset zeroes the first moment and keeps the second");

    let wrong_rank = Basis::fit(&rig.x_host, M, K, &BasisFit { rank: 2, oversample: 2, seed: 1 }).unwrap();
    assert!(rig.ft.refresh_basis(0, &wrong_rank, MomentTransport::Transport).is_err(), "a basis of another rank is refused");
    assert!(rig.ft.refresh_basis(1, &rotated(&old), MomentTransport::Transport).is_err(), "a dense tensor has no basis to refresh");
}

/// Spec: a refit from new activations is the basis `Basis::fit` gives for them, deterministic under its seed, and
/// reports what it kept.
#[brain_testutil::test]
fn a_refit_from_new_activations_is_deterministic_under_its_seed() {
    let mut rng = Lcg::random();
    let fresh = subspace_activations(&mut rng, M, K, RANK);
    let refit = |seed: u64| {
        let mut rig = Rig::new(config(100), 3);
        let before = rig.ft.basis(0).unwrap().clone();
        let report = rig.ft.refit_basis(0, &fresh, M, &fit_cfg(seed), MomentTransport::Transport).unwrap();
        (rig.ft.basis(0).unwrap().clone(), before, report)
    };
    // Each rig draws its own weights and gradients: what repeats is the basis, a function of the activations and the
    // seed alone, and the report stays a fraction.
    let (a, before, report) = refit(5);
    assert_eq!(a, Basis::fit(&fresh, M, K, &fit_cfg(5)).unwrap());
    assert_eq!(a, refit(5).0, "the same seed and activations give the same basis");
    assert_ne!(a, refit(6).0);
    assert!(report.retained_momentum >= 0.0 && report.retained_momentum <= 1.0 + 1e-6, "{}", report.retained_momentum);
    assert_ne!(a, before);
}

/// Spec: a projected tensor's optimizer state is its host moments (`rows * rank + rows` floats), not two dense
/// slots over `[rows, width]`.
#[brain_testutil::test]
fn a_projected_tensor_plans_host_moments_instead_of_dense_slots() {
    let cfg = config(100);
    let host_state = |specs: &[ResidentSpec]| {
        let all = demands(&cfg, specs).unwrap();
        all.iter().find(|d| d.category == Category::OptimizerState).unwrap().variants[0].host_bytes
    };
    let dense = host_state(&[ResidentSpec::linear("w", D as u32, K as u32, 0)]);
    let projected = host_state(&[ResidentSpec::linear("w", D as u32, K as u32, 0).projected(RANK as u32)]);
    assert_eq!(dense - projected, (2 * 4 * D * K - 4 * (D * RANK + D)) as u64);
}

/// Spec: a toy model of two heads on shared inputs, one projected and one dense, trains under a learning-rate
/// schedule, the accumulation average of two micro-batches and a global clip: both losses fall.
#[brain_testutil::test]
fn a_toy_model_with_dense_and_projected_tensors_trains() {
    let gpu = gpu_core::testgpu::private(training_kernel_list());
    let ops = ops_on(gpu.share());
    let mut rng = Lcg::random();
    let init = initial(&mut rng);
    // Inputs in a RANK-dimensional subspace, so a basis of RANK directions holds the whole gradient.
    let x_host = subspace_activations(&mut rng, M, K, RANK);
    let teachers = [rng.vec_scaled(D * K, 0.3), rng.vec_scaled(D * K, 0.3)];
    let mut ft = build(&ops, config(100), &init);
    ft.set_basis(0, &Basis::fit(&x_host, M, K, &fit_cfg(3)).unwrap()).unwrap();
    let gpu = ops.gpu();
    let x = upload(gpu, &x_host);
    let target = |t: &[f32]| -> Vec<f32> { (0..M * D).map(|p| (0..K).map(|i| x_host[(p / D) * K + i] * t[(p % D) * K + i]).sum()).collect() };
    let targets = [target(&teachers[0]), target(&teachers[1])];
    let predict = |ft: &ResidentFullFt, i: usize| -> Vec<f32> {
        let y = gpu.storage((M * D) as u64);
        let mut s = Vec::new();
        let act = ops.act_f32(&x, 0, M as u32, K as u32);
        ops.matmul_rows(&mut s, ft.weight(i), (0, D as u32), &act, &y, 0);
        gpu.submit(&[], &s);
        gpu.read(&y, M * D)
    };
    let losses = |ft: &ResidentFullFt| -> [f64; 2] {
        [0, 1].map(|i| predict(ft, i).iter().zip(&targets[i]).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>() / (2.0 * M as f64))
    };
    let schedule = LrSchedule { peak: 0.03, floor: 0.003, warmup: 5, hold: 0, decay_iters: 80 };
    let start = losses(&ft);
    for step in 0..80u32 {
        // Two micro-batches: the gradients of the halves of the batch accumulate and the step averages them.
        for half in 0..2 {
            let grads: [Vec<f32>; 2] = [0, 1].map(|i| {
                let y = predict(&ft, i);
                (0..M * D).map(|p| if (p / D) % 2 == half { (y[p] - targets[i][p]) / M as f32 } else { 0.0 }).collect()
            });
            backward(&ft, &ops, &x, [&upload(gpu, &grads[0]), &upload(gpu, &grads[1])]);
        }
        ft.step(&ops, schedule.at(step), Some(1.0), 0.5).unwrap();
    }
    let end = losses(&ft);
    println!("losses {start:?} -> {end:?}");
    for i in 0..2 {
        assert!(end[i] < 0.2 * start[i], "tensor {i} ({}): {} -> {}", if i == 0 { "projected" } else { "dense" }, start[i], end[i]);
    }
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("brain-projected-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Everything a resumed run must reproduce: the masters, the projected moments (M, v), the basis and the step.
type Snapshot = (Vec<Vec<f32>>, (Vec<f32>, Vec<f32>), Option<Basis>, u32);

fn snapshot(ops: &Ops, ft: &mut ResidentFullFt) -> Snapshot {
    let masters = (0..2).map(|i| ft.read_master(ops, i).unwrap()).collect();
    (masters, moments(ft), ft.basis(0).cloned(), ft.step_count())
}

/// Spec: `N` steps, against `N / 2` + commit + restore into a fresh build + `N / 2`, with a basis refresh in the
/// first half: the weights, both moments, the basis, the step and the RNG counter agree bit for bit.
#[brain_testutil::test]
fn a_resumed_run_reproduces_an_uninterrupted_one_bit_for_bit() {
    for (value, master) in [(ResidentValue::F32, MasterPolicy::None), (ResidentValue::Bf16, MasterPolicy::F32)] {
        let dir = scratch("resume");
        let ckpt = CheckpointDir::new(&dir).unwrap();
        let gpu = gpu_core::testgpu::private(training_kernel_list());
        let ops = ops_on(gpu.share());
        let mut rng = Lcg::random();
        let init = initial(&mut rng);
        let x_host = subspace_activations(&mut rng, M, K, RANK);
        let refreshed = Basis::fit(&subspace_activations(&mut rng, M, K, RANK), M, K, &fit_cfg(9)).unwrap();
        let gammas: Vec<[Vec<f32>; 2]> = (0..6).map(|_| [rng.vec_scaled(M * D, 1.0), rng.vec_scaled(M * D, 1.0)]).collect();
        let x = upload(ops.gpu(), &x_host);
        let advance = |ft: &mut ResidentFullFt, steps: std::ops::Range<usize>| {
            for t in steps {
                if t == 2 {
                    ft.refresh_basis(0, &refreshed, MomentTransport::Transport).unwrap();
                }
                backward(ft, &ops, &x, [&upload(ops.gpu(), &gammas[t][0]), &upload(ops.gpu(), &gammas[t][1])]);
                ft.step(&ops, 0.02 / (1 + t) as f32, Some(2.0), 0.5).unwrap();
            }
        };
        let fresh = || {
            let mut ft = build(&ops, config_with(value, master), &init);
            ft.set_basis(0, &Basis::fit(&x_host, M, K, &fit_cfg(7)).unwrap()).unwrap();
            ft
        };

        let mut whole = fresh();
        advance(&mut whole, 0..3);
        let run = whole.run_state(41, vec![("lr_position".into(), 3.0)]);
        whole.commit(&ops, &ckpt, &run).unwrap();
        advance(&mut whole, 3..6);

        let mut resumed = build(&ops, config_with(value, master), &init);
        let restored = resumed.restore(&ops, &ckpt).unwrap().expect("a checkpoint");
        assert_eq!((restored.step, restored.rng_counter, restored.schedule.clone()), (3, 41, vec![("lr_position".to_string(), 3.0)]));
        assert_eq!(resumed.basis(0), Some(&refreshed), "the basis the run was on comes back with the checkpoint");
        advance(&mut resumed, 3..6);

        assert_eq!(snapshot(&ops, &mut whole), snapshot(&ops, &mut resumed), "{value:?} with {master:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
