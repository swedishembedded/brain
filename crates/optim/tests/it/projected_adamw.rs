// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded full-weight training of language models on small accelerators for
// its clients. If your team needs expertise in optimizer state in a low-rank gradient basis, then you can procure
// our services by sending an email to info@swedishembedded.com.

//! Spec of AdamW in projected coordinates on the streamed optimiser:
//!
//! ```text
//!   M_t = b1 M + (1 - b1) S      v_i = b2 v_i + (1 - b2) mean_j S_ij^2
//!   U_i = Mhat_i / (sqrt(vhat_i) + eps)      dW = -eta c U Q^T,   c = sqrt(k / r)
//! ```
//!
//! * a mixed dense and projected optimiser follows a host f64 reference over several steps (accumulation average,
//!   global clip, decoupled decay, a different rate each step), whatever the tile size;
//! * the global norm is the dense tensors' norm and the norm of `S`, which is the norm of the dense projected
//!   gradients `S Q^T` for an orthonormal `Q`;
//! * a projected tensor holds no dense moments;
//! * transport carries the first moment through `Q_old^T Q_new` and reports the norm retained; the second moment is
//!   kept; reset zeroes the first;
//! * a checkpoint carries moments, basis and step: a restored run continues bit for bit.

use std::io;
use std::path::PathBuf;

use optim::checkpoint::{CheckpointDir, RunState};
use optim::codec::Rounding;
use optim::projected::{MomentTransport, ProjectedShape, ProjectionScale};
use optim::rule::Rule;
use optim::storage::{BlockStateStorage, MemBacking, OptimizerStateStorage};
use optim::streamed::{state_layout, tensor_layout, HostParams, ParamTiles, StreamedOptimizer, TensorSpec};
use optim::{grad_multiplier, Adam};
use paramstore::precision::{MasterPolicy, ParamPrecision, StateFormat};

const DENSE: usize = 12;
const ROWS: usize = 6;
const WIDTH: usize = 10;
const RANK: usize = 3;
const ADAM: Adam = Adam { beta1: 0.9, beta2: 0.99, eps: 1e-6 };
const WD: f32 = 0.1;

/// `RANK` orthonormal vectors of `R^WIDTH` (`Q^T`, `[RANK, WIDTH]`), by Gram-Schmidt in f64 over fixed vectors.
fn orthonormal(phase: f64) -> Vec<f32> {
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for t in 0..RANK {
        let mut v: Vec<f64> = (0..WIDTH).map(|i| ((i * (t + 2)) as f64 * 0.7 + phase + t as f64).sin()).collect();
        for q in &rows {
            let dot: f64 = v.iter().zip(q).map(|(a, b)| a * b).sum();
            v.iter_mut().zip(q).for_each(|(a, b)| *a -= dot * b);
        }
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        rows.push(v.iter().map(|a| a / norm).collect());
    }
    rows.into_iter().flatten().map(|v| v as f32).collect()
}

fn fill(n: usize, salt: usize) -> Vec<f32> {
    (0..n).map(|i| (((i * 31 + salt * 17) % 23) as f32 - 11.0) / 7.0).collect()
}

/// A host store whose projected tensor's basis is `qt`.
struct Params {
    host: HostParams<MemBacking, MemBacking>,
    qt: Option<Vec<f32>>,
}

impl ParamTiles for Params {
    fn read_value(&mut self, t: usize, start: usize, out: &mut [f32]) -> io::Result<()> {
        self.host.read_value(t, start, out)
    }
    fn write_value(&mut self, t: usize, start: usize, vals: &[f32], rnd: Rounding) -> io::Result<()> {
        self.host.write_value(t, start, vals, rnd)
    }
    fn read_grad(&mut self, t: usize, start: usize, out: &mut [f32]) -> io::Result<()> {
        self.host.read_grad(t, start, out)
    }
    fn apply_projection(&mut self, _: usize, first: usize, w: &mut [f32], u: &[f32], scale: f32) -> io::Result<()> {
        let qt = self.qt.as_ref().expect("a basis");
        for (p, w) in w.iter_mut().enumerate() {
            let (row, col) = ((first + p) / WIDTH, (first + p) % WIDTH);
            *w += scale * (0..RANK).map(|t| u[row * RANK + t] * qt[t * WIDTH + col]).sum::<f32>();
        }
        Ok(())
    }
    fn projection_bytes(&self, _: usize) -> Option<Vec<u8>> {
        self.qt.as_ref().map(|q| q.iter().flat_map(|v| v.to_le_bytes()).collect())
    }
    fn restore_projection(&mut self, _: usize, bytes: &[u8]) -> io::Result<()> {
        self.qt = Some(bytes.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
        Ok(())
    }
}

struct Rig {
    opt: StreamedOptimizer<BlockStateStorage<MemBacking>>,
    p: Params,
}

fn write(p: &mut Params, t: usize, data: &[f32], grad: bool) {
    for (c, chunk) in data.chunks(16).enumerate() {
        match grad {
            true => p.host.grads.write_tile(t, 0, c * 16, chunk, Rounding::NEAREST).unwrap(),
            false => p.host.values.write_tile(t, 0, c * 16, chunk, Rounding::NEAREST).unwrap(),
        }
    }
}

fn read_values(r: &mut Rig, t: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    r.p.read_value(t, 0, &mut out).unwrap();
    out
}

/// Tensor 0 dense `[DENSE]`, tensor 1 a `[ROWS, WIDTH]` weight projected to `RANK`.
fn rig(tile: usize, master: MasterPolicy) -> Rig {
    let precision = ParamPrecision { master, ..ParamPrecision::FP32 };
    let specs = vec![
        TensorSpec { name: "bias".into(), numel: DENSE, precision, row_len: None, projection: None },
        TensorSpec { name: "w".into(), numel: ROWS * WIDTH, precision, row_len: None, projection: Some(ProjectedShape { rows: ROWS, rank: RANK }) },
    ];
    let rule = Rule::AdamW { adam: ADAM, wd: WD };
    let layout = state_layout(&rule, &specs);
    let st = BlockStateStorage::new(layout.clone(), MemBacking::zeroed(layout.total_bytes()), 8192).unwrap();
    let mut opt = StreamedOptimizer::new(rule, specs, st, 5, tile).unwrap();
    let values = tensor_layout(&[DENSE, ROWS * WIDTH], StateFormat::F32);
    let grads = tensor_layout(&[DENSE, ROWS * RANK], StateFormat::F32);
    let host = HostParams {
        values: BlockStateStorage::new(values.clone(), MemBacking::zeroed(values.total_bytes()), 8192).unwrap(),
        grads: BlockStateStorage::new(grads.clone(), MemBacking::zeroed(grads.total_bytes()), 8192).unwrap(),
    };
    let mut p = Params { host, qt: Some(orthonormal(0.3)) };
    write(&mut p, 0, &fill(DENSE, 1), false);
    write(&mut p, 1, &fill(ROWS * WIDTH, 2), false);
    if master == MasterPolicy::F32 {
        opt.init_master(&mut p).unwrap();
    }
    Rig { opt, p }
}

fn gradients(step: usize) -> (Vec<f32>, Vec<f32>) {
    (fill(DENSE, 10 + step), fill(ROWS * RANK, 20 + step).iter().map(|v| v * 2.0).collect())
}

/// The rule in f64 over the same steps.
struct Reference {
    w_dense: Vec<f64>,
    w: Vec<f64>,
    dense_state: (Vec<f64>, Vec<f64>),
    m: Vec<f64>,
    v: Vec<f64>,
    qt: Vec<f64>,
}

impl Reference {
    fn new(qt: &[f32]) -> Reference {
        Reference {
            w_dense: fill(DENSE, 1).iter().map(|&v| v as f64).collect(),
            w: fill(ROWS * WIDTH, 2).iter().map(|&v| v as f64).collect(),
            dense_state: (vec![0.0; DENSE], vec![0.0; DENSE]),
            m: vec![0.0; ROWS * RANK],
            v: vec![0.0; ROWS],
            qt: qt.iter().map(|&v| v as f64).collect(),
        }
    }

    fn step(&mut self, t: u32, lr: f64, clip: f64, extra: f64, (gd, s): &(Vec<f32>, Vec<f32>), scale: f64) {
        let sum_sq: f64 = gd.iter().chain(s).map(|&g| (g as f64).powi(2)).sum();
        let norm = sum_sq.sqrt() * extra;
        let mult = extra * (clip / (norm + 1e-6)).min(1.0);
        let (b1, b2, eps) = (ADAM.beta1 as f64, ADAM.beta2 as f64, ADAM.eps as f64);
        let (bc1, bc2) = (1.0 - b1.powi(t as i32), 1.0 - b2.powi(t as i32));
        for i in 0..DENSE {
            let g = gd[i] as f64 * mult;
            self.dense_state.0[i] = b1 * self.dense_state.0[i] + (1.0 - b1) * g;
            self.dense_state.1[i] = b2 * self.dense_state.1[i] + (1.0 - b2) * g * g;
            self.w_dense[i] -= lr * WD as f64 * self.w_dense[i];
            self.w_dense[i] -= lr * (self.dense_state.0[i] / bc1) / ((self.dense_state.1[i] / bc2).sqrt() + eps);
        }
        let mut u = [0f64; ROWS * RANK];
        for i in 0..ROWS {
            let g: Vec<f64> = (0..RANK).map(|j| s[i * RANK + j] as f64 * mult).collect();
            for j in 0..RANK {
                self.m[i * RANK + j] = b1 * self.m[i * RANK + j] + (1.0 - b1) * g[j];
            }
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g.iter().map(|x| x * x).sum::<f64>() / RANK as f64;
            for j in 0..RANK {
                u[i * RANK + j] = (self.m[i * RANK + j] / bc1) / ((self.v[i] / bc2).sqrt() + eps);
            }
        }
        for p in 0..ROWS * WIDTH {
            let (row, col) = (p / WIDTH, p % WIDTH);
            self.w[p] -= lr * WD as f64 * self.w[p];
            self.w[p] -= lr * scale * (0..RANK).map(|j| u[row * RANK + j] * self.qt[j * WIDTH + col]).sum::<f64>();
        }
    }
}

fn max_rel(got: &[f32], want: &[f64]) -> f64 {
    let peak = want.iter().fold(1e-9f64, |a, v| a.max(v.abs()));
    got.iter().zip(want).fold(0f64, |a, (g, w)| a.max((*g as f64 - w).abs())) / peak
}

const LRS: [f32; 5] = [0.05, 0.04, 0.03, 0.02, 0.01];
/// The accumulation average of two micro-batches, and a clip that bites in the first steps only.
const EXTRA: f32 = 0.5;
const CLIP: f32 = 2.0;

fn drive(r: &mut Rig, from: usize, to: usize) {
    for (step, &lr) in LRS.iter().enumerate().take(to).skip(from) {
        let (gd, s) = gradients(step);
        write(&mut r.p, 0, &gd, true);
        write(&mut r.p, 1, &s, true);
        r.opt.step(&mut r.p, lr, Some(CLIP), EXTRA).unwrap();
    }
}

/// Spec: the optimiser follows the f64 reference of the projected rule over several steps, for tiles that straddle
/// rows and with or without a master copy; the dense tensor beside it is plain AdamW.
#[test]
fn a_mixed_dense_and_projected_optimizer_follows_the_f64_reference() {
    let scale = (WIDTH as f64 / RANK as f64).sqrt();
    for (tile, master) in [(7, MasterPolicy::None), (16, MasterPolicy::F32), (ROWS * WIDTH, MasterPolicy::None)] {
        let mut r = rig(tile, master);
        let mut want = Reference::new(&orthonormal(0.3));
        for (step, &lr) in LRS.iter().enumerate() {
            drive(&mut r, step, step + 1);
            want.step(step as u32 + 1, lr as f64, CLIP as f64, EXTRA as f64, &gradients(step), scale);
        }
        let (got_dense, got_w) = (read_values(&mut r, 0, DENSE), read_values(&mut r, 1, ROWS * WIDTH));
        assert!(max_rel(&got_dense, &want.w_dense) < 2e-5, "tile {tile} {master:?}: dense tensor {}", max_rel(&got_dense, &want.w_dense));
        assert!(max_rel(&got_w, &want.w) < 2e-5, "tile {tile} {master:?}: projected tensor {}", max_rel(&got_w, &want.w));
        let moments = r.opt.projected_moments(1).expect("moments");
        assert!(max_rel(&moments.m, &want.m) < 2e-5 && max_rel(&moments.v, &want.v) < 2e-5, "tile {tile}: moments");
        assert_eq!(r.opt.step_count(), LRS.len() as u32);
    }
}

/// Spec: `c` is a declared setting; a fixed `c` replaces `sqrt(k / r)`.
#[test]
fn the_projection_scale_is_a_declared_setting() {
    let mut r = rig(16, MasterPolicy::None);
    r.opt.set_projection_scale(ProjectionScale::Fixed(2.0));
    let mut want = Reference::new(&orthonormal(0.3));
    drive(&mut r, 0, 1);
    want.step(1, LRS[0] as f64, CLIP as f64, EXTRA as f64, &gradients(0), 2.0);
    assert!(max_rel(&read_values(&mut r, 1, ROWS * WIDTH), &want.w) < 2e-5);
}

/// Spec: the global norm counts `S` for a projected tensor, which equals the norm of the dense projected gradient
/// `S Q^T` for an orthonormal `Q`.
#[test]
fn the_global_norm_with_projected_tensors_is_the_norm_of_the_dense_projected_gradients() {
    let mut r = rig(7, MasterPolicy::None);
    let (gd, s) = gradients(0);
    write(&mut r.p, 0, &gd, true);
    write(&mut r.p, 1, &s, true);
    let qt = r.p.qt.clone().unwrap();
    let dense_projected: f64 = (0..ROWS * WIDTH).map(|p| (0..RANK).map(|t| s[(p / WIDTH) * RANK + t] as f64 * qt[t * WIDTH + p % WIDTH] as f64).sum::<f64>().powi(2)).sum();
    let want = gd.iter().map(|&g| (g as f64).powi(2)).sum::<f64>() + dense_projected;
    let got = r.opt.grad_sum_sq(&mut r.p).unwrap();
    assert!((got - want).abs() < 1e-5 * want, "global sum of squares {got} vs {want}");
    // The multiplier a clip derives from it is the one the reference computes.
    assert_eq!(grad_multiplier(got, Some(1.0), 1.0), grad_multiplier(want, Some(1.0), 1.0));
}

/// Spec: a projected tensor holds neither elementwise moments nor a dense gradient: its state is the master slot
/// (when it has one) plus `rows * rank + rows` floats.
#[test]
fn a_projected_tensor_holds_no_dense_moments() {
    let plain = rig(7, MasterPolicy::None);
    let dense_only = DENSE * 2 * 4;
    assert_eq!(plain.opt.state_physical_bytes(), (dense_only + 4 * (ROWS * RANK + ROWS)) as u64);
    let mastered = rig(7, MasterPolicy::F32);
    assert_eq!(mastered.opt.state_physical_bytes(), (dense_only + 4 * DENSE + 4 * ROWS * WIDTH + 4 * (ROWS * RANK + ROWS)) as u64);
}

fn rotation() -> Vec<f32> {
    // A 90-degree rotation of the first two basis vectors and a sign flip of the third: orthogonal.
    vec![0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0]
}

/// Spec: transport is `M <- M T`; an orthogonal `T` retains the whole norm, a zero `T` none, reset zeroes `M`, and
/// the second moment is kept in every case.
#[test]
fn transport_carries_the_first_moment_and_reports_what_it_retains() {
    let populated = || {
        let mut r = rig(7, MasterPolicy::None);
        drive(&mut r, 0, 3);
        r
    };
    let mut r = populated();
    let (m0, v0) = {
        let mo = r.opt.projected_moments(1).unwrap();
        (mo.m.clone(), mo.v.clone())
    };
    let kept = r.opt.transport_projected(1, &rotation(), MomentTransport::Transport).unwrap();
    assert!((kept - 1.0).abs() < 1e-6, "an orthogonal transport keeps the norm: {kept}");
    let mo = r.opt.projected_moments(1).unwrap();
    let t = rotation();
    for i in 0..ROWS {
        for j in 0..RANK {
            let want: f32 = (0..RANK).map(|a| m0[i * RANK + a] * t[a * RANK + j]).sum();
            assert!((mo.m[i * RANK + j] - want).abs() < 1e-6, "M T at ({i}, {j})");
        }
    }
    assert_eq!(mo.v, v0);

    let mut r = populated();
    let kept = r.opt.transport_projected(1, &[0.0; RANK * RANK], MomentTransport::Transport).unwrap();
    assert_eq!(kept, 0.0);
    assert!(r.opt.projected_moments(1).unwrap().m.iter().all(|&m| m == 0.0));

    // A projection onto one of three directions keeps a fraction strictly between.
    let mut r = populated();
    let mut half = vec![0.0; RANK * RANK];
    half[0] = 1.0;
    let kept = r.opt.transport_projected(1, &half, MomentTransport::Transport).unwrap();
    assert!(kept > 0.0 && kept < 1.0, "{kept}");

    let mut r = populated();
    r.opt.transport_projected(1, &rotation(), MomentTransport::Reset).unwrap();
    let mo = r.opt.projected_moments(1).unwrap();
    assert!(mo.m.iter().all(|&m| m == 0.0));
    assert_eq!(mo.v, v0);
    assert!(r.opt.transport_projected(0, &rotation(), MomentTransport::Transport).is_err(), "a dense tensor has no moments to transport");
    assert!(r.opt.transport_projected(1, &[1.0], MomentTransport::Transport).is_err(), "an overlap of the wrong shape is refused");
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("brain-projected-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Spec: a run committed through the transactional checkpoint and restored into a fresh optimiser continues bit for
/// bit: weights, both moments, the basis and the step.
#[test]
fn a_restored_projected_run_continues_exactly() {
    let dir = scratch("resume");
    let ckpt = CheckpointDir::new(&dir).unwrap();
    let mut a = rig(16, MasterPolicy::F32);
    drive(&mut a, 0, 2);
    let run = RunState { step: a.opt.step_count(), seed: a.opt.seed(), rng_counter: 0, schedule: vec![] };
    ckpt.commit(&mut a.opt, &mut a.p, &run).unwrap();
    drive(&mut a, 2, 5);

    let mut b = rig(16, MasterPolicy::F32);
    b.p.qt = None;
    let restored = ckpt.restore(&mut b.opt, &mut b.p).unwrap().expect("a checkpoint");
    assert_eq!(restored.step, 2);
    assert_eq!(b.p.qt, Some(orthonormal(0.3)), "the basis comes back with the checkpoint");
    drive(&mut b, 2, 5);
    for t in [0, 1] {
        let n = [DENSE, ROWS * WIDTH][t];
        assert_eq!(read_values(&mut a, t, n), read_values(&mut b, t, n), "tensor {t}");
    }
    assert_eq!(a.opt.projected_moments(1), b.opt.projected_moments(1));
    assert_eq!(a.opt.step_count(), b.opt.step_count());

    // A checkpoint of another shape is not this run's.
    let mut other = rig(16, MasterPolicy::F32);
    other.opt = {
        let precision = ParamPrecision { master: MasterPolicy::F32, ..ParamPrecision::FP32 };
        let specs = vec![
            TensorSpec { name: "bias".into(), numel: DENSE, precision, row_len: None, projection: None },
            TensorSpec { name: "w".into(), numel: ROWS * WIDTH, precision, row_len: None, projection: Some(ProjectedShape { rows: ROWS, rank: RANK - 1 }) },
        ];
        let rule = Rule::AdamW { adam: ADAM, wd: WD };
        let layout = state_layout(&rule, &specs);
        StreamedOptimizer::new(rule, specs, BlockStateStorage::new(layout.clone(), MemBacking::zeroed(layout.total_bytes()), 8192).unwrap(), 5, 16).unwrap()
    };
    assert!(ckpt.restore(&mut other.opt, &mut other.p).is_err(), "a checkpoint of a different projection is refused");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Spec: a projected tensor needs AdamW and a projection that fits its shape.
#[test]
fn a_projected_tensor_under_another_rule_or_a_misfit_is_refused() {
    let build = |rule: Rule, shape: ProjectedShape| {
        let specs = vec![TensorSpec { name: "w".into(), numel: ROWS * WIDTH, precision: ParamPrecision::FP32, row_len: None, projection: Some(shape) }];
        let layout = state_layout(&rule, &specs);
        StreamedOptimizer::new(rule, specs, BlockStateStorage::new(layout.clone(), MemBacking::zeroed(layout.total_bytes()), 8192).unwrap(), 1, 16).map(|_| ())
    };
    let ok = ProjectedShape { rows: ROWS, rank: RANK };
    assert!(build(Rule::AdamW { adam: ADAM, wd: 0.0 }, ok).is_ok());
    assert!(build(Rule::adafactor(0.0), ok).unwrap_err().to_string().contains("AdamW"));
    assert!(build(Rule::AdamW { adam: ADAM, wd: 0.0 }, ProjectedShape { rows: ROWS, rank: WIDTH + 1 }).is_err());
    assert!(build(Rule::AdamW { adam: ADAM, wd: 0.0 }, ProjectedShape { rows: 7, rank: RANK }).is_err());
}
