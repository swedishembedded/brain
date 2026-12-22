// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining language models with
// fewer tokens through matrix-aware optimizers for its clients. If your team
// needs expertise in verifying optimizer implementations then you can procure
// our services by sending an email to info@swedishembedded.com.

//! Goldens of the shape-aware rules (`model::matopt`): every rule's first, second and tenth update, a clipped
//! gradient, and a save/resume, against an independent f64 implementation written here from the same published
//! algorithm. Nothing in this file calls the code under test to produce an expected value: the reference has its own
//! Newton-Schulz loop, its own Jacobi eigensolver and its own power iteration.

use data::rng::Lcg;
use model::hostmath::matrix::NEWTON_SCHULZ_QUINTIC;
use model::matopt::kron::{Shampoo, Soap};
use model::matopt::muon::{Hyperball, MonarchMuon, Muon, MuonGs, SaMuon, VarianceAdaptiveMuon, VarianceVariant};
use model::matopt::{MatrixRule, MatrixShape, MatrixState, MuonScale};
use optim::rule::StepScalars;

// ---- the independent f64 reference ----

type M = Vec<f64>;

fn mm(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> M {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
        }
    }
    out
}

fn tr(a: &[f64], r: usize, c: usize) -> M {
    let mut out = vec![0.0; r * c];
    for i in 0..r {
        for j in 0..c {
            out[j * r + i] = a[i * c + j];
        }
    }
    out
}

fn fro(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Five-term quintic Newton-Schulz on a Frobenius-normalized copy, through the transpose when tall.
fn ns(x: &[f64], r: usize, c: usize, steps: u32, eps: f64) -> M {
    if r > c {
        return tr(&ns(&tr(x, r, c), c, r, steps, eps), c, r);
    }
    let [a, b, cc] = NEWTON_SCHULZ_QUINTIC;
    let n = fro(x) + eps;
    let mut y: M = x.iter().map(|v| v / n).collect();
    for _ in 0..steps {
        let g = mm(&y, &tr(&y, r, c), r, c, r);
        let g2 = mm(&g, &g, r, r, r);
        let p: M = g.iter().zip(&g2).map(|(g, g2)| b * g + cc * g2).collect();
        let py = mm(&p, &y, r, r, c);
        y = y.iter().zip(&py).map(|(y, py)| a * y + py).collect();
    }
    y
}

/// Cyclic Jacobi: eigenvalues ascending and eigenvectors as columns of an `n x n` matrix.
fn jacobi(a: &[f64], n: usize) -> (Vec<f64>, M) {
    let mut a = a.to_vec();
    let mut v = vec![0.0; n * n];
    (0..n).for_each(|i| v[i * n + i] = 1.0);
    for _ in 0..100 {
        let off: f64 = (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| a[i * n + j].powi(2)).sum();
        if off < 1e-30 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p * n + q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * a[p * n + q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let (cs, sn) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = cs * akp - sn * akq;
                    a[k * n + q] = sn * akp + cs * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = cs * apk - sn * aqk;
                    a[q * n + k] = sn * apk + cs * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = cs * vkp - sn * vkq;
                    v[k * n + q] = sn * vkp + cs * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]));
    let values = order.iter().map(|&i| a[i * n + i]).collect();
    let mut vectors = vec![0.0; n * n];
    for (col, &i) in order.iter().enumerate() {
        for k in 0..n {
            vectors[k * n + col] = v[k * n + i];
        }
    }
    (values, vectors)
}

/// The exact top-`k` singular triples `(sigma, u, v)` of `a`.
fn top_singular(a: &[f64], r: usize, c: usize, k: usize) -> Vec<(f64, M, M)> {
    let (values, vectors) = jacobi(&mm(&tr(a, r, c), a, c, r, c), c);
    (0..k)
        .map(|i| {
            let col = c - 1 - i;
            let v: M = (0..c).map(|j| vectors[j * c + col]).collect();
            let s = values[col].max(0.0).sqrt();
            let u: M = mm(a, &v, r, c, 1).iter().map(|x| x / s).collect();
            (s, u, v)
        })
        .collect()
}

fn root(a: &[f64], n: usize, p: f64) -> M {
    let (values, vectors) = jacobi(a, n);
    let mut out = vec![0.0; n * n];
    for (k, l) in values.iter().enumerate() {
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] += l.powf(-1.0 / p) * vectors[i * n + k] * vectors[j * n + k];
            }
        }
    }
    out
}

/// One rule's reference: its own state, one update of `w` from the already-scaled gradient `g`.
trait Reference {
    fn step(&mut self, w: &mut [f64], g: &[f64], t: u32, lr: f64);
}

fn shape_ratio(r: usize, c: usize) -> f64 {
    (r as f64 / c as f64).max(1.0).sqrt()
}

struct RefMuon {
    r: usize,
    c: usize,
    mu: f64,
    wd: f64,
    gs: bool,
    m: M,
}

impl RefMuon {
    fn direction(&mut self, g: &[f64]) -> M {
        let mu = self.mu;
        self.m = self.m.iter().zip(g).map(|(m, g)| mu * m + g).collect();
        let d: M = g.iter().zip(&self.m).map(|(g, m)| g + mu * m).collect();
        ns(&d, self.r, self.c, 5, 1e-7)
    }
}

impl Reference for RefMuon {
    fn step(&mut self, w: &mut [f64], g: &[f64], _t: u32, lr: f64) {
        let o = self.direction(g);
        let k = shape_ratio(self.r, self.c);
        let mut p: M = o.iter().map(|o| k * o).collect();
        if self.gs {
            let ww: f64 = w.iter().map(|x| x * x).sum();
            let wp: f64 = w.iter().zip(&p).map(|(a, b)| a * b).sum();
            p = p.iter().zip(w.iter()).map(|(p, w)| p - wp / ww * w).collect();
        }
        for (w, p) in w.iter_mut().zip(&p) {
            *w -= lr * (p + self.wd * *w);
        }
    }
}

struct RefHyperball {
    muon: RefMuon,
    radius: Option<f64>,
    eps: f64,
}

impl Reference for RefHyperball {
    fn step(&mut self, w: &mut [f64], g: &[f64], _t: u32, lr: f64) {
        let r = *self.radius.get_or_insert(fro(w));
        let o = self.muon.direction(g);
        let on = fro(&o) + self.eps;
        let z: M = w.iter().zip(&o).map(|(w, o)| w - lr * r * o / on).collect();
        let zn = fro(&z) + self.eps;
        w.iter_mut().zip(&z).for_each(|(w, z)| *w = r * z / zn);
    }
}

struct RefSaMuon {
    r: usize,
    c: usize,
    mu: f64,
    gamma: f64,
    horizon: f64,
    k: Option<usize>,
    m: M,
}

impl Reference for RefSaMuon {
    fn step(&mut self, w: &mut [f64], g: &[f64], t: u32, lr: f64) {
        let mu = self.mu;
        self.m = self.m.iter().zip(g).map(|(m, g)| mu * m + (1.0 - mu) * g).collect();
        let wt = 0.5 * (1.0 - (std::f64::consts::PI * (t as f64 / self.horizon).min(1.0)).cos());
        let gt = 1.0 + (self.gamma - 1.0) * wt;
        let mut o: M = ns(&self.m, self.r, self.c, 5, 1e-7).iter().map(|x| gt * x).collect();
        let k = self.k.unwrap_or(1);
        for (i, (_, u, v)) in top_singular(&self.m, self.r, self.c, k).iter().enumerate() {
            let si = if self.k.is_some() { 1.0 + (self.gamma - 1.0) * ((i + 1) as f64).ln() / (k as f64).ln() } else { 1.0 };
            let coef = gt - (1.0 + (si - 1.0) * wt);
            for a in 0..self.r {
                for b in 0..self.c {
                    o[a * self.c + b] -= coef * u[a] * v[b];
                }
            }
        }
        let kappa = (self.r as f64 / self.c as f64).sqrt();
        w.iter_mut().zip(&o).for_each(|(w, o)| *w -= lr * kappa * o);
    }
}

struct RefVariance {
    r: usize,
    c: usize,
    beta: f64,
    eps: f64,
    nsr: Option<f64>,
    m: M,
    v: M,
}

impl Reference for RefVariance {
    fn step(&mut self, w: &mut [f64], g: &[f64], t: u32, lr: f64) {
        let b = self.beta;
        for i in 0..g.len() {
            self.v[i] = b * self.v[i] + b * (1.0 - b) * (self.m[i] - g[i]).powi(2);
            self.m[i] = b * self.m[i] + (1.0 - b) * g[i];
        }
        let bc = 1.0 - b.powi(t as i32);
        let n: M = (0..g.len())
            .map(|i| {
                let l = g[i] + b / (1.0 - b) * self.m[i] / bc;
                let vh = self.v[i] / bc;
                let d = match self.nsr {
                    Some(gamma) => (l * l + gamma * vh).sqrt(),
                    None => vh.sqrt(),
                };
                l / (d + self.eps)
            })
            .collect();
        let k = 0.2 * (self.r.max(self.c) as f64).sqrt();
        let o = ns(&n, self.r, self.c, 5, 1e-7);
        w.iter_mut().zip(&o).for_each(|(w, o)| *w -= lr * k * o);
    }
}

struct RefMonarch {
    blocks: usize,
    r: usize,
    c: usize,
    beta: f64,
    m: M,
}

impl Reference for RefMonarch {
    fn step(&mut self, w: &mut [f64], g: &[f64], _t: u32, lr: f64) {
        let br = self.r / self.blocks;
        let n = br * self.c;
        for j in 0..self.blocks {
            for i in j * n..(j + 1) * n {
                self.m[i] = self.beta * self.m[i] + (1.0 - self.beta) * g[i];
            }
            let o = ns(&self.m[j * n..(j + 1) * n], br, self.c, 5, 1e-7);
            let k = shape_ratio(br, self.c);
            for (i, o) in o.iter().enumerate() {
                w[j * n + i] -= lr * k * o;
            }
        }
    }
}

struct RefShampoo {
    n: usize,
    l: M,
    rr: M,
}

impl Reference for RefShampoo {
    fn step(&mut self, w: &mut [f64], g: &[f64], _t: u32, lr: f64) {
        let n = self.n;
        let ggt = mm(g, &tr(g, n, n), n, n, n);
        let gtg = mm(&tr(g, n, n), g, n, n, n);
        self.l.iter_mut().zip(&ggt).for_each(|(a, b)| *a += b);
        self.rr.iter_mut().zip(&gtg).for_each(|(a, b)| *a += b);
        let p = mm(&mm(&root(&self.l, n, 4.0), g, n, n, n), &root(&self.rr, n, 4.0), n, n, n);
        w.iter_mut().zip(&p).for_each(|(w, p)| *w -= lr * p);
    }
}

struct RefSoap {
    n: usize,
    b1: f64,
    b2: f64,
    bs: f64,
    eps: f64,
    freq: u32,
    m: M,
    v: M,
    l: M,
    rr: M,
    ql: M,
    qr: M,
}

impl Reference for RefSoap {
    fn step(&mut self, w: &mut [f64], g: &[f64], t: u32, lr: f64) {
        let n = self.n;
        let ggt = mm(g, &tr(g, n, n), n, n, n);
        let gtg = mm(&tr(g, n, n), g, n, n, n);
        let bs = self.bs;
        self.l = self.l.iter().zip(&ggt).map(|(a, b)| bs * a + (1.0 - bs) * b).collect();
        self.rr = self.rr.iter().zip(&gtg).map(|(a, b)| bs * a + (1.0 - bs) * b).collect();
        if (t - 1).is_multiple_of(self.freq) {
            self.ql = jacobi(&self.l, n).1;
            self.qr = jacobi(&self.rr, n).1;
        }
        if t == 1 {
            return;
        }
        let k = (t - 1) as i32;
        self.m = self.m.iter().zip(g).map(|(m, g)| self.b1 * m + (1.0 - self.b1) * g).collect();
        let rot = |x: &[f64]| mm(&mm(&tr(&self.ql, n, n), x, n, n, n), &self.qr, n, n, n);
        let gr = rot(g);
        self.v = self.v.iter().zip(&gr).map(|(v, x)| self.b2 * v + (1.0 - self.b2) * x * x).collect();
        let (bc1, bc2) = (1.0 - self.b1.powi(k), 1.0 - self.b2.powi(k));
        let nr: M = rot(&self.m).iter().zip(&self.v).map(|(m, v)| (m / bc1) / ((v / bc2).sqrt() + self.eps)).collect();
        let d = mm(&mm(&self.ql, &nr, n, n, n), &tr(&self.qr, n, n), n, n, n);
        w.iter_mut().zip(&d).for_each(|(w, d)| *w -= lr * d);
    }
}

// ---- the cases ----

struct Case {
    name: &'static str,
    rule: MatrixRule,
    shape: MatrixShape,
    reference: fn(MatrixShape) -> Box<dyn Reference>,
    /// Largest error of the f32 rule against the f64 reference, relative to how far the reference moved the weights.
    /// Measured on 2026-12-22 at no more than 6.1e-6 for any rule at steps 1, 2 and 10 (hyperball's first step is the
    /// largest); 1e-4 leaves room for f32 rounding of the products on another host, and nothing wider is accepted.
    tolerance: f64,
}

fn muon_rule() -> Muon {
    Muon::reference(0.01)
}

fn cases() -> Vec<Case> {
    let tall = MatrixShape { rows: 6, cols: 4 };
    let square = MatrixShape { rows: 5, cols: 5 };
    vec![
        Case { name: "muon", rule: MatrixRule::Muon(muon_rule()), shape: tall, reference: |s| Box::new(RefMuon { r: s.rows, c: s.cols, mu: 0.95, wd: 0.01, gs: false, m: vec![0.0; s.numel()] }), tolerance: 1e-4 },
        Case {
            name: "muon_gs",
            rule: MatrixRule::MuonGs(MuonGs { momentum: 0.95, nesterov: true, ns_steps: 5, ns_coeffs: NEWTON_SCHULZ_QUINTIC, ns_eps: 1e-7, scale: MuonScale::ShapeRatio, weight_decay: 0.0 }),
            shape: tall,
            reference: |s| Box::new(RefMuon { r: s.rows, c: s.cols, mu: 0.95, wd: 0.0, gs: true, m: vec![0.0; s.numel()] }),
            tolerance: 1e-4,
        },
        Case {
            name: "hyperball",
            rule: MatrixRule::Hyperball(Hyperball { momentum: 0.95, nesterov: true, ns_steps: 5, ns_coeffs: NEWTON_SCHULZ_QUINTIC, ns_eps: 1e-7, radius: None, eps: 1e-15 }),
            shape: tall,
            reference: |s| Box::new(RefHyperball { muon: RefMuon { r: s.rows, c: s.cols, mu: 0.95, wd: 0.0, gs: false, m: vec![0.0; s.numel()] }, radius: None, eps: 1e-15 }),
            tolerance: 1e-4,
        },
        Case {
            name: "samuon_lite",
            rule: MatrixRule::SaMuon(SaMuon { momentum: 0.9, gamma: 5.0, warmup_steps: 4, lite: true, rank: 0, oversample: 0, power_iters: 60, ns_steps: 5, ns_coeffs: NEWTON_SCHULZ_QUINTIC, ns_eps: 1e-7, weight_decay: 0.0, seed: 3 }),
            shape: tall,
            reference: |s| Box::new(RefSaMuon { r: s.rows, c: s.cols, mu: 0.9, gamma: 5.0, horizon: 4.0, k: None, m: vec![0.0; s.numel()] }),
            tolerance: 1e-4,
        },
        Case {
            // rank + oversample spans the short side, so the randomized SVD is exact and comparable to Jacobi's.
            name: "samuon",
            rule: MatrixRule::SaMuon(SaMuon { momentum: 0.9, gamma: 7.0, warmup_steps: 4, lite: false, rank: 3, oversample: 1, power_iters: 2, ns_steps: 5, ns_coeffs: NEWTON_SCHULZ_QUINTIC, ns_eps: 1e-7, weight_decay: 0.0, seed: 4 }),
            shape: tall,
            reference: |s| Box::new(RefSaMuon { r: s.rows, c: s.cols, mu: 0.9, gamma: 7.0, horizon: 4.0, k: Some(3), m: vec![0.0; s.numel()] }),
            tolerance: 1e-4,
        },
        Case {
            name: "muon_nsr",
            rule: MatrixRule::VarianceAdaptiveMuon(VarianceAdaptiveMuon { variant: VarianceVariant::NoiseToSignal { gamma: 1000.0 }, beta: 0.95, eps: 1e-8, scale: MuonScale::MatchRms { rms: 0.2 }, ns_steps: 5, ns_coeffs: NEWTON_SCHULZ_QUINTIC, ns_eps: 1e-7, weight_decay: 0.0 }),
            shape: tall,
            reference: |s| Box::new(RefVariance { r: s.rows, c: s.cols, beta: 0.95, eps: 1e-8, nsr: Some(1000.0), m: vec![0.0; s.numel()], v: vec![0.0; s.numel()] }),
            tolerance: 1e-4,
        },
        Case {
            name: "muon_vs",
            rule: MatrixRule::VarianceAdaptiveMuon(VarianceAdaptiveMuon { variant: VarianceVariant::VarianceScaled, beta: 0.95, eps: 1e-8, scale: MuonScale::MatchRms { rms: 0.2 }, ns_steps: 5, ns_coeffs: NEWTON_SCHULZ_QUINTIC, ns_eps: 1e-7, weight_decay: 0.0 }),
            shape: tall,
            reference: |s| Box::new(RefVariance { r: s.rows, c: s.cols, beta: 0.95, eps: 1e-8, nsr: None, m: vec![0.0; s.numel()], v: vec![0.0; s.numel()] }),
            tolerance: 1e-4,
        },
        Case {
            name: "monarch_muon",
            rule: MatrixRule::MonarchMuon(MonarchMuon { blocks: 2, momentum: 0.9, scale: MuonScale::ShapeRatio, ns_steps: 5, ns_coeffs: NEWTON_SCHULZ_QUINTIC, ns_eps: 1e-7, weight_decay: 0.0 }),
            shape: MatrixShape { rows: 8, cols: 3 },
            reference: |s| Box::new(RefMonarch { blocks: 2, r: s.rows, c: s.cols, beta: 0.9, m: vec![0.0; s.numel()] }),
            tolerance: 1e-4,
        },
        Case {
            name: "shampoo",
            rule: MatrixRule::Shampoo(Shampoo { epsilon: 1e-2, weight_decay: 0.0 }),
            shape: square,
            reference: |s| {
                let n = s.rows;
                let eye: M = (0..n * n).map(|i| if i % (n + 1) == 0 { 1e-2 } else { 0.0 }).collect();
                Box::new(RefShampoo { n, l: eye.clone(), rr: eye })
            },
            tolerance: 1e-4,
        },
        Case {
            name: "soap",
            rule: MatrixRule::Soap(Soap { beta1: 0.9, beta2: 0.95, eps: 1e-8, shampoo_beta: 0.95, precondition_frequency: 3, weight_decay: 0.0 }),
            shape: square,
            reference: |s| {
                let n = s.rows;
                Box::new(RefSoap { n, b1: 0.9, b2: 0.95, bs: 0.95, eps: 1e-8, freq: 3, m: vec![0.0; n * n], v: vec![0.0; n * n], l: vec![0.0; n * n], rr: vec![0.0; n * n], ql: vec![0.0; n * n], qr: vec![0.0; n * n] })
            },
            tolerance: 1e-4,
        },
    ]
}

const LR: f32 = 0.02;

fn initial(shape: MatrixShape) -> Vec<f32> {
    Lcg::new(17).vec(shape.numel())
}

fn gradient(shape: MatrixShape, t: u32) -> Vec<f32> {
    Lcg::new(1000 + u64::from(t)).vec(shape.numel())
}

/// The f32 rule's weights after each of `steps` updates, every gradient multiplied by `grad_scale`.
fn run_rule(rule: &MatrixRule, shape: MatrixShape, steps: u32, grad_scale: f32) -> Vec<Vec<f32>> {
    let mut w = initial(shape);
    let mut state = rule.new_state(shape, &w);
    (1..=steps)
        .map(|t| {
            let s = StepScalars { t, lr: LR, grad_scale, bias_corrections: (1.0, 1.0) };
            rule.update(shape, &mut w, &gradient(shape, t), &mut state, s).unwrap();
            w.clone()
        })
        .collect()
}

/// The reference's weights after each of `steps` updates, every gradient multiplied by `grad_scale` in f64.
fn run_reference(case: &Case, steps: u32, grad_scale: f64) -> Vec<M> {
    let mut reference = (case.reference)(case.shape);
    let mut w: M = initial(case.shape).iter().map(|&x| f64::from(x)).collect();
    (1..=steps)
        .map(|t| {
            let g: M = gradient(case.shape, t).iter().map(|&x| f64::from(x) * grad_scale).collect();
            reference.step(&mut w, &g, t, f64::from(LR));
            w.clone()
        })
        .collect()
}

/// The largest error of `got` against `want`, relative to how far `want` moved from the initial weights.
fn relative_error(shape: MatrixShape, got: &[f32], want: &[f64]) -> f64 {
    let w0 = initial(shape);
    let moved = want.iter().zip(&w0).map(|(w, &w0)| (w - f64::from(w0)).abs()).fold(0.0, f64::max);
    let err = got.iter().zip(want).map(|(&g, w)| (f64::from(g) - w).abs()).fold(0.0, f64::max);
    // A step that moves nothing (SOAP's first) must leave the weights exactly where they were.
    if moved == 0.0 {
        return if err == 0.0 { 0.0 } else { f64::INFINITY };
    }
    err / moved
}

/// Spec: every rule's first, second and tenth update equal the independent f64 reference within its measured band.
#[brain_testutil::test]
fn every_matrix_rule_matches_its_independent_reference() {
    for case in cases() {
        case.rule.validate(case.shape).unwrap();
        let got = run_rule(&case.rule, case.shape, 10, 1.0);
        let want = run_reference(&case, 10, 1.0);
        for step in [1usize, 2, 10] {
            let e = relative_error(case.shape, &got[step - 1], &want[step - 1]);
            assert!(e < case.tolerance, "{} step {step}: relative error {e:e} past {:e}", case.name, case.tolerance);
        }
    }
}

/// Spec: a clipped step multiplies the raw gradient before the rule sees it, as the reference does with the
/// scaled gradient.
#[brain_testutil::test]
fn a_clip_multiplier_reaches_every_rule_before_its_arithmetic() {
    for case in cases() {
        let raw: f64 = gradient(case.shape, 1).iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        let clip = optim::grad_multiplier(raw * raw, Some(0.5), 1.0);
        assert!(clip < 1.0, "the clip must bind for the golden to mean anything");
        let got = run_rule(&case.rule, case.shape, 3, clip);
        let want = run_reference(&case, 3, f64::from(clip));
        let e = relative_error(case.shape, &got[2], &want[2]);
        assert!(e < case.tolerance, "{} clipped: relative error {e:e} past {:e}", case.name, case.tolerance);
    }
}

/// Spec: saving the state after four updates and resuming it into a fresh state gives the uninterrupted run's
/// weights after ten, bit for bit.
#[brain_testutil::test]
fn a_saved_state_resumes_bit_identically() {
    for case in cases() {
        let straight = run_rule(&case.rule, case.shape, 10, 1.0);
        let mut w = initial(case.shape);
        let mut state = case.rule.new_state(case.shape, &w);
        for t in 1..=10u32 {
            if t == 5 {
                let bytes = state.to_bytes();
                state = MatrixState::from_bytes(&bytes, &case.rule.state_lengths(case.shape)).unwrap();
            }
            let s = StepScalars { t, lr: LR, grad_scale: 1.0, bias_corrections: (1.0, 1.0) };
            case.rule.update(case.shape, &mut w, &gradient(case.shape, t), &mut state, s).unwrap();
        }
        assert_eq!(w, straight[9], "{}", case.name);
    }
}

/// Spec: a rule's configuration round-trips through the served JSON, tagged by its name.
#[brain_testutil::test]
fn rules_round_trip_through_their_json() {
    for case in cases() {
        let json = serde_json::to_value(case.rule).unwrap();
        assert_eq!(json["rule"].as_str().map(|r| case.rule.name().starts_with(r) || r == "variance_adaptive_muon"), Some(true), "{json}");
        let back: MatrixRule = serde_json::from_value(json).unwrap();
        assert_eq!(back, case.rule);
    }
    let muon: MatrixRule = serde_json::from_value(serde_json::json!({"rule": "muon"})).unwrap();
    assert_eq!(muon, MatrixRule::Muon(Muon::reference(0.0)), "muon's published constants are its defaults");
    assert!(serde_json::from_value::<MatrixRule>(serde_json::json!({"rule": "muon", "momentun": 0.9})).is_err(), "a misspelt constant is refused");
    assert!(serde_json::from_value::<MatrixRule>(serde_json::json!({"rule": "soap", "beta1": 0.9})).is_err(), "a rule without its required constants is refused");
}
