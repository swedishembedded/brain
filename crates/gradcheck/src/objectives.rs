// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining objectives whose total gradient is proven against
// finite differences for its clients. If your team needs expertise in verifying composite training objectives then
// you can procure our services by sending an email to info@swedishembedded.com.

//! `check_objectives_*` - the composable auxiliary objectives of [`model::objectives`], gradient-checked on the WHOLE
//! objective a step trains (the next-token cross-entropy plus every active term, weighted), not term by term.
//!
//! [`check_objectives_oracle`] runs the terms on a tiny two-layer causal model written here in f64 (an embedding,
//! two residual MLP layers that mix each position with the one before it, a gained RMS norm and an untied head),
//! with a fixed teacher: the analytic gradient (the model's own backward with the terms' gradients added where a
//! trainer adds them: the final hidden states, the residual stream, the head; and the auxiliary heads' own) against
//! f64 central differences of the total, for every parameter and every auxiliary head, along random directions.
//! [`check_objectives_qwen3`] is the same objective on a tiny qwen3 through its seams, on whichever backend
//! `BRAIN_DEVICE` selects, with f32 directional differences ([`crate::directional_check`]).

use data::rng::Lcg;
use model::hostmath::objective as math;
use model::objectives::{ModelShape, ObjectiveSpec, ObjectiveTerms, TeacherOutputs, TermInputs};
use model::IGNORE;

use crate::{directional_check, CheckModel, Report};

const V: usize = 11;
const D: usize = 6;
const FF: usize = 5;
const T: usize = 6;
const ROWS: usize = 2;
const N: usize = ROWS * T;
const LAYERS: usize = 2;
/// The teacher's width, unlike the student's, so an alignment head is a real projection.
const D_TEACHER: usize = 4;
const RMS_EPS: f64 = 1e-6;

/// The oracle model's parameters, by name, row-major.
#[derive(Clone)]
struct Oracle {
    params: Vec<(String, Vec<f64>)>,
}

/// What the oracle's forward keeps for its backward.
struct Tape {
    /// The residual stream entering each layer, and leaving the last (`[N, D]` each).
    res: Vec<Vec<f64>>,
    /// Per layer: the mixed input and the activation `tanh(A m)`.
    mixed: Vec<Vec<f64>>,
    act: Vec<Vec<f64>>,
    /// The normalized final stream before the gain, its inverse RMS per row, and the final hidden states.
    unit: Vec<f64>,
    inv: Vec<f64>,
    hidden: Vec<f64>,
}

impl Oracle {
    fn new(rng: &mut Lcg) -> Oracle {
        let mut params = vec![("embed".to_string(), (0..V * D).map(|_| f64::from(rng.signed())).collect::<Vec<_>>())];
        for l in 0..LAYERS {
            params.push((format!("a{l}"), (0..FF * D).map(|_| f64::from(rng.signed()) * 0.6).collect()));
            params.push((format!("b{l}"), (0..D * FF).map(|_| f64::from(rng.signed()) * 0.6).collect()));
        }
        params.push(("gain".into(), (0..D).map(|_| 1.0 + 0.2 * f64::from(rng.signed())).collect()));
        params.push(("head".into(), (0..V * D).map(|_| f64::from(rng.signed()) * 0.7).collect()));
        Oracle { params }
    }

    fn p(&self, name: &str) -> &[f64] {
        &self.params.iter().find(|(n, _)| n == name).expect("a parameter of the oracle").1
    }

    fn forward(&self, tokens: &[u32]) -> Tape {
        let embed = self.p("embed");
        let mut r: Vec<f64> = tokens.iter().flat_map(|&tok| embed[tok as usize * D..(tok as usize + 1) * D].to_vec()).collect();
        let (mut res, mut mixed, mut act) = (vec![r.clone()], Vec::new(), Vec::new());
        for l in 0..LAYERS {
            let (a, b) = (self.p(&format!("a{l}")), self.p(&format!("b{l}")));
            let m: Vec<f64> = (0..N * D).map(|j| r[j] + if !(j / D).is_multiple_of(T) { 0.5 * r[j - D] } else { 0.0 }).collect();
            let u: Vec<f64> = (0..N).flat_map(|i| math::matvec(a, &m[i * D..(i + 1) * D], FF).into_iter().map(f64::tanh)).collect();
            for i in 0..N {
                let delta = math::matvec(b, &u[i * FF..(i + 1) * FF], D);
                (0..D).for_each(|c| r[i * D + c] += delta[c]);
            }
            mixed.push(m);
            act.push(u);
            res.push(r.clone());
        }
        let gain = self.p("gain");
        let (mut unit, mut inv, mut hidden) = (Vec::with_capacity(N * D), Vec::with_capacity(N), Vec::with_capacity(N * D));
        for i in 0..N {
            let (y, s) = math::rms_normalize(&r[i * D..(i + 1) * D], RMS_EPS);
            hidden.extend(y.iter().zip(gain).map(|(a, g)| a * g));
            unit.extend(y);
            inv.push(s);
        }
        Tape { res, mixed, act, unit, inv, hidden }
    }

    /// The mean next-token cross-entropy over the supervised positions and its gradient with respect to the final
    /// hidden states and the head.
    fn cross_entropy(&self, hidden: &[f64], targets: &[u32]) -> (f64, Vec<f64>, Vec<f64>) {
        let head = self.p("head");
        let supervised: Vec<usize> = (0..N).filter(|&i| targets[i] != IGNORE).collect();
        let scale = 1.0 / supervised.len() as f64;
        let (mut loss, mut dh, mut dw) = (0.0, vec![0.0; N * D], vec![0.0; V * D]);
        for &i in &supervised {
            let h = &hidden[i * D..(i + 1) * D];
            let (l, g) = math::label_ce(&math::matvec(head, h, V), targets[i] as usize);
            loss += l * scale;
            let g: Vec<f64> = g.iter().map(|x| x * scale).collect();
            let back = math::matvec_t(head, &g, D);
            (0..D).for_each(|c| dh[i * D + c] += back[c]);
            math::outer_add(&mut dw, &g, h);
        }
        (loss, dh, dw)
    }

    /// The gradient of every parameter given the gradients of the final hidden states, of the head and of the
    /// residual stream entering each layer (`d_res[l]`, `l` 1 to `LAYERS`).
    fn backward(&self, tokens: &[u32], tape: &Tape, d_hidden: &[f64], d_head: Vec<f64>, d_res: &[(usize, Vec<f64>)]) -> Vec<(String, Vec<f64>)> {
        let gain = self.p("gain");
        let mut grads: Vec<(String, Vec<f64>)> = self.params.iter().map(|(n, v)| (n.clone(), vec![0.0; v.len()])).collect();
        let set = |grads: &mut Vec<(String, Vec<f64>)>, name: &str, v: Vec<f64>| grads.iter_mut().find(|(n, _)| n == name).expect("a parameter").1 = v;
        set(&mut grads, "head", d_head);
        let mut dgain = vec![0.0; D];
        let mut dr = vec![0.0; N * D];
        for i in 0..N {
            let dy: Vec<f64> = (0..D).map(|c| d_hidden[i * D + c] * gain[c]).collect();
            (0..D).for_each(|c| dgain[c] += d_hidden[i * D + c] * tape.unit[i * D + c]);
            let back = math::rms_normalize_backward(&tape.unit[i * D..(i + 1) * D], tape.inv[i], &dy);
            (0..D).for_each(|c| dr[i * D + c] = back[c]);
        }
        set(&mut grads, "gain", dgain);
        for l in (0..LAYERS).rev() {
            if let Some((_, g)) = d_res.iter().find(|(layer, _)| *layer == l + 1) {
                dr.iter_mut().zip(g).for_each(|(a, b)| *a += b);
            }
            let (a, b) = (self.p(&format!("a{l}")), self.p(&format!("b{l}")));
            let (m, u) = (&tape.mixed[l], &tape.act[l]);
            let (mut da, mut db, mut dm) = (vec![0.0; FF * D], vec![0.0; D * FF], vec![0.0; N * D]);
            for i in 0..N {
                let g = &dr[i * D..(i + 1) * D];
                math::outer_add(&mut db, g, &u[i * FF..(i + 1) * FF]);
                let du = math::matvec_t(b, g, FF);
                let dpre: Vec<f64> = du.iter().zip(&u[i * FF..(i + 1) * FF]).map(|(d, y)| d * (1.0 - y * y)).collect();
                math::outer_add(&mut da, &dpre, &m[i * D..(i + 1) * D]);
                let back = math::matvec_t(a, &dpre, D);
                (0..D).for_each(|c| dm[i * D + c] = back[c]);
            }
            // r' = r + B tanh(A m), m_i = r_i + 0.5 r_{i-1} within a row.
            let mut next = dr.clone();
            for j in 0..N * D {
                next[j] += dm[j];
                if !(j / D).is_multiple_of(T) {
                    next[j - D] += 0.5 * dm[j];
                }
            }
            dr = next;
            set(&mut grads, &format!("a{l}"), da);
            set(&mut grads, &format!("b{l}"), db);
        }
        if let Some((_, g)) = d_res.iter().find(|(layer, _)| *layer == 0) {
            dr.iter_mut().zip(g).for_each(|(a, b)| *a += b);
        }
        let mut de = vec![0.0; V * D];
        for (i, &tok) in tokens.iter().enumerate() {
            (0..D).for_each(|c| de[tok as usize * D + c] += dr[i * D + c]);
        }
        set(&mut grads, "embed", de);
        grads
    }
}

/// The batch, the teacher and the oracle's evaluation of the total objective.
struct Problem {
    tokens: Vec<u32>,
    targets: Vec<u32>,
    teacher: TeacherOutputs,
}

impl Problem {
    fn new(rng: &mut Lcg, members: usize) -> Problem {
        let tokens: Vec<u32> = (0..N).map(|_| rng.next_u32() % V as u32).collect();
        // The last position of each row and one more unsupervised.
        let targets: Vec<u32> = (0..N).map(|i| if i % T == T - 1 || i == 2 { IGNORE } else { rng.next_u32() % V as u32 }).collect();
        let teacher = TeacherOutputs { logits: Some((0..N * V).map(|_| 2.0 * f64::from(rng.signed())).collect()), residuals: vec![(1, (0..N * D_TEACHER).map(|_| f64::from(rng.signed())).collect())], members: (0..members).map(|_| (0..N * V).map(|_| 2.0 * f64::from(rng.signed())).collect()).collect() };
        Problem { tokens, targets, teacher }
    }

    /// The total objective at `model` with `terms`' heads, and the inputs it was computed from.
    fn total(&self, model: &Oracle, terms: &mut ObjectiveTerms) -> (f64, Tape, model::objectives::TermGradients, Vec<f64>, Vec<f64>) {
        let tape = model.forward(&self.tokens);
        let (ce, dh, dw) = model.cross_entropy(&tape.hidden, &self.targets);
        let residuals: Vec<(usize, Vec<f64>)> = (1..=LAYERS).map(|l| (l, tape.res[l].clone())).collect();
        let inputs = TermInputs { rows: ROWS, t: T, targets: &self.targets, final_hidden: &tape.hidden, head: model.p("head"), residuals: &residuals, teacher: Some(&self.teacher) };
        let grads = terms.forward(&inputs);
        (ce + grads.loss, tape, grads, dh, dw)
    }
}

/// One parameter's (or auxiliary head's) directional derivative: name, analytic, numeric.
pub type DirectionalCheck = (String, f64, f64);

/// The whole objective of `spec` (every term active at update 1) on the f64 oracle: for every parameter and every
/// auxiliary head, the analytic directional derivative along `dirs` random directions and its f64 central
/// difference.
pub fn check_objectives_oracle(spec: &ObjectiveSpec, seed: u64) -> Vec<DirectionalCheck> {
    check_objectives_oracle_ensemble(spec, seed, 0)
}

/// [`check_objectives_oracle`] with a distillation ensemble: the teacher and `members` further teachers of random
/// logits, a `distill` term distilling the mean of their distributions ([`model::objectives::TeacherOutputs::members`]).
pub fn check_objectives_oracle_ensemble(spec: &ObjectiveSpec, seed: u64, members: usize) -> Vec<DirectionalCheck> {
    spec.check_ensemble(members).expect("a spec an ensemble runs");
    let mut rng = Lcg::new(seed);
    let model = Oracle::new(&mut rng);
    let problem = Problem::new(&mut rng, members);
    let shape = ModelShape { n_layers: LAYERS as u32, d_model: D as u32, vocab: V as u32, block: T as u32 };
    let teacher_shape = ModelShape { n_layers: 1, d_model: D_TEACHER as u32, vocab: V as u32, block: T as u32 };
    let support = model::objectives::ObjectiveSupport { head_terms: true, residual_terms: true, teacher: true };
    spec.check("oracle", shape, support, spec.needs_teacher().then_some(teacher_shape)).expect("a spec the oracle runs");
    let mut terms = ObjectiveTerms::new(spec, shape, Some(D_TEACHER as u32), RMS_EPS, seed);
    terms.begin_update(1);
    // Heads off the identity, so their gradients are not special.
    for (name, rows, cols) in terms.head_names() {
        let w: Vec<f64> = terms.read_head(&name).expect("a live head").iter().map(|x| x + 0.3 * f64::from(rng.signed())).collect();
        assert_eq!(w.len(), rows * cols);
        terms.write_head(&name, &w).expect("same shape");
    }

    // The analytic gradient: the model's backward with the terms' gradients added, and the heads' own.
    terms.zero_grads();
    let (_, tape, grads, mut dh, mut dw) = problem.total(&model, &mut terms);
    terms.commit_backward();
    if let Some(g) = &grads.final_hidden {
        dh.iter_mut().zip(g).for_each(|(a, b)| *a += b);
    }
    if let Some(g) = &grads.head {
        dw.iter_mut().zip(g).for_each(|(a, b)| *a += b);
    }
    let analytic = model.backward(&problem.tokens, &tape, &dh, dw, &grads.residuals);

    let h = 1e-5;
    let mut checks = Vec::new();
    for (name, g) in &analytic {
        let v: Vec<f64> = (0..g.len()).map(|_| f64::from(rng.signed())).collect();
        let along: f64 = g.iter().zip(&v).map(|(a, b)| a * b).sum();
        let mut at = |s: f64| {
            let mut shifted = model.clone();
            let w = &mut shifted.params.iter_mut().find(|(n, _)| n == name).expect("a parameter").1;
            w.iter_mut().zip(&v).for_each(|(x, d)| *x += s * d);
            problem.total(&shifted, &mut terms).0
        };
        checks.push((name.clone(), along, (at(h) - at(-h)) / (2.0 * h)));
    }
    for (name, _, _) in terms.head_names() {
        let g = terms.head_grad(&name).expect("a live head");
        let w0 = terms.read_head(&name).expect("a live head");
        let v: Vec<f64> = (0..g.len()).map(|_| f64::from(rng.signed())).collect();
        let along: f64 = g.iter().zip(&v).map(|(a, b)| a * b).sum();
        let mut at = |s: f64| {
            let w: Vec<f64> = w0.iter().zip(&v).map(|(x, d)| x + s * d).collect();
            terms.write_head(&name, &w).expect("same shape");
            problem.total(&model, &mut terms).0
        };
        let numeric = (at(h) - at(-h)) / (2.0 * h);
        terms.write_head(&name, &w0).expect("same shape");
        checks.push((name, along, numeric));
    }
    checks
}

/// A trainer that runs the auxiliary terms, as the harness reaches them.
trait WithTerms: model::Model {
    fn terms<R>(&self, f: impl FnOnce(&mut ObjectiveTerms) -> R) -> Option<R>;
    fn terms_loss(&self) -> f64;
}

impl WithTerms for qwen3::Qwen {
    fn terms<R>(&self, f: impl FnOnce(&mut ObjectiveTerms) -> R) -> Option<R> {
        self.with_objective_terms(f)
    }
    fn terms_loss(&self) -> f64 {
        self.objective_loss()
    }
}

impl WithTerms for ouro::model::Ouro {
    fn terms<R>(&self, f: impl FnOnce(&mut ObjectiveTerms) -> R) -> Option<R> {
        self.with_objective_terms(f)
    }
    fn terms_loss(&self) -> f64 {
        self.objective_loss()
    }
}

/// A tiny trainer with the objective's terms, as the gradient checker drives it: the loss is the whole objective
/// (the model's own loss plus the terms'), the parameters the model's and the auxiliary heads'.
struct TermsObjective<M: WithTerms> {
    m: M,
    tokens: Vec<u32>,
    targets: Vec<u32>,
}

impl<M: WithTerms> CheckModel for TermsObjective<M> {
    fn param_names(&self) -> Vec<String> {
        let heads = self.m.terms(|t| t.head_names().into_iter().map(|(n, _, _)| n).collect::<Vec<_>>()).unwrap_or_default();
        model::Model::param_names(&self.m).into_iter().chain(heads).collect()
    }
    fn read_weight(&self, name: &str) -> Vec<f32> {
        match self.m.terms(|t| t.read_head(name)).flatten() {
            Some(w) => w.into_iter().map(|x| x as f32).collect(),
            None => model::Model::read_weight(&self.m, name),
        }
    }
    fn write_weight(&self, name: &str, data: &[f32]) {
        let wide: Vec<f64> = data.iter().map(|&x| f64::from(x)).collect();
        if self.m.terms(|t| t.write_head(name, &wide).is_ok()) != Some(true) {
            model::Model::write_weight(&self.m, name, data);
        }
    }
    fn read_grad(&self, name: &str) -> Vec<f32> {
        match self.m.terms(|t| t.head_grad(name)).flatten() {
            Some(g) => g.into_iter().map(|x| x as f32).collect(),
            None => model::Model::read_grad(&self.m, name),
        }
    }
    fn loss(&self) -> f32 {
        model::Model::set_batch(&self.m, model::Batch::Lm { tokens: &self.tokens, targets: &self.targets });
        let own = model::Model::forward(&self.m);
        (f64::from(own) + self.m.terms_loss()) as f32
    }
    fn zero_grads(&self) {
        model::Model::zero_grads(&self.m);
    }
    fn backward(&self) {
        model::Model::backward(&self.m);
    }
}

/// The whole objective of `spec` on a tiny qwen3 (two rows of eight positions, a tiny qwen3 teacher of another
/// initialization), directionally checked on the selected backend. The step is 2e-3, not the 5e-3 of the plain
/// cross-entropy gates: the terms add curvature along the attention's query and key directions, and at 5e-3 the
/// central difference's truncation error alone was 2e-2 on the first layer's query projection, shrinking with the
/// square of the step (4e-3 at 2e-3) while every other tensor agreed to 1e-4.
pub fn check_objectives_qwen3(spec: &ObjectiveSpec, seed: u64) -> Report {
    use qwen3::{Qwen, QwenConfig};
    let cfg = QwenConfig { block_size: 8, max_position_embeddings: 8, tie_embeddings: false, ..QwenConfig::tiny() };
    let (rows, t) = (2u32, 8u32);
    let mut m = Qwen::new(cfg.clone(), rows, t, &qwen3::init_weights(&cfg, seed));
    let teacher = spec.needs_teacher().then(|| {
        let tcfg = QwenConfig { n_layers: 3, ..cfg.clone() };
        Qwen::new_frozen_on(Some(m.gpu()), tcfg.clone(), 1, t, &qwen3::init_weights(&tcfg, seed ^ 0x7eac), gpu_core::select::Dtype::F32, gpu_core::provider::library::GemmPrecision::Fp32Reference)
    });
    m.set_objectives_with(spec, teacher).expect("the tiny qwen3 runs the spec");
    model::Model::begin_update(&mut m, 1);
    let n = (rows * t) as usize;
    let tokens: Vec<u32> = (0..n as u32).map(|i| (i * 5 + 1) % cfg.vocab).collect();
    let targets: Vec<u32> = (0..n).map(|i| if i % t as usize == t as usize - 1 { IGNORE } else { (i as u32 * 7 + 3) % cfg.vocab }).collect();
    directional_check(&TermsObjective { m, tokens, targets }, 2e-3, 4, seed ^ 0x0b1e)
}

/// The whole objective of `spec` (head and residual terms, no teacher) on a tiny Ouro, its exit-weighted next-token
/// loss beside the terms taken over the same exit distribution (the head terms on every pass, the residual terms on
/// the final one), directionally checked on the selected backend: the gates' parameters are among those checked.
pub fn check_objectives_ouro(spec: &ObjectiveSpec, seed: u64) -> Report {
    use ouro::model::Ouro;
    let cfg = ouro::OuroConfig::tiny();
    let (rows, t) = (2u32, 4u32);
    let mut m = Ouro::new_train(cfg.clone(), rows, t, &ouro::init::init_weights(&cfg, seed));
    m.set_objectives_with(spec).expect("the tiny ouro runs the spec");
    model::Model::begin_update(&mut m, 1);
    let n = (rows * t) as usize;
    let tokens: Vec<u32> = (0..n as u32).map(|i| (i * 7 + 1) % cfg.vocab).collect();
    let targets: Vec<u32> = (0..n).map(|i| if i % t as usize == t as usize - 1 { IGNORE } else { (i as u32 * 7 + 2) % cfg.vocab }).collect();
    directional_check(&TermsObjective { m, tokens, targets }, 1e-3, 8, seed ^ 0x0a0b)
}
