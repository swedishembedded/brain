// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Direct weight edits of DeepSeek V4.1 Flash: the model as `model::editing::Editable`, so `modelopt::edit` (the
//! target search, the moments, the preservation-constrained solve and the measurement) runs on it unchanged.
//!
//! [`Editor`] drives the training forward and backward of [`Trainer`] (no adapters: every weight frozen, as stored)
//! one sequence of the batch at a time, and adds what an edit reads and writes:
//!
//! - **capture** (`EditSeams::capture`): the residual stream at a layer boundary (the four hyper-connected copies,
//!   `hc * dim` wide), a linear's input (the shared expert's down projection `w2`: its activation `h`; the attention's
//!   output projection `wo_b`: its input `r`), and the gains with which each copy takes that linear's output (the
//!   sublayer's mixer `post` maps, `Tap::WriteGains`). A capture runs only the layers it needs: the moments of an edit
//!   band in the first quarter of the model cost a quarter of a forward.
//! - **residual override**: rows of the stream at one boundary replaced in the forward, their loss gradient read back
//!   from a backward that stops at that boundary (the layers below do not depend on it).
//! - **per-token objectives**: the head's per-token log-probabilities and per-token loss weights (`HeadCe`).
//! - **weights**: a linear site reads as its stored weight decoded to f32 plus the edit written into it; a write keeps
//!   the difference as an f32 overlay on the device (`LinearAdapter`), added by every product of that linear (the
//!   training forward and the inference forward alike). The checkpoint is never rewritten.
//!
//! The edit sites are the dense projections whose output enters the residual stream: each layer's shared expert down
//! projection (`ffn.shared_experts.w2`, the MLP output an association edit writes into) and the attention's output
//! projection's dense half (`attn.wo_b`). Routed experts are not edit sites: a routed expert sees only the rows the
//! router sends it, so an edit keyed on one would be gated by routing (open in `deepseek41.md`).

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

use gpu_core::{DeviceBuffer, Gpu, Step};
use model::adapter::{LinearSite, TargetSpec};
use model::editing::{EditSeams, Editable, Position, Tap};
use model::head_ce::IGNORE;
use model::mhc;
use model::training::TokenObjectives;

use super::super::{LinearAdapter, Model, Pre, Run};
use super::{lora_cfg, Keep, Pass, TrainOptions, Trainer};

/// The leaf of each layer's shared expert down projection: the MLP output an association edit writes into.
pub const MLP_OUTPUT_LEAF: &str = "shared_experts.w2";
/// The leaf of the attention output projection's dense half.
pub const ATTN_OUTPUT_LEAF: &str = "wo_b";

/// Edits written into linears, each held as its f32 difference `D^T` (`[in, out]`) on the device and added to every
/// product of the linear: `y += x D^T`.
struct Overlay {
    g: Gpu,
    dx: usize,
    deltas: RefCell<HashMap<String, (DeviceBuffer, usize, usize)>>,
}

impl LinearAdapter for Overlay {
    fn forward(&self, name: &str, x: &DeviceBuffer, y: &DeviceBuffer, m: u32, k: u32, n: u32) -> Vec<Step> {
        match self.deltas.borrow().get(name) {
            // `matmul_dx`: dx [m, k'] (+)= dy [m, n'] W [n', k'] with dy = x, W = D^T, dx = y
            Some((dt, out, inn)) if *out == n as usize && *inn == k as usize => vec![self.g.step(self.dx, &[x, dt, y], &[m, n, k, 1], m * n)],
            Some((_, out, inn)) => panic!("edit overlay {name}: [{out}, {inn}] does not match a product of [{n}, {k}]"),
            None => Vec::new(),
        }
    }
}

/// The residual override: rows replaced at one boundary, and their gradient from the latest backward.
struct Override {
    boundary: usize,
    rows: usize,
    positions: Vec<Position>,
    values: Vec<f32>,
    grad: RefCell<Vec<f32>>,
}

/// One row's forward, kept for its backward while an override is set.
struct Saved {
    row: usize,
    pass: Pass,
    xs: Vec<DeviceBuffer>,
    pres: Vec<Pre>,
    x: DeviceBuffer,
    pre: Pre,
    z: DeviceBuffer,
    zn: DeviceBuffer,
    labels: Vec<u32>,
}

/// What one row's forward through some layers left: its pass state, every layer's input and collapse gains, the stream
/// and gains after the last layer run, the asked boundaries' streams and the kept intermediates.
struct Fwd {
    pass: Pass,
    xs: Vec<DeviceBuffer>,
    pres: Vec<Pre>,
    x: DeviceBuffer,
    pre: Pre,
    bounds: HashMap<usize, DeviceBuffer>,
    kept: Keep,
}

/// A linear site's layer, the intermediate holding its input, its input width and the mixer whose `post` gains carry its
/// output into the stream.
struct SiteInput {
    layer: usize,
    key: String,
    width: usize,
    mixer: &'static str,
}

/// DeepSeek V4.1 as an edit target (module doc): a batch of `rows` sequences of up to `block` tokens.
pub struct Editor<'m, 'g> {
    t: Trainer<'m, 'g>,
    overlay: Rc<Overlay>,
    rows: usize,
    block: usize,
    batch: RefCell<(Vec<u32>, Vec<u32>)>,
    logprobs: RefCell<Vec<f32>>,
    weights: RefCell<Option<Vec<f32>>>,
    denominator: Cell<Option<f32>>,
    ovr: RefCell<Option<Override>>,
    saved: RefCell<Vec<Saved>>,
    /// The stored weights of written sites, decoded once.
    base: RefCell<HashMap<String, Vec<f32>>>,
    /// Forward passes run per row and layers they ran (a capture runs a prefix), for the cost report.
    layer_passes: Cell<u64>,
}

impl<'m, 'g> Editor<'m, 'g> {
    /// An editor over `m` (activation-f32 numerics, one device) for batches of `rows` sequences of up to `block` tokens,
    /// its products as `opts` asks. Sets the model's adapter to the edit overlay (none written yet) until dropped.
    pub fn new(m: &'m Model<'g>, rows: usize, block: usize, opts: TrainOptions) -> Result<Editor<'m, 'g>, String> {
        let mut cfg = lora_cfg(1, 1.0);
        cfg.targets.clear();
        // no adapters: the seed draws nothing
        let t = Trainer::new(m, cfg, block, data::rng::random_seed(), opts)?;
        let g = m.g;
        let overlay = Rc::new(Overlay { g: g.share(), dx: t.k.dx, deltas: RefCell::new(HashMap::new()) });
        m.set_adapter(Some(overlay.clone()));
        Ok(Editor {
            t,
            overlay,
            rows,
            block,
            batch: RefCell::new((Vec::new(), Vec::new())),
            logprobs: RefCell::new(Vec::new()),
            weights: RefCell::new(None),
            denominator: Cell::new(None),
            ovr: RefCell::new(None),
            saved: RefCell::new(Vec::new()),
            base: RefCell::new(HashMap::new()),
            layer_passes: Cell::new(0),
        })
    }

    /// The model edited.
    pub fn model(&self) -> &'m Model<'g> {
        self.t.m
    }

    /// Layer forwards run so far, summed over rows (a whole forward of one row counts every layer).
    pub fn layer_passes(&self) -> u64 {
        self.layer_passes.get()
    }

    /// Hold the discrete choices (each row's experts, the indexer's lists) of the forward of `tokens` fixed in every
    /// following forward ([`Trainer::freeze_choices`]): for a finite-difference check on batches of that one sequence.
    pub fn freeze_choices(&self, tokens: Option<&[u32]>) -> Result<(), String> {
        self.t.freeze_choices(tokens)
    }

    /// The edits written so far, as `(site, out, in)`.
    pub fn written(&self) -> Vec<(String, usize, usize)> {
        let mut v: Vec<(String, usize, usize)> = self.overlay.deltas.borrow().iter().map(|(n, (_, o, i))| (n.clone(), *o, *i)).collect();
        v.sort();
        v
    }

    fn site_input(&self, name: &str) -> Result<SiteInput, String> {
        let m = self.t.m;
        let c = &m.cfg;
        let rest = name.strip_prefix("layers.").ok_or_else(|| format!("deepseek41 edit: {name} is not a layer's linear"))?;
        let (l, leaf) = rest.split_once('.').ok_or_else(|| format!("deepseek41 edit: {name} is not a layer's linear"))?;
        let layer: usize = l.parse().map_err(|_| format!("deepseek41 edit: {name} is not a layer's linear"))?;
        if layer >= m.layers {
            return Err(format!("deepseek41 edit: {name} is past the {} layers run", m.layers));
        }
        match leaf {
            "ffn.shared_experts.w2.weight" => Ok(SiteInput { layer, key: format!("layers.{layer}.ffn.shared_experts.h"), width: c.moe_inter as usize, mixer: "ffn" }),
            "attn.wo_b.weight" => Ok(SiteInput { layer, key: format!("layers.{layer}.attn.wo_b.in"), width: (c.o_groups * c.o_lora) as usize, mixer: "attn" }),
            _ => Err(format!("deepseek41 edit: {name} is not an edit site (the shared expert's w2 and the attention's wo_b of each layer are)")),
        }
    }

    /// Row `r` of the batch: its tokens, its labels, and how many of them a forward must run (through the last scored
    /// position; 0 when nothing is scored).
    fn row(&self, r: usize) -> (Vec<u32>, Vec<u32>, usize) {
        let b = self.batch.borrow();
        let (tokens, targets) = (&b.0[r * self.block..(r + 1) * self.block], &b.1[r * self.block..(r + 1) * self.block]);
        let len = targets.iter().rposition(|&t| t != IGNORE).map_or(0, |p| p + 1);
        (tokens.to_vec(), targets.to_vec(), len)
    }

    /// Row `row`'s forward over `tokens` through layers `0 .. depth`, the override applied at its boundary, the streams
    /// of `bounds` kept and every intermediate of the layers in `keep`.
    fn layers(&self, row: usize, tokens: &[u32], depth: usize, bounds: &BTreeSet<usize>, keep: &BTreeSet<usize>) -> Result<Fwd, String> {
        let t = &self.t;
        let m = t.m;
        let g = m.g;
        let s = tokens.len();
        if let Some(&tk) = tokens.iter().find(|&&tk| tk >= m.cfg.vocab || tk == m.image_token) {
            return Err(format!("deepseek41 edit: token {tk} is out of range or an image token"));
        }
        g.hold_freed_blocks(true);
        let (d, hc) = (m.cfg.dim as usize, m.cfg.hc as usize);
        let width = hc * d;
        let mut pass = t.new_pass(tokens)?;
        let mut run = Run { g, k: &m.k, steps: Vec::new(), tap: None, keep: None };
        let embed = m.w.get("embed.weight")?;
        let x0: Vec<f32> = tokens.iter().flat_map(|&tk| std::iter::repeat_n(&embed[tk as usize * d..(tk as usize + 1) * d], hc).flatten().copied()).collect();
        let mut x = run.upload("x", &x0);
        let mut pre = Pre::Plain(run.upload("pre", &mhc::host::identity_pre(&m.hc, s)));
        let (mut xs, mut pres, mut out_bounds, mut kept) = (Vec::new(), Vec::new(), HashMap::new(), HashMap::new());
        let ovr = self.ovr.borrow();
        for l in 0..=depth {
            if let Some(o) = ovr.as_ref().filter(|o| o.boundary == l) {
                for (i, &(seq, p)) in o.positions.iter().enumerate() {
                    if seq as usize == row && (p as usize) < s {
                        let v = run.upload("override", &o.values[i * width..(i + 1) * width]);
                        run.copy_rows(&v, 0, &x, p as usize, 1, width);
                    }
                }
            }
            if bounds.contains(&l) {
                out_bounds.insert(l, x.clone());
            }
            if l == depth {
                break;
            }
            let lw = m.layer_weights(l, None)?;
            xs.push(x.clone());
            pres.push(pre.clone());
            run.keep = keep.contains(&l).then(HashMap::new);
            let (xo, fmaps, _) = t.layer(&mut run, &lw, l, &x, &pre, &mut pass)?;
            if let Some(k) = run.keep.take() {
                kept.extend(k);
            }
            t.capture(l, &mut pass)?;
            run.flush();
            (x, pre) = (xo, Pre::Maps(fmaps));
        }
        // an override at the last boundary run is recorded after the last layer's flush
        run.flush();
        self.layer_passes.set(self.layer_passes.get() + depth as u64);
        Ok(Fwd { pass, xs, pres, x, pre, bounds: out_bounds, kept })
    }

    /// The loss denominator of the batch set: the caller's, else its scored tokens.
    fn denom(&self) -> f32 {
        self.denominator.get().unwrap_or_else(|| self.batch.borrow().1.iter().filter(|&&t| t != IGNORE).count().max(1) as f32)
    }

    fn forward_impl(&self) -> Result<f32, String> {
        let t = &self.t;
        let m = t.m;
        let g = m.g;
        let d = m.cfg.dim as usize;
        let ops = m.ops().ok_or("deepseek41 edit: the op façade cannot be built on this device")?;
        let keep_state = self.ovr.borrow().is_some();
        self.saved.borrow_mut().clear();
        let mut lp = vec![0.0f32; self.rows * self.block];
        let mut loss = 0.0f64;
        let weights = self.weights.borrow().clone();
        for r in 0..self.rows {
            let (tokens, targets, len) = self.row(r);
            if len == 0 {
                continue;
            }
            let f = self.layers(r, &tokens[..len], m.layers, &BTreeSet::new(), &BTreeSet::new())?;
            let mut run = Run { g, k: &m.k, steps: Vec::new(), tap: None, keep: None };
            let z = g.storage((len * d) as u64);
            run.push(mhc::pre_step(g, &m.k.mhc, &m.hc, len as u32, &f.x, f.pre.gains(&m.hc), &z));
            let zn = run.rms(&z, &m.norm, len, d, m.eps);
            run.flush();
            let labels = targets[..len].to_vec();
            let w = weights.as_ref().map(|w| w[r * self.block..r * self.block + len].to_vec());
            let hl = t.head.forward(ops, &zn, len as u32, &labels, w.as_deref(), 1.0);
            loss += hl.loss_sum;
            lp[r * self.block..r * self.block + len].copy_from_slice(&hl.logprobs[..len]);
            if keep_state {
                self.saved.borrow_mut().push(Saved { row: r, pass: f.pass, xs: f.xs, pres: f.pres, x: f.x, pre: f.pre, z, zn, labels });
            }
        }
        *self.logprobs.borrow_mut() = lp;
        Ok((loss / f64::from(self.denom())) as f32)
    }

    fn backward_impl(&self) -> Result<(), String> {
        let t = &self.t;
        let m = t.m;
        let g = m.g;
        let ovr = self.ovr.borrow();
        let o = ovr.as_ref().ok_or("deepseek41 edit: a backward reads only a residual override's gradient; none is set")?;
        let (d, hc, mix) = (m.cfg.dim as usize, m.cfg.hc as usize, m.hc.mix() as usize);
        let width = hc * d;
        let ops = m.ops().ok_or("deepseek41 edit: the op façade cannot be built on this device")?;
        let weights = self.weights.borrow().clone();
        let scale = 1.0 / self.denom();
        let mut grad = vec![0.0f32; o.rows * width];
        let mut saved = self.saved.borrow_mut();
        for sv in saved.iter_mut() {
            let s = sv.labels.len();
            let mine: Vec<(usize, usize)> = o.positions.iter().enumerate().filter(|(_, pos)| pos.0 as usize == sv.row && (pos.1 as usize) < s).map(|(i, pos)| (i, pos.1 as usize)).collect();
            if mine.is_empty() {
                continue;
            }
            let mut run = Run { g, k: &m.k, steps: Vec::new(), tap: None, keep: None };
            let dzn = g.storage((s * d) as u64);
            let w = weights.as_ref().map(|w| w[sv.row * self.block..sv.row * self.block + s].to_vec());
            t.head.backward(ops, &sv.zn, &dzn, s as u32, &sv.labels, w.as_deref(), scale, 1.0, None);
            let dz = g.storage((s * d) as u64);
            t.rms_bwd(&mut run, &sv.z, &m.norm, &dzn, &dz, s, d);
            let (mut dx, mut dmaps) = (g.storage((s * width) as u64), g.storage((s * mix) as u64));
            run.push(mhc::pre_bwd_step(g, &t.k.mhc, &m.hc, s as u32, &dz, &sv.x, sv.pre.gains(&m.hc), &dx, &dmaps, false));
            run.flush();
            let mut dckv: HashMap<usize, DeviceBuffer> = HashMap::new();
            // the layers above the boundary only: the replaced rows do not depend on the ones below
            for l in (o.boundary..m.layers).rev() {
                let lw = m.layer_weights(l, None)?;
                t.restore(l, &mut sv.pass)?;
                let mut rk = Run { g, k: &m.k, steps: Vec::new(), tap: None, keep: Some(HashMap::new()) };
                let (_, _, moe) = t.layer(&mut rk, &lw, l, &sv.xs[l], &sv.pres[l], &mut sv.pass)?;
                let keep = rk.keep.take().expect("set above");
                let (dxi, dpre) = t.layer_bwd(&mut rk, &lw, l, &keep, &moe, &sv.pres[l], &dx, &dmaps, &mut sv.pass, &mut dckv)?;
                rk.flush();
                (dx, dmaps) = (dxi, dpre);
            }
            self.layer_passes.set(self.layer_passes.get() + (m.layers - o.boundary) as u64);
            for (i, p) in mine {
                let v = run.read_at(&dx, p * width, width);
                grad[i * width..(i + 1) * width].copy_from_slice(&v);
            }
        }
        g.poll_wait();
        *o.grad.borrow_mut() = grad;
        Ok(())
    }

    fn capture_impl(&self, taps: &[Tap<'_>], positions: &[Position]) -> Result<Vec<Vec<f32>>, String> {
        let m = self.t.m;
        let (d, hc, mix) = (m.cfg.dim as usize, m.cfg.hc as usize, m.hc.mix() as usize);
        let width = hc * d;
        let mut depth = 0usize;
        let (mut bounds, mut keep) = (BTreeSet::new(), BTreeSet::new());
        let mut inputs: Vec<Option<SiteInput>> = Vec::with_capacity(taps.len());
        for tap in taps {
            match *tap {
                Tap::Residual(b) if b <= m.layers => {
                    bounds.insert(b);
                    depth = depth.max(b);
                    inputs.push(None);
                }
                Tap::Residual(b) => return Err(format!("deepseek41 edit: residual boundary {b} is past the last ({})", m.layers)),
                Tap::LinearInput(name) | Tap::WriteGains(name) => {
                    let si = self.site_input(name)?;
                    keep.insert(si.layer);
                    depth = depth.max(si.layer + 1);
                    inputs.push(Some(si));
                }
            }
        }
        let widths: Vec<usize> = taps
            .iter()
            .zip(&inputs)
            .map(|(tap, si)| match (tap, si) {
                (Tap::Residual(_), _) => width,
                (Tap::LinearInput(_), Some(si)) => si.width,
                _ => hc,
            })
            .collect();
        let mut out: Vec<Vec<f32>> = widths.iter().map(|w| vec![0.0f32; positions.len() * w]).collect();
        let rows: BTreeSet<usize> = positions.iter().map(|&(r, _)| r as usize).collect();
        for r in rows {
            if r >= self.rows {
                return Err(format!("deepseek41 edit: sequence {r} of a batch of {}", self.rows));
            }
            let (tokens, _, scored) = self.row(r);
            let mine: Vec<(usize, usize)> = positions.iter().enumerate().filter(|(_, pos)| pos.0 as usize == r).map(|(i, pos)| (i, pos.1 as usize)).collect();
            // as far as the scoring forward runs the row, so every product sees the row count (and the device's kernel
            // choice for it) the forward does: a row's values do not depend on later rows, but their rounding does
            let len = mine.iter().map(|&(_, p)| p + 1).max().expect("a row with positions").max(scored);
            if len > self.block {
                return Err(format!("deepseek41 edit: position {} is past the block of {}", len - 1, self.block));
            }
            let f = self.layers(r, &tokens[..len], depth, &bounds, &keep)?;
            let mut run = Run { g: m.g, k: &m.k, steps: Vec::new(), tap: None, keep: None };
            for ((tap, si), (dst, &w)) in taps.iter().zip(&inputs).zip(out.iter_mut().zip(&widths)) {
                for &(i, p) in &mine {
                    let row = match (tap, si) {
                        (Tap::Residual(b), _) => run.read_at(&f.bounds[b], p * width, width),
                        (Tap::LinearInput(_), Some(si)) => {
                            let buf = &f.kept.get(&si.key).ok_or_else(|| format!("deepseek41 edit: the forward kept no {}", si.key))?.0;
                            run.read_at(buf, p * si.width, si.width)
                        }
                        (_, Some(si)) => {
                            let key = format!("layers.{}.hc_{}.maps", si.layer, si.mixer);
                            let buf = &f.kept.get(&key).ok_or_else(|| format!("deepseek41 edit: the forward kept no {key}"))?.0;
                            run.read_at(buf, p * mix + hc, hc)
                        }
                        _ => unreachable!("every site tap has its site"),
                    };
                    dst[i * w..(i + 1) * w].copy_from_slice(&row);
                }
            }
        }
        Ok(out)
    }

    fn base_of(&self, name: &str) -> Vec<f32> {
        if let Some(b) = self.base.borrow().get(name) {
            return b.clone();
        }
        let b = self.t.m.w.take(name).unwrap_or_else(|e| panic!("deepseek41 edit: {e}"));
        self.base.borrow_mut().insert(name.to_string(), b.clone());
        b
    }
}

impl Drop for Editor<'_, '_> {
    fn drop(&mut self) {
        self.t.m.set_adapter(None);
    }
}

impl Editable for Editor<'_, '_> {
    fn set_batch(&self, batch: model::Batch) {
        let model::Batch::Lm { tokens, targets } = batch else { panic!("deepseek41 edit: only a causal-LM batch") };
        assert!(tokens.len() == self.rows * self.block && targets.len() == tokens.len(), "deepseek41 edit: a batch of {} tokens for {} rows of {}", tokens.len(), self.rows, self.block);
        *self.batch.borrow_mut() = (tokens.to_vec(), targets.to_vec());
        *self.weights.borrow_mut() = None;
        self.denominator.set(None);
        self.saved.borrow_mut().clear();
    }

    fn forward(&self) -> f32 {
        self.forward_impl().unwrap_or_else(|e| panic!("{e}"))
    }

    fn backward(&self) {
        self.backward_impl().unwrap_or_else(|e| panic!("{e}"))
    }

    fn zero_grads(&self) {
        if let Some(o) = self.ovr.borrow().as_ref() {
            o.grad.borrow_mut().iter_mut().for_each(|v| *v = 0.0);
        }
    }

    fn token_objectives(&self) -> Option<&dyn TokenObjectives> {
        Some(self)
    }

    fn token_objectives_mut(&mut self) -> Option<&mut dyn TokenObjectives> {
        Some(self)
    }

    fn edit_seams(&self) -> Option<&dyn EditSeams> {
        Some(self)
    }

    fn edit_seams_mut(&mut self) -> Option<&mut dyn EditSeams> {
        Some(self)
    }

    fn linear_sites(&self) -> Vec<LinearSite> {
        let c = &self.t.m.cfg;
        let (d, ff, wr) = (c.dim as usize, c.moe_inter as usize, (c.o_groups * c.o_lora) as usize);
        (0..self.t.m.layers)
            .flat_map(|l| {
                [
                    LinearSite { name: format!("layers.{l}.attn.wo_b.weight"), leaf: ATTN_OUTPUT_LEAF, layer: Some(l), spec: TargetSpec::whole(d, wr), save_name: None },
                    LinearSite { name: format!("layers.{l}.ffn.shared_experts.w2.weight"), leaf: MLP_OUTPUT_LEAF, layer: Some(l), spec: TargetSpec::whole(d, ff), save_name: None },
                ]
            })
            .collect()
    }

    fn read_weight(&self, name: &str) -> Vec<f32> {
        self.site_input(name).unwrap_or_else(|e| panic!("{e}"));
        let mut w = self.base_of(name);
        if let Some((dt, out, inn)) = self.overlay.deltas.borrow().get(name) {
            let t = self.t.m.g.read(dt, out * inn);
            for o in 0..*out {
                for i in 0..*inn {
                    w[o * inn + i] += t[i * out + o];
                }
            }
        }
        w
    }

    fn write_weight(&self, name: &str, data: &[f32]) {
        self.site_input(name).unwrap_or_else(|e| panic!("{e}"));
        let base = self.base_of(name);
        assert_eq!(base.len(), data.len(), "deepseek41 edit: {name} holds {} values, not {}", base.len(), data.len());
        let site = self.linear_sites().into_iter().find(|s| s.name == name).expect("an edit site");
        let (out, inn) = (site.spec.out, site.spec.inn);
        let mut dt = vec![0.0f32; out * inn];
        let mut any = false;
        for o in 0..out {
            for i in 0..inn {
                let v = data[o * inn + i] - base[o * inn + i];
                any |= v != 0.0;
                dt[i * out + o] = v;
            }
        }
        let mut deltas = self.overlay.deltas.borrow_mut();
        if any {
            deltas.insert(name.to_string(), (self.t.m.g.storage_init("edit_overlay", &dt), out, inn));
        } else {
            deltas.remove(name);
        }
    }
}

impl TokenObjectives for Editor<'_, '_> {
    fn enable_weighted_loss(&mut self) {}

    fn batch_token_logprobs(&self) -> Vec<f32> {
        self.logprobs.borrow().clone()
    }

    fn set_loss_weights(&self, weights: &[f32]) {
        assert_eq!(weights.len(), self.rows * self.block, "deepseek41 edit: one loss weight per position of the batch");
        *self.weights.borrow_mut() = Some(weights.to_vec());
    }

    fn set_loss_denominator(&self, tokens: f32) {
        self.denominator.set(Some(tokens));
    }

    fn set_logit_scale(&mut self, scale: f32) {
        assert!(scale == 1.0, "deepseek41 edit: the head's logits are not scaled (asked {scale})");
    }
}

impl EditSeams for Editor<'_, '_> {
    fn residual_width(&self) -> usize {
        let c = &self.t.m.cfg;
        (c.hc * c.dim) as usize
    }

    fn boundaries(&self) -> usize {
        self.t.m.layers + 1
    }

    fn mlp_output_leaf(&self) -> &'static str {
        MLP_OUTPUT_LEAF
    }

    fn capture(&self, taps: &[Tap<'_>], positions: &[Position]) -> Result<Vec<Vec<f32>>, String> {
        self.capture_impl(taps, positions)
    }

    fn set_residual_override(&mut self, at: Option<(usize, u32)>) -> Result<(), String> {
        self.saved.borrow_mut().clear();
        *self.ovr.borrow_mut() = match at {
            None => None,
            Some((boundary, _)) if boundary > self.t.m.layers => return Err(format!("deepseek41 edit: residual boundary {boundary} is past the last ({})", self.t.m.layers)),
            Some((boundary, rows)) => {
                let rows = rows as usize;
                let width = self.residual_width();
                Some(Override { boundary, rows, positions: Vec::new(), values: Vec::new(), grad: RefCell::new(vec![0.0; rows * width]) })
            }
        };
        Ok(())
    }

    fn write_override(&self, positions: &[Position], values: &[f32]) -> Result<(), String> {
        let width = self.residual_width();
        let mut ovr = self.ovr.borrow_mut();
        let o = ovr.as_mut().ok_or("deepseek41 edit: no residual override is set")?;
        if positions.len() != o.rows || values.len() != o.rows * width {
            return Err(format!("the override replaces {} rows of {width}; got {} positions and {} values", o.rows, positions.len(), values.len()));
        }
        if let Some(&(r, p)) = positions.iter().find(|&&(r, p)| r as usize >= self.rows || p as usize >= self.block) {
            return Err(format!("deepseek41 edit: position ({r}, {p}) is outside the batch of {} rows of {}", self.rows, self.block));
        }
        o.positions = positions.to_vec();
        o.values = values.to_vec();
        Ok(())
    }

    fn override_grad(&self) -> Result<Vec<f32>, String> {
        Ok(self.ovr.borrow().as_ref().ok_or("deepseek41 edit: no residual override is set")?.grad.borrow().clone())
    }
}
