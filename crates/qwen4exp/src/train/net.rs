// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for training hybrid recurrent and sparse-attention decoders end to end for
// its clients. If your team needs expertise in hand-written backward passes then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The whole text decoder as one differentiable function of its parameters, generic over [`Fp`]: token ids in, the
//! weighted next-token cross-entropy out, and its gradient with respect to any named parameter.
//!
//! ```text
//! x      = embed_tokens(tokens) repeated into hc streams
//! layer  : x += ple(x, tokens)                                  PLE layers only
//!          x  = write(x, mixer(read_attn(x)), inject_attn(x))   GDN or QSA, `model::gated_residual`
//!          x  = write(x, moe(read_mlp(x)), inject_mlp(x))
//! logits = lm_head(hyper_connection_mixer.read(x));  loss = sum_t w_t CE(logits_t, tokens_{t+1}) / sum_t w_t
//! ```
//!
//! Every layer's activations go through `model::saved::BlockStack`: kept, or only the layer input kept and the layer
//! rebuilt from it when the backward reaches it (the recompute replays the layer's own routing and selection, so the
//! rebuilt activations are the ones the forward made).

use std::collections::BTreeSet;

use model::gated_residual::{self, Forward, Mixer, Shape};
use model::hostmath::scalar::Fp;
use model::lsa::Selection;
use model::saved::{BlockStack, SavedPolicy};

use super::gdn::{self, GdnCache};
use super::math::linear;
use super::moe::{self, MoeCache};
use super::ple::{self, PleCache};
use super::qsa::{self, QsaCacheT};
use super::{Grads, Params, View};
use crate::config::{LayerType, TextConfig};
use crate::weights::Weights;

/// One training sequence: `tokens`, every position but the last predicting the next, each prediction weighted by
/// `weights[t]` (`None`: every prediction weighs one; a zero weight masks a prompt token).
#[derive(Clone, Debug, PartialEq)]
pub struct Example {
    pub tokens: Vec<u32>,
    pub weights: Option<Vec<f32>>,
}

impl Example {
    pub fn new(tokens: Vec<u32>) -> Example {
        Example { tokens, weights: None }
    }

    fn validate(&self, vocab: usize) -> Result<(), String> {
        if self.tokens.len() < 2 {
            return Err(format!("qwen4exp train: a sequence of {} tokens has nothing to predict", self.tokens.len()));
        }
        if let Some(t) = self.tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(format!("qwen4exp train: token id {t} is outside the {vocab}-token vocabulary"));
        }
        match &self.weights {
            Some(w) if w.len() != self.tokens.len() - 1 => Err(format!("qwen4exp train: {} weights for {} predictions", w.len(), self.tokens.len() - 1)),
            Some(w) if w.iter().any(|v| !v.is_finite() || *v < 0.0) => Err("qwen4exp train: a prediction weight is negative or not finite".into()),
            _ => Ok(()),
        }
    }

    fn weight(&self, t: usize) -> f64 {
        self.weights.as_ref().map_or(1.0, |w| f64::from(w[t]))
    }
}

/// The discrete choices of one forward over one sequence, per decoder layer: the MoE selection `[n, top_k]` and, on a
/// QSA layer, each query's selection. Replayed, they make the forward a smooth function of the parameters.
#[derive(Clone, Debug)]
pub struct Routes {
    pub experts: Vec<Vec<u32>>,
    pub selections: Vec<Option<Selection>>,
}

enum MixerCache<T> {
    Gdn(GdnCache<T>),
    Qsa(QsaCacheT<T>),
}

struct LayerCache<T> {
    ple: Option<PleCache<T>>,
    attn_in: Vec<T>,
    attn: Forward<T>,
    mixer: MixerCache<T>,
    mixer_out: Vec<T>,
    mlp_in: Vec<T>,
    mlp: Forward<T>,
    moe: MoeCache<T>,
    moe_out: Vec<T>,
}

/// The decoder over a parameter view, reading the PLE rows from `table`.
pub struct Net<'a, T> {
    text: &'a TextConfig,
    w: View<'a, T>,
    table: &'a dyn Weights,
}

/// One optimisation step's worth of results.
pub struct StepResult<T> {
    /// The weighted mean cross-entropy over the batch.
    pub loss: f64,
    /// The gradient of `loss` with respect to every parameter asked for.
    pub grads: Grads<T>,
    /// Each sequence's routing and selection.
    pub routes: Vec<Routes>,
}

/// The layers' inputs, and their caches under the saved-activation policy.
type Stack<T> = BlockStack<Vec<T>, Option<LayerCache<T>>>;

/// Per sequence, what the head and the loss leave for the backward.
pub(crate) struct Tape<T> {
    /// A rebuilt cache is `None` only when its rebuild failed (the error is reported, never trained on).
    stack: Stack<T>,
    x_final: Vec<T>,
    read: Forward<T>,
    logits: Vec<T>,
    routes: Routes,
}

impl<T> Tape<T> {
    /// The logits `[n, vocab]` of the sequence.
    pub(crate) fn logits(&self) -> &[T] {
        &self.logits
    }
}

/// Rows of one sequence's residual streams replaced at a boundary: each a position and its `hc * hidden` values.
pub(crate) struct Replace<'r, T> {
    pub boundary: usize,
    pub rows: Vec<(usize, &'r [T])>,
}

/// What the MLP sublayer of the layer that just ran held, for an edit to read (`rows` = positions of the sequence).
pub(crate) struct MlpTap<'c, T> {
    pub layer: usize,
    /// `[rows, hc]`: the gain with which each stream takes the block's output.
    pub inject: &'c [T],
    /// `[rows, shared_expert_intermediate_size]`: the shared expert's SwiGLU product scaled by its sigmoid gate.
    pub shared_key: Vec<T>,
}

/// A reader of a boundary's streams (`[rows, hc * hidden]`), told which boundary.
pub(crate) type BoundaryReader<'p, T> = &'p mut dyn FnMut(usize, &[T]);
/// A reader of a layer's MLP sublayer.
pub(crate) type MlpReader<'p, T> = &'p mut dyn FnMut(MlpTap<'_, T>);

/// What an edit does to one forward: replaces rows of the streams at a boundary and reads what the layers hold.
pub(crate) struct Probe<'p, T> {
    pub replace: Option<Replace<'p, T>>,
    /// Called with every boundary the forward reaches (`l`: the streams entering layer `l`, after any replacement;
    /// the last is the head's input).
    pub boundary: Option<BoundaryReader<'p, T>>,
    /// Called after each layer's forward with its MLP sublayer's activations.
    pub mlp: Option<MlpReader<'p, T>>,
}

impl<T: Fp> Probe<'_, T> {
    /// A probe that changes and reads nothing.
    pub(crate) fn none() -> Self {
        Probe { replace: None, boundary: None, mlp: None }
    }

    /// The forward reached boundary `at` with streams `x` of `width` values a row: replace the rows asked for, then
    /// tell the reader.
    fn reach(&mut self, at: usize, x: &mut [T], width: usize) {
        if let Some(r) = self.replace.as_ref().filter(|r| r.boundary == at) {
            for &(p, row) in &r.rows {
                if let Some(dst) = x.get_mut(p * width..(p + 1) * width) {
                    dst.copy_from_slice(row);
                }
            }
        }
        if let Some(f) = self.boundary.as_mut() {
            f(at, x);
        }
    }
}

fn residual_names(prefix: &str, inject: bool) -> [Option<String>; 4] {
    let leaf = |s: &str| Some(format!("{prefix}.{s}.weight"));
    [leaf("hc_norm"), leaf("input_mix_weight_down"), leaf("input_mix_weight_up"), if inject { leaf("block_inject_weight") } else { None }]
}

impl<'a, T: Fp> Net<'a, T> {
    /// The decoder `text` describes over `params` with `overlay`'s tensors in place of theirs (an adapter's effective
    /// weights), the PLE rows from `table`.
    pub fn new(text: &'a TextConfig, params: &'a Params<T>, overlay: Option<&'a Params<T>>, table: &'a dyn Weights) -> Net<'a, T> {
        Net { text, w: View { base: params, overlay }, table }
    }

    /// The tensor `name` the forward reads (the overlay's when it holds one).
    pub(crate) fn tensor(&self, name: &str) -> Result<&'a [T], String> {
        self.w.get(name)
    }

    fn shape(&self) -> Shape {
        Shape { hc: self.text.hc.count, d: self.text.hidden_size, rank: self.text.hc.lowrank, eps: self.text.rms_norm_eps }
    }

    fn mixer(&self, prefix: &str, inject: bool) -> Result<Mixer<'_, T>, String> {
        let [g, down, up, inj] = residual_names(prefix, inject);
        let get = |n: &Option<String>| -> Result<&[T], String> { self.w.get(n.as_deref().expect("named")) };
        let inject = match &inj {
            Some(n) => Some(self.w.get(n)?),
            None => None,
        };
        Mixer::new(self.shape(), gated_residual::Weights { norm_gain: get(&g)?, down: get(&down)?, up: get(&up)?, inject })
    }

    fn residual_backward(&self, prefix: &str, x: &[T], f: &Forward<T>, dread: &[T], dinject: &[T], grads: &mut Grads<T>) -> Result<Vec<T>, String> {
        let inject = !f.inject.is_empty();
        let rows = x.len() / self.shape().width();
        let (dx, wg) = self.mixer(prefix, inject)?.backward(x, &f.saved, &f.inject, dread, dinject, rows)?;
        let [g, down, up, inj] = residual_names(prefix, inject);
        for (n, v) in [(g, Some(wg.norm_gain)), (down, Some(wg.down)), (up, Some(wg.up)), (inj, wg.inject)] {
            if let (Some(n), Some(v)) = (n, v) {
                if let Some(s) = grads.slot(&n) {
                    super::math::add_into(s, &v);
                }
            }
        }
        Ok(dx)
    }

    /// Decoder layer `layer` over the streams `x` of `tokens`, replaying `replay`'s choices when given.
    fn layer_forward(&self, layer: usize, tokens: &[u32], x: &[T], replay: Option<(&[u32], Option<&Selection>)>) -> Result<(Vec<T>, LayerCache<T>), String> {
        let text = self.text;
        let rows = tokens.len();
        let (ple, x) = match text.ple.layers.iter().position(|&l| l == layer) {
            Some(index) => {
                let (out, cache) = ple::forward(text, &self.w, self.table, layer, index, tokens, x)?;
                (Some(cache), out)
            }
            None => (None, x.to_vec()),
        };
        let shape = self.shape();
        let attn_prefix = format!("blocks.{layer}.attn_hyper_connection");
        let attn = self.mixer(&attn_prefix, true)?.forward(&x, rows)?;
        let (mixer_out, mixer) = match text.layer_types[layer] {
            LayerType::LinearAttention => {
                let (o, c) = gdn::forward(text, &self.w, layer, &attn.read)?;
                (o, MixerCache::Gdn(c))
            }
            LayerType::FullAttention => {
                let (o, c) = qsa::forward(text, &self.w, layer, &attn.read, replay.and_then(|r| r.1))?;
                (o, MixerCache::Qsa(c))
            }
        };
        let mlp_in = gated_residual::write(&x, &mixer_out, &attn.inject, shape, rows)?;
        let mlp = self.mixer(&format!("blocks.{layer}.mlp_hyper_connection"), true)?.forward(&mlp_in, rows)?;
        let (moe_out, moe) = moe::forward(text, &self.w, layer, &mlp.read, replay.map(|r| r.0))?;
        let out = gated_residual::write(&mlp_in, &moe_out, &mlp.inject, shape, rows)?;
        Ok((out, LayerCache { ple, attn_in: x, attn, mixer, mixer_out, mlp_in, mlp, moe, moe_out }))
    }

    fn layer_backward(&self, layer: usize, c: &LayerCache<T>, dout: &[T], grads: &mut Grads<T>) -> Result<Vec<T>, String> {
        let (text, shape) = (self.text, self.shape());
        let rows = c.attn_in.len() / shape.width();
        let (dmoe, dinject) = gated_residual::write_backward(&c.moe_out, &c.mlp.inject, dout, shape, rows)?;
        let dread = moe::backward(text, &self.w, layer, &c.moe, &dmoe, grads)?;
        let mut dmid = self.residual_backward(&format!("blocks.{layer}.mlp_hyper_connection"), &c.mlp_in, &c.mlp, &dread, &dinject, grads)?;
        super::math::add_into(&mut dmid, dout);

        let (dmix, dinject) = gated_residual::write_backward(&c.mixer_out, &c.attn.inject, &dmid, shape, rows)?;
        let dread = match &c.mixer {
            MixerCache::Gdn(g) => gdn::backward(text, &self.w, layer, g, &dmix, grads)?,
            MixerCache::Qsa(q) => qsa::backward(text, &self.w, layer, q, &dmix, grads)?,
        };
        let mut dx = self.residual_backward(&format!("blocks.{layer}.attn_hyper_connection"), &c.attn_in, &c.attn, &dread, &dinject, grads)?;
        super::math::add_into(&mut dx, &dmid);
        match &c.ple {
            Some(p) => ple::backward(text, &self.w, layer, p, &dx, grads),
            None => Ok(dx),
        }
    }

    fn head_name(&self) -> &'static str {
        if self.text.tie_word_embeddings {
            "tok.weight"
        } else {
            "lm_head.weight"
        }
    }

    /// The streams after the first `depth` layers over one sequence, keeping what `saved` names for the backward and
    /// letting `probe` replace and read along the way.
    fn layers(&self, tokens: &[u32], replay: Option<&Routes>, saved: SavedPolicy, depth: usize, probe: &mut Probe<T>) -> Result<(Vec<T>, Stack<T>, Routes), String> {
        let text = self.text;
        let (d, hc) = (text.hidden_size, text.hc.count);
        let tok = self.w.get("tok.weight")?;
        let mut x: Vec<T> = tokens.iter().flat_map(|&t| tok[t as usize * d..(t as usize + 1) * d].iter().cycle().take(hc * d).copied()).collect();
        let mut stack = BlockStack::new("qwen4exp", saved)?;
        let mut routes = Routes { experts: Vec::new(), selections: Vec::new() };
        for layer in 0..=depth {
            probe.reach(layer, &mut x, hc * d);
            if layer == depth {
                break;
            }
            let r = replay.map(|r| (r.experts[layer].as_slice(), r.selections[layer].as_ref()));
            let (out, cache) = self.layer_forward(layer, tokens, &x, r)?;
            if let Some(tap) = probe.mlp.as_mut() {
                tap(MlpTap { layer, inject: &cache.mlp.inject, shared_key: cache.moe.shared_key() });
            }
            routes.experts.push(cache.moe.selected.clone());
            routes.selections.push(match &cache.mixer {
                MixerCache::Qsa(q) => Some(q.selection.clone()),
                MixerCache::Gdn(_) => None,
            });
            stack.push(&x, Some(cache));
            x = out;
        }
        Ok((x, stack, routes))
    }

    /// The forward over one sequence, `probe` applied, keeping what `saved` names for the backward.
    pub(crate) fn forward(&self, tokens: &[u32], replay: Option<&Routes>, saved: SavedPolicy, probe: &mut Probe<T>) -> Result<Tape<T>, String> {
        let text = self.text;
        let (x, stack, routes) = self.layers(tokens, replay, saved, text.num_hidden_layers, probe)?;
        let read = self.mixer("hyper_connection_mixer", false)?.forward(&x, tokens.len())?;
        let logits = linear(&read.read, self.w.get(self.head_name())?, tokens.len(), text.hidden_size, text.vocab_size);
        Ok(Tape { stack, x_final: x, read, logits, routes })
    }

    /// Run the first `depth` layers over one sequence for `probe` to read; no head, no backward state kept.
    pub(crate) fn read_layers(&self, tokens: &[u32], depth: usize, probe: &mut Probe<T>) -> Result<(), String> {
        self.layers(tokens, None, SavedPolicy::recompute_if(true), depth, probe).map(|_| ())
    }

    /// The weighted cross-entropy sum of `ex` and its logit gradient scaled by `1 / total_weight`.
    fn loss_rows(&self, ex: &Example, logits: &[T], total_weight: f64) -> (f64, Vec<T>) {
        let n = ex.tokens.len();
        let targets: Vec<Option<u32>> = (0..n).map(|t| ex.tokens.get(t + 1).copied()).collect();
        let weights: Vec<f64> = (0..n).map(|t| if t + 1 < n { ex.weight(t) } else { 0.0 }).collect();
        self.weighted_ce(logits, &targets, &weights, total_weight)
    }

    /// `sum_t w_t CE(logits_t, target_t)` over the positions with a target and a non-zero weight, and its logit
    /// gradient scaled by `1 / total_weight`.
    pub(crate) fn weighted_ce(&self, logits: &[T], targets: &[Option<u32>], weights: &[f64], total_weight: f64) -> (f64, Vec<T>) {
        let v = self.text.vocab_size;
        let mut dlogits = vec![T::ZERO; logits.len()];
        let mut sum = 0f64;
        for (t, (&target, &wt)) in targets.iter().zip(weights).enumerate() {
            let Some(target) = target.map(|t| t as usize).filter(|_| wt != 0.0) else { continue };
            let row = &logits[t * v..(t + 1) * v];
            let mx = row.iter().fold(f64::NEG_INFINITY, |m, x| m.max(x.to_f64()));
            let total: f64 = row.iter().map(|x| (x.to_f64() - mx).exp()).sum();
            sum += wt * (total.ln() + mx - row[target].to_f64());
            for (j, x) in row.iter().enumerate() {
                let p = (x.to_f64() - mx).exp() / total;
                dlogits[t * v + j] = T::from_f64((p - if j == target { 1.0 } else { 0.0 }) * wt / total_weight);
            }
        }
        (sum, dlogits)
    }

    /// The batch's loss and its gradient with respect to `wanted` (each a parameter of the view), replaying `replay`'s
    /// per-sequence choices when given.
    pub fn step(&self, batch: &[Example], wanted: &BTreeSet<String>, replay: Option<&[Routes]>, saved: SavedPolicy) -> Result<StepResult<T>, String> {
        if batch.is_empty() {
            return Err("qwen4exp train: an empty batch".into());
        }
        if replay.is_some_and(|r| r.len() != batch.len()) {
            return Err("qwen4exp train: one replayed route set per sequence".into());
        }
        for ex in batch {
            ex.validate(self.text.vocab_size)?;
        }
        let total_weight: f64 = batch.iter().map(|ex| (0..ex.tokens.len() - 1).map(|t| ex.weight(t)).sum::<f64>()).sum();
        if total_weight <= 0.0 {
            return Err("qwen4exp train: every prediction of the batch is masked".into());
        }
        let mut grads = self.w.zeros_like(wanted)?;
        let (mut loss, mut all_routes) = (0f64, Vec::with_capacity(batch.len()));
        for (i, ex) in batch.iter().enumerate() {
            let tape = self.forward(&ex.tokens, replay.map(|r| &r[i]), saved, &mut Probe::none())?;
            let (sum, dlogits) = self.loss_rows(ex, &tape.logits, total_weight);
            loss += sum / total_weight;
            self.backward(&ex.tokens, &tape, &dlogits, &mut grads, 0)?;
            all_routes.push(tape.routes);
        }
        Ok(StepResult { loss, grads, routes: all_routes })
    }

    /// The batch's loss alone (the finite-difference side of a gradient check).
    pub fn loss(&self, batch: &[Example], replay: Option<&[Routes]>) -> Result<f64, String> {
        Ok(self.step(batch, &BTreeSet::new(), replay, SavedPolicy::Keep)?.loss)
    }

    /// The logits `[n, vocab]` of one sequence (the comparison with the serving forward).
    pub fn logits(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        Ok(super::math::cast(&self.forward(tokens, None, SavedPolicy::Keep, &mut Probe::none())?.logits))
    }

    /// The backward of one sequence from `dlogits` down to the streams entering layer `floor`, whose gradient it
    /// returns (`[n, hc * hidden]`). The layers below `floor` are not run; at `0` the embedding's gradient is added too.
    pub(crate) fn backward(&self, tokens: &[u32], tape: &Tape<T>, dlogits: &[T], grads: &mut Grads<T>, floor: usize) -> Result<Vec<T>, String> {
        let text = self.text;
        let (d, n) = (text.hidden_size, tokens.len());
        let head = self.head_name();
        let dread = super::math::linear_bwd(&tape.read.read, self.w.get(head)?, dlogits, n, d, text.vocab_size, grads.slot(head));
        let mut dx = self.residual_backward("hyper_connection_mixer", &tape.x_final, &tape.read, &dread, &[], grads)?;
        let failure = std::cell::RefCell::new(None);
        tape.stack.rev_for_each(
            |layer, x| {
                if layer < floor {
                    return None;
                }
                let replay = Some((tape.routes.experts[layer].as_slice(), tape.routes.selections[layer].as_ref()));
                self.layer_forward(layer, tokens, x, replay).map(|(_, c)| c).map_err(|e| failure.borrow_mut().get_or_insert(e).clone()).ok()
            },
            |layer, cache| {
                if layer < floor || failure.borrow().is_some() {
                    return;
                }
                let result = cache.as_ref().ok_or_else(|| format!("qwen4exp train: layer {layer} was not rebuilt")).and_then(|c| self.layer_backward(layer, c, &dx, grads));
                match result {
                    Ok(g) => dx = g,
                    Err(e) => *failure.borrow_mut() = Some(e),
                }
            },
        );
        if let Some(e) = failure.into_inner() {
            return Err(e);
        }
        if floor == 0 {
            if let Some(s) = grads.slot("tok.weight") {
                let hc = text.hc.count;
                for (t, &id) in tokens.iter().enumerate() {
                    for g in 0..hc {
                        super::math::add_into(&mut s[id as usize * d..(id as usize + 1) * d], &dx[(t * hc + g) * d..(t * hc + g + 1) * d]);
                    }
                }
            }
        }
        Ok(dx)
    }
}
