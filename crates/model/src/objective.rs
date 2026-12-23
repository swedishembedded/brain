// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The `Objective` seam (self-improve roadmap P8): the one piece of the
//! training step loop that genuinely differs between plain causal-LM SFT
//! (`train::fit`), weighted/reward-driven training (`crates/rl`'s
//! `fit_weighted`), and future regimes (DPO, GRPO, distillation, replay).
//!
//! Everything else - LR schedule, grad accumulation and its averaging scale,
//! global-norm clipping, AdamW, resume, wall-clock checkpointing, eval
//! cadence, the final save - stays in one loop, owned by [`crate::train::fit_with`],
//! never by the objective, so it cannot drift between objectives the way the
//! five copy-pasted step loops this phase replaces already had (one of them,
//! `rl::fit_weighted`, had silently dropped the char-vocab save call).
//!
//! Swedish Embedded AB implements training-loop infrastructure that adds a
//! new training regime without copy-pasting the step loop, for teams whose
//! model roadmap outgrows a single fixed training recipe. If your team needs
//! expertise in composing training regimes (SFT, weighted/reward training,
//! preference optimization) over a shared execution engine, you can procure
//! our services by sending an email to info@swedishembedded.com.

use data::rng::Rng;

use crate::training::Unsupported;
use crate::Model;

/// What an objective decides about the optimiser step that follows its
/// [`Objective::micro_steps`]: the loop applies the accumulated gradients only
/// on [`StepVerdict::Apply`].
#[derive(Debug)]
pub enum StepVerdict {
    /// Take the AdamW step.
    Apply,
    /// Leave the weights and the optimiser state as they are: the step holds
    /// nothing to learn from (no training rows) or something that must not
    /// reach the weights (a non-finite loss or gradient). The run goes on.
    Skip(String),
    /// Stop the run with this error: skipping again would not help.
    Abort(std::io::Error),
}

/// Whether the run's next optimiser step has data, as an objective that is fed while it runs answers
/// ([`Objective::supply`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Supply {
    /// The next step's records are there: take it.
    Ready,
    /// The objective's stream has ended and every record of it was trained: the run is complete, short of
    /// [`crate::FitOpts::steps`].
    Finished,
    /// The run is to stop where it is, resumable (its feed was cancelled): as when
    /// [`crate::FitControl::on_step`] answers `false`.
    Stopped,
}

/// One training objective: the batch-drawing, forward/backward, and
/// (optional) eval/logging behavior that varies per training regime.
///
/// The seam is deliberately at the level of "one micro-step" (set batch,
/// forward, decide weights, backward), not "produce a `Batch`" - a
/// pairwise/grouped objective's per-token weights are a function of that
/// forward's own output (e.g. DPO/GRPO reading back per-token logprobs), so
/// a `Batch`-producing seam could not express them; a micro-step-producing
/// one can.
pub trait Objective<M: Model> {
    /// Short, stable identifier for this training regime (e.g. `"causal_lm"`,
    /// `"weighted_lm"`) - for logging and future run-provenance records.
    fn regime(&self) -> &'static str;

    /// One-time setup after the model is constructed, before the first
    /// [`Objective::micro_step`] - e.g. opting the model into weighted-loss
    /// support via [`crate::training::TokenObjectives::enable_weighted_loss`]. An objective that
    /// needs a capability the model lacks refuses here with [`Unsupported`], so
    /// the run fails at configuration time and not inside the step loop.
    fn prepare(&mut self, _model: &mut M) -> Result<(), Unsupported> {
        Ok(())
    }

    /// Refuse data this objective holds that `model` cannot take - a token id past the model's vocabulary, a
    /// row longer than its block - before any step is taken. Called once, after [`Self::prepare`] and before
    /// the first step (a resumed run included). The default accepts: an objective whose data is checked
    /// where it is read needs nothing here.
    fn check_data(&mut self, _model: &M) -> Result<(), std::io::Error> {
        Ok(())
    }

    /// The run is about to take its first step, `draws_done` RECORDS into its
    /// data (more than 0 on a resume: the steps completed times
    /// [`crate::train::FitOpts::grad_accum`] times
    /// [`crate::train::FitOpts::batch_size`]), seeded by `seed`: an objective
    /// that orders its data by epochs positions itself here, so a resumed run
    /// continues the order a straight run would have followed. An objective
    /// that draws its own batches of another size than `batch_size` divides by
    /// it, or the run sets `batch_size` to its batch (knowledge #576).
    fn begin(&mut self, _seed: u64, _draws_done: u64) {}

    /// Restrict this objective's training stream to one rank's shard of it:
    /// rank `rank` of `world` trains on record `n` exactly when
    /// `n % world == rank`, while every rank still consumes the whole stream
    /// so their positions stay aligned. The shards are disjoint and their
    /// union is that stream, which is what makes a data-parallel run average
    /// genuinely different gradients instead of repeating one rank's batch on
    /// every rank. Evaluation is never sharded.
    ///
    /// The default refuses: an objective whose batches come from somewhere
    /// other than a reproducible stream this seam can index (a rollout, a
    /// fixed replay buffer) cannot split one, and training it whole on every
    /// rank would silently duplicate the data rather than parallelise it.
    fn shard(&mut self, _rank: usize, _world: usize) -> Result<(), std::io::Error> {
        Err(std::io::Error::other("this training objective cannot split its batch stream across ranks"))
    }

    /// Draw the next batches from the data's domains in these proportions (a [`crate::runctl::RunControl`] update,
    /// applied at a step boundary). The default refuses: an objective whose stream has no weighted domains cannot
    /// honour one, and an update it refuses is recorded as refused, not silently ignored.
    fn set_domain_weights(&mut self, _weights: &[f32]) -> Result<(), String> {
        Err("this run's objective draws from no weighted domains".to_string())
    }

    /// Run exactly one micro-step: draw a batch, upload it via
    /// [`Model::set_batch`], forward, decide any per-position loss weights,
    /// and backward - returning the scalar loss [`Model::forward`] produced.
    /// Called once per grad-accumulation slot, and (with a throwaway `rng`)
    /// a few times before training starts to estimate the initial loss.
    fn micro_step(&mut self, model: &M, rng: &mut Rng) -> f32;

    /// `k` micro-steps of one optimiser step, their gradients accumulating:
    /// the summed loss. An objective whose batches a model can run
    /// overlapped ([`Model::accumulate_overlapped`]) overrides this.
    fn micro_steps(&mut self, model: &M, rng: &mut Rng, k: u32) -> f32 {
        (0..k).map(|_| self.micro_step(model, rng)).sum()
    }

    /// What the [`Self::micro_steps`] just run measured: the seconds its
    /// phases took and the tokens it accounted for
    /// ([`crate::StepWork`]). The loop asks once per step, right after the
    /// micro-steps, and reports the answer on [`crate::StepReport`] with the
    /// optimizer's own time added. Default: nothing measured, so only the
    /// optimizer phase is reported for this objective.
    fn step_work(&mut self) -> Option<crate::StepWork> {
        None
    }

    /// Whether the optimiser step after the [`Self::micro_steps`] just run
    /// may be taken. Asked once per step, after the gradients are accumulated
    /// and before they are applied. The default always applies, which is what
    /// every objective whose micro-steps always yield a gradient wants.
    fn step_verdict(&mut self) -> StepVerdict {
        StepVerdict::Apply
    }

    /// Whether the next step has data, asked before the first step and after each step's state was saved: an
    /// objective fed while the run goes on (a stream of records) waits here until a step's worth has arrived, its feed
    /// ended or it was stopped. Default: [`Supply::Ready`], an objective whose data is all there.
    fn supply(&mut self) -> Supply {
        Supply::Ready
    }

    /// The run's training state, with this objective's [`Self::cursor`], was written after step `completed`: what
    /// the objective trained up to that step survives a restart. Default: not interested.
    fn state_saved(&mut self, _completed: u32) {}

    /// How many optimiser updates the run has applied so far: reported before the first step (the
    /// count a resumed run continues from, 0 when fresh) and again after every step. It is the
    /// shared loop's count - a step this objective's [`Self::step_verdict`] allowed can still be
    /// skipped by the loop's update gate - so an objective that tracks "which policy the weights
    /// hold" (a version stamped on its rollouts, a moved-weights flag) must derive it from this
    /// and not from its own verdicts. Default: not interested.
    fn updates_applied(&mut self, _applied: u32) {}

    /// What the run has shown the model so far, cumulated over its steps ([`crate::exposure`]): asked after every
    /// step for [`crate::StepReport::exposure`]. Default: `None`, an objective that keeps no ledger.
    fn exposure(&self) -> Option<crate::exposure::Exposure> {
        None
    }

    /// The whole ledger at the end of the run, per document included, for [`crate::FitReport::exposure`]. Default:
    /// `None`.
    fn exposure_ledger(&self) -> Option<crate::exposure::ExposureLedger> {
        None
    }

    /// Where this objective is in a data stream it walks on its own - the position of a cycling
    /// dataset, the index of the next record a source is asked for - and any history it reports for
    /// the whole run (per-step statistics), as a value [`Self::restore_cursor`] puts back. The shared
    /// loop saves it with the exact-resume state, so a resumed run continues the stream an
    /// uninterrupted one would have followed and reports what that run would. `None` (the default)
    /// says the objective keeps no state of its own: its order is a function of the loop's batch
    /// generator and [`Self::begin`].
    fn cursor(&self) -> Option<serde_json::Value> {
        None
    }

    /// Put back a position [`Self::cursor`] returned. Called after [`Self::prepare`] and before
    /// [`Self::begin`] when a run resumes; an objective that cannot honour the value refuses.
    fn restore_cursor(&mut self, _cursor: &serde_json::Value) -> Result<(), std::io::Error> {
        Err(std::io::Error::other("this training objective keeps no stream position to restore"))
    }

    /// A loss on a training batch without differentiating it: what the
    /// estimate of the loss a run starts from is made of. Defaults to
    /// [`Self::micro_step`] (which differentiates, into gradients the first
    /// optimiser step zeroes first); an objective that can read its loss on
    /// the forward alone overrides it, since on a large model the backward
    /// is most of a step.
    fn loss_probe(&mut self, model: &M, rng: &mut Rng) -> f32 {
        self.micro_step(model, rng)
    }

    /// Forward-only evaluation loss averaged over `batches` held-out
    /// batches, or `None` if this objective has no eval split to report
    /// against (default: unsupported, so the training loop simply skips the
    /// periodic eval line).
    fn eval(&mut self, _model: &M, _rng: &mut Rng, _batches: u32) -> Option<f32> {
        None
    }

    /// Extra scalar metrics to print alongside the periodic eval line
    /// (default: none).
    fn metrics(&self) -> Vec<(&'static str, f32)> {
        Vec::new()
    }

    /// What the optimiser step just taken measured beyond its loss, as text for the end of its log line
    /// (default: nothing). Read from numbers the step already computed.
    fn step_log(&self) -> Option<String> {
        None
    }

    /// Char-tokenizer vocab to embed in the checkpoint via
    /// [`Model::save_with_itos`], if this objective's dataset carries one
    /// (default: none). The training loop always asks for this and always
    /// calls `save_with_itos` - never `save` - so no objective can silently
    /// forget to carry it, the way `rl::fit_weighted` used to.
    fn itos(&self) -> Option<&[char]> {
        None
    }

    /// The `(rows, block)` shape this objective's [`Model::set_batch`] calls
    /// will actually upload, for a caller that CONSTRUCTS the model on the
    /// objective's behalf rather than being handed one already sized (today:
    /// `rl::improve::cycle`). `None` (the default) means "one row at the
    /// checkpoint's own block size" - what every rollout-driven objective
    /// here uploads, and what those callers hardcoded before this existed.
    ///
    /// This is not a preference the caller may override: a model built for
    /// `b` rows has a token buffer of exactly `b * t` elements, and uploading
    /// a differently-sized batch into it either overruns the buffer or leaves
    /// stale rows in the forward - a silent wrong-loss, not a crash. So the
    /// objective, which is the only thing that knows what it uploads, is what
    /// declares it.
    fn batch_shape(&self) -> Option<(u32, u32)> {
        None
    }
}

/// Forwarding impl so a caller that must pick between two structurally
/// DIFFERENT concrete objectives at runtime can still feed the one seam every
/// consumer offers: [`crate::train::fit_with`] (and everything layered on it)
/// takes `O: Objective<M>` BY VALUE and is monomorphized per call site, so a
/// runtime choice has to be erased into a single type first. `Box<dyn
/// Objective<M> + '_>` is that type, and this impl is what makes it usable.
///
/// `?Sized` so it covers both the trait object and an ordinary boxed concrete
/// objective. The non-`'static` case is load-bearing rather than incidental:
/// an objective is free to BORROW its environment (`rl`'s GRPO objective
/// borrows the curriculum it draws tasks from), so pinning this to `'static`
/// would exclude exactly the objectives a runtime choice is usually between.
///
/// It lives here, next to the trait, because it has to: `Box` is
/// `#[fundamental]`, so the same impl written in a downstream crate would
/// unwrap to a blanket impl of a foreign trait for a foreign type and violate
/// the orphan rule.
impl<M: Model, O: Objective<M> + ?Sized> Objective<M> for Box<O> {
    fn regime(&self) -> &'static str {
        (**self).regime()
    }
    fn prepare(&mut self, model: &mut M) -> Result<(), Unsupported> {
        (**self).prepare(model)
    }
    fn check_data(&mut self, model: &M) -> Result<(), std::io::Error> {
        (**self).check_data(model)
    }
    fn begin(&mut self, seed: u64, draws_done: u64) {
        (**self).begin(seed, draws_done)
    }
    fn shard(&mut self, rank: usize, world: usize) -> Result<(), std::io::Error> {
        (**self).shard(rank, world)
    }
    fn micro_step(&mut self, model: &M, rng: &mut Rng) -> f32 {
        (**self).micro_step(model, rng)
    }
    fn micro_steps(&mut self, model: &M, rng: &mut Rng, k: u32) -> f32 {
        (**self).micro_steps(model, rng, k)
    }
    fn step_verdict(&mut self) -> StepVerdict {
        (**self).step_verdict()
    }
    fn updates_applied(&mut self, applied: u32) {
        (**self).updates_applied(applied)
    }
    fn exposure(&self) -> Option<crate::exposure::Exposure> {
        (**self).exposure()
    }
    fn exposure_ledger(&self) -> Option<crate::exposure::ExposureLedger> {
        (**self).exposure_ledger()
    }
    fn supply(&mut self) -> Supply {
        (**self).supply()
    }
    fn state_saved(&mut self, completed: u32) {
        (**self).state_saved(completed)
    }
    fn cursor(&self) -> Option<serde_json::Value> {
        (**self).cursor()
    }
    fn restore_cursor(&mut self, cursor: &serde_json::Value) -> Result<(), std::io::Error> {
        (**self).restore_cursor(cursor)
    }
    fn loss_probe(&mut self, model: &M, rng: &mut Rng) -> f32 {
        (**self).loss_probe(model, rng)
    }
    fn eval(&mut self, model: &M, rng: &mut Rng, batches: u32) -> Option<f32> {
        (**self).eval(model, rng, batches)
    }
    fn metrics(&self) -> Vec<(&'static str, f32)> {
        (**self).metrics()
    }
    fn step_log(&self) -> Option<String> {
        (**self).step_log()
    }
    fn itos(&self) -> Option<&[char]> {
        (**self).itos()
    }
    fn batch_shape(&self) -> Option<(u32, u32)> {
        (**self).batch_shape()
    }
}

/// A borrowed objective drives a run too, so the caller keeps it afterwards
/// and can read what it recorded (statistics, logs) once the run is over.
impl<M: Model, O: Objective<M> + ?Sized> Objective<M> for &mut O {
    fn regime(&self) -> &'static str {
        (**self).regime()
    }
    fn prepare(&mut self, model: &mut M) -> Result<(), Unsupported> {
        (**self).prepare(model)
    }
    fn check_data(&mut self, model: &M) -> Result<(), std::io::Error> {
        (**self).check_data(model)
    }
    fn begin(&mut self, seed: u64, draws_done: u64) {
        (**self).begin(seed, draws_done)
    }
    fn shard(&mut self, rank: usize, world: usize) -> Result<(), std::io::Error> {
        (**self).shard(rank, world)
    }
    fn micro_step(&mut self, model: &M, rng: &mut Rng) -> f32 {
        (**self).micro_step(model, rng)
    }
    fn micro_steps(&mut self, model: &M, rng: &mut Rng, k: u32) -> f32 {
        (**self).micro_steps(model, rng, k)
    }
    fn step_verdict(&mut self) -> StepVerdict {
        (**self).step_verdict()
    }
    fn updates_applied(&mut self, applied: u32) {
        (**self).updates_applied(applied)
    }
    fn exposure(&self) -> Option<crate::exposure::Exposure> {
        (**self).exposure()
    }
    fn exposure_ledger(&self) -> Option<crate::exposure::ExposureLedger> {
        (**self).exposure_ledger()
    }
    fn supply(&mut self) -> Supply {
        (**self).supply()
    }
    fn state_saved(&mut self, completed: u32) {
        (**self).state_saved(completed)
    }
    fn cursor(&self) -> Option<serde_json::Value> {
        (**self).cursor()
    }
    fn restore_cursor(&mut self, cursor: &serde_json::Value) -> Result<(), std::io::Error> {
        (**self).restore_cursor(cursor)
    }
    fn loss_probe(&mut self, model: &M, rng: &mut Rng) -> f32 {
        (**self).loss_probe(model, rng)
    }
    fn eval(&mut self, model: &M, rng: &mut Rng, batches: u32) -> Option<f32> {
        (**self).eval(model, rng, batches)
    }
    fn metrics(&self) -> Vec<(&'static str, f32)> {
        (**self).metrics()
    }
    fn step_log(&self) -> Option<String> {
        (**self).step_log()
    }
    fn itos(&self) -> Option<&[char]> {
        (**self).itos()
    }
    fn batch_shape(&self) -> Option<(u32, u32)> {
        (**self).batch_shape()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::HashMap;

    use super::*;
    use crate::{Batch, ModelConfig};

    #[derive(Clone)]
    struct NullCfg;
    impl ModelConfig for NullCfg {
        fn param_list(&self) -> Vec<(String, usize)> {
            Vec::new()
        }
        fn to_json(&self) -> serde_json::Value {
            serde_json::json!({})
        }
        fn from_json(_v: &serde_json::Value) -> Self {
            NullCfg
        }
        fn vocab(&self) -> u32 {
            0
        }
        fn block_size(&self) -> u32 {
            0
        }
        fn finalize_for_dataset(self, _v: u32, _b: u32) -> Self {
            self
        }
    }

    /// A `Model` that computes nothing: this test is about the OBJECTIVE
    /// seam's type plumbing, and a real model would only add GPU cost to a
    /// question no arithmetic is involved in.
    struct NullModel;
    impl Model for NullModel {
        type Config = NullCfg;
        fn new(_cfg: NullCfg, _b: u32, _t: u32, _init: &HashMap<String, Vec<f32>>) -> Self {
            NullModel
        }
        fn init_weights(_cfg: &NullCfg, _seed: u64) -> HashMap<String, Vec<f32>> {
            HashMap::new()
        }
        fn config(&self) -> &NullCfg {
            &NullCfg
        }
        fn set_batch(&self, _b: Batch) {}
        fn forward(&self) -> f32 {
            0.0
        }
        fn backward(&self) {}
        fn zero_grads(&self) {}
        fn adamw_step(&self, _t: u32, _lr: f32, _wd: f32, _adam: crate::Adam, _clip: Option<f32>, _extra_scale: f32) {}
        fn poll_wait(&self) {}
        fn param_names(&self) -> Vec<String> {
            Vec::new()
        }
        fn read_weight(&self, _name: &str) -> Vec<f32> {
            Vec::new()
        }
        fn write_weight(&self, _name: &str, _data: &[f32]) {}
        fn read_grad(&self, _name: &str) -> Vec<f32> {
            Vec::new()
        }
        fn logits_all(&self, _tokens: &[u32]) -> Option<Vec<f32>> {
            None
        }
        fn save(&self, _path: &str) {}
        fn config_json(&self) -> serde_json::Value {
            serde_json::json!({})
        }
    }

    /// An objective that BORROWS - i.e. is not `'static` - the way a
    /// GRPO objective borrows the curriculum it draws its tasks from.
    struct Borrowing<'a> {
        calls: &'a Cell<u32>,
        itos: Vec<char>,
    }
    impl<M: Model> Objective<M> for Borrowing<'_> {
        fn regime(&self) -> &'static str {
            "borrowing"
        }
        fn prepare(&mut self, _model: &mut M) -> Result<(), Unsupported> {
            self.calls.set(self.calls.get() + 100);
            Ok(())
        }
        fn micro_step(&mut self, _model: &M, _rng: &mut Rng) -> f32 {
            self.calls.set(self.calls.get() + 1);
            self.calls.get() as f32
        }
        fn eval(&mut self, _model: &M, _rng: &mut Rng, _batches: u32) -> Option<f32> {
            Some(-1.0)
        }
        fn metrics(&self) -> Vec<(&'static str, f32)> {
            vec![("calls", self.calls.get() as f32)]
        }
        fn itos(&self) -> Option<&[char]> {
            Some(&self.itos)
        }
        fn batch_shape(&self) -> Option<(u32, u32)> {
            Some((7, 11))
        }
    }

    /// An objective that overrides nothing - the shape every rollout-driven
    /// objective in this repo has, and the one whose defaults a boxed choice
    /// must not change.
    struct Plain;
    impl<M: Model> Objective<M> for Plain {
        fn regime(&self) -> &'static str {
            "plain"
        }
        fn micro_step(&mut self, _model: &M, _rng: &mut Rng) -> f32 {
            0.5
        }
    }

    struct Driven {
        regime: &'static str,
        loss: f32,
        eval: Option<f32>,
        metrics: Vec<(&'static str, f32)>,
        itos: Option<Vec<char>>,
    }

    /// The shape every consumer of this seam has: generic over `O`, taking it
    /// BY VALUE. If `Box<dyn Objective<M> + '_>` does not itself implement
    /// `Objective<M>`, a runtime choice between two objectives cannot reach
    /// this function at all.
    fn drive<M: Model, O: Objective<M>>(model: &mut M, mut obj: O) -> Driven {
        obj.prepare(model).unwrap();
        let mut rng = Rng::new(data::rng::random_seed());
        let loss = obj.micro_step(model, &mut rng);
        let eval = obj.eval(model, &mut rng, 1);
        Driven { regime: obj.regime(), loss, eval, metrics: obj.metrics(), itos: obj.itos().map(|s| s.to_vec()) }
    }

    #[test]
    fn a_boxed_non_static_trait_object_is_itself_an_objective_and_forwards_every_method() {
        let calls = Cell::new(0u32);
        let mut model = NullModel;
        // The erasure a runtime regime choice needs: a borrowing objective,
        // boxed as `dyn Objective<M> + '_` (NOT `'static`), handed to a
        // by-value generic consumer.
        let boxed: Box<dyn Objective<NullModel> + '_> = Box::new(Borrowing { calls: &calls, itos: vec!['x', 'y'] });
        let d = drive(&mut model, boxed);
        assert_eq!(d.regime, "borrowing", "regime() must forward to the inner objective, not report the box");
        assert_eq!(calls.get(), 101, "prepare() and micro_step() must both reach the inner objective exactly once");
        assert_eq!(d.loss, 101.0);
        assert_eq!(d.eval, Some(-1.0));
        assert_eq!(d.metrics, vec![("calls", 101.0)]);
        assert_eq!(d.itos, Some(vec!['x', 'y']), "itos() must forward, or a boxed objective would silently drop the checkpoint's char vocab");
        let shape: Box<dyn Objective<NullModel> + '_> = Box::new(Borrowing { calls: &calls, itos: Vec::new() });
        assert_eq!(shape.batch_shape(), Some((7, 11)), "batch_shape() must forward, or a boxed objective would be handed a model sized for the wrong batch");
    }

    /// The same impl must also cover an ordinary boxed CONCRETE objective
    /// (`Box<Anchor>`, not `Box<dyn _>`), which is what the `?Sized` bound
    /// buys - without it a caller boxing a concrete arm would not compile.
    #[test]
    fn a_boxed_concrete_objective_is_also_an_objective() {
        let calls = Cell::new(0u32);
        let mut model = NullModel;
        let boxed: Box<Borrowing> = Box::new(Borrowing { calls: &calls, itos: Vec::new() });
        let d = drive(&mut model, boxed);
        assert_eq!(d.regime, "borrowing");
        assert_eq!(d.itos, Some(Vec::new()));
    }

    /// Boxing must not change an objective's DEFAULTS either: the callers that
    /// build a model from `batch_shape` reproduce their old hardcoded one-row
    /// shape only as long as an unoverridden objective still answers `None`,
    /// boxed or not.
    #[test]
    fn boxing_preserves_the_defaults_an_objective_did_not_override() {
        let plain = Plain;
        assert_eq!(Objective::<NullModel>::batch_shape(&plain), None);
        assert_eq!(Objective::<NullModel>::itos(&plain), None);
        let boxed: Box<dyn Objective<NullModel>> = Box::new(Plain);
        assert_eq!(boxed.batch_shape(), None, "a boxed default must stay None, or every GRPO-shaped call site silently changes model shape");
        assert_eq!(boxed.itos(), None);
        assert_eq!(boxed.metrics(), Vec::new());
        assert_eq!(boxed.regime(), "plain");
    }
}
