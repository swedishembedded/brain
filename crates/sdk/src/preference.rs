// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements preference fine-tuning of chat models on a
// product's own reviewed answers for its clients. If your team needs
// expertise in preference optimization (DPO) and its evaluation, you can
// procure our services by sending an email to info@swedishembedded.com.

//! [`PreferenceFineTune`]: LoRA fine-tuning of a Qwen3 chat model by direct
//! preference optimization (DPO) on `generic-preference-v1` pairs, and
//! [`score_preference`]: the held-out measurement of how much more the tuned
//! model prefers the chosen answers than the base does.
//!
//! ```no_run
//! # fn main() -> brain::Result<()> {
//! let outcome = brain::PreferenceFineTune::from_pretrained("/models/qwen3-0.6b/model.brain.safetensors")
//!     .dataset("pairs.jsonl")
//!     .held_out("held_out_pairs.jsonl")
//!     .out_dir("runs/prefs-1")
//!     .steps(200)
//!     .run()?;
//! if let Some(score) = outcome.held_out_score {
//!     println!("held-out accuracy {:?}, mean margin {:?}", score.accuracy, score.mean_margin);
//! }
//! # Ok(()) }
//! ```
//!
//! **The objective.** By default standard DPO (`.loss` takes IPO, SimPO or ORPO instead, `rl::objective::dpo::PairLoss`;
//! the reference-free ones score no reference): per pair, `-log sigmoid(beta * ((log
//! pi(chosen) - log ref(chosen)) - (log pi(rejected) - log ref(rejected))))`,
//! each log-probability summed over the candidate's own assistant-turn tokens
//! (the positions [`crate::ChatFineTune`] would supervise). The reference is
//! the model the run starts from - the base, or the base plus the adapter
//! passed to [`PreferenceFineTune::continue_from`] - frozen: it is scored once
//! per pair before the first step and never again, so no second model is held
//! during training. It trains through `rl::objective::dpo::Dpo` over
//! `model::fit_controlled`, the one training loop, one pair per step.
//!
//! Everything else is [`crate::ChatFineTune`]'s contract: the dataset is
//! validated against the base's own tokenizer and chat template
//! ([`crate::validate_preference_dataset_for`]) before a device is claimed,
//! progress and cancellation go through [`crate::CancelToken`], a cancelled
//! run resumes exactly, and the exported adapter's card records its training
//! provenance, including the base's digest.

use std::path::{Path, PathBuf};

use data::chat_template::ChatTemplate;
use data::preference::EncodedTurn;
use data::qwen_tokenizer::QwenBpe;

use crate::chat_trainer::{ChatEntry, PreferenceJob};
use crate::finetune::{base_digest, block_for, digest, fit_opts, lora_shape, resolve_seed, tokenizer_and_template, utf8};
use model::training::Capability;

use crate::{CancelToken, Device, Error, FineTuneProgress, FineTuneStatus, Result};

const STATE_FILE: &str = "train.state";
const ADAPTER_FILE: &str = "adapter.safetensors";
const RECORD_FILE: &str = "training.json";

/// The DPO temperature used when [`PreferenceFineTune::beta`] is not called:
/// the conventional DPO default.
pub const DEFAULT_DPO_BETA: f32 = 0.1;

/// The weight of the anchor on the chosen answer when [`PreferenceFineTune::nll_weight`] is not called: none, plain
/// DPO.
pub const DEFAULT_DPO_NLL_WEIGHT: f32 = 0.0;

/// Whether each candidate's reasoning is trained on when [`PreferenceFineTune::keep_reasoning`] is not called.
pub const DEFAULT_DPO_KEEP_REASONING: bool = false;

/// The rows one step holds: the chosen and the rejected candidate of a pair share one forward.
pub const PAIR_ROWS: u32 = 2;

/// A DPO LoRA fine-tune of a Qwen3 chat model. See this module's doc.
#[derive(Clone, Debug)]
pub struct PreferenceFineTune {
    base: String,
    /// The architecture named by [`Self::arch`]; unnamed, the base's own config tells it (`qwen3` where it does not).
    arch: Option<String>,
    models_dir: Option<String>,
    dataset: Option<PathBuf>,
    held_out: Option<PathBuf>,
    continue_from: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    adapter_id: Option<String>,
    rank: Option<u32>,
    alpha: Option<f32>,
    beta: f32,
    loss: rl::objective::dpo::PairLoss,
    nll_weight: f32,
    grad_accum: u32,
    strict_updates: bool,
    beta_ablation: bool,
    stages: u32,
    native_sparse: Option<model::NativeSparse>,
    keep_reasoning: bool,
    steps: u32,
    lr: f32,
    seed: Option<u64>,
    max_block: Option<u32>,
    checkpoint_every: u32,
    resume_state: Option<PathBuf>,
    cycle: u64,
    device: Device,
    /// The caller has scoped this thread to its device ([`PreferenceFineTune::placed`]).
    placed: bool,
    /// What each step's backward keeps of its forward ([`PreferenceFineTune::activations`]); `None` is the base's own.
    activations: Option<model::saved::SavedPolicy>,
    base_format: Option<String>,
    /// This run as one rank of a data-parallel group ([`PreferenceFineTune::data_parallel`]).
    parallel: Option<crate::DataParallel>,
}

impl PreferenceFineTune {
    /// A preference fine-tune of `base`, resolved like
    /// [`crate::ChatFineTune::from_pretrained`]'s; the tokenizer and chat
    /// template are read from the checkpoint's directory.
    pub fn from_pretrained(base: impl Into<String>) -> PreferenceFineTune {
        PreferenceFineTune {
            base: base.into(),
            arch: None,
            models_dir: None,
            dataset: None,
            held_out: None,
            continue_from: None,
            out_dir: None,
            adapter_id: None,
            rank: None,
            alpha: None,
            beta: DEFAULT_DPO_BETA,
            loss: rl::objective::dpo::PairLoss::Dpo,
            nll_weight: DEFAULT_DPO_NLL_WEIGHT,
            grad_accum: 1,
            strict_updates: false,
            beta_ablation: false,
            stages: 0,
            native_sparse: None,
            keep_reasoning: DEFAULT_DPO_KEEP_REASONING,
            steps: 100,
            lr: crate::finetune::DEFAULT_LORA_LR,
            seed: None,
            max_block: None,
            checkpoint_every: 0,
            resume_state: None,
            cycle: 0,
            device: Device::default(),
            placed: false,
            activations: None,
            base_format: None,
            parallel: None,
        }
    }

    /// Train as one rank of a data-parallel group ([`crate::DataParallel`]), as [`crate::ChatFineTune::data_parallel`]
    /// does: every rank runs this fine-tune with the same settings and the same [`Self::seed`], each on its own card,
    /// trains on its own shard of the pairs (rank `r` of `world` trains the `n`-th pair drawn when `n % world == r`,
    /// so a step of `world` ranks trains the pairs one rank accumulating `world` would), and every step's gradients
    /// are reduced over the group, so the ranks' adapters stay byte-identical. Each rank scores the frozen reference of
    /// every pair (any of them can be drawn on any rank); rank 0 alone scores the exported adapter, the other ranks'
    /// outcomes carry no score.
    pub fn data_parallel(mut self, rank: crate::DataParallel) -> Self {
        self.parallel = Some(rank);
        self
    }

    /// Hold the frozen base in the named format (`f32`, `bf16`, `int8`, `nf4`, `fp8`; default
    /// `f32`): the policy trains its adapter over that base, the starting policy being the
    /// reference. A format the architecture's trainer does not hold is refused naming the
    /// architecture and the formats it does. An architecture that scores pairs from the exported
    /// adapter (qwen3) scores them on the fp32 base.
    pub fn base_format(mut self, spec: impl Into<String>) -> Self {
        self.base_format = Some(spec.into());
        self
    }

    /// The architecture of the base (a `brain_arch` id). Unnamed, the base's own `config.json` tells it, as
    /// [`crate::ChatFineTune`]'s does, and `qwen3` is the architecture of a checkpoint with none.
    /// Looked up in the same registry as [`crate::study::DocumentStudy`]; an
    /// architecture without a chat fine-tuner or without token objectives (DPO needs them) is refused before anything is read.
    pub fn arch(mut self, id: impl Into<String>) -> Self {
        self.arch = Some(id.into());
        self
    }

    /// The models directory a `vendor/repo` base resolves in.
    pub fn models_dir(mut self, dir: impl Into<String>) -> Self {
        self.models_dir = Some(dir.into());
        self
    }

    /// The `generic-preference-v1` pairs to train on (required).
    pub fn dataset(mut self, path: impl Into<PathBuf>) -> Self {
        self.dataset = Some(path.into());
        self
    }

    /// Pairs to score the tuned adapter on, never trained on. Without it the
    /// outcome's held-out score is `None`.
    pub fn held_out(mut self, path: impl Into<PathBuf>) -> Self {
        self.held_out = Some(path.into());
        self
    }

    /// Continue training this adapter instead of starting a fresh one. Base
    /// plus this adapter is then the frozen reference; its rank and alpha are
    /// the run's, and its digest is recorded as the new adapter's parent.
    pub fn continue_from(mut self, adapter: impl Into<PathBuf>) -> Self {
        self.continue_from = Some(adapter.into());
        self
    }

    /// Where the adapter, its training record and any resume state go
    /// (required). One directory per run.
    pub fn out_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.out_dir = Some(dir.into());
        self
    }

    /// The id written on the adapter's card (default `<base id>:local:dpo:latest`).
    pub fn adapter_id(mut self, id: impl Into<String>) -> Self {
        self.adapter_id = Some(id.into());
        self
    }

    /// LoRA rank (default 8, or a continued adapter's own; a different one is
    /// refused).
    pub fn rank(mut self, rank: u32) -> Self {
        self.rank = Some(rank);
        self
    }

    /// LoRA alpha (default `2 * rank`, or a continued adapter's own).
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = Some(alpha);
        self
    }

    /// The DPO temperature `beta` scaling the reference-normalized margin
    /// inside the sigmoid (default [`DEFAULT_DPO_BETA`]).
    pub fn beta(mut self, beta: f32) -> Self {
        self.beta = beta;
        self
    }

    /// The loss of a pair (default [`rl::objective::dpo::PairLoss::Dpo`]): DPO, IPO, or the reference-free SimPO and
    /// ORPO, which score no reference (`beta` is each loss's own scale: SimPO's `beta`, ORPO's `lambda`).
    pub fn loss(mut self, loss: rl::objective::dpo::PairLoss) -> Self {
        self.loss = loss;
        self
    }

    /// Allow a `beta` that is zero or negative. Such a run removes or reverses the preference, so it is refused
    /// unless it is asked for as an ablation control.
    pub fn beta_ablation(mut self, allow: bool) -> Self {
        self.beta_ablation = allow;
        self
    }

    /// Weight of an anchor on the chosen answer: its mean negative
    /// log-likelihood is added to the DPO loss (default 0, plain DPO). DPO
    /// alone can lower the probability of both answers while widening the
    /// margin between them; the anchor keeps the chosen one from falling.
    pub fn nll_weight(mut self, weight: f32) -> Self {
        self.nll_weight = weight;
        self
    }

    /// Pairs summed into each optimizer step (default 1), the effective
    /// batch size. One pair per update is a noisy gradient for a preference
    /// objective.
    /// Cut the model into exactly this many pipeline stages (default 0: one stage when a device holds it, else the
    /// fewest that fit the selected cards). An architecture whose trainer lays itself out refuses a count by name.
    pub fn stages(mut self, stages: u32) -> Self {
        self.stages = stages;
        self
    }

    /// Train the global-attention layers with native sparse attention (N-LSA); see
    /// [`crate::ChatFullFineTune::native_sparse_attention`].
    pub fn native_sparse_attention(mut self, cfg: model::lsa::LsaConfig, long_range: bool) -> Self {
        self.native_sparse = Some(model::NativeSparse { cfg, long_range });
        self
    }

    /// Abort the run at the first optimiser step whose loss or gradient is not finite, instead of skipping
    /// it and going on (the default skips up to two in a row and aborts on the third). The weights are left as
    /// they were either way: a non-finite value never reaches them.
    pub fn strict_updates(mut self, strict: bool) -> Self {
        self.strict_updates = strict;
        self
    }

    pub fn grad_accum(mut self, pairs: u32) -> Self {
        self.grad_accum = pairs;
        self
    }

    /// Train on the reasoning of each candidate (default off). A reasoning
    /// model's template drops a closed think block from the assistant turns it
    /// renders as history, which is how every candidate is rendered here; with
    /// this set the block is kept, so a model that is asked from an empty
    /// closed block trains on exactly that form. See
    /// [`crate::ChatFineTune::keep_reasoning`].
    pub fn keep_reasoning(mut self, on: bool) -> Self {
        self.keep_reasoning = on;
        self
    }

    /// Optimizer steps, one pair each (default 100). The first fifth warms
    /// the rate up, and it decays over all of them.
    pub fn steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }

    /// Peak learning rate (default 3e-4); it decays to a tenth of this.
    pub fn lr(mut self, lr: f32) -> Self {
        self.lr = lr;
        self
    }

    /// Seeds the fresh adapter's initialisation and the pair order. Unset, a
    /// run continuing a saved state takes that state's seed and any other
    /// draws a random one; [`PreferenceFineTuneOutcome::seed`] and the
    /// training record carry the seed used, and passing it reproduces the run.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// The longest training row allowed. Rows are sized to the longest
    /// candidate; a pair with a longer one is refused by name rather than
    /// trained on truncated.
    pub fn max_block(mut self, tokens: u32) -> Self {
        self.max_block = Some(tokens);
        self
    }

    /// Also save the resume state every this-many steps (default 0: only when
    /// cancelled).
    pub fn checkpoint_every(mut self, steps: u32) -> Self {
        self.checkpoint_every = steps;
        self
    }

    /// Exact resume through this training-state file instead of `<out_dir>/train.state`: a caller whose out
    /// directory does not outlive the run (a job's private directory) keeps the state where it survives. A stopped
    /// run continues from it, to the adapter an uninterrupted run exports; a state of another run is refused.
    pub fn resume_state(mut self, path: impl Into<PathBuf>) -> Self {
        self.resume_state = Some(path.into());
        self
    }

    /// The caller's loop iteration this run belongs to, recorded in the
    /// adapter's training provenance (default 0).
    pub fn cycle(mut self, cycle: u64) -> Self {
        self.cycle = cycle;
        self
    }

    /// What each step's backward keeps of its forward: every layer's activations or only each layer's input, recomputed
    /// in the backward ([`model::saved::SavedPolicy`]). Unset, the base decides (Qwen3 always recomputes); a choice the
    /// base cannot run fails the run by name before the first step.
    pub fn activations(mut self, policy: model::saved::SavedPolicy) -> Self {
        self.activations = Some(policy);
        self
    }

    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    /// Run on the device this thread is already scoped to (`gpu_core::devices::with_gpu`, or the host tier), the
    /// way a residency-managed workload is: the process owns the device selection and other models are being
    /// served from it, so the run neither resolves [`Self::device`] nor publishes a selection of its own.
    pub fn placed(mut self, on: bool) -> Self {
        self.placed = on;
        self
    }

    /// The tier a placed run holds its frozen base at when none was named: the one [`crate::ChatFineTune`] picks for
    /// the card this thread is scoped to (`None`, the host tier, where there is none), sized for the two rows of a
    /// pair. A run that is not placed holds it in fp32, as it always did.
    fn placed_base_tier(&self, arch: &str, block: u32) -> Result<String> {
        let card_bytes = gpu_core::devices::current_gpu().and_then(|index| gpu_core::devices::gpus().iter().find(|d| d.index == index)).map(|d| d.identity.vram_bytes);
        let mut sizing = crate::ChatFineTune::from_pretrained(self.base.as_str()).arch(arch);
        if let Some(dir) = &self.models_dir {
            sizing = sizing.models_dir(dir.as_str());
        }
        Ok(sizing.footprint(block.saturating_mul(PAIR_ROWS), card_bytes)?.base_tier)
    }

    /// Run to completion.
    pub fn run(&self) -> Result<PreferenceFineTuneOutcome> {
        self.run_with(&CancelToken::default(), |_| {})
    }

    /// Run, reporting every optimizer step to `on_progress` (its loss is
    /// that step's DPO loss) and stopping at the next step boundary once
    /// `cancel` fires. A cancelled run exports no adapter; it leaves its
    /// resume state, and running the same fine-tune again continues it.
    pub fn run_with(&self, cancel: &CancelToken, mut on_progress: impl FnMut(&FineTuneProgress)) -> Result<PreferenceFineTuneOutcome> {
        let store_root = loader::model_dir::resolve(self.models_dir.as_deref());
        let (weights, model_dir, base_id) = loader::model_dir::resolve_base(&self.base, store_root.as_deref()).map_err(Error::ModelNotFound)?;
        let arch = match self.arch.as_deref() {
            Some(named) => crate::study::arch(named)?,
            None => crate::study::arch_of_checkpoint(&model_dir).map_or_else(|| crate::study::arch("qwen3"), Ok)?,
        };
        arch.require(Capability::ChatFineTune)?;
        arch.require(Capability::TokenObjectives)?;
        let chat = arch.chat.ok_or_else(|| Error::Unsupported(model::training::Unsupported::new(arch.id, Capability::ChatFineTune)))?;
        if self.native_sparse.is_some() && !chat.native_sparse {
            return Err(Error::InvalidRequest("PreferenceFineTune: native sparse attention training is not available for this architecture".to_string()));
        }
        if self.stages > 0 && !chat.pipelined {
            return Err(Error::Backend(format!("{}: {} stages asked for, and this architecture's trainer lays itself out over the cards and takes no stage count", "PreferenceFineTune", self.stages)));
        }
        let dataset = self.dataset.as_deref().ok_or_else(|| Error::MissingArgument("PreferenceFineTune: no dataset; call .dataset(path)".to_string()))?;
        let out_dir = self.out_dir.as_deref().ok_or_else(|| Error::MissingArgument("PreferenceFineTune: no out directory; call .out_dir(path)".to_string()))?;
        if !(self.nll_weight.is_finite() && self.nll_weight >= 0.0) {
            return Err(Error::InvalidRequest(format!("PreferenceFineTune: nll_weight must be zero or positive, got {}", self.nll_weight)));
        }
        if self.grad_accum == 0 {
            return Err(Error::InvalidRequest("PreferenceFineTune: grad_accum must be at least 1".to_string()));
        }
        // The cheap numeric refusals first, before the base is read; the plan below re-checks them with the row length.
        rl::objective::dpo::DpoConfig { beta: self.beta, seq_len: 2, nll_weight: self.nll_weight, beta_ablation: self.beta_ablation, loss: self.loss }
            .validate()
            .map_err(|why| Error::InvalidRequest(format!("PreferenceFineTune: invalid dpo configuration: {why}")))?;
        // Every file is checked against the base's own template before a
        // device is claimed.
        let (tok, tmpl) = tokenizer_and_template(&model_dir)?;
        let render = data::chat::RenderOpts { keep_reasoning: self.keep_reasoning };
        let train = encode_checked(dataset, &tok, &tmpl, self.max_block, render)?;
        let held_out = self.held_out.as_deref().map(|path| encode_checked(path, &tok, &tmpl, None, render)).transpose()?;
        let block = block_for(longest(&train), self.max_block)?;
        // Held-out pairs may repeat training pairs on purpose, to measure fit: they are scored as given, and the run
        // says how many it also trains on.
        let pair_key = |(c, r): &(EncodedTurn, EncodedTurn)| (c.ids.clone(), c.mask.clone(), r.ids.clone(), r.mask.clone());
        let held_out_repeats = held_out.as_ref().map(|pairs| crate::finetune::repeated(pairs.iter().map(pair_key), &train.iter().map(pair_key).collect()));
        let base_format = match self.base_format.as_deref() {
            Some(spec) => chat.lora_bases.parse(spec).map_err(Error::Backend)?,
            None if self.placed => chat.lora_bases.parse(&self.placed_base_tier(arch.id, block)?).map_err(Error::Backend)?,
            None => gpu_core::select::Dtype::F32,
        };
        let base_tiers = model::ops::TierPolicy::uniform(base_format);
        let (rank, alpha, parent) = lora_shape(self.continue_from.as_deref(), self.rank, self.alpha, Default::default())?;
        let seq_len = block as usize;
        let packed = train
            .iter()
            .enumerate()
            .map(|(i, (c, r))| rl::objective::dpo::PackedPair::from_masked(seq_len, (&c.ids, &c.mask), (&r.ids, &r.mask)).map_err(|e| Error::Backend(format!("{}: record {}: {e}", dataset.display(), i + 1))))
            .collect::<Result<Vec<_>>>()?;

        let gpus: Vec<u32> = if self.placed { gpu_core::devices::current_gpu().into_iter().collect() } else { crate::device::resolve(&self.device)?.gpus };
        let ran_on = crate::data_parallel::place_rank("PreferenceFineTune", self.parallel.as_ref(), self.seed, &gpus)?;

        let state_path = self.resume_state.clone().unwrap_or_else(|| out_dir.join(STATE_FILE));
        let seed = resolve_seed(self.seed, Some(&state_path))?;
        // Both rows of a pair share one forward.
        let requested = model::FitOpts { batch_size: PAIR_ROWS, grad_accum: self.grad_accum, strict_updates: self.strict_updates, stages: self.stages, native_sparse: self.native_sparse, precision: model::TrainPrecision { activations: self.activations, ..Default::default() }, ..fit_opts(self.steps, block, self.lr, seed) };
        let dpo = rl::objective::dpo::DpoConfig { beta: self.beta, seq_len, nll_weight: self.nll_weight, beta_ablation: self.beta_ablation, loss: self.loss };
        let opts = model::training_plan::ValidatedTrainingPlan::build(requested, &[&dpo]).map_err(|e| Error::InvalidRequest(format!("PreferenceFineTune: {e}")))?.into_opts();
        let base_digest = base_digest(&weights)?;
        let dataset_id = digest(dataset)?;
        let identity = serde_json::json!({
            "regime": "dpo",
            "base": base_digest,
            "dataset": dataset_id,
            "parent": parent,
            "rank": rank,
            "alpha_bits": alpha.to_bits(),
            "beta_bits": self.beta.to_bits(),
            "beta_ablation": self.beta_ablation,
            // The reference is the policy the run starts from: the base (by digest) and the adapter continued (by
            // digest), scored in the format the frozen base is held in. A different base format scores a different
            // reference, so a state saved under another is a different run.
            "reference": { "base_digest": base_digest, "adapter_digest": parent, "base_format": self.base_format },
            "nll_weight_bits": self.nll_weight.to_bits(),
            "grad_accum": self.grad_accum,
            // Named only when it is not DPO, so a run saved before the losses existed is the same run.
            "loss": (self.loss != rl::objective::dpo::PairLoss::Dpo).then(|| format!("{:?}", self.loss)),
            "keep_reasoning": self.keep_reasoning,
        });
        std::fs::create_dir_all(out_dir).map_err(|e| Error::Backend(format!("{}: {e}", out_dir.display())))?;
        let mut on_step = |s: &model::StepReport| {
            on_progress(&FineTuneProgress::of(s));
            crate::data_parallel::keep_going(self.parallel.as_ref(), s.step, cancel)
        };
        let control = model::FitControl { on_step: Some(&mut on_step), state: Some(&state_path), state_every: self.checkpoint_every, identity, snapshots: None, publish: None, grad_sync: self.parallel.as_ref().map(crate::DataParallel::grad_sync), reshard: self.parallel.as_ref().and_then(crate::DataParallel::reshard) };
        let adapter_path = out_dir.join(ADAPTER_FILE);
        let adapter_id = self.adapter_id.clone().unwrap_or_else(|| format!("{base_id}:local:dpo:latest"));
        let provenance = checkpoint::st::TrainingProvenance {
            code_revision: format!("brain {}", env!("CARGO_PKG_VERSION")),
            regime: "dpo".to_string(),
            seed,
            hyperparams: serde_json::json!({
                "rank": rank,
                "alpha": alpha,
                "beta": self.beta,
                "loss": self.loss.name(),
                "gamma": match self.loss { rl::objective::dpo::PairLoss::SimPo { gamma } => Some(gamma), _ => None },
                "nll_weight": self.nll_weight,
                "grad_accum": self.grad_accum,
                "keep_reasoning": self.keep_reasoning,
                "steps": self.steps,
                "lr": self.lr,
                "block": block,
                "train_pairs": train.len(),
                "reference": { "base_digest": base_digest, "adapter_digest": parent },
            }),
            environment: gpu_core::backend_name().to_string(),
            gate: None,
            trained_from: parent.clone(),
            base_digest: Some(base_digest.clone()),
            cycle: self.cycle,
            run: None,
        };
        // A family that cannot score its exported adapter is scored on the
        // resident model: the training pairs and the held-out pairs that fit the row.
        let (score_sets, held_out_skipped) = if chat.scores_exported_pairs {
            (Vec::new(), 0)
        } else {
            let fits: Vec<rl::objective::dpo::PackedPair> = held_out
                .iter()
                .flatten()
                .filter_map(|(c, r)| rl::objective::dpo::PackedPair::from_masked(seq_len, (&c.ids, &c.mask), (&r.ids, &r.mask)).ok())
                .collect();
            let skipped = held_out.as_ref().map_or(0, |pairs| pairs.len() - fits.len());
            let mut sets = vec![packed.clone()];
            if held_out.is_some() {
                sets.push(fits);
            }
            (sets, skipped)
        };
        let job = PreferenceJob {
            base: &weights,
            lora: model::finetune::LoraRequest { rank, alpha, continue_from: self.continue_from.as_deref(), base: &base_tiers, modules_to_save: &[] },
            opts: &opts,
            dpo,
            pairs: packed,
            adapter: &adapter_path,
            lineage: model::finetune::AdapterLineage { card_id: &adapter_id, base_id: &base_id, dataset_id: Some(&dataset_id), provenance: Some(provenance) },
            score_sets,
        };
        let (report, resident) = (chat.preference)(job, control).map_err(|e| Error::Backend(format!("training: {e}")))?;

        let mut outcome = PreferenceFineTuneOutcome {
            status: FineTuneStatus::Completed,
            adapter: None,
            adapter_digest: None,
            record: None,
            resume_state: None,
            seed,
            steps: self.steps,
            steps_completed: report.steps_completed,
            resumed_at: report.resumed_at,
            initial_loss: Some(report.initial_loss),
            final_loss: report.final_loss,
            train_pairs: train.len(),
            block,
            rank,
            alpha,
            beta: self.beta,
            loss: self.loss,
            nll_weight: self.nll_weight,
            trained_from: parent.clone(),
            base_digest: Some(base_digest.clone()),
            train_score: None,
            held_out_score: None,
            held_out_repeats,
            parallel: crate::data_parallel::ParallelReport::of(self.parallel.as_ref(), ran_on),
        };
        if report.interrupted {
            outcome.status = FineTuneStatus::Cancelled;
            outcome.resume_state = Some(state_path);
            return Ok(outcome);
        }

        outcome.adapter_digest = Some(digest(&adapter_path)?);

        let reference = self.continue_from.as_deref();
        if chat.scores_exported_pairs {
            // Each scored pair is four forwards of two rows (policy and reference, chosen and rejected) on the serving
            // path, so the training pairs are estimated on an even sample: the held-out pairs are the measurement.
            // The ranks of a group hold the same adapter: rank 0 alone scores it.
            if self.parallel.as_ref().is_none_or(|p| p.rank() == 0) {
                let sample = even_sample(&train, MAX_TRAIN_SCORE_PAIRS);
                outcome.train_score = score_pairs(&chat, &weights, reference, &adapter_path, &sample, base_format);
                outcome.held_out_score = held_out.as_ref().and_then(|pairs| score_pairs(&chat, &weights, reference, &adapter_path, pairs, base_format));
            }
        } else {
            outcome.train_score = resident.first().map(|margins| margins_score(margins, 0));
            outcome.held_out_score = resident.get(1).map(|margins| margins_score(margins, held_out_skipped));
        }
        outcome.adapter = Some(adapter_path);

        let record_path = out_dir.join(RECORD_FILE);
        std::fs::write(&record_path, serde_json::to_vec_pretty(&outcome.record_json(&base_id, &dataset_id)).map_err(|e| Error::Backend(e.to_string()))?)
            .map_err(|e| Error::Backend(format!("{}: {e}", record_path.display())))?;
        outcome.record = Some(record_path);
        // The run is exported; its state would only resume into the same
        // adapter again.
        std::fs::remove_file(&state_path).ok();
        Ok(outcome)
    }
}

/// What one preference fine-tune did. Anything not measured is `None`.
#[derive(Clone, Debug, PartialEq)]
pub struct PreferenceFineTuneOutcome {
    pub status: FineTuneStatus,
    /// The adapter file; `None` unless completed.
    pub adapter: Option<PathBuf>,
    /// `sha256:<hex>` of the adapter file.
    pub adapter_digest: Option<String>,
    /// The JSON training record written beside the adapter.
    pub record: Option<PathBuf>,
    /// The resume state a cancelled run left; running again continues it.
    pub resume_state: Option<PathBuf>,
    /// The seed of the fresh adapter's initialisation and the pair order:
    /// the one asked for, the one a continued state was saved with, or the
    /// one drawn. Passing it to [`PreferenceFineTune::seed`] reproduces the run.
    pub seed: u64,
    pub steps: u32,
    /// Steps completed in the whole run, including any before a resume.
    pub steps_completed: u32,
    /// The step this call resumed at, when it continued a saved state.
    pub resumed_at: Option<u32>,
    /// The DPO loss estimated before this call's first step. On a fresh or
    /// continued start the policy is the reference, so this is `ln 2`.
    pub initial_loss: Option<f32>,
    /// The last step's DPO loss; `None` when this call ran no step.
    pub final_loss: Option<f32>,
    pub train_pairs: usize,
    /// The training row length, sized to the longest candidate.
    pub block: u32,
    pub rank: u32,
    pub alpha: f32,
    pub beta: f32,
    /// The pair loss the run trained with.
    pub loss: rl::objective::dpo::PairLoss,
    pub nll_weight: f32,
    /// The digest of the adapter this run continued - also the reference's
    /// adapter - if it continued one.
    pub trained_from: Option<String>,
    /// `sha256:<hex>` of the base checkpoint file the reference (and the
    /// adapter) is built on - the digest the adapter's card records as
    /// `TrainingProvenance::base_digest`. `None` when the run did not compute
    /// it.
    pub base_digest: Option<String>,
    /// The tuned adapter against the run's reference on the training pairs (an even sample of at most 32 of them when
    /// the run trained on more: the held-out score is the measurement); `None` unless completed.
    pub train_score: Option<PreferenceScore>,
    /// The same on the held-out pairs; `None` unless completed with a
    /// held-out set.
    pub held_out_score: Option<PreferenceScore>,
    /// Of the held-out pairs, those the run also trains on (both answers the same tokens with the same supervision as
    /// a training pair's): held-out pairs may repeat training pairs on purpose, to measure fit, and their score is
    /// then partly a training score. `None` without a held-out set.
    pub held_out_repeats: Option<usize>,
    /// How the run was spread over ranks, cards and servers, as it ran ([`crate::ParallelReport`]).
    pub parallel: crate::ParallelReport,
}

impl PreferenceFineTuneOutcome {
    fn record_json(&self, base_id: &str, dataset_id: &str) -> serde_json::Value {
        let score = |s: &Option<PreferenceScore>| s.as_ref().map(|s| serde_json::json!({ "accuracy": s.accuracy, "mean_margin": s.mean_margin, "pairs": s.pairs, "skipped": s.skipped }));
        serde_json::json!({
            "regime": "dpo",
            "base": base_id,
            "dataset": dataset_id,
            "adapter_digest": self.adapter_digest,
            "seed": self.seed,
            "trained_from": self.trained_from,
            "reference": { "base_digest": self.base_digest, "adapter_digest": self.trained_from },
            "steps": self.steps,
            "steps_completed": self.steps_completed,
            "resumed_at": self.resumed_at,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "train_pairs": self.train_pairs,
            "block": self.block,
            "rank": self.rank,
            "alpha": self.alpha,
            "beta": self.beta,
            "loss": self.loss.name(),
            "nll_weight": self.nll_weight,
            "train_score": score(&self.train_score),
            "held_out_score": score(&self.held_out_score),
            "held_out_repeats": self.held_out_repeats,
            "parallel": self.parallel,
        })
    }
}

/// How much more a tuned model prefers each pair's chosen answer over its
/// rejected one than its reference does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreferenceScore {
    /// Fraction of scored pairs whose margin is positive; `None` when no
    /// pair was scored.
    pub accuracy: Option<f32>,
    /// Mean over scored pairs of `(log pi(chosen) - log ref(chosen)) - (log
    /// pi(rejected) - log ref(rejected))`, in nats, each log-probability
    /// summed over the candidate's assistant-turn tokens (no `beta`); `None`
    /// when no pair was scored.
    pub mean_margin: Option<f32>,
    /// Pairs scored.
    pub pairs: usize,
    /// Pairs skipped because a candidate does not fit the model's context.
    pub skipped: usize,
}

/// Score `base` with `adapter` folded in - exactly as serving folds it -
/// against `base` alone on the `generic-preference-v1` pairs in `dataset`.
/// `base` is resolved like [`PreferenceFineTune::from_pretrained`]'s; the
/// tokenizer and template come from its directory, and the file is
/// validated against them first.
pub fn score_preference(base: &str, adapter: &Path, dataset: &Path) -> Result<PreferenceScore> {
    let store_root = loader::model_dir::resolve(None);
    let (weights, model_dir, _) = loader::model_dir::resolve_base(base, store_root.as_deref()).map_err(Error::ModelNotFound)?;
    let weights_str = utf8(&weights)?;
    checkpoint::weightio::WeightReader::open(weights_str).map_err(|e| Error::Backend(format!("{weights_str}: {e}")))?;
    checkpoint::st::read_card(utf8(adapter)?).map_err(|e| Error::Backend(format!("{}: {e}", adapter.display())))?;
    let (tok, tmpl) = tokenizer_and_template(&model_dir)?;
    let pairs = encode_checked(dataset, &tok, &tmpl, None, data::chat::RenderOpts::default())?;
    // Scoring folds an adapter into the base the way serving does: a qwen3 path.
    let chat = crate::study::arch("qwen3")?.chat.expect("qwen3 has chat fine-tuners");
    score_pairs(&chat, &weights, None, adapter, &pairs, gpu_core::select::Dtype::F32).ok_or_else(|| Error::Backend("qwen3 does not score preference pairs".to_string()))
}

/// The policy `weights` + `policy` against the reference `weights` +
/// `reference` (or the base alone), on a scoring row that fits the longest
/// candidate; `None` when the architecture does not score preference pairs.
fn score_pairs(chat: &ChatEntry, weights: &Path, reference: Option<&Path>, policy: &Path, pairs: &[(EncodedTurn, EncodedTurn)], base: gpu_core::select::Dtype) -> Option<PreferenceScore> {
    let block = block_for(longest(pairs), None).expect("no cap, so every length fits");
    let m = (chat.margins)(weights, reference, policy, pairs, block, base)?;
    let n = m.margins.len();
    let scored = (n > 0).then_some(n as f64);
    Some(PreferenceScore {
        accuracy: scored.map(|n| (m.margins.iter().filter(|&&x| x > 0.0).count() as f64 / n) as f32),
        mean_margin: scored.map(|n| (m.margins.iter().sum::<f64>() / n) as f32),
        pairs: n,
        skipped: m.skipped,
    })
}

/// The score of pairs whose margins were measured on the resident model.
fn margins_score(margins: &[f64], skipped: usize) -> PreferenceScore {
    let n = margins.len();
    let scored = (n > 0).then_some(n as f64);
    PreferenceScore {
        accuracy: scored.map(|n| (margins.iter().filter(|&&x| x > 0.0).count() as f64 / n) as f32),
        mean_margin: scored.map(|n| (margins.iter().sum::<f64>() / n) as f32),
        pairs: n,
        skipped,
    }
}

fn encode_checked(path: &Path, tok: &QwenBpe, tmpl: &ChatTemplate, max_block: Option<u32>, render: data::chat::RenderOpts) -> Result<Vec<(EncodedTurn, EncodedTurn)>> {
    let (summary, pairs) = crate::preference_dataset::check_pairs(path, tok, tmpl, max_block, render).map_err(Error::Backend)?;
    if summary.pairs == 0 {
        return Err(Error::Backend(format!("{}: holds no preference pairs", path.display())));
    }
    Ok(pairs)
}

/// The most training pairs a run scores after it exported ([`PreferenceFineTuneOutcome::train_score`]).
const MAX_TRAIN_SCORE_PAIRS: usize = 32;

/// At most `n` of `pairs`, evenly spaced through them in order (all of them when there are no more than `n`).
fn even_sample(pairs: &[(EncodedTurn, EncodedTurn)], n: usize) -> Vec<(EncodedTurn, EncodedTurn)> {
    if pairs.len() <= n {
        return pairs.to_vec();
    }
    (0..n).map(|i| pairs[i * pairs.len() / n].clone()).collect()
}

fn longest(pairs: &[(EncodedTurn, EncodedTurn)]) -> usize {
    pairs.iter().map(|(c, r)| c.ids.len().max(r.ids.len())).max().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(id: u32) -> EncodedTurn {
        EncodedTurn { ids: vec![id], mask: vec![true] }
    }

    /// The training pairs scored after a run are an even sample in dataset order, never more than asked, and all of
    /// them when there are no more than asked.
    #[test]
    fn the_training_score_sample_is_even_ordered_and_bounded() {
        let pairs: Vec<_> = (0..175).map(|i| (turn(i), turn(1000 + i))).collect();
        let sample = even_sample(&pairs, 32);
        assert_eq!(sample.len(), 32);
        assert!(sample.windows(2).all(|w| w[0].0.ids[0] < w[1].0.ids[0]), "in dataset order, none twice");
        assert_eq!(sample[0].0.ids[0], 0);
        assert!(sample[31].0.ids[0] >= 175 - 175 / 32 - 1, "reaches the end of the set");
        assert_eq!(even_sample(&pairs[..5], 32).len(), 5);
    }
}
