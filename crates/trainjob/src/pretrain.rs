// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training services that pretrain language
// models on raw text beside the models being served, for its clients. If your
// team needs expertise in pretraining small models on shared accelerators,
// you can procure our services by sending an email to info@swedishembedded.com.

//! `pretrain`: raw-text causal-LM training of every weight of a base, as a job of the service
//! ([`brain::Pretrain`]). The corpus and an optional held-out corpus come by digest or blob (JSONL `{"text": ...}`
//! documents); each document is encoded with the base's tokenizer and followed by a separator token, trained in
//! windows that never cross a document (every token after a document's first is a target), and the held-out corpus is
//! scored every `eval_every` steps (an `eval_loss` on that step's frame). The report carries the corpus revision and
//! the exposure ledger. The checkpoint leaves like every checkpoint job's.

use std::time::Instant;

use capability::{ActionResult, ActionSpec, Blob, BlobSpec, Invocation, Media, ParamSpec, ParamType, Progress};
use serde::Deserialize;
use serde_json::json;

use crate::consolidate::{allow_cpu_param, check_install_name, check_resume, checkpoint_every_param, checkpoint_outcome_of, exit_entropy_param, open_run_resharding, resume_key_param, train_precision_of, train_precision_param};
use crate::job::{self, trainer_failure, utf8, JobEnv, Workdir};
use crate::request::{DataRefs, Source};

/// The action's name.
pub const ACTION: &str = "pretrain";
/// The longest separator token named, in bytes.
pub use crate::request::MAX_SEPARATOR_BYTES;

/// What `pretrain` is.
pub fn spec() -> ActionSpec {
    let f = |name: &str, help: &str, min: f64, max: f64| ParamSpec::new(name, ParamType::Float, help).min(min).max(max);
    let count = |name: &str, help: &str, default: u32, min: f64, max: f64| ParamSpec::new(name, ParamType::Int, help).default(json!(default)).min(min).max(max).step(1.0);
    ActionSpec::new(ACTION, "pretrain every weight of a base on raw text (JSONL {\"text\"} documents, each followed by a separator token, trained in windows that never cross a document), scoring a held-out corpus as it goes: the checkpoint leaves by manifest digest in the artifact store (and optionally into the model store)")
        .training()
        .streaming()
        .cancellable()
        .param(ParamSpec::new("base", ParamType::Str, "the base model, `<vendor>/<repo>` in the server's model store (an init_model checkpoint, or any model of an architecture with a full-parameter trainer)").required())
        .param(ParamSpec::new("data", ParamType::Str, "JSON document naming the corpora: {\"train\": SRC, \"held_out\"?: SRC} where SRC is {\"digest\": \"<blake3 hex>\"} or {\"blob\": \"dataset\" | \"held_out\"}; a JSONL corpus has one {\"text\", \"domain\"?} record a line, and train may instead be the manifest_digest of a tokenize_corpus token corpus encoded with the base's tokenizer").required())
        .param(count("steps", "optimiser steps", 100, 1.0, capability::bounds::TRAIN_STEPS))
        .param(count("batch", "rows per micro-batch", 8, 1.0, 4096.0))
        .param(count("block", "tokens per row, at most the model's positions", 256, 2.0, capability::bounds::CONTEXT_TOKENS))
        .param(count("grad_accum", "micro-batches averaged into one optimiser step", 1, 1.0, 4096.0))
        .param(f("lr", "peak learning rate (default 1e-3)", 0.0, 1.0))
        .param(f("min_lr", "the rate the cosine decays to (default a tenth of lr)", 0.0, 1.0))
        .param(ParamSpec::new("warmup", ParamType::Int, "linear warmup steps (default a twentieth of the run)").min(0.0).max(capability::bounds::TRAIN_COUNT).step(1.0))
        .param(f("weight_decay", "AdamW weight decay (default 0.1)", 0.0, 1.0))
        .param(f("grad_clip", "global gradient-norm clip (default 1; 0 turns it off)", 0.0, 1e6))
        .param(count("eval_every", "steps between evaluations of the held-out corpus (0: none; needs held_out)", 0, 0.0, capability::bounds::TRAIN_COUNT))
        .param(count("eval_batches", "batches of held-out windows one evaluation averages", 8, 1.0, 4096.0))
        .param(ParamSpec::new("separator", ParamType::Str, "the special token every document is followed by (default `<|endoftext|>`; the vocabulary must hold it)"))
        .param(ParamSpec::new("strict_updates", ParamType::Bool, "abort at the first optimiser step whose loss or gradient is not finite (off: such a step is skipped)").default(json!(false)))
        .param(ParamSpec::new("seed", ParamType::Int, "seed of the window draws (random when omitted; the report carries the one used)").min(0.0).max(capability::bounds::EXACT_INTEGER))
        .param(ParamSpec::new("arch", ParamType::Str, "the base's architecture when its checkpoint does not tell it"))
        .param(ParamSpec::new("install_as", ParamType::Str, "also install the checkpoint in the server's model store as `local/<this name>` (letters, digits, `.`, `_`, `-`; it must not exist yet)"))
        .param(resume_key_param())
        .param(checkpoint_every_param())
        .param(allow_cpu_param())
        .param(exit_entropy_param(&brain::from_scratch::PRETRAIN_EXIT_ENTROPY.to_string()))
        .param(ParamSpec::new("objectives", ParamType::Str, "JSON array of auxiliary objective terms trained beside the next-token loss, each {\"term\": T, \"weight\": w, \"from\"?: first update, \"until\"?: first update past it} with T one of \"z_loss\", \"label_smoothing\", {\"multi_token\": {\"offset\": k}}, {\"intermediate_head\": {\"layer\": l}}, {\"distill\": {\"temperature\"?, \"top_k\"?, \"tail\"?: \"bucket\" | \"renormalize\"}}, {\"hidden_align\": {\"layer\": l, \"teacher_layer\": m, \"loss\"?: \"mse\" | \"cosine\"}}; a term the architecture's trainer cannot run is refused by name"))
        .param(ParamSpec::new("teacher", ParamType::Str, "the teacher a distill or hidden_align term reads, `<vendor>/<repo>` in the server's model store, of the base's architecture (required exactly when such a term is given)"))
        .param(ParamSpec::new("ensemble_teachers", ParamType::Str, "JSON array of further teachers of a distill term beside teacher, each `<vendor>/<repo>` in the server's model store of the base's architecture and vocabulary: the term distils the mean of every teacher's distribution at its temperature (at most 8 teachers in all; refused beside a hidden_align term or without a distill term)"))
        .param(ParamSpec::new("optimizer", ParamType::Str, "JSON document naming the update rule and its parameter groups: {\"rule\": \"adamw\"|\"lion\"|\"sgd\"|\"adafactor\"|\"muon\"|\"hyperball\"|\"muon_gs\"|\"samuon\"|\"variance_adaptive_muon\"|\"monarch_muon\"|\"shampoo\"|\"soap\", ...constants, \"groups\"?: [{\"role\", \"rule\"?, \"lr_scale\"?, \"weight_decay\"?}], \"diagnostics_every\"?: N} (default: AdamW with weight_decay)"))
        .param(ParamSpec::new("schedule", ParamType::Str, "JSON document of the learning-rate (and optional weight-decay) schedule as factors of lr and weight_decay: {\"kind\": \"constant\"|\"linear\"|\"warmup_cosine\"|\"wsd\"|\"piecewise\"|\"cyclic\", \"unit\"?: \"steps\"|\"tokens\", ...fields, \"weight_decay\"?: {\"kind\": ...}} (default: warmup then cosine to min_lr)"))
        .param(train_precision_param())
        .param(crate::parallel::cards_param("one rank of the run, sharded as `sharding` says", "every pretraining run; a resumable run resumes on the cards and sharding it began on, or, resubmitted with another count of two or more of this server's cards and the same `sharding` named (replicated or optimizer), continues as a deliberate reshard from the state its earlier layout committed"))
        .param(crate::parallel::job_param("its sharding is the run's", ""))
        .param(crate::parallel::sharding_param())
        .param(ParamSpec::new("expert_parallel", ParamType::Int, "split a mixture-of-experts model's routed experts over this many ranks of the run (expert parallelism): each rank computes its shard of every layer's experts for every rank's tokens, exchanged each forward and backward, and the dense tensors stay replicated; the step is the replicated run's within the reduction band. 1 (the default) keeps every expert on every rank; above one it must divide the run's ranks (cards, or a job's world: consecutive ranks form an expert group, and below the run's ranks the expert groups exchange their rows in one all-to-all of the run while the dense gradients reduce over every rank) with a replicated sharding, the experts must split evenly over it, and an architecture without routed experts (anything but qwen35moe) is refused by name. Part of the run's identity when above one").min(1.0).max(f64::from(MAX_EXPERT_PARALLEL)).step(1.0))
        .param(ParamSpec::new("budget", ParamType::Str, "JSON document of the run's budget, {\"max_tokens\"?: N, \"max_seconds\"?: S}: the run stops, completed, after the step at which the tokens its forward passes computed (over every rank) or the seconds in its training loop reach the limit, and the report's budget.stopped states the limit, what was used and the overshoot. Counted over the whole run, a resumed run's earlier steps included"))
        .param(ParamSpec::new("mixture", ParamType::Str, "JSON object of domain weights, {\"<domain>\": w, ...}: the training documents are drawn from the corpus's domains at these shares instead of shuffled epochs (a domain left out is not trained, every named one must be a domain of the corpus: a token corpus's declared domains, a JSONL corpus's records' `domain`s, `text` for a record without one); the report's exposure states each domain's requested and delivered share. Part of the run's identity"))
        .param(ParamSpec::new("mixture_exhaustion", ParamType::Str, "what a mixture domain that has delivered every document once does: `repeat` (a fresh shuffled epoch of it, counted in its epochs), `renormalize` (dropped, its weight shared among the others) or `error` (the run stops naming it)").default(json!("repeat")))
        .param(ParamSpec::new("utility", ParamType::Str, "JSON document of a utility probe measured as the run trains: {\"candidates\": SRC, \"target\": SRC, \"every\": N, \"sketch_dim\"?: K} where SRC is {\"digest\": \"<blake3 hex>\"} or {\"blob\": \"utility_candidates\" | \"utility_target\"}: every N steps (before the first, and on the final weights when the cadence lands on the end) each candidate document's loss and the estimated inner product of its gradient with the target corpus's (a K-row sketch, default 1024), as document_utility measures it; the report's utility lists each measurement with its step. At most 256 candidate documents and 8 measurements; changes nothing the run trains with"))
        .param(ParamSpec::new("checkpoint_at", ParamType::Str, "JSON document of the milestones whose weights the run keeps, {\"steps\"?: [N], \"tokens\"?: [N], \"score\"?: bool}: after the step reaching each (a token milestone counts the tokens forwarded over every rank) the weights are exported and published like the final checkpoint, listed in the report's checkpoints as {step, tokens, flops, digest, weights_sha256, installed_as?, scored?}; with install_as each is installed as `local/<install_as>-step-<step>`, a base a new run forks from; with score (needs held_out) each scores the held-out texts, its totals per domain in scored and the per-text values in a published file (scored.digest). At most 64 milestones, each within the run"))
        .param(ParamSpec::new("pipeline_schedule", ParamType::Str, "the order a pipelined model's stages run each step's micro-batches in: `gpipe` (the default; every forward, then every backward) or `1f1b` (warm-up forwards, then a forward and a backward in turn), which train the same gradients; each step frame of a pipelined step carries its stages' measurement under `pipeline`. An architecture whose trainer cuts no pipeline stages refuses `1f1b` by name"))
        .param(ParamSpec::new("head_skipping", ParamType::Bool, "skip the LM-head chunks that hold no supervised token in the forward and the backward: the loss and gradients are the unskipped ones up to the order of the head's weight-gradient sum, and each step frame's work states what was not computed. Part of the run's identity when on; an architecture whose model cannot skip (anything but qwen3 and qwen35) is refused by name"))
        .param(ParamSpec::new("loop_passes", ParamType::Int, "a looped architecture (ouro): train only the first this-many loops (loop forcing; the exit distribution over them, the last taking the remaining mass), the checkpoint keeping every loop its configuration declares. Part of the run's identity; refused by name for an architecture without loops, and when it exceeds the base's loops").min(1.0).max(f64::from(MAX_LOOP_PASSES)).step(1.0))
        .param(ParamSpec::new("mup", ParamType::Bool, "train a muP-initialized base (init_model with init.mup) with muP's learning rates: each tensor's rate is lr times the lr_scale its init.json records (the hidden matrices, routers and the head at base_width / width), applied as optimizer role groups (AdamW at weight_decay unless optimizer names a rule; one that already groups those roles is refused). Refused by name for a base not initialized with muP or with a tied embedding"))
        .param(ParamSpec::new("initial_moments", ParamType::Str, "JSON document {\"digest\": \"<blake3 hex>\"} or {\"blob\": \"initial_moments\"} naming a moments file (brain-moments/1, as a growth's optimizer migration writes it for the grown model, or a run's saved training state): a fresh run starts its AdamW moments from it instead of zeros (every parameter the run optimises at its size, no other name, or the run fails naming the parameter); a resumed run continues its own. Refused beside optimizer or mup, whose state is not the model's AdamW"))
        .param(ParamSpec::new("stages", ParamType::Int, "cut the model into exactly this many pipeline stages on this server (omitted: the trainer lays the model out itself); an architecture whose trainer lays itself out refuses a count by name").min(1.0).max(f64::from(MAX_STAGES)).step(1.0))
        .param(ParamSpec::new("pipetempo", ParamType::Str, "JSON document {\"stage_lr\": \"unscaled\" | \"sqrt\" | \"linear\", \"clip\"?: norm} selecting the experimental PipeTempo arm instead of the synchronous schedule (needs `stages` of two or more, by an architecture whose trainer cuts stages): each step is a segment of grad_accum micro-batches in which every stage updates its own weights on its own window (AdamW at weight_decay, the stage's rate lr times stage_lr's factor of its window, its window gradient clipped to clip on its own norm), with weight stashing and at most one update of staleness; never reported as the synchronous schedule (resolved.pipeline_schedule is null, resolved.pipetempo and every step frame's pipetempo name the arm and say experimental). A setting the arm does not run is refused by name. Part of the run's identity"))
        .param(ParamSpec::new("validate_only", ParamType::Bool, "check the request against the base and its architecture's trainer (train_precision, stages of the plan, lr, warmup, block against the model's positions, the separator, exit_entropy, arch, cards and sharding, the memory each card needs) and answer with what the run would train with, without training: host work that takes no card. A setting the run would refuse is refused the same way, at submission").default(json!(false)))
        .input(BlobSpec::new("dataset", Media::Bytes, "the training corpus (JSONL)"))
        .input(BlobSpec::new("held_out", Media::Bytes, "the held-out corpus (JSONL)"))
        .param(ParamSpec::new("probes", ParamType::Str, "JSON document of mechanistic probe passes taken as the run trains: {\"every\": N, \"induction_rows\"?: R}: every N steps (before the first, and on the final weights when the cadence lands on the end) the probe action's measurements over the first block positions of the first 64 held-out texts (when data names held_out) and R rows of the induction set (default 4) drawn from the run's seed; the report's probes lists each pass with its step and cost. At most 8 passes; changes nothing the run trains with"))
        .input(BlobSpec::new("utility_candidates", Media::Bytes, "the utility probe's candidate documents (JSONL)"))
        .input(BlobSpec::new("utility_target", Media::Bytes, "the utility probe's target corpus (JSONL)"))
        .input(BlobSpec::new("initial_moments", Media::Bytes, "the moments file a fresh run starts its AdamW state from (safetensors)"))
        .output(BlobSpec::new("report", Media::Text, "the report (JSON) when the server has no artifact store to publish a checkpoint to"))
}

/// The scalar settings, exactly the params the spec declares.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub base: String,
    pub data: String,
    pub steps: u32,
    pub batch: u32,
    pub block: u32,
    pub grad_accum: u32,
    pub lr: Option<f32>,
    pub min_lr: Option<f32>,
    pub warmup: Option<u32>,
    pub weight_decay: Option<f32>,
    pub grad_clip: Option<f32>,
    pub eval_every: u32,
    pub eval_batches: u32,
    pub separator: Option<String>,
    pub strict_updates: bool,
    pub seed: Option<u64>,
    pub arch: Option<String>,
    pub install_as: Option<String>,
    pub resume_key: Option<String>,
    pub checkpoint_every: Option<u32>,
    pub allow_cpu: bool,
    pub exit_entropy: Option<f32>,
    pub objectives: Option<String>,
    pub teacher: Option<String>,
    pub ensemble_teachers: Option<String>,
    pub optimizer: Option<String>,
    pub schedule: Option<String>,
    pub train_precision: Option<String>,
    pub cards: u32,
    pub job: Option<String>,
    pub sharding: Option<String>,
    pub expert_parallel: Option<u32>,
    pub budget: Option<String>,
    pub checkpoint_at: Option<String>,
    pub mixture: Option<String>,
    pub mixture_exhaustion: String,
    pub pipeline_schedule: Option<String>,
    pub head_skipping: Option<bool>,
    pub loop_passes: Option<u32>,
    pub mup: Option<bool>,
    pub initial_moments: Option<String>,
    pub stages: Option<u32>,
    pub pipetempo: Option<String>,
    pub utility: Option<String>,
    pub probes: Option<String>,
    pub validate_only: bool,
}

/// The longest `pipetempo` document accepted, in bytes.
pub const MAX_PIPETEMPO_DOCUMENT_BYTES: usize = 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PipeTempoDoc {
    stage_lr: brain::StageLr,
    clip: Option<f32>,
}

/// The `pipetempo` document `text`, checked: bounded, no unknown field, a known stage rate rule and a positive clip.
fn pipetempo_of(text: Option<&str>) -> Result<Option<(brain::StageLr, Option<f32>)>, String> {
    let Some(text) = text else { return Ok(None) };
    if text.len() > MAX_PIPETEMPO_DOCUMENT_BYTES {
        return Err(format!("{ACTION}: pipetempo: the document is {} bytes; at most {MAX_PIPETEMPO_DOCUMENT_BYTES} are accepted", text.len()));
    }
    let doc: PipeTempoDoc = serde_json::from_str(text).map_err(|e| format!("{ACTION}: pipetempo: {e}"))?;
    if doc.clip.is_some_and(|c| !(c.is_finite() && c > 0.0)) {
        return Err(format!("{ACTION}: pipetempo: clip must be a positive finite norm"));
    }
    Ok(Some((doc.stage_lr, doc.clip)))
}

/// The most pipeline stages `stages` names.
pub const MAX_STAGES: u32 = 64;

/// The most ranks `expert_parallel` names.
pub const MAX_EXPERT_PARALLEL: u32 = 1024;

/// The most loop passes `loop_passes` names: far beyond any looped model's configured loops.
pub const MAX_LOOP_PASSES: u32 = 256;

/// The longest `budget` document accepted, in bytes.
pub const MAX_BUDGET_DOCUMENT_BYTES: usize = 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BudgetDoc {
    max_tokens: Option<u64>,
    max_seconds: Option<f64>,
}

/// The `budget` document `text`, checked: a bounded document with no unknown field and limits a run can be held to.
fn budget_of(text: Option<&str>) -> Result<brain::Budget, String> {
    let Some(text) = text else { return Ok(brain::Budget::default()) };
    if text.len() > MAX_BUDGET_DOCUMENT_BYTES {
        return Err(format!("{ACTION}: budget: the document is {} bytes; at most {MAX_BUDGET_DOCUMENT_BYTES} are accepted", text.len()));
    }
    let doc: BudgetDoc = serde_json::from_str(text).map_err(|e| format!("{ACTION}: budget: {e}"))?;
    let budget = brain::Budget { max_tokens: doc.max_tokens, max_seconds: doc.max_seconds };
    budget.validate().map_err(|e| format!("{ACTION}: {e}"))?;
    Ok(budget)
}

/// The longest `checkpoint_at` document accepted, in bytes.
pub const MAX_CHECKPOINT_AT_DOCUMENT_BYTES: usize = 4096;

/// The `checkpoint_at` document `text`, checked: bounded, no unknown field, and scored only with a held-out corpus.
fn checkpoint_at_of(text: Option<&str>, held_out: bool) -> Result<brain::CheckpointAt, String> {
    let Some(text) = text else { return Ok(brain::CheckpointAt::default()) };
    if text.len() > MAX_CHECKPOINT_AT_DOCUMENT_BYTES {
        return Err(format!("{ACTION}: checkpoint_at: the document is {} bytes; at most {MAX_CHECKPOINT_AT_DOCUMENT_BYTES} are accepted", text.len()));
    }
    let at: brain::CheckpointAt = serde_json::from_str(text).map_err(|e| format!("{ACTION}: checkpoint_at: {e}"))?;
    if at.is_empty() {
        return Err(format!("{ACTION}: checkpoint_at names no milestone"));
    }
    if at.score && !held_out {
        return Err(format!("{ACTION}: checkpoint_at score scores the held-out texts under each kept checkpoint, and data names no held_out corpus"));
    }
    Ok(at)
}

/// A run's domain mixture: each domain's requested weight and what an exhausted domain does.
pub type DomainWeights = (Vec<(String, f64)>, brain::Exhaustion);

/// The longest `mixture` document accepted, in bytes.
pub const MAX_MIXTURE_DOCUMENT_BYTES: usize = 64 * 1024;

/// The `mixture` document `text` and its exhaustion policy, checked: a bounded JSON object of domain weights (each
/// weight is checked by the run's settings, every domain against the corpus once it is staged).
fn mixture_of(text: Option<&str>, exhaustion: &str) -> Result<Option<DomainWeights>, String> {
    let exhaustion = match exhaustion {
        "repeat" => brain::Exhaustion::Repeat,
        "renormalize" => brain::Exhaustion::Renormalize,
        "error" => brain::Exhaustion::Error,
        other => return Err(format!("{ACTION}: mixture_exhaustion {other:?} is not one of repeat, renormalize, error")),
    };
    let Some(text) = text else { return Ok(None) };
    if text.len() > MAX_MIXTURE_DOCUMENT_BYTES {
        return Err(format!("{ACTION}: mixture: the document is {} bytes; at most {MAX_MIXTURE_DOCUMENT_BYTES} are accepted", text.len()));
    }
    let weights: serde_json::Map<String, serde_json::Value> = serde_json::from_str(text).map_err(|e| format!("{ACTION}: mixture is not a JSON object of domain weights: {e}"))?;
    let weights = weights.into_iter().map(|(domain, w)| w.as_f64().map(|w| (domain.clone(), w)).ok_or_else(|| format!("{ACTION}: mixture weight of {domain:?} is not a number"))).collect::<Result<Vec<_>, _>>()?;
    Ok(Some((weights, exhaustion)))
}

/// The most documents the utility probe measures (its report lists each), and the most measurements a run takes.
pub const MAX_UTILITY_DOCUMENTS: usize = crate::utility::MAX_DOCUMENTS;
pub const MAX_UTILITY_PROBES: u32 = 8;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UtilityDoc {
    candidates: crate::request::SourceDoc,
    target: crate::request::SourceDoc,
    every: u32,
    #[serde(default = "default_sketch_dim")]
    sketch_dim: usize,
}

fn default_sketch_dim() -> usize {
    1024
}

/// The mechanistic probe passes a request asks for ([`brain::Pretrain::probes`]): cadence and induction rows.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProbesDoc {
    pub every: u32,
    #[serde(default = "default_induction_rows")]
    pub induction_rows: u32,
}

fn default_induction_rows() -> u32 {
    4
}

/// The `probes` document `text` of a run of `steps` steps over a held-out corpus or none, checked: bounded, no unknown
/// field, at most [`MAX_UTILITY_PROBES`] passes, something to probe.
fn probes_of(text: Option<&str>, steps: u32, held_out: bool) -> Result<Option<ProbesDoc>, String> {
    let Some(text) = text else { return Ok(None) };
    if text.len() > crate::request::MAX_DATA_DOCUMENT_BYTES {
        return Err(format!("{ACTION}: probes: the document is {} bytes; at most {} are accepted", text.len(), crate::request::MAX_DATA_DOCUMENT_BYTES));
    }
    let doc: ProbesDoc = serde_json::from_str(text).map_err(|e| format!("{ACTION}: probes: {e}"))?;
    if doc.every == 0 || steps / doc.every + 1 > MAX_UTILITY_PROBES {
        return Err(format!("{ACTION}: probes.every {} must be at least 1 and take at most {MAX_UTILITY_PROBES} passes of a run of {steps} steps", doc.every));
    }
    if doc.induction_rows > crate::probe::MAX_INDUCTION_ROWS {
        return Err(format!("{ACTION}: probes.induction_rows must be at most {}", crate::probe::MAX_INDUCTION_ROWS));
    }
    if !held_out && doc.induction_rows == 0 {
        return Err(format!("{ACTION}: probes have nothing to probe: data names no held_out corpus and induction_rows is 0"));
    }
    Ok(Some(doc))
}

/// A utility probe a request asks for: where its candidates and target come from, its cadence and sketch.
#[derive(Debug)]
pub struct UtilityProbe {
    pub candidates: Source,
    pub target: Source,
    pub every: u32,
    pub sketch_dim: usize,
}

impl UtilityProbe {
    fn sources(&self) -> [&Source; 2] {
        [&self.candidates, &self.target]
    }
}

/// The `utility` document `text` of a run of `steps` steps, checked: bounded, no unknown field, each source a digest
/// or its own blob (attached), a cadence that takes at most [`MAX_UTILITY_PROBES`] measurements and a sketch within
/// bounds.
fn utility_of(text: Option<&str>, steps: u32, inv: &Invocation) -> Result<Option<UtilityProbe>, String> {
    let Some(text) = text else { return Ok(None) };
    if text.len() > crate::request::MAX_DATA_DOCUMENT_BYTES {
        return Err(format!("{ACTION}: utility: the document is {} bytes; at most {} are accepted", text.len(), crate::request::MAX_DATA_DOCUMENT_BYTES));
    }
    let doc: UtilityDoc = serde_json::from_str(text).map_err(|e| format!("{ACTION}: utility: {e}"))?;
    let source = |doc: crate::request::SourceDoc, slot: &str, blob: &str| -> Result<Source, String> {
        let source = doc.resolve(&format!("utility.{slot}")).map_err(|e| format!("{ACTION}: {e}"))?;
        match &source {
            Source::Blob(name) if name != blob => Err(format!("{ACTION}: utility.{slot}: the blob of the {slot} is \"{blob}\", not \"{name}\"")),
            Source::Blob(name) if !inv.blobs.contains_key(name) => Err(format!("{ACTION}: the input blob \"{name}\" is named but not attached")),
            _ => Ok(source),
        }
    };
    let probe = UtilityProbe { candidates: source(doc.candidates, "candidates", "utility_candidates")?, target: source(doc.target, "target", "utility_target")?, every: doc.every, sketch_dim: doc.sketch_dim };
    if probe.every == 0 || steps / probe.every + 1 > MAX_UTILITY_PROBES {
        return Err(format!("{ACTION}: utility.every {} must be at least 1 and take at most {MAX_UTILITY_PROBES} measurements of a run of {steps} steps", probe.every));
    }
    if probe.sketch_dim == 0 || probe.sketch_dim > brain::document_utility::MAX_SKETCH_DIM {
        return Err(format!("{ACTION}: utility.sketch_dim must be 1 to {}", brain::document_utility::MAX_SKETCH_DIM));
    }
    Ok(Some(probe))
}

/// The first `count` non-blank lines of the JSONL file `from`, written to `to`.
fn first_lines(from: &std::path::Path, to: &std::path::Path, count: usize) -> Result<(), String> {
    use std::io::BufRead;
    let file = std::fs::File::open(from).map_err(|e| format!("{ACTION}: reading the held-out corpus: {e}"))?;
    let (mut kept, mut taken) = (String::new(), 0usize);
    for line in std::io::BufReader::new(file).lines() {
        let line = line.map_err(|e| format!("{ACTION}: reading the held-out corpus: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        if taken == count {
            break;
        }
        kept.push_str(&line);
        kept.push('\n');
        taken += 1;
    }
    std::fs::write(to, kept).map_err(|e| format!("{ACTION}: writing the probe texts: {e}"))
}

/// The `initial_moments` document `text`, checked: bounded, no unknown field, a digest or the action's own attached
/// blob, and not beside an optimizer (or muP's role groups) whose state is not the model's AdamW.
fn initial_moments_of(p: &Params, inv: &Invocation) -> Result<Option<Source>, String> {
    let Some(text) = p.initial_moments.as_deref() else { return Ok(None) };
    if text.len() > crate::request::MAX_DATA_DOCUMENT_BYTES {
        return Err(format!("{ACTION}: initial_moments: the document is {} bytes; at most {} are accepted", text.len(), crate::request::MAX_DATA_DOCUMENT_BYTES));
    }
    let doc: crate::request::SourceDoc = serde_json::from_str(text).map_err(|e| format!("{ACTION}: initial_moments: {e}"))?;
    let source = doc.resolve("initial_moments").map_err(|e| format!("{ACTION}: {e}"))?;
    match &source {
        Source::Blob(name) if name != "initial_moments" => return Err(format!("{ACTION}: initial_moments: the blob of the moments is \"initial_moments\", not \"{name}\"")),
        Source::Blob(name) if !inv.blobs.contains_key(name) => return Err(format!("{ACTION}: the input blob \"{name}\" is named but not attached")),
        _ => {}
    }
    if p.optimizer.is_some() || p.mup == Some(true) {
        return Err(format!("{ACTION}: initial_moments go into the model's own AdamW state, and this run selects an optimizer (or muP's role groups) that keeps its state on the host"));
    }
    Ok(Some(source))
}

/// The non-blank lines of the JSONL file `path`, counted without parsing them (the run's reader names a bad one).
fn count_documents(path: &std::path::Path) -> Result<usize, String> {
    use std::io::BufRead;
    let file = std::fs::File::open(path).map_err(|e| format!("{ACTION}: reading the utility candidates: {e}"))?;
    let mut count = 0;
    for line in std::io::BufReader::new(file).lines() {
        if !line.map_err(|e| format!("{ACTION}: reading the utility candidates: {e}"))?.trim().is_empty() {
            count += 1;
        }
    }
    Ok(count)
}

/// The name the milestone checkpoint at `step` of a run installed as `install_as` is installed under.
pub fn milestone_name(install_as: &str, step: u32) -> String {
    format!("{install_as}-step-{step}")
}

/// The teachers of a run's objective terms, resolved in the model store: the one a term reads and the further teachers
/// of a distillation ensemble.
#[derive(Debug, Default)]
pub struct Teachers {
    pub first: Option<std::path::PathBuf>,
    pub ensemble: Vec<std::path::PathBuf>,
}

/// A request that passed the spec and every check that needs no file and no device.
#[derive(Debug)]
pub struct Request {
    pub params: Params,
    pub data: DataRefs,
    pub objectives: brain::ObjectiveSpec,
    pub optimizer: Option<brain::OptimizerSpec>,
    pub schedule: Option<brain::Schedule>,
    /// How the run is spread over this server's cards and, with a `job`, over several servers.
    pub spread: crate::parallel::Spread,
    /// The sharding the request names, or its job's plan does; `None` leaves it to [`plan`].
    pub sharding: Option<brain::Sharding>,
    /// The milestones whose weights the run keeps.
    pub checkpoint_at: brain::CheckpointAt,
    /// The domain mixture the run draws from.
    pub mixture: Option<DomainWeights>,
    /// The utility probe measured as the run trains.
    pub utility: Option<UtilityProbe>,
    /// The mechanistic probe passes taken as the run trains.
    pub probes: Option<ProbesDoc>,
    /// The further teachers of a distillation ensemble, by name.
    pub ensemble: Vec<String>,
    /// The moments file a fresh run starts its AdamW state from.
    pub initial_moments: Option<Source>,
}

impl Request {
    /// Reads the validated invocation `inv`: a `data` document naming more than a training and a held-out corpus is
    /// refused by name, as is an evaluation with nothing to evaluate.
    pub fn from_invocation(inv: &Invocation) -> Result<Request, String> {
        let params: Params = serde_json::from_value(inv.params.clone()).map_err(|e| format!("{ACTION}: {e}"))?;
        let data = DataRefs::parse(&params.data)?;
        let unsupported: Vec<&str> = [
            (data.held_out_text.is_some(), "held_out_text"),
            (data.monitor.is_some(), "monitor"),
            (data.start_adapter.is_some(), "start_adapter"),
            (!data.replay.is_empty(), "replay"),
            (!data.weighted_replay.is_empty(), "weighted_replay"),
        ]
        .into_iter()
        .filter_map(|(named, name)| named.then_some(name))
        .collect();
        if !unsupported.is_empty() {
            return Err(format!("{ACTION}: {} are not corpora of pretraining (it takes train and held_out)", unsupported.join(", ")));
        }
        if params.eval_every > 0 && data.held_out.is_none() {
            return Err(format!("{ACTION}: eval_every needs a held_out corpus"));
        }
        if let Some(sep) = &params.separator {
            if sep.is_empty() || sep.len() > MAX_SEPARATOR_BYTES {
                return Err(format!("{ACTION}: separator must be 1 to {MAX_SEPARATOR_BYTES} bytes"));
            }
        }
        if let (Some(lr), Some(min)) = (params.lr, params.min_lr) {
            if min > lr {
                return Err(format!("{ACTION}: min_lr {min} is above lr {lr}"));
            }
        }
        if let Some(name) = &params.install_as {
            check_install_name(name)?;
        }
        check_resume(ACTION, params.resume_key.as_deref(), params.checkpoint_every)?;
        train_precision_of(ACTION, params.train_precision.as_deref())?;
        budget_of(params.budget.as_deref())?;
        let checkpoint_at = checkpoint_at_of(params.checkpoint_at.as_deref(), data.held_out.is_some())?;
        if let Some(name) = params.install_as.as_deref().filter(|_| !checkpoint_at.is_empty()) {
            // No milestone lies past the run's last step: its name is the longest a milestone's can be.
            check_install_name(&milestone_name(name, params.steps))?;
        }
        let mixture = mixture_of(params.mixture.as_deref(), &params.mixture_exhaustion)?;
        pipetempo_of(params.pipetempo.as_deref())?;
        let spread = crate::parallel::Spread::parse(ACTION, params.cards, params.job.as_deref(), params.seed, true)?;
        let sharding = spread.sharding(ACTION, params.sharding.as_deref())?;
        if let Some(degree) = params.expert_parallel.filter(|&d| d > 1) {
            if !spread.world().is_multiple_of(degree as usize) {
                return Err(format!("{ACTION}: expert_parallel {degree} splits the experts over expert groups of {degree} of the run's ranks, and {degree} does not divide its {}", spread.world()));
            }
        }
        let utility = utility_of(params.utility.as_deref(), params.steps, inv)?;
        let probes = probes_of(params.probes.as_deref(), params.steps, data.held_out.is_some())?;
        let initial_moments = initial_moments_of(&params, inv)?;
        let probe_blobs: Vec<&str> = utility.iter().flat_map(|u| u.sources()).chain(initial_moments.iter()).filter_map(|s| if let Source::Blob(n) = s { Some(n.as_str()) } else { None }).collect();
        crate::request::check_attached_also(&data, &probe_blobs, inv)?;
        let objectives = match &params.objectives {
            Some(json) => brain::ObjectiveSpec::parse(json).map_err(|e| format!("{ACTION}: {e}"))?,
            None => brain::ObjectiveSpec::default(),
        };
        match (objectives.needs_teacher(), params.teacher.is_some()) {
            (true, false) => return Err(format!("{ACTION}: a distill or hidden_align objective term needs a teacher")),
            (false, true) => return Err(format!("{ACTION}: a teacher was given but no objective term reads it")),
            _ => {}
        }
        let ensemble: Vec<String> = match &params.ensemble_teachers {
            Some(text) if text.len() > crate::request::MAX_DATA_DOCUMENT_BYTES => return Err(format!("{ACTION}: ensemble_teachers: the document is {} bytes; at most {} are accepted", text.len(), crate::request::MAX_DATA_DOCUMENT_BYTES)),
            Some(text) => serde_json::from_str(text).map_err(|e| format!("{ACTION}: ensemble_teachers is not a JSON array of model names: {e}"))?,
            None => Vec::new(),
        };
        if !ensemble.is_empty() && params.teacher.is_none() {
            return Err(format!("{ACTION}: ensemble_teachers extends the teacher of a distill term, and no teacher is given"));
        }
        objectives.check_ensemble(ensemble.len()).map_err(|e| format!("{ACTION}: ensemble_teachers: {e}"))?;
        for name in &ensemble {
            brain_modelref::ModelRef::parse(name).map_err(|e| format!("{ACTION}: ensemble_teachers \"{name}\": {e}"))?;
        }
        let document = |name: &str, text: &str| serde_json::from_str::<serde_json::Value>(text).map_err(|e| format!("{ACTION}: {name} is not a JSON document: {e}"));
        let optimizer = params.optimizer.as_deref().map(|t| document("optimizer", t).and_then(|v| brain::OptimizerSpec::from_json(&v).map_err(|e| format!("{ACTION}: {e}")))).transpose()?;
        let schedule = params.schedule.as_deref().map(|t| document("schedule", t).and_then(|v| brain::Schedule::from_json(&v).map_err(|e| format!("{ACTION}: {e}")))).transpose()?;
        Ok(Request { params, data, objectives, optimizer, schedule, spread, sharding, checkpoint_at, mixture, utility, probes, ensemble, initial_moments })
    }

    /// The teacher and the ensemble's further teachers, resolved in the model store.
    pub fn teachers(&self, env: &JobEnv) -> Result<Teachers, String> {
        let resolve = |name: &str| job::resolve_model(env.models_dir.as_deref(), "teacher", name);
        Ok(Teachers { first: self.params.teacher.as_deref().map(resolve).transpose()?, ensemble: self.ensemble.iter().map(|n| resolve(n)).collect::<Result<_, _>>()? })
    }

    /// Every digest the request names: its corpora's, its utility probe's and its initial moments'.
    pub fn digests(&self) -> Vec<crate::store::Digest> {
        let mut digests = self.data.digests();
        digests.extend(self.utility.iter().flat_map(|u| u.sources()).chain(self.initial_moments.iter()).filter_map(|s| if let Source::Digest(d) = s { Some(*d) } else { None }));
        digests
    }

    /// The SDK run over the staged corpora, every setting applied.
    pub fn pretrain(&self, base_dir: &std::path::Path, teachers: &Teachers, staged: &job::Staged, out_dir: &std::path::Path) -> Result<brain::Pretrain, String> {
        let mut run = self.settings(base_dir, teachers)?.placed(true).corpus(&staged.train).out_dir(out_dir);
        if let Some(path) = &staged.held_out {
            run = run.held_out(path);
        }
        Ok(run)
    }

    /// The SDK run with every setting that does not depend on a staged corpus: what admission checks
    /// ([`brain::Pretrain::check`]) and what the run trains with.
    pub fn settings(&self, base_dir: &std::path::Path, teachers: &Teachers) -> Result<brain::Pretrain, String> {
        let p = &self.params;
        let mut run = brain::Pretrain::from_pretrained(utf8(base_dir)?)
            .steps(p.steps)
            .batch(p.batch)
            .block(p.block)
            .grad_accum(p.grad_accum)
            .eval_every(p.eval_every)
            .eval_batches(p.eval_batches)
            .strict_updates(p.strict_updates)
            .head_skipping(p.head_skipping.unwrap_or(false))
            .mup(p.mup.unwrap_or(false))
            .stages(p.stages.unwrap_or(0))
            .objectives(self.objectives.clone())
            .checkpoint_at(self.checkpoint_at.clone());
        if let Some((weights, exhaustion)) = &self.mixture {
            run = run.mixture(weights.clone(), *exhaustion);
        }
        if let Some(dir) = &teachers.first {
            run = run.teacher(utf8(dir)?);
        }
        if !teachers.ensemble.is_empty() {
            run = run.ensemble_teachers(teachers.ensemble.iter().map(|d| utf8(d).map(str::to_string)).collect::<Result<Vec<_>, _>>()?);
        }
        if let Some(precision) = train_precision_of(ACTION, p.train_precision.as_deref())? {
            run = run.train_precision(precision);
        }
        let budget = budget_of(p.budget.as_deref())?;
        if let Some(tokens) = budget.max_tokens {
            run = run.max_tokens(tokens);
        }
        if let Some(seconds) = budget.max_seconds {
            run = run.max_seconds(seconds);
        }
        if let Some(arch) = &p.arch {
            run = run.arch(arch.as_str());
        }
        if let Some(passes) = p.loop_passes {
            run = run.loop_passes(passes);
        }
        if let Some(degree) = p.expert_parallel {
            run = run.expert_parallel(degree);
        }
        if let Some((stage_lr, clip)) = pipetempo_of(p.pipetempo.as_deref())? {
            run = run.pipetempo(stage_lr, clip);
        }
        if let Some(schedule) = &p.pipeline_schedule {
            run = run.pipeline_schedule(brain::PipelineSchedule::parse(schedule).map_err(|e| format!("{ACTION}: pipeline_schedule: {e}"))?);
        }
        if let Some(v) = p.lr {
            run = run.lr(v);
        }
        if let Some(beta) = p.exit_entropy {
            run = run.exit_entropy(beta);
        }
        if let Some(v) = p.min_lr {
            run = run.min_lr(v);
        }
        if let Some(v) = p.warmup {
            run = run.warmup(v);
        }
        if let Some(v) = p.weight_decay {
            run = run.weight_decay(v);
        }
        if let Some(v) = p.grad_clip {
            run = run.grad_clip(v);
        }
        if let Some(v) = &p.separator {
            run = run.separator(v.as_str());
        }
        if let Some(v) = p.seed {
            run = run.seed(v);
        }
        if let Some(spec) = &self.optimizer {
            run = run.optimizer(spec.clone());
        }
        if let Some(schedule) = &self.schedule {
            run = run.schedule(schedule.clone());
        }
        Ok(run)
    }
}

/// The run of `request` over the base in `base_dir`, every setting checked as the run would ([`brain::Pretrain::check`]),
/// and how it shards over its ranks with what each rank asks of a card of this server
/// ([`brain::Pretrain::sharding_plan`]): what admission charges every claimed card and what the run trains with.
pub fn plan(env: &JobEnv, request: &Request, base_dir: &std::path::Path) -> Result<(brain::PretrainPlan, brain::ShardingPlan), String> {
    let run = request.settings(base_dir, &request.teachers(env)?)?;
    let checked = run.check().map_err(|e| format!("{ACTION}: {e}"))?;
    let sharded = run.sharding_plan(request.spread.world(), env.largest_card_bytes, request.sharding).map_err(|e| format!("{ACTION}: {e}"))?;
    Ok((checked, sharded))
}

/// The run's resolved settings with the ones only the request knows (the base and teachers by name, the cards, the job,
/// the mixture's exhaustion policy, the utility probe), so `resolved` states every param the action declares that changes what is
/// trained.
fn served_resolved(p: &Params, mut resolved: serde_json::Value) -> serde_json::Value {
    resolved["base"] = json!(p.base);
    resolved["teacher"] = json!(p.teacher);
    resolved["probes"] = p.probes.as_deref().and_then(|t| serde_json::from_str::<serde_json::Value>(t).ok()).unwrap_or(serde_json::Value::Null);
    resolved["utility"] = p.utility.as_deref().and_then(|t| serde_json::from_str::<serde_json::Value>(t).ok()).unwrap_or(serde_json::Value::Null);
    resolved["ensemble_teachers"] = p.ensemble_teachers.as_deref().and_then(|t| serde_json::from_str::<serde_json::Value>(t).ok()).unwrap_or_else(|| json!([]));
    resolved["cards"] = json!(p.cards);
    resolved["job"] = json!(p.job);
    resolved["mixture_exhaustion"] = json!(p.mixture_exhaustion);
    // The moments by the document that named them, not the staged file's path on this server.
    resolved["initial_moments"] = p.initial_moments.as_deref().and_then(|t| serde_json::from_str::<serde_json::Value>(t).ok()).unwrap_or(serde_json::Value::Null);
    resolved
}

/// What `validate_only` answers: the settings the run would train with, as the trainer resolved them, and the memory
/// it would reserve on each card.
fn validation_report(p: &Params, plan: &brain::PretrainPlan, sharded: &brain::ShardingPlan) -> serde_json::Value {
    json!({
        "status": "valid",
        "objective": "pretrain",
        "base": p.base,
        "arch": plan.arch,
        "steps": p.steps,
        "batch": p.batch,
        "block": p.block,
        "grad_accum": p.grad_accum,
        "separator": plan.separator,
        "separator_id": plan.separator_id,
        "exit_entropy": plan.exit_entropy,
        "resolved": served_resolved(p, plan.resolved.clone()),
        "train_precision": p.train_precision.clone().unwrap_or_else(|| "fp32".to_string()),
        "cards": p.cards,
        "sharding": crate::parallel::sharding_name(sharded.sharding),
        "device_bytes": sharded.footprint.device_bytes,
        "footprint": sharded.footprint.reason,
    })
}

/// Publishes the milestone checkpoint `kept` like the final one (its manifest to the artifact store, and with
/// `install_as` installed as [`milestone_name`]), with the held-out scores it took as a file of their own: its entry of
/// the report's `checkpoints`.
fn publish_milestone(env: &JobEnv, kept: &brain::MilestoneCheckpoint, install_as: Option<&str>, resumed: bool) -> Result<serde_json::Value, String> {
    let mut entry = kept.report();
    let digest = match &env.store {
        Some(store) => crate::consolidate::publish_checkpoint(store, &kept.dir)?.0,
        None => crate::consolidate::manifest_digest(&kept.dir)?,
    };
    entry["digest"] = json!(digest.hex());
    if let Some(name) = install_as {
        let models_dir = env.models_dir.as_deref().ok_or("pretrain: this server has no model store to install into")?;
        let installed = crate::consolidate::install(models_dir, &milestone_name(name, kept.step), &kept.dir, resumed)?;
        entry["served"] = json!(env.installed.serve(&installed));
        entry["installed_as"] = json!(installed);
    }
    if let (Some(scores), Some(store)) = (&kept.scored, &env.store) {
        let (_, file) = crate::score_text::report_of(scores);
        let published = store.publish_bytes(file.to_string().as_bytes()).map_err(|e| crate::job::store_failure(&e))?;
        entry["scored"]["digest"] = json!(published.hex());
    }
    Ok(entry)
}

/// Runs the `pretrain` job `inv` on `devices`, the cards claimed for it: on the one this thread is scoped to, or as one
/// rank per card of the request's spread ([`crate::parallel::train_as_ranks`]), sharded as [`plan`] says.
pub fn run(env: &JobEnv, inv: &Invocation, devices: &[residency::Device], progress: &mut dyn FnMut(Progress)) -> ActionResult {
    inv.cancel.check()?;
    let request = Request::from_invocation(inv)?;
    let p = &request.params;
    if p.validate_only {
        let base_dir = job::resolve_base(env.models_dir.as_deref(), &p.base)?;
        let (checked, sharded) = plan(env, &request, &base_dir)?;
        let mut outcome = capability::Outcome::new();
        outcome.outputs = validation_report(p, &checked, &sharded);
        return Ok(outcome);
    }
    let resumable = match open_run_resharding(env, ACTION, p.resume_key.as_deref(), inv, p.seed, &request.spread.layout(request.sharding))? {
        Some(crate::runs::Opened::Completed(mut result)) => {
            result["resume"] = crate::runs::completed_report(p.resume_key.as_deref().unwrap_or_default());
            let mut outcome = capability::Outcome::new();
            outcome.outputs = result;
            return Ok(outcome);
        }
        Some(crate::runs::Opened::Run(run)) => Some(*run),
        None => None,
    };
    let base_dir = job::resolve_base(env.models_dir.as_deref(), &p.base)?;
    let teachers = request.teachers(env)?;
    let (_, sharded) = plan(env, &request, &base_dir)?;
    let work = Workdir::create(env)?;
    progress(Progress::event(0, p.steps, json!({"type": "stage", "stage": "staging the corpora", "phase": crate::observe::STAGING})));
    let mut staged = job::stage(&request.data, &inv.blobs, env.store.as_ref(), &work)?;
    // A token corpus by its manifest's digest trains as the directory it lists (its tokenizer is checked against the
    // base's when it is opened).
    if let Some(dir) = crate::tokenize::stage_token_corpus(&request.data.train, env.store.as_ref(), &work, &inv.cancel, ACTION)? {
        staged.train = dir;
    }
    inv.cancel.check()?;
    let out_dir = work.path().join("run");
    let mut run = request.pretrain(&base_dir, &teachers, &staged, &out_dir)?;
    // A caller steers its own run through the job's control input, applied at step boundaries.
    let resumable_run = resumable.is_some();
    let _steering = inv.inbox.take().map(|receiver| {
        let handle = brain::RunControl::new();
        run = run.clone().run_control(handle.clone());
        let domains = request.mixture.as_ref().map(|(weights, _)| weights.iter().map(|(d, _)| d.clone()).collect()).unwrap_or_default();
        crate::run_control::answer(receiver, crate::run_control::Steerable { handle, domains, resumable: resumable_run })
    });
    if let Some(probe) = &request.utility {
        let candidates = work.path().join("utility-candidates.jsonl");
        let target = work.path().join("utility-target.jsonl");
        job::bring(&probe.candidates, &inv.blobs, env.store.as_ref(), work.staging(), &candidates)?;
        job::bring(&probe.target, &inv.blobs, env.store.as_ref(), work.staging(), &target)?;
        let documents = count_documents(&candidates)?;
        if documents == 0 || documents > MAX_UTILITY_DOCUMENTS {
            return Err(format!("{ACTION}: the utility candidates hold {documents} documents; a probe measures 1 to {MAX_UTILITY_DOCUMENTS}"));
        }
        run = run.utility_probe(candidates, target, probe.every, probe.sketch_dim);
    }
    if let Some(probes) = &request.probes {
        // The first texts of the held-out corpus, bounded as the probe action bounds its probe set.
        let texts = match &staged.held_out {
            Some(held_out) => {
                let path = work.path().join("probe-texts.jsonl");
                first_lines(held_out, &path, crate::probe::MAX_TEXTS)?;
                Some(path)
            }
            None => None,
        };
        run = run.probes(probes.every, texts, probes.induction_rows);
    }
    if let Some(source) = &request.initial_moments {
        let moments = work.path().join("initial-moments.safetensors");
        job::bring(source, &inv.blobs, env.store.as_ref(), work.staging(), &moments)?;
        run = run.initial_moments(moments);
    }
    if let Some(r) = &resumable {
        run = run.seed(r.seed()).resume_state(r.state_path()).checkpoint_every(p.checkpoint_every.unwrap_or(crate::runs::DEFAULT_CHECKPOINT_EVERY)).milestones_dir(r.milestones_dir());
    }
    let milestones_dir = resumable.as_ref().map(crate::runs::Run::milestones_dir);
    progress(Progress::event(0, p.steps, json!({"type": "stage", "stage": "encoding the corpora, loading the base and training", "phase": crate::observe::MODEL_LOAD})));
    let began = Instant::now();
    let frame = |step: &brain::FineTuneProgress| Progress::event(step.step, step.steps, job::step_frame(step, began.elapsed().as_secs_f64()));
    let outcome = if request.spread.ranked() {
        // Every rank draws the same windows: the resumable run's seed, the request's, or one drawn here for all of
        // them. Rank 0 writes where the run does, this server's other ranks each in a directory of their own; a
        // resumable run's state path is the run's for every rank (the trainer keeps each rank's state apart beside it).
        let seed = resumable.as_ref().map(crate::runs::Run::seed).or(p.seed).unwrap_or_else(brain::random_seed);
        // A run resharded onto this layout continues the previous layout's committed state (and its job plan).
        let rank = |i: usize, rank: brain::DataParallel, frames: Option<std::sync::mpsc::Sender<Progress>>| {
            let rank = match &resumable {
                Some(run) => run.reshard_rank(rank).map_err(trainer_failure)?,
                None => rank,
            };
            let dir = if i == 0 { out_dir.clone() } else { work.path().join(format!("rank-{i}")) };
            let outcome = run.clone().out_dir(dir).seed(seed).data_parallel(rank).run_with(&inv.cancel, |step| {
                if let Some(frames) = &frames {
                    let _ = frames.send(frame(step));
                }
            });
            outcome.map_err(trainer_failure)
        };
        let mut outcomes = crate::parallel::train_as_ranks(&request.spread, ACTION, env, devices, sharded.sharding, rank, progress)?;
        outcomes.swap_remove(0)
    } else {
        run.run_with(&inv.cancel, |step| progress(frame(step))).map_err(trainer_failure)?
    };
    if outcome.status != brain::FineTuneStatus::Completed {
        return Err(capability::failure::CANCELLED.to_string());
    }
    work.ensure_within_quota()?;
    // A server that runs none of a job's rank 0 answers for its ranks only: the server of rank 0 publishes the run.
    if let Some(mut answer) = request.spread.answer_for_ranks("pretrain") {
        if let Some(r) = resumable {
            r.finish(&mut answer, outcome.resumed_at)?;
        }
        let mut result = capability::Outcome::new();
        result.outputs = answer;
        return Ok(result);
    }
    let checkpoint = outcome.checkpoint.clone().ok_or("pretrain: the run completed with no checkpoint")?;
    let mut report = outcome.report();
    report["resolved"] = served_resolved(p, report["resolved"].take());
    report["utility"] = serde_json::Value::Array(outcome.utility.iter().map(|(step, measured)| {
        let mut entry = crate::utility::report(measured);
        if let Some(fields) = entry.as_object_mut() {
            fields.remove("status");
            fields.remove("objective");
            fields.insert("step".into(), json!(step));
        }
        entry
    }).collect());
    report["probes"] = serde_json::Value::Array(outcome.probes.iter().map(|(step, measured)| json!({"step": step, "probe": measured})).collect());
    let resumed = resumable.as_ref().is_some_and(|r| r.resumed);
    report["checkpoints"] = serde_json::Value::Array(outcome.checkpoints.iter().map(|kept| publish_milestone(env, kept, p.install_as.as_deref(), resumed)).collect::<Result<_, _>>()?);
    let mut result = checkpoint_outcome_of(env, &checkpoint, p.install_as.as_deref(), report, resumable.map(|r| (r, outcome.resumed_at)))?;
    // The run's result is recorded with every milestone it published: their copies in the run's record go.
    if let Some(dir) = milestones_dir {
        std::fs::remove_dir_all(&dir).ok();
    }
    if env.store.is_none() {
        let text = result.outputs.to_string();
        result = result.blob("report", Blob::new(Media::Text, text.into_bytes()));
    }
    Ok(result)
}
