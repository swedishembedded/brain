// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training services that accept a fine-tune as
// a typed, bounded request and refuse everything else at the boundary, for its
// clients. If your team needs expertise in exposing model training as a
// service without exposing the host, you can procure our services by sending
// an email to info@swedishembedded.com.

//! The `train` action's contract: its [`ActionSpec`], and the typed request
//! built from an invocation that passed it.
//!
//! The scalar settings are ordinary params, bounded by the spec (a caller sees
//! and is held to the ranges). Where the data comes from is a document in the
//! `data` param, parsed into [`DataRefs`] with unknown fields refused: each
//! dataset is either an input blob of the call (a file descriptor over D-Bus)
//! or a digest in the server's artifact store. A caller never names a path.

use brain::policy_gradient_settings::{PgSetting, Served, SettingKind, SETTINGS};
use capability::{ActionSpec, BlobSpec, Invocation, Media, ParamSpec, ParamType};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::store::Digest;

/// The model id the training workload is registered under.
pub const MODEL: &str = "brain/train";
/// The action's name.
pub const ACTION: &str = "train";

/// The most replay datasets (`replay` plus `weighted_replay`) a run mixes in.
pub const MAX_REPLAY_SETS: usize = 8;
/// The input blobs of the action, in the order a replay set takes them.
pub const REPLAY_BLOBS: [&str; MAX_REPLAY_SETS] = ["replay_0", "replay_1", "replay_2", "replay_3", "replay_4", "replay_5", "replay_6", "replay_7"];
/// The longest `data` document accepted, in bytes.
pub const MAX_DATA_DOCUMENT_BYTES: usize = 64 * 1024;
/// The most evaluations (`steps / eval_every`) one run takes, so its report, which lists them, is bounded.
pub const MAX_EVALUATIONS: u32 = 1024;
/// The longest adapter id accepted.
pub const MAX_ADAPTER_ID_LEN: usize = 200;
/// What the trainer applies to each LoRA and objective setting a request omits, by param name, read from the trainer's
/// own defaults: [`brain::PolicyGradientConfig::default`] for the policy gradient, the preference trainer's and the
/// LoRA fine-tunes' constants for the rest. `GET /v1/capabilities` declares each as the param's `implied_default`
/// (never filled in: naming a setting of another objective is refused). A setting whose default is off (an unset
/// `clip_eps_high`, `max_step_kl`, ...) has none.
pub fn implied_defaults() -> Map<String, Value> {
    // An f32 as the decimal it was written as, not its widened binary value (0.2, not 0.20000000298023224).
    let float = |v: f32| v.to_string().parse::<f64>().map(Value::from).unwrap_or(Value::Null);
    let declared = [
        ("rank", Some(json!(brain::DEFAULT_LORA_RANK))),
        ("lr", Some(float(brain::DEFAULT_LORA_LR))),
        ("weight_decay", Some(float(brain::LORA_WEIGHT_DECAY))),
        ("champion_beta", Some(float(brain::DEFAULT_CHAMPION_BETA))),
        ("beta", Some(float(brain::DEFAULT_DPO_BETA))),
        ("loss", Some(json!(brain::PairLoss::default().name()))),
        ("gamma", Some(float(brain::DEFAULT_SIMPO_GAMMA))),
        ("nll_weight", Some(float(brain::DEFAULT_DPO_NLL_WEIGHT))),
        ("keep_reasoning", Some(json!(brain::DEFAULT_DPO_KEEP_REASONING))),
        ("desirable_weight", Some(float(brain::DEFAULT_KTO_DESIRABLE_WEIGHT))),
        ("undesirable_weight", Some(float(brain::DEFAULT_KTO_UNDESIRABLE_WEIGHT))),
        ("top_k", Some(json!(brain::DEFAULT_DISTILL_TOP_K))),
    ];
    let pg = brain::PolicyGradientConfig::default();
    let policy_gradient = SETTINGS.iter().filter_map(|s| {
        let value = match s.served {
            Served::Param => s.get(&pg),
            Served::Own(value) => value(&pg),
            Served::No(_) => return None,
        };
        let value = match (s.kind, value.as_f64()) {
            (SettingKind::Float { .. }, Some(v)) => float(v as f32),
            _ => value,
        };
        Some((s.name, (!value.is_null()).then_some(value)))
    });
    declared.into_iter().chain(policy_gradient).filter_map(|(name, v)| Some((name.to_string(), v?))).collect()
}

/// What the training action is.
pub fn action_spec() -> ActionSpec {
    let mut spec = spec_without_defaults();
    let defaults = implied_defaults();
    for p in &mut spec.params {
        if let Some(v) = defaults.get(&p.name) {
            p.implied_default = Some(v.clone());
        }
    }
    spec
}

fn spec_without_defaults() -> ActionSpec {
    let optional_f = |name: &str, help: &str, min: f64, max: f64| ParamSpec::new(name, ParamType::Float, help).min(min).max(max);
    let blob = |name: &str, help: &str| BlobSpec::new(name, Media::Bytes, help);
    let mut spec = ActionSpec::new(ACTION, "fine-tune a chat model's LoRA adapter on a chat dataset, by supervised imitation, by the clipped policy gradient on rollouts, or by direct preference optimization on chosen/rejected pairs (datasets in by blob or artifact digest, the adapter out by digest or blob)")
        .training()
        .streaming()
        .cancellable()
        .param(ParamSpec::new("base", ParamType::Str, "the base model, `<vendor>/<repo>` in the server's model store").required())
        .param(ParamSpec::new("data", ParamType::Str, "JSON document naming the datasets: {\"train\": SRC, \"held_out\"?, \"held_out_text\"?, \"monitor\"?, \"start_adapter\"?, \"replay\"?: [SRC], \"weighted_replay\"?: [{SRC fields, \"share\"}]} where SRC is {\"digest\": \"<blake3 hex>\"} (an artifact of the server's store) or {\"blob\": \"<input name>\"} (an input blob of this call); exactly one of data and stream"))
        .param(ParamSpec::new("stream", ParamType::Str, "rollout groups posted while the job runs (`POST /v1/jobs/{id}/records`, D-Bus `Input`) instead of a dataset, trained by the policy gradient: JSON document {\"publish_adapter\": \"<vendor>/<repo>:<owner>:<name>:<tag>\", \"publish_every\": STEPS, \"step_tokens\": TOKENS, \"queue_tokens\": TOKENS, \"max_staleness\"?: VERSIONS, \"max_steps\"?: STEPS, \"top_k\"?: K, \"start_adapter\"?: SRC, \"retain_versions\"?: N} (top_k: the sampler top-K the records carry, with estimator score-centred); every publish_every steps the adapter is served under publish_adapter as its next version, and with retain_versions also under <publish_adapter>-v<version> for the N newest versions; instead of publish_adapter, publish_weights (same id form) trains every weight and serves each version as a model of its own, optionally from \"start_weights\": {\"version\": \"<served version id>\"}; exactly one of data and stream"))
        .param(ParamSpec::new("objective", ParamType::Enum(vec!["sft".into(), "policy_gradient".into(), "preference".into(), "feedback".into(), "distill".into()]), "supervised imitation; the clipped policy gradient on rollout records that carry a reward and group (training-record contract v2) or a teacher context; preference optimization on `generic-preference-v1` pairs by the pair loss `loss` (`dataset` and `held_out` hold pairs); KTO on `generic-feedback-v1` desirable and undesirable completions; or top-K distillation from a teacher policy of the same base on the supervised turns of chat records").default(json!("sft")))
        .param(ParamSpec::new("steps", ParamType::Int, "optimiser steps").default(json!(100)).min(1.0).max(1_000_000.0).step(1.0))
        .param(ParamSpec::new("rank", ParamType::Int, "LoRA rank of a fresh adapter; a continued adapter keeps its own (default 8)").min(1.0).max(256.0).step(1.0))
        .param(optional_f("alpha", "LoRA alpha (default 2 x rank)", 0.0, 1024.0))
        .param(optional_f("lr", "peak learning rate", 0.0, 1.0))
        .param(optional_f("weight_decay", "AdamW weight decay on the adapter", 0.0, 1.0))
        .param(optional_f("champion_beta", "sft, policy_gradient: the weight of the KL-to-champion term on rehearsal tokens (the supervised answers whose records carry the champion's champion_logprobs), trained by beta * (e^u - u - 1), u the policy's log-probability less the champion's, instead of cross-entropy", 0.0, 1000.0))
        .param(ParamSpec::new("grad_accum", ParamType::Int, "records averaged into one optimiser step").default(json!(1)).min(1.0).max(4096.0).step(1.0))
        .param(ParamSpec::new("micro_batch_rows", ParamType::Int, "sft, policy_gradient: records a micro-batch holds, trained together with each record exactly as alone (a divisor of grad_accum; a stream's step is cut into micro-batches of this many of its records). Unset, the most that fit the card within a token budget").min(1.0).max(4096.0).step(1.0))
        .param(ParamSpec::new("strict_updates", ParamType::Bool, "abort at the first optimiser step whose loss or gradient is not finite (off: such a step is skipped, and the run aborts on the third in a row); the adapter is never updated with a non-finite value").default(json!(false)))
        .param(ParamSpec::new("seed", ParamType::Int, "seed of a fresh adapter's initialisation and the batch order (random when omitted; the report carries the one used)").min(0.0))
        .param(crate::parallel::cards_param("the run's whole footprint", "every objective but feedback"))
        .param(crate::parallel::job_param("sharding replicated", " and an objective other than feedback"))
        .param(ParamSpec::new("max_block", ParamType::Int, "the longest training row in tokens: the memory reserved for the run is sized to it, and a record longer than it is refused by name").default(json!(8192)).min(64.0).max(1_048_576.0).step(1.0))
        .param(ParamSpec::new("thinking", ParamType::Bool, "train the model to reason before it answers (off: trained for no-think mode); sft and policy_gradient only").default(json!(true)))
        .param(ParamSpec::new("pack_answers", ParamType::Bool, "train a record that supervises several turns as one sequence; sft and policy_gradient only").default(json!(false)))
        .param(ParamSpec::new("arch", ParamType::Str, "the base's architecture (`qwen3`, `qwen35`) when its directory carries no config.json to tell it by; a Hugging Face checkpoint needs none"))
        .param(ParamSpec::new("train_precision", ParamType::Str, "a stream with `publish_weights` (every weight of the base trains): what each trainable parameter, its gradient and its optimiser state are stored as, `key=value,...` (e.g. `weights=bf16,projected=RANK`); the default is fp32 everywhere"))
        .param(ParamSpec::new("base_format", ParamType::Str, "how the frozen base is held: f32, bf16, int8, nf4, fp8, ...; refused by name when the architecture's trainer does not hold it (default: the tier that fits the card)"))
        .param(ParamSpec::new("eval_every", ParamType::Int, "steps between evaluations of the monitoring and held-out records (0: none)").default(json!(0)).min(0.0).max(1_000_000.0).step(1.0))
        .param(ParamSpec::new("patience", ParamType::Int, "evaluations without improvement before the run stops (0: never)").default(json!(0)).min(0.0).max(1_000_000.0).step(1.0))
        .param(optional_f("replay_share", "the share of draws that come from the replay sets in all, in (0, 1)", 0.0, 1.0))
        .param(ParamSpec::new("adapter_id", ParamType::Str, "the id written on the adapter's card"))
        .param(ParamSpec::new("keep_evaluations", ParamType::Bool, "also publish the adapter of every evaluation (needs eval_every > 0)").default(json!(false)))
        .param(ParamSpec::new("return_adapter", ParamType::Bool, "also return the adapter as an output blob (a file descriptor over D-Bus); over HTTP take it by digest from the artifact store").default(json!(false)));
    for p in policy_gradient_params() {
        let beside_the_teacher_model = p.name == "distill_teacher";
        spec = spec.param(p);
        if beside_the_teacher_model {
            spec = spec.param(ParamSpec::new("top_k", ParamType::Int, "distill: the teacher's most likely tokens kept per position (default 16)").min(1.0).max(256.0).step(1.0));
        }
    }
    spec = spec
        .param(ParamSpec::new("loss", ParamType::Enum(brain::PairLoss::NAMES.iter().map(|n| n.to_string()).collect()), "preference: the pair loss: `dpo` (default), `ipo`, or the reference-free `simpo` and `orpo`, which score no reference"))
        .param(optional_f("gamma", "preference with loss simpo: the target margin (default 0.5)", 0.0, 100.0))
        .param(optional_f("beta", "preference, feedback: the temperature of the preference loss (default 0.1; simpo's beta, orpo's lambda)", 0.0, 100.0))
        .param(optional_f("nll_weight", "preference: the weight of the supervised likelihood of the chosen answer added to the loss (default 0)", 0.0, 1000.0))
        .param(ParamSpec::new("keep_reasoning", ParamType::Bool, "preference, feedback: train on the reasoning of each candidate (the template drops a closed think block from an assistant turn otherwise)"))
        .param(optional_f("desirable_weight", "feedback: the weight of a desirable example's term (default 1)", 0.0, 1000.0))
        .param(optional_f("undesirable_weight", "feedback: the weight of an undesirable example's term (default 1)", 0.0, 1000.0))
        .param(crate::consolidate::allow_cpu_param())
        .param(crate::consolidate::resume_key_param())
        .param(crate::consolidate::checkpoint_every_param())
        .param(ParamSpec::new("validate_only", ParamType::Bool, "check the request and answer with what the run would train with, without training: the settings against the base and its architecture's trainer (objective, arch, base_format, rank, the policy-gradient or pair-loss settings), the memory the run needs on a card of this server, and every dataset read as the trainer reads it (a refused record named by its line, an example longer than max_block refused); host work that takes no card and publishes nothing. A setting the run would refuse is refused the same way, at submission").default(json!(false)))
        .input(blob("dataset", "the training records (`generic-messages-v2` JSONL; raw-text `{\"text\": ...}` records for sft, each a document followed by a separator token with every token supervised and no chat template, a dataset holding one kind of record, which `check_dataset` kind `text` lists; `generic-preference-v1` pairs for preference; `generic-feedback-v1` judged completions for feedback)"))
        .input(blob("held_out", "records scored before and after, never trained on (preference pairs for preference)"))
        .input(blob("held_out_text", "the writer's own text, scored before and after beside the held-out records"))
        .input(blob("monitor", "records scored every eval_every steps"))
        .input(blob("adapter", "the adapter to continue instead of starting a fresh one"));
    for name in REPLAY_BLOBS {
        spec = spec.input(blob(name, "a replay dataset"));
    }
    spec.output(BlobSpec::new("adapter", Media::Bytes, "the trained adapter (only when return_adapter is set)")).output(BlobSpec::new("record", Media::Text, "the training record the trainer wrote beside the adapter (JSON); published to the artifact store (record_digest) when there is one, returned when return_adapter is set or there is none"))
}

/// The params of the policy gradient, in the order the action lists them: `algorithm`, each served setting of the one
/// declaration ([`brain::policy_gradient_settings`]), and, beside the two settings they complete, the request-level
/// params that are no field of the configuration: the constant of a constant-length aggregation and the teacher model
/// of on-policy distillation.
fn policy_gradient_params() -> Vec<ParamSpec> {
    let mut params = vec![ParamSpec::new("algorithm", ParamType::Enum(brain::PolicyGradientAlgorithm::ALL.iter().map(|a| a.name().to_string()).collect()), "policy gradient: a named algorithm whose settings are the defaults of this run (any setting named beside it overrides it): `grpo` (z-score, seq-mean, symmetric clip, the KL term), `dr-grpo` (mean-centred, constant-length over max_block, no KL), `dapo` (z-score, clip-higher 0.28, token-sum, truncated masked, no KL) or `rloo` (leave-one-out, token-sum); the result records every setting the run trained with")];
    for s in SETTINGS.iter().filter(|s| !matches!(s.served, Served::No(_))) {
        params.push(setting_param(s));
        match s.name {
            "loss_agg" => params.push(ParamSpec::new("loss_agg_length", ParamType::Int, "policy gradient with loss_agg constant-length: the constant, in tokens, every sequence's token sum is divided by (default max_block)").min(1.0).max(1_048_576.0).step(1.0)),
            "teacher" => params.push(ParamSpec::new("distill_teacher", ParamType::Str, "policy gradient: on-policy distillation from another model, `<vendor>/<repo>` in the server's model store: the teacher whose scores of the sampled answers the rollout records carry. Its tokenizer is compared with the base's; per-token scores (`teacher_logprobs`) train only for identical tokenizers and are refused otherwise, per-answer scores (`teacher_logprob`, the higher-variance sequence-level estimator) train for any teacher. Only its tokenizer is read")),
            _ => {}
        }
    }
    params
}

/// The param a served setting is, typed and bounded as its row declares.
fn setting_param(s: &PgSetting) -> ParamSpec {
    match s.kind {
        SettingKind::Float { min, max } => ParamSpec::new(s.name, ParamType::Float, s.help).min(min).max(max),
        SettingKind::Choice(values) => ParamSpec::new(s.name, ParamType::Enum(values().into_iter().map(String::from).collect()), s.help),
        SettingKind::Switch => ParamSpec::new(s.name, ParamType::Bool, s.help),
        SettingKind::Text | SettingKind::Document | SettingKind::Computed => ParamSpec::new(s.name, ParamType::Str, s.help),
    }
}

/// Where one dataset comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// An input blob of the call, by its name.
    Blob(String),
    /// An artifact of the server's store.
    Digest(Digest),
}

/// A source as it is written in the `data` document: exactly one of the two fields.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SourceDoc {
    digest: Option<String>,
    blob: Option<String>,
}

impl SourceDoc {
    pub(crate) fn resolve(self, what: &str) -> Result<Source, String> {
        match (self.digest, self.blob) {
            (Some(digest), None) => Digest::parse(&digest).map(Source::Digest).map_err(|e| format!("data.{what}.digest: {e}")),
            (None, Some(blob)) => Ok(Source::Blob(blob)),
            _ => Err(format!("data.{what}: name exactly one of \"digest\" and \"blob\"")),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WeightedDoc {
    digest: Option<String>,
    blob: Option<String>,
    share: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DataDoc {
    train: SourceDoc,
    held_out: Option<SourceDoc>,
    held_out_text: Option<SourceDoc>,
    monitor: Option<SourceDoc>,
    start_adapter: Option<SourceDoc>,
    #[serde(default)]
    replay: Vec<SourceDoc>,
    #[serde(default)]
    weighted_replay: Vec<WeightedDoc>,
}

/// The longest separator token a request names, in bytes.
pub const MAX_SEPARATOR_BYTES: usize = 128;

/// The datasets of a run, and where each comes from.
#[derive(Clone, Debug, PartialEq)]
pub struct DataRefs {
    pub train: Source,
    pub held_out: Option<Source>,
    pub held_out_text: Option<Source>,
    pub monitor: Option<Source>,
    pub start_adapter: Option<Source>,
    pub replay: Vec<Source>,
    pub weighted_replay: Vec<(Source, f32)>,
}

impl DataRefs {
    /// Parses and checks the `data` document. `deny_unknown_fields` throughout; a replay set count past
    /// [`MAX_REPLAY_SETS`], a share outside (0, 1) and a blob that is not an input of the action are refused.
    pub fn parse(text: &str) -> Result<DataRefs, String> {
        if text.len() > MAX_DATA_DOCUMENT_BYTES {
            return Err(format!("data: the document is {} bytes; at most {MAX_DATA_DOCUMENT_BYTES} are accepted", text.len()));
        }
        let doc: DataDoc = serde_json::from_str(text).map_err(|e| format!("data: {e}"))?;
        if doc.replay.len() + doc.weighted_replay.len() > MAX_REPLAY_SETS {
            return Err(format!("data: at most {MAX_REPLAY_SETS} replay sets (replay and weighted_replay together)"));
        }
        let optional = |source: Option<SourceDoc>, what: &str| source.map(|s| s.resolve(what)).transpose();
        let refs = DataRefs {
            train: doc.train.resolve("train")?,
            held_out: optional(doc.held_out, "held_out")?,
            held_out_text: optional(doc.held_out_text, "held_out_text")?,
            monitor: optional(doc.monitor, "monitor")?,
            start_adapter: optional(doc.start_adapter, "start_adapter")?,
            replay: doc.replay.into_iter().enumerate().map(|(i, s)| s.resolve(&format!("replay[{i}]"))).collect::<Result<_, _>>()?,
            weighted_replay: doc
                .weighted_replay
                .into_iter()
                .enumerate()
                .map(|(i, w)| {
                    if !(w.share > 0.0 && w.share < 1.0) {
                        return Err(format!("data.weighted_replay[{i}].share: {} is not in (0, 1)", w.share));
                    }
                    SourceDoc { digest: w.digest, blob: w.blob }.resolve(&format!("weighted_replay[{i}]")).map(|s| (s, w.share))
                })
                .collect::<Result<_, _>>()?,
        };
        refs.check_blob_names()?;
        Ok(refs)
    }

    /// Every blob name the document refers to, in the order the run reads them.
    pub fn blob_names(&self) -> Vec<&str> {
        self.sources().into_iter().filter_map(|s| if let Source::Blob(name) = s { Some(name.as_str()) } else { None }).collect()
    }

    fn sources(&self) -> Vec<&Source> {
        [Some(&self.train), self.held_out.as_ref(), self.held_out_text.as_ref(), self.monitor.as_ref(), self.start_adapter.as_ref()]
            .into_iter()
            .flatten()
            .chain(self.replay.iter())
            .chain(self.weighted_replay.iter().map(|(s, _)| s))
            .collect()
    }

    /// Every digest the document refers to.
    pub fn digests(&self) -> Vec<Digest> {
        self.sources().into_iter().filter_map(|s| if let Source::Digest(d) = s { Some(*d) } else { None }).collect()
    }

    fn check_blob_names(&self) -> Result<(), String> {
        let known: Vec<&str> = ["dataset", "held_out", "held_out_text", "monitor", "adapter"].into_iter().chain(REPLAY_BLOBS).collect();
        let names = self.blob_names();
        for (i, name) in names.iter().enumerate() {
            if !known.contains(name) {
                return Err(format!("data: \"{name}\" is not an input of this action (inputs: {})", known.join(", ")));
            }
            if names[..i].contains(name) {
                return Err(format!("data: the input blob \"{name}\" is named twice"));
            }
        }
        Ok(())
    }
}

/// Why the feedback objective (KTO) does not train as ranks: what a shard of its step would optimise.
const FEEDBACK_ON_ONE_CARD: &str = "its reference point is a KL estimate over the step's whole batch, so a rank holding a shard of the batch would estimate another one and optimise another objective";

/// The objective the run trains.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    Sft,
    PolicyGradient,
    Preference,
    Feedback,
    Distill,
}

impl Objective {
    /// The name the spec and the report give it.
    pub fn name(self) -> &'static str {
        match self {
            Objective::Sft => "sft",
            Objective::PolicyGradient => "policy_gradient",
            Objective::Preference => "preference",
            Objective::Feedback => "feedback",
            Objective::Distill => "distill",
        }
    }

    /// The training rows one optimiser step holds at once: a preference step holds both candidates of a pair, a
    /// feedback step an example and its mismatched pair.
    pub fn rows_per_step(self) -> u32 {
        match self {
            Objective::Preference | Objective::Feedback => brain::PAIR_ROWS,
            Objective::Sft | Objective::PolicyGradient | Objective::Distill => 1,
        }
    }
}

/// The scalar settings, exactly the params the spec declares (the invocation was validated against it). The settings of
/// the policy gradient's configuration are in [`Self::policy_gradient`]; `algorithm`, the aggregation with its constant
/// and the teacher model are the request's own, and `teacher` is also the distill objective's.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub base: String,
    pub data: Option<String>,
    pub stream: Option<String>,
    pub objective: Objective,
    pub steps: u32,
    pub rank: Option<u32>,
    pub alpha: Option<f32>,
    pub lr: Option<f32>,
    pub weight_decay: Option<f32>,
    pub champion_beta: Option<f32>,
    pub grad_accum: u32,
    pub micro_batch_rows: Option<u32>,
    pub strict_updates: bool,
    pub seed: Option<u64>,
    pub cards: u32,
    pub job: Option<String>,
    pub max_block: u32,
    pub thinking: bool,
    pub pack_answers: bool,
    pub arch: Option<String>,
    pub base_format: Option<String>,
    pub train_precision: Option<String>,
    pub eval_every: u32,
    pub patience: u32,
    pub replay_share: Option<f32>,
    pub adapter_id: Option<String>,
    pub keep_evaluations: bool,
    pub return_adapter: bool,
    pub algorithm: Option<String>,
    pub loss_agg: Option<String>,
    pub loss_agg_length: Option<u32>,
    pub teacher: Option<String>,
    pub distill_teacher: Option<String>,
    pub top_k: Option<u32>,
    pub beta: Option<f32>,
    pub loss: Option<String>,
    pub gamma: Option<f32>,
    pub nll_weight: Option<f32>,
    pub keep_reasoning: Option<bool>,
    pub desirable_weight: Option<f32>,
    pub undesirable_weight: Option<f32>,
    pub allow_cpu: bool,
    pub resume_key: Option<String>,
    pub checkpoint_every: Option<u32>,
    pub validate_only: bool,
    /// The configuration settings a policy-gradient request names, laid over its algorithm's (empty for another
    /// objective, whose request names none: the guard refuses them by name).
    #[serde(skip)]
    pub policy_gradient: brain::policy_gradient_settings::PgSettingsPatch,
}

/// The settings of the policy gradient's configuration that `Params` declares too: the distill objective names its
/// teacher by `teacher`.
const SHARED_WITH_PARAMS: [&str; 1] = ["teacher"];

/// A request that passed the spec and every check that needs no file and no device.
#[derive(Debug)]
pub struct Request {
    pub params: Params,
    /// The datasets of a run over a dataset; `None` for a stream.
    pub data: Option<DataRefs>,
    /// The settings of a run over rollout groups posted while it runs; `None` for a dataset.
    pub stream: Option<crate::stream::StreamRefs>,
    /// How the run is spread over this server's cards and, with a `job`, over several servers.
    pub spread: crate::parallel::Spread,
}

impl Request {
    /// Reads the validated invocation `inv` as a request, refusing what the spec alone cannot: settings that
    /// belong to the other objective, a `data` document that is malformed or names a blob the call does not
    /// carry (or carries one the document does not use), an adapter id that is not plain text.
    pub fn from_invocation(inv: &Invocation) -> Result<Request, String> {
        let named = |name: &str| inv.params.get(name).is_some_and(|v| !v.is_null());
        let pg_named: Vec<String> = policy_gradient_params().into_iter().map(|p| p.name).filter(|name| named(name)).collect();
        let pg_named: Vec<&str> = pg_named.iter().map(String::as_str).collect();
        let mut fields = inv.params.as_object().cloned().ok_or_else(|| "train: the params are not an object".to_string())?;
        let mut settings = Vec::new();
        for s in SETTINGS.iter().filter(|s| matches!(s.served, Served::Param)) {
            let value = if SHARED_WITH_PARAMS.contains(&s.name) { fields.get(s.name).cloned() } else { fields.remove(s.name) };
            settings.extend(value.filter(|v| !v.is_null()).map(|v| (s.name, v)));
        }
        let mut params: Params = serde_json::from_value(Value::Object(fields)).map_err(|e| format!("train: {e}"))?;
        if params.objective == Objective::PolicyGradient {
            for (name, value) in settings {
                params.policy_gradient.insert(name, value).map_err(|e| format!("train: {name}: {e}"))?;
            }
        }
        let refused = |what: &str| Err(format!("train: {what}"));
        let (data, stream) = match (params.data.as_deref(), params.stream.as_deref()) {
            (Some(data), None) => (Some(DataRefs::parse(data)?), None),
            (None, Some(stream)) => (None, Some(crate::stream::StreamRefs::parse(stream)?)),
            (Some(_), Some(_)) => return refused("name exactly one of data and stream"),
            (None, None) => return refused("name the datasets (data) or a stream of rollout groups (stream)"),
        };
        if let Some(refs) = &stream {
            crate::stream::check_request(&params, refs)?;
        } else if params.train_precision.is_some() {
            return refused("train_precision is the precision of a run over every weight, which a stream with publish_weights is; this run trains an adapter");
        }
        if params.micro_batch_rows.is_some() && !matches!(params.objective, Objective::Sft | Objective::PolicyGradient) {
            return refused(&format!("micro_batch_rows lays out the records of sft and policy_gradient steps; the objective is {}", params.objective.name()));
        }
        if params.objective != Objective::Distill && params.top_k.is_some() {
            return refused(&format!("top_k configures distillation; the objective is {}", params.objective.name()));
        }
        if let (Objective::Distill, Some(data)) = (params.objective, &data) {
            check_distill(&params, data, &pg_named)?;
        }
        if params.objective == Objective::Sft && !pg_named.is_empty() {
            return refused(&format!("{} configure the policy gradient; the objective is sft", pg_named.join(", ")));
        }
        // Each preference setting, and the objectives it belongs to.
        let preference_named: Vec<(&str, &[Objective])> = [
            (params.beta.is_some(), "beta", &[Objective::Preference, Objective::Feedback][..]),
            (params.loss.is_some(), "loss", &[Objective::Preference][..]),
            (params.gamma.is_some(), "gamma", &[Objective::Preference][..]),
            (params.nll_weight.is_some(), "nll_weight", &[Objective::Preference][..]),
            (params.keep_reasoning.is_some(), "keep_reasoning", &[Objective::Preference, Objective::Feedback][..]),
            (params.desirable_weight.is_some(), "desirable_weight", &[Objective::Feedback][..]),
            (params.undesirable_weight.is_some(), "undesirable_weight", &[Objective::Feedback][..]),
        ]
        .into_iter()
        .filter_map(|(named, name, of)| named.then_some((name, of)))
        .collect();
        let foreign: Vec<&str> = preference_named.iter().filter(|(_, of)| !of.contains(&params.objective)).map(|(name, _)| *name).collect();
        if !foreign.is_empty() {
            let owners: Vec<&str> = preference_named.iter().filter(|(_, of)| !of.contains(&params.objective)).flat_map(|(_, of)| of.iter().map(|o| o.name())).fold(Vec::new(), |mut all, o| {
                if !all.contains(&o) {
                    all.push(o);
                }
                all
            });
            return refused(&format!("{} configure the {} objective; the objective is {}", foreign.join(", "), owners.join(" or "), params.objective.name()));
        }
        if let (Objective::Preference | Objective::Feedback, Some(data)) = (params.objective, &data) {
            check_preference(&params, data, &pg_named)?;
        }
        if params.objective == Objective::Preference {
            crate::job::pair_loss(&params)?;
        }
        if params.objective == Objective::PolicyGradient {
            // Every setting the trainer would refuse is refused here, before a job exists.
            crate::job::policy_gradient_config(&params)?.validate().map_err(|why| format!("train: {why}"))?;
        }
        crate::consolidate::check_resume(ACTION, params.resume_key.as_deref(), params.checkpoint_every)?;
        if params.cards > 1 && params.objective == Objective::Feedback {
            return refused(&format!("cards {} trains data-parallel, one rank per card, and the feedback objective trains on one card: {FEEDBACK_ON_ONE_CARD}", params.cards));
        }
        if params.keep_evaluations && params.eval_every == 0 {
            return refused("keep_evaluations needs eval_every > 0");
        }
        if params.patience > 0 && params.eval_every == 0 {
            return refused("patience stops on the evaluations, so it needs eval_every > 0");
        }
        if params.eval_every > 0 && params.steps.div_ceil(params.eval_every) > MAX_EVALUATIONS {
            return refused(&format!("{} steps evaluated every {} is more than {MAX_EVALUATIONS} evaluations; raise eval_every", params.steps, params.eval_every));
        }
        if let Some(id) = &params.adapter_id {
            if id.is_empty() || id.len() > MAX_ADAPTER_ID_LEN || !id.chars().all(|c| c.is_ascii_alphanumeric() || "/:._-".contains(c)) {
                return refused(&format!("adapter_id must be 1 to {MAX_ADAPTER_ID_LEN} characters of letters, digits and / : . _ -"));
            }
            // The id is written on the adapter's card, and a server offers an adapter only under an id in the model
            // reference grammar: refused here, before the run, rather than after it by the server that would serve it.
            if !brain_modelref::ModelRef::parse(id).is_ok_and(|r| r.adapter().is_some()) {
                return refused(&format!("adapter_id {id:?} does not name an adapter: an adapter card is named <vendor>/<repo>:<owner>:<name>:<tag>, as a server offers it"));
            }
        }
        let spread = crate::parallel::Spread::parse(ACTION, params.cards, params.job.as_deref(), params.seed, false)?;
        if spread.job.is_some() && params.objective == Objective::Feedback {
            return refused(&format!("job trains data-parallel across servers, and the feedback objective trains on one card: {FEEDBACK_ON_ONE_CARD}"));
        }
        match (&data, &stream) {
            (Some(data), _) => check_attached(data, inv)?,
            (None, Some(stream)) => stream.check_attached(inv)?,
            (None, None) => unreachable!("one of data and stream was parsed"),
        }
        Ok(Request { params, data, stream, spread })
    }

    /// Every artifact digest the request names.
    pub fn digests(&self) -> Vec<Digest> {
        match (&self.data, &self.stream) {
            (Some(data), _) => data.digests(),
            (None, Some(stream)) => stream.digests(),
            (None, None) => Vec::new(),
        }
    }
}

/// Every blob `data` names is in the call, and every blob the call carries is used.
pub(crate) fn check_attached(data: &DataRefs, inv: &Invocation) -> Result<(), String> {
    check_attached_also(data, &[], inv)
}

/// [`check_attached`] for an action whose other params name the input blobs `also` (each already checked to be
/// attached by them).
pub(crate) fn check_attached_also(data: &DataRefs, also: &[&str], inv: &Invocation) -> Result<(), String> {
    let mut named = data.blob_names();
    named.extend_from_slice(also);
    for name in &named {
        if !inv.blobs.contains_key(*name) {
            return Err(format!("data: the input blob \"{name}\" is named but not attached"));
        }
    }
    if let Some(extra) = inv.blobs.keys().find(|k| !named.contains(&k.as_str())) {
        return Err(format!("data: the input blob \"{extra}\" is attached but the document does not use it"));
    }
    Ok(())
}

/// The teacher of a distillation, as a request names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DistillTeacherRef {
    Base,
    /// The start_adapter, which the request must carry.
    Start,
    /// An adapter of the artifact store.
    Adapter(Digest),
}

impl DistillTeacherRef {
    /// `base`, `start` or `adapter:<blake3 digest>`; omitted, the base.
    pub fn parse(teacher: Option<&str>) -> Result<DistillTeacherRef, String> {
        match teacher {
            None | Some("base") => Ok(DistillTeacherRef::Base),
            Some("start") => Ok(DistillTeacherRef::Start),
            Some(other) => match other.strip_prefix("adapter:") {
                Some(digest) => Digest::parse(digest).map(DistillTeacherRef::Adapter).map_err(|e| format!("train: teacher: {e}")),
                None => Err(format!("train: teacher {other:?} is none of base, start, adapter:<blake3 digest>")),
            },
        }
    }
}

/// What a distillation does not take, refused by name: every policy-gradient setting but `teacher`, the held-out,
/// monitoring and replay sets, and the monitoring settings; a `start` teacher needs the start_adapter it names.
fn check_distill(params: &Params, data: &DataRefs, pg_named: &[&str]) -> Result<(), String> {
    let mut unsupported: Vec<&str> = pg_named.iter().copied().filter(|n| *n != "teacher").collect();
    let sets = [
        (data.held_out.is_some(), "held_out"),
        (data.held_out_text.is_some(), "held_out_text"),
        (data.monitor.is_some(), "monitor"),
        (!data.replay.is_empty(), "replay"),
        (!data.weighted_replay.is_empty(), "weighted_replay"),
        (params.replay_share.is_some(), "replay_share"),
        (params.weight_decay.is_some(), "weight_decay"),
        (params.champion_beta.is_some(), "champion_beta"),
        (params.eval_every > 0, "eval_every"),
        (params.patience > 0, "patience"),
        (params.keep_evaluations, "keep_evaluations"),
        (params.pack_answers, "pack_answers"),
    ];
    unsupported.extend(sets.into_iter().filter_map(|(named, name)| named.then_some(name)));
    if !unsupported.is_empty() {
        return Err(format!("train: {} are not settings of the distill objective (it takes dataset and start_adapter, teacher, top_k, thinking and the optimiser settings)", unsupported.join(", ")));
    }
    if DistillTeacherRef::parse(params.teacher.as_deref())? == DistillTeacherRef::Start && data.start_adapter.is_none() {
        return Err("train: teacher start is the adapter the run starts from; name data.start_adapter".to_string());
    }
    Ok(())
}

/// What a preference run does not take: every setting of the other objectives is refused by name rather than
/// ignored, so a caller who believes it set a replay mix or a monitor is told it did not.
fn check_preference(params: &Params, data: &DataRefs, pg_named: &[&str]) -> Result<(), String> {
    let mut unsupported: Vec<&str> = pg_named.to_vec();
    let sets = [
        (params.objective == Objective::Feedback && data.held_out.is_some(), "held_out"),
        (data.held_out_text.is_some(), "held_out_text"),
        (data.monitor.is_some(), "monitor"),
        (!data.replay.is_empty(), "replay"),
        (!data.weighted_replay.is_empty(), "weighted_replay"),
        (params.replay_share.is_some(), "replay_share"),
        (params.weight_decay.is_some(), "weight_decay"),
        (params.champion_beta.is_some(), "champion_beta"),
        (params.eval_every > 0, "eval_every"),
        (params.patience > 0, "patience"),
        (params.keep_evaluations, "keep_evaluations"),
        (params.pack_answers, "pack_answers"),
        (!params.thinking, "thinking"),
    ];
    unsupported.extend(sets.into_iter().filter_map(|(named, name)| named.then_some(name)));
    if unsupported.is_empty() {
        return Ok(());
    }
    let takes = match params.objective {
        Objective::Feedback => "dataset and start_adapter, beta, desirable_weight, undesirable_weight, keep_reasoning and the optimiser settings",
        _ => "dataset, held_out and start_adapter pairs, beta, nll_weight, keep_reasoning and the optimiser settings",
    };
    Err(format!("train: {} are not settings of the {} objective (it takes {takes})", unsupported.join(", "), params.objective.name()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use capability::Blob;

    fn digest(n: u8) -> String {
        format!("{n:02x}").repeat(32)
    }

    fn validated(params: serde_json::Value, blobs: &[&str]) -> Result<Invocation, String> {
        let mut inv = Invocation::new();
        inv.params = params;
        for name in blobs {
            inv.blobs.insert((*name).to_string(), Blob::new(Media::Bytes, b"{}".to_vec()));
        }
        action_spec().validate_served(inv)
    }

    fn request(params: serde_json::Value, blobs: &[&str]) -> Result<Request, String> {
        Request::from_invocation(&validated(params, blobs)?)
    }

    /// The policy-gradient part of the served contract is the one it was before its settings were declared once
    /// (EC-1, pinned on 41aec7d47): every param from `algorithm` to `advantage_norm`, with its name, type, help,
    /// range, default and implied default, in order, and so what `GET /v1/capabilities` shows. The blake3 of their
    /// debug form.
    #[test]
    fn the_served_policy_gradient_params_are_pinned() {
        let spec = action_spec();
        let at = |name: &str| spec.params.iter().position(|p| p.name == name).unwrap();
        let params = &spec.params[at("algorithm")..=at("advantage_norm")];
        assert_eq!(blake3::hash(format!("{params:?}").as_bytes()).to_hex().to_string(), "884fc46845fc8a906070bf5247f5f4da071312a0f68f5ae7d88be5021edea9a7");
    }

    /// EC-1: every setting of the policy gradient's one declaration is a param of the action (or says why not), is
    /// refused by name for an objective it does not configure, and a request setting it to its row's example, a value
    /// off the default, trains with exactly that value and every other setting at its default.
    #[test]
    fn every_policy_gradient_setting_is_served_and_reaches_the_configuration() {
        let spec = action_spec();
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        let default = brain::PolicyGradientConfig::default();
        for s in SETTINGS {
            let Served::Param = s.served else {
                assert!(matches!(s.served, Served::No(_)) || spec.params.iter().any(|p| p.name == s.name), "{}: a served setting is a param", s.name);
                continue;
            };
            assert!(spec.params.iter().any(|p| p.name == s.name && p.help == s.help), "{}: a param with the row's help", s.name);
            let example: Value = serde_json::from_str(s.example.expect("a served setting has an example")).unwrap();
            let named = request(json!({"base": "a/b", "data": data, "objective": "policy_gradient", s.name: example}), &[]).unwrap_or_else(|e| panic!("{}: {e}", s.name));
            let config = crate::job::policy_gradient_config(&named.params).unwrap();
            let mut want = default;
            s.set(&mut want, &example).unwrap();
            assert_ne!(want, default, "{}: the example is off the default", s.name);
            assert_eq!(config, want, "{}: the request's value is the run's, and nothing else changed", s.name);
            let e = request(json!({"base": "a/b", "data": data, s.name: example}), &[]).unwrap_err();
            assert!(e.contains(s.name) && e.contains("sft"), "{}: refused by name for sft: {e}", s.name);
        }
    }

    #[test]
    fn a_minimal_request_takes_the_specs_defaults() {
        let r = request(json!({"base": "Qwen/Qwen3.8-27B-FP8", "data": json!({"train": {"digest": digest(1)}}).to_string()}), &[]).unwrap();
        assert_eq!((r.params.objective, r.params.steps, r.params.max_block, r.params.grad_accum, r.params.thinking), (Objective::Sft, 100, 8192, 1, true));
        assert_eq!((r.params.rank, r.params.lr, r.params.seed), (None, None, None), "what the caller does not name stays the trainer's own default");
        assert_eq!(r.digests().len(), 1);
        assert!(!r.params.strict_updates, "a non-finite step is skipped by default");
        assert_eq!(r.params.cards, 1, "a run trains on one card unless it asks for more");
        let strict = request(json!({"base": "Qwen/Qwen3.8-27B-FP8", "data": json!({"train": {"digest": digest(1)}}).to_string(), "strict_updates": true}), &[]).unwrap();
        assert!(strict.params.strict_updates);
    }

    #[test]
    fn micro_batch_rows_lay_out_the_records_of_sft_and_policy_gradient_runs_only() {
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        let asked = |objective: &str| request(json!({"base": "a/b", "data": data, "objective": objective, "grad_accum": 8, "micro_batch_rows": 4}), &[]);
        assert_eq!(asked("sft").unwrap().params.micro_batch_rows, Some(4));
        assert_eq!(request(json!({"base": "a/b", "data": data}), &[]).unwrap().params.micro_batch_rows, None, "unset, the run sizes its micro-batches to the card");
        let err = asked("preference").unwrap_err();
        assert!(err.contains("micro_batch_rows") && err.contains("preference"), "{err}");
        assert!(request(json!({"base": "a/b", "data": data, "micro_batch_rows": 0}), &[]).is_err(), "a micro-batch holds a record at least");
    }

    /// What `GET /v1/capabilities` declares for an omitted setting is what the trainer applies: each declared default
    /// is carried by its param and never filled in, a policy-gradient request naming every declared default builds
    /// exactly the trainer's default configuration, and a setting left undeclared is one the trainer leaves off.
    #[test]
    fn the_declared_defaults_are_the_trainers_own() {
        let spec = action_spec();
        let defaults = implied_defaults();
        for (name, value) in &defaults {
            let p = spec.params.iter().find(|p| &p.name == name).unwrap_or_else(|| panic!("{name} is declared but no param of the action"));
            assert_eq!((p.implied_default.as_ref(), p.default.as_ref()), (Some(value), None), "{name}: declared, never filled in");
        }
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        let mut params = json!({"base": "a/b", "data": data, "objective": "policy_gradient"});
        let mut off = Vec::new();
        for p in spec.params.iter().filter(|p| p.help.starts_with("policy gradient")) {
            match defaults.get(&p.name) {
                Some(v) => params[&p.name] = v.clone(),
                None => off.push(p.name.as_str()),
            }
        }
        let named = request(params, &[]).expect("every declared default is a value the action accepts");
        assert_eq!(crate::job::policy_gradient_config(&named.params).unwrap(), brain::PolicyGradientConfig::default(), "the declared defaults are the trainer's");
        let pg = brain::PolicyGradientConfig::default();
        assert_eq!((pg.loss.clip_eps_high, pg.loss.max_step_kl, pg.loss.max_step_grad_norm, pg.advantage_bound, pg.sequence_advantage_cap), (None, None, None, None, None));
        assert_eq!(off, ["algorithm", "clip_eps_high", "max_step_kl", "max_step_grad_norm", "loss_agg_length", "distill_teacher", "advantage_bound", "sequence_advantage_cap"], "only the settings the trainer leaves off, or that depend on the request (the constant length is max_block's), are undeclared");
        for p in spec.params.iter().filter(|p| p.help.starts_with("preference") || p.help.starts_with("feedback:")) {
            assert!(defaults.contains_key(&p.name), "{}: a preference setting declares its default", p.name);
        }
        assert_eq!(defaults["loss_agg"], json!(pg.loss.loss_agg.name()), "read from the configuration, not the aggregation's own default");
    }

    #[test]
    fn a_dataset_is_a_blob_of_the_call_or_a_digest_never_a_path() {
        let ok = json!({"base": "a/b", "data": json!({"train": {"blob": "dataset"}, "held_out": {"digest": digest(2)}}).to_string()});
        let r = request(ok, &["dataset"]).unwrap();
        assert_eq!(r.data.as_ref().unwrap().train, Source::Blob("dataset".into()));
        for (doc, why) in [
            (json!({"train": {"path": "/etc/passwd"}}), "a path"),
            (json!({"train": "/etc/passwd"}), "a bare string"),
            (json!({"train": {"digest": "../../etc/passwd"}}), "a path-like digest"),
            (json!({"train": {"digest": digest(1).to_uppercase()}}), "an upper-case digest"),
            (json!({"train": {"digest": digest(1), "blob": "dataset"}}), "both"),
            (json!({"train": {}}), "neither"),
            (json!({"train": {"digest": digest(1)}, "extra": 1}), "an unknown field"),
            (json!({"held_out": {"digest": digest(1)}}), "no training set"),
            (json!({"train": {"blob": "../dataset"}}), "a blob that is not an input"),
        ] {
            assert!(request(json!({"base": "a/b", "data": doc.to_string()}), &["dataset"]).is_err(), "{why} must be refused");
        }
    }

    #[test]
    fn the_blobs_attached_and_the_blobs_named_must_agree() {
        let doc = json!({"train": {"blob": "dataset"}}).to_string();
        let missing = request(json!({"base": "a/b", "data": doc}), &[]).unwrap_err();
        assert!(missing.contains("named but not attached"), "{missing}");
        let unused = request(json!({"base": "a/b", "data": doc}), &["dataset", "monitor"]).unwrap_err();
        assert!(unused.contains("\"monitor\"") && unused.contains("does not use"), "{unused}");
        let twice = json!({"train": {"blob": "dataset"}, "monitor": {"blob": "dataset"}}).to_string();
        assert!(request(json!({"base": "a/b", "data": twice}), &["dataset"]).unwrap_err().contains("twice"));
    }

    #[test]
    fn replay_sets_are_bounded_and_their_shares_are_proper_fractions() {
        let many: Vec<_> = (0..=MAX_REPLAY_SETS).map(|i| json!({"digest": digest(i as u8)})).collect();
        let doc = json!({"train": {"digest": digest(1)}, "replay": many}).to_string();
        assert!(request(json!({"base": "a/b", "data": doc}), &[]).unwrap_err().contains("at most 8 replay sets"));
        for share in [0.0, 1.0, -0.5, 2.0] {
            let doc = json!({"train": {"digest": digest(1)}, "weighted_replay": [{"digest": digest(2), "share": share}]}).to_string();
            assert!(request(json!({"base": "a/b", "data": doc}), &[]).is_err(), "share {share}");
        }
        let doc = json!({"train": {"digest": digest(1)}, "replay": [{"digest": digest(2)}], "weighted_replay": [{"blob": "replay_1", "share": 0.25}]}).to_string();
        let r = request(json!({"base": "a/b", "data": doc}), &["replay_1"]).unwrap();
        let data = r.data.as_ref().unwrap();
        assert_eq!((data.replay.len(), data.weighted_replay.len()), (1, 1));
    }

    #[test]
    fn an_oversized_document_is_refused_unparsed() {
        let doc = format!("{{\"train\":{{\"digest\":\"{}\"}},\"pad\":\"{}\"}}", digest(1), "x".repeat(MAX_DATA_DOCUMENT_BYTES));
        let e = request(json!({"base": "a/b", "data": doc}), &[]).unwrap_err();
        assert!(e.contains("at most 65536"), "{e}");
        // Deeply nested JSON is serde_json's own recursion limit, not a stack overflow.
        let nested = format!("{}{}", "[".repeat(5000), "]".repeat(5000));
        assert!(request(json!({"base": "a/b", "data": nested}), &[]).is_err());
    }

    #[test]
    fn the_spec_bounds_every_scalar_before_anything_is_read() {
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        for (name, value) in [
            ("steps", json!(0)), ("steps", json!(10_000_000)), ("rank", json!(0)), ("rank", json!(100_000)), ("grad_accum", json!(0)), ("max_block", json!(1)), ("max_block", json!(u64::MAX)),
            ("lr", json!(-1.0)), ("seed", json!(-1)), ("eval_every", json!(-1)), ("alpha", json!(1e12)), ("objective", json!("rl")), ("steps", json!("ten")), ("base", json!(5)),
        ] {
            let mut p = json!({"base": "a/b", "data": data});
            p[name] = value.clone();
            assert!(validated(p, &[]).is_err(), "{name}={value}");
        }
        for unknown in ["path", "out", "weights", "models_dir", "device", "save"] {
            let mut p = json!({"base": "a/b", "data": data});
            p[unknown] = json!("/etc/passwd");
            let e = validated(p, &[]).unwrap_err();
            assert!(e.contains("unknown param"), "{unknown}: {e}");
        }
    }

    #[test]
    fn policy_gradient_settings_belong_to_the_policy_gradient_objective() {
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        let e = request(json!({"base": "a/b", "data": data, "kl_beta": 0.1, "teacher": "start"}), &[]).unwrap_err();
        assert!(e.contains("kl_beta, teacher") && e.contains("sft"), "{e}");
        assert!(request(json!({"base": "a/b", "data": data, "objective": "policy_gradient", "kl_beta": 0.1, "teacher": "start", "reference": "base", "loss_agg": "token-sum"}), &[]).is_ok());
        // On-policy distillation names its teacher model beside the policy gradient, and nowhere else.
        let distilled = request(json!({"base": "a/b", "data": data, "objective": "policy_gradient", "distill_teacher": "c/d"}), &[]).unwrap();
        assert_eq!(distilled.params.distill_teacher.as_deref(), Some("c/d"));
        for objective in ["sft", "distill", "preference"] {
            let e = request(json!({"base": "a/b", "data": data, "objective": objective, "distill_teacher": "c/d"}), &[]).unwrap_err();
            assert!(e.contains("distill_teacher"), "{objective}: {e}");
        }
        assert!(request(json!({"base": "a/b", "data": data, "keep_evaluations": true}), &[]).unwrap_err().contains("eval_every"));
        let e = request(json!({"base": "a/b", "data": data, "max_step_kl": 0.1}), &[]).unwrap_err();
        assert!(e.contains("max_step_kl") && e.contains("sft"), "the step guard belongs to the policy gradient: {e}");
        let stable = json!({"base": "a/b", "data": data, "objective": "policy_gradient", "clip_eps_high": 0.28, "importance": "truncate:2", "max_step_kl": 0.1, "max_step_grad_norm": 5.0});
        assert!(request(stable, &[]).is_ok());
    }

    /// `advantage_norm` names one of the three normalisations, is the trainer's when named, and belongs to the policy
    /// gradient.
    #[test]
    fn the_advantage_normalisation_is_named_on_the_wire() {
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        for norm in brain::AdvantageNorm::ALL {
            let named = request(json!({"base": "a/b", "data": data, "objective": "policy_gradient", "advantage_norm": norm.name()}), &[]).unwrap();
            assert_eq!(crate::job::policy_gradient_config(&named.params).unwrap().loss.advantage_norm, norm);
        }
        assert!(request(json!({"base": "a/b", "data": data, "objective": "policy_gradient", "advantage_norm": "standardised"}), &[]).is_err(), "an unknown normalisation is refused by the spec");
        let e = request(json!({"base": "a/b", "data": data, "advantage_norm": "z-score"}), &[]).unwrap_err();
        assert!(e.contains("advantage_norm") && e.contains("sft"), "{e}");
    }

    /// Dr. GRPO's aggregation on the wire: `constant-length` divides by `loss_agg_length`, the run's `max_block` when it
    /// is omitted; the constant belongs to that aggregation and to the policy gradient.
    #[test]
    fn the_constant_length_aggregation_takes_its_constant_or_the_runs_max_block() {
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        let pg = |extra: serde_json::Value| {
            let mut p = json!({"base": "a/b", "data": data, "objective": "policy_gradient", "max_block": 2048});
            p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            request(p, &[])
        };
        let config = |r: Request| crate::job::policy_gradient_config(&r.params).unwrap().loss.loss_agg;
        assert_eq!(config(pg(json!({"loss_agg": "constant-length"})).unwrap()), brain::LossAgg::ConstantLength(2048));
        assert_eq!(config(pg(json!({"loss_agg": "constant-length", "loss_agg_length": 512})).unwrap()), brain::LossAgg::ConstantLength(512));
        let e = pg(json!({"loss_agg": "token-sum", "loss_agg_length": 512})).unwrap_err();
        assert!(e.contains("loss_agg_length") && e.contains("constant-length"), "{e}");
        assert!(pg(json!({"loss_agg": "constant-length", "loss_agg_length": 0})).is_err(), "the spec bounds the constant");
        let e = request(json!({"base": "a/b", "data": data, "loss_agg_length": 512}), &[]).unwrap_err();
        assert!(e.contains("loss_agg_length") && e.contains("sft"), "{e}");
    }

    /// The advantage floor on the wire: `none` (the trainer's default) or `zero`, a policy-gradient setting.
    #[test]
    fn the_advantage_floor_is_named_on_the_wire() {
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        for f in brain::AdvantageFloor::ALL {
            let named = request(json!({"base": "a/b", "data": data, "objective": "policy_gradient", "advantage_floor": f.name()}), &[]).unwrap();
            assert_eq!(crate::job::policy_gradient_config(&named.params).unwrap().loss.advantage_floor, f);
        }
        assert!(request(json!({"base": "a/b", "data": data, "objective": "policy_gradient", "advantage_floor": "clip"}), &[]).is_err());
        let e = request(json!({"base": "a/b", "data": data, "advantage_floor": "zero"}), &[]).unwrap_err();
        assert!(e.contains("advantage_floor") && e.contains("sft"), "{e}");
    }

    /// DAPO's truncated-rollout handling on the wire: `mask` (the trainer's default) or `keep`, a policy-gradient setting.
    #[test]
    fn the_truncated_rollout_handling_is_named_on_the_wire() {
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        for t in brain::TruncatedRollouts::ALL {
            let named = request(json!({"base": "a/b", "data": data, "objective": "policy_gradient", "truncated": t.name()}), &[]).unwrap();
            assert_eq!(crate::job::policy_gradient_config(&named.params).unwrap().truncated, t);
        }
        assert!(request(json!({"base": "a/b", "data": data, "objective": "policy_gradient", "truncated": "drop"}), &[]).is_err());
        let e = request(json!({"base": "a/b", "data": data, "truncated": "keep"}), &[]).unwrap_err();
        assert!(e.contains("truncated") && e.contains("sft"), "{e}");
    }

    /// A named algorithm is the configuration's base: each expands to its own settings, a setting named beside it
    /// overrides it, an unknown name is refused by the spec, and it belongs to the policy gradient.
    /// A run over every weight has no frozen reference: unless the request names a `kl_beta`, its configuration carries
    /// none (the algorithms' own default is for a run that has one), and a request that does name one is refused by name.
    #[test]
    fn a_full_weight_run_takes_no_kl_term_unless_one_is_named_and_refuses_a_named_one() {
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        let full = |extra: serde_json::Value| {
            let mut p = json!({"base": "a/b", "data": data, "objective": "policy_gradient", "max_block": 512});
            p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            request(p, &[]).map(|r| crate::job::full_policy_gradient_config(&r.params).unwrap())
        };
        for extra in [json!({}), json!({"algorithm": "grpo"})] {
            let config = full(extra.clone()).unwrap();
            assert_eq!(config.loss.kl_beta, 0.0, "{extra}");
            config.validate_direct_weights().unwrap_or_else(|e| panic!("{extra}: {e}"));
        }
        let named = full(json!({"kl_beta": 0.1})).unwrap();
        assert!(named.validate_direct_weights().unwrap_err().contains("kl_beta"));
    }

    #[test]
    fn a_named_algorithm_is_the_base_its_requests_settings_override() {
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        let pg = |extra: serde_json::Value| {
            let mut p = json!({"base": "a/b", "data": data, "objective": "policy_gradient", "max_block": 512});
            p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            request(p, &[]).map(|r| crate::job::policy_gradient_config(&r.params).unwrap())
        };
        for algorithm in brain::PolicyGradientAlgorithm::ALL {
            assert_eq!(pg(json!({"algorithm": algorithm.name()})).unwrap(), algorithm.config(512), "{}", algorithm.name());
        }
        let dapo = pg(json!({"algorithm": "dapo", "clip_eps_high": 0.35, "kl_beta": 0.01, "truncated": "keep"})).unwrap();
        assert_eq!((dapo.loss.clip_eps_high, dapo.loss.kl_beta, dapo.truncated, dapo.loss.loss_agg), (Some(0.35), 0.01, brain::TruncatedRollouts::Keep, brain::LossAgg::TokenSum));
        assert_eq!(pg(json!({"algorithm": "dr-grpo", "loss_agg_length": 64})).unwrap().loss.loss_agg, brain::LossAgg::ConstantLength(64), "dr-grpo takes its constant alone");
        assert!(pg(json!({"algorithm": "dapo", "loss_agg_length": 64})).is_err(), "dapo's aggregation has no constant");
        assert_eq!(pg(json!({})).unwrap().loss.dual_clip, Some(brain::DEFAULT_DUAL_CLIP), "the dual clip is on by default");
        assert_eq!(pg(json!({"dual_clip": 5.0})).unwrap().loss.dual_clip, Some(5.0));
        assert!(pg(json!({"dual_clip": 1.0})).is_err(), "a dual clip of one or less is refused");
        assert!(pg(json!({"algorithm": "ppo"})).is_err());
        let e = request(json!({"base": "a/b", "data": data, "algorithm": "rloo"}), &[]).unwrap_err();
        assert!(e.contains("algorithm") && e.contains("sft"), "{e}");
    }

    /// KTO takes judged completions and its own settings (beta and keep_reasoning shared with dpo), refuses another
    /// objective's by name, has no held-out set, and a step holds an example and its mismatched pair.
    #[test]
    fn a_feedback_request_takes_its_own_settings_and_refuses_the_rest_by_name() {
        let data = json!({"train": {"digest": digest(1)}, "start_adapter": {"digest": digest(3)}}).to_string();
        let ok = request(json!({"base": "a/b", "data": data, "objective": "feedback", "beta": 0.2, "desirable_weight": 1.0, "undesirable_weight": 1.33, "keep_reasoning": true, "grad_accum": 8}), &[]).unwrap();
        assert_eq!((ok.params.objective, ok.params.beta, ok.params.undesirable_weight), (Objective::Feedback, Some(0.2), Some(1.33)));
        assert_eq!(Objective::Feedback.rows_per_step(), 2);
        for (extra, named) in [(json!({"nll_weight": 0.5}), "nll_weight"), (json!({"clip_eps": 0.2}), "clip_eps"), (json!({"algorithm": "dapo"}), "algorithm"), (json!({"eval_every": 5}), "eval_every")] {
            let mut p = json!({"base": "a/b", "data": data, "objective": "feedback"});
            p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            let e = request(p, &[]).unwrap_err();
            assert!(e.contains(named) && e.contains("feedback"), "{named}: {e}");
        }
        let held = json!({"train": {"digest": digest(1)}, "held_out": {"digest": digest(2)}}).to_string();
        assert!(request(json!({"base": "a/b", "data": held, "objective": "feedback"}), &[]).unwrap_err().contains("held_out"));
        let e = request(json!({"base": "a/b", "data": data, "objective": "preference", "desirable_weight": 2.0}), &[]).unwrap_err();
        assert!(e.contains("desirable_weight") && e.contains("feedback") && e.contains("preference"), "{e}");
    }

    /// A distillation names its teacher (the base by default, the start_adapter, or an adapter of the store by digest)
    /// and its top-K, and refuses another objective's settings by name.
    #[test]
    fn a_distill_request_names_its_teacher_and_refuses_the_rest_by_name() {
        let plain = json!({"train": {"digest": digest(1)}}).to_string();
        let started = json!({"train": {"digest": digest(1)}, "start_adapter": {"digest": digest(3)}}).to_string();
        let ask = |data: &str, extra: serde_json::Value| {
            let mut p = json!({"base": "a/b", "data": data, "objective": "distill"});
            p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            request(p, &[])
        };
        let teacher = |r: Request| DistillTeacherRef::parse(r.params.teacher.as_deref()).unwrap();
        assert_eq!(teacher(ask(&plain, json!({})).unwrap()), DistillTeacherRef::Base);
        assert_eq!(teacher(ask(&started, json!({"teacher": "start", "top_k": 8})).unwrap()), DistillTeacherRef::Start);
        assert_eq!(teacher(ask(&plain, json!({"teacher": format!("adapter:{}", digest(9))})).unwrap()), DistillTeacherRef::Adapter(Digest::parse(&digest(9)).unwrap()));
        assert!(ask(&plain, json!({"teacher": "start"})).unwrap_err().contains("start_adapter"));
        for bad in ["adapter:/etc/passwd", "adapter:", "teacher", "adapter:../x"] {
            assert!(ask(&plain, json!({"teacher": bad})).is_err(), "{bad}");
        }
        for (extra, named) in [(json!({"kl_beta": 0.1}), "kl_beta"), (json!({"beta": 0.1}), "beta"), (json!({"eval_every": 2}), "eval_every"), (json!({"top_k": 0}), "top_k")] {
            assert!(ask(&plain, extra).is_err(), "{named}");
        }
        let held = json!({"train": {"digest": digest(1)}, "held_out": {"digest": digest(2)}}).to_string();
        assert!(ask(&held, json!({})).unwrap_err().contains("held_out"));
        let e = request(json!({"base": "a/b", "data": plain, "top_k": 8}), &[]).unwrap_err();
        assert!(e.contains("top_k") && e.contains("sft"), "{e}");
        let e = request(json!({"base": "a/b", "data": plain, "objective": "policy_gradient", "teacher": "adapter:00"}), &[]).unwrap_err();
        assert!(e.contains("teacher"), "the policy gradient's teacher is base or start: {e}");
    }

    /// The preference objective is `preference` (the name `dpo` is gone, no alias) and its pair loss is `loss`: `dpo` by
    /// default, `ipo`, `simpo` (with its `gamma`) or `orpo`; `gamma` is simpo's alone, and the reference-free losses
    /// take no policy-gradient `reference`.
    #[test]
    fn the_preference_objective_names_its_pair_loss() {
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        let pref = |extra: serde_json::Value| {
            let mut p = json!({"base": "a/b", "data": data, "objective": "preference"});
            p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            request(p, &[]).and_then(|r| crate::job::pair_loss(&r.params))
        };
        assert_eq!(pref(json!({})), Ok(brain::PairLoss::Dpo));
        assert_eq!(pref(json!({"loss": "ipo"})), Ok(brain::PairLoss::Ipo));
        assert_eq!(pref(json!({"loss": "orpo", "beta": 0.1})), Ok(brain::PairLoss::Orpo));
        assert_eq!(pref(json!({"loss": "simpo"})), Ok(brain::PairLoss::SimPo { gamma: brain::DEFAULT_SIMPO_GAMMA }));
        assert_eq!(pref(json!({"loss": "simpo", "gamma": 1.2})), Ok(brain::PairLoss::SimPo { gamma: 1.2 }));
        assert!(pref(json!({"loss": "orpo", "gamma": 1.0})).unwrap_err().contains("gamma"));
        assert!(pref(json!({"loss": "kto"})).is_err(), "the spec bounds the loss");
        assert!(pref(json!({"loss": "simpo", "reference": "base"})).unwrap_err().contains("reference"), "no reference is taken");
        let e = request(json!({"base": "a/b", "data": data, "objective": "dpo"}), &[]).unwrap_err();
        assert!(e.contains("objective"), "the old name is refused by the spec, no alias: {e}");
        let e = request(json!({"base": "a/b", "data": data, "objective": "feedback", "loss": "simpo"}), &[]).unwrap_err();
        assert!(e.contains("loss") && e.contains("preference"), "{e}");
    }

    /// A policy-gradient setting the trainer would refuse is refused when the job is submitted, naming it.
    #[test]
    fn a_policy_gradient_setting_the_trainer_refuses_is_refused_at_submission() {
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        let e = request(json!({"base": "a/b", "data": data, "objective": "policy_gradient", "clip_eps": 0.3, "clip_eps_high": 0.1}), &[]).unwrap_err();
        assert!(e.contains("clip_eps_high"), "{e}");
    }

    #[test]
    fn a_run_is_resumable_under_a_well_formed_key_and_checkpoint_every_needs_one() {
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        let r = request(json!({"base": "a/b", "data": data, "resume_key": "run-1", "checkpoint_every": 5}), &[]).unwrap();
        assert_eq!((r.params.resume_key.as_deref(), r.params.checkpoint_every), (Some("run-1"), Some(5)));
        assert!(request(json!({"base": "a/b", "data": data, "checkpoint_every": 5}), &[]).unwrap_err().contains("name a resume_key"));
        for bad in ["", "a/b", ".hidden", "x y"] {
            assert!(request(json!({"base": "a/b", "data": data, "resume_key": bad}), &[]).unwrap_err().contains("resume_key"), "{bad:?}");
        }
    }

    #[test]
    fn the_evaluations_of_a_run_are_bounded_so_its_report_is() {
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        assert!(request(json!({"base": "a/b", "data": data, "steps": 1_000_000, "eval_every": 1}), &[]).unwrap_err().contains("more than 1024 evaluations"));
        assert!(request(json!({"base": "a/b", "data": data, "steps": 1_000_000, "eval_every": 1000}), &[]).is_ok());
    }

    #[test]
    fn an_adapter_id_is_plain_text() {
        let data = json!({"train": {"digest": digest(1)}}).to_string();
        // "lsp-g1" and "Qwen/Qwen3-4B" are plain text but no adapter a server could offer: serving names an adapter
        // card `<vendor>/<repo>:<owner>:<name>:<tag>` and would refuse to serve what the run trained.
        for bad in ["", "has space", "new\nline", "../../x y", &"a".repeat(MAX_ADAPTER_ID_LEN + 1), "lsp-g1", "Qwen/Qwen3-4B", "Qwen/Qwen3-4B:lsp:g1"] {
            assert!(request(json!({"base": "a/b", "data": data, "adapter_id": bad}), &[]).is_err(), "{bad:?}");
        }
        assert!(request(json!({"base": "a/b", "data": data, "adapter_id": "Qwen/Qwen3.8-27B-FP8:local:chat:cand-1"}), &[]).is_ok());
    }

    #[test]
    fn a_preference_request_takes_pairs_and_its_own_settings_and_refuses_the_rest_by_name() {
        let data = json!({"train": {"digest": digest(1)}, "held_out": {"digest": digest(2)}, "start_adapter": {"digest": digest(3)}}).to_string();
        let ok = request(json!({"base": "a/b", "data": data, "objective": "preference", "beta": 0.2, "nll_weight": 0.5, "keep_reasoning": true, "steps": 10, "grad_accum": 4, "strict_updates": true}), &[]).unwrap();
        assert_eq!((ok.params.objective, ok.params.beta, ok.params.nll_weight, ok.params.keep_reasoning), (Objective::Preference, Some(0.2), Some(0.5), Some(true)));
        assert_eq!(Objective::Preference.rows_per_step(), 2, "both candidates of a pair share a forward");
        let plain = request(json!({"base": "a/b", "data": data, "objective": "preference"}), &[]).unwrap();
        assert_eq!((plain.params.beta, plain.params.nll_weight), (None, None), "the trainer's own defaults apply");
        for (extra, named) in [
            (json!({"clip_eps": 0.2}), "clip_eps"),
            (json!({"kl_beta": 0.1}), "kl_beta"),
            (json!({"eval_every": 5}), "eval_every"),
            (json!({"patience": 2}), "patience"),
            (json!({"weight_decay": 0.1}), "weight_decay"),
            (json!({"champion_beta": 0.5}), "champion_beta"),
            (json!({"replay_share": 0.5}), "replay_share"),
            (json!({"pack_answers": true}), "pack_answers"),
            (json!({"thinking": false}), "thinking"),
        ] {
            let mut p = json!({"base": "a/b", "data": data, "objective": "preference"});
            p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            let e = request(p, &[]).unwrap_err();
            assert!(e.contains(named) && e.contains("preference"), "{named}: {e}");
        }
        for sets in [json!({"monitor": {"digest": digest(4)}}), json!({"held_out_text": {"digest": digest(4)}}), json!({"replay": [{"digest": digest(4)}]})] {
            let mut doc = json!({"train": {"digest": digest(1)}});
            doc.as_object_mut().unwrap().extend(sets.as_object().unwrap().clone());
            assert!(request(json!({"base": "a/b", "data": doc.to_string(), "objective": "preference"}), &[]).unwrap_err().contains("not settings of the preference objective"));
        }
        // Its own settings belong to it alone, and are bounded by the spec.
        let e = request(json!({"base": "a/b", "data": data, "beta": 0.1}), &[]).unwrap_err();
        assert!(e.contains("beta") && e.contains("sft"), "{e}");
        let e = request(json!({"base": "a/b", "data": data, "objective": "policy_gradient", "behaviour": "start_of_run_proxy", "nll_weight": 1.0}), &[]).unwrap_err();
        assert!(e.contains("nll_weight") && e.contains("policy_gradient"), "{e}");
        for (name, value) in [("beta", json!(-0.1)), ("beta", json!(1e9)), ("nll_weight", json!(-1.0)), ("nll_weight", json!(1e9)), ("keep_reasoning", json!("yes"))] {
            let mut p = json!({"base": "a/b", "data": data, "objective": "preference"});
            p[name] = value.clone();
            assert!(validated(p, &[]).is_err(), "{name}={value}");
        }
    }
}
