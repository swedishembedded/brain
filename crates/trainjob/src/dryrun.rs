// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data pipelines that check a dataset against the
// model that will train on it before any accelerator is claimed, for its clients. If your
// team needs expertise in preparing and validating fine-tuning data, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The `check_dataset` action: a dry run of a training dataset against a base, without training.
//!
//! The dataset (an input blob or an artifact digest) is read with the base's own tokenizer and chat template, as the
//! trainer reads it ([`brain::dataset_report::check_dataset`]), and the answer is the report: records, examples,
//! tokens and supervised tokens per example, examples longer than the training row, and every refused record by line.
//! It loads no weights and claims no card; it is host work, scheduled and bounded like the other jobs of the service.

use capability::{ActionResult, ActionSpec, BlobSpec, Invocation, Media, Outcome, ParamSpec, ParamType, Progress};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::job::{self, bring, Workdir, JobEnv};
use crate::request::Source;
use crate::store::Digest;

/// The action's name.
pub const ACTION: &str = "check_dataset";

/// What `check_dataset` is.
pub fn spec() -> ActionSpec {
    ActionSpec::new(ACTION, "dry-run a training dataset against a base's tokenizer and chat template: records, examples, tokens and supervised tokens per example, examples longer than the training row, every refused record by line; nothing is trained")
        .cancellable()
        .training()
        .param(ParamSpec::new("base", ParamType::Str, "the base model whose tokenizer and chat template read the dataset, `<vendor>/<repo>` in the server's model store (needed for `chat`, `text` and `preference`; a `timeline` dataset has no base)"))
        .param(ParamSpec::new("kind", ParamType::Enum(vec!["chat".into(), "text".into(), "preference".into(), "feedback".into(), "timeline".into()]), "`chat` (`generic-messages-v2` records, for sft, policy_gradient and full_train), `text` (raw-text `{\"text\": ...}` records, for sft and full_train: each is one example, the document and a separator token, every token supervised, read with no chat template; the lengths are the tokens the training row has to hold), `preference` (`generic-preference-v1` pairs, for dpo), `feedback` (`generic-feedback-v1` judged completions, for feedback) or `timeline` (`timeline-v1` subjects, for timeline_train: each line validated, no tokens counted)").default(json!("chat")))
        .param(ParamSpec::new("dataset_digest", ParamType::Str, "the dataset, as a blake3 digest of the server's artifact store (or attach it as the input blob `dataset`; exactly one of the two)"))
        .param(ParamSpec::new("thinking", ParamType::Bool, "render as a run with this `thinking` setting would (chat only)").default(json!(true)))
        .param(ParamSpec::new("pack_answers", ParamType::Bool, "render as a run with this `pack_answers` setting would (chat only)").default(json!(false)))
        .param(ParamSpec::new("max_block", ParamType::Int, "the training row in tokens: examples longer than it are counted (a run refuses them)").default(json!(8192)).min(64.0).max(1_048_576.0).step(1.0))
        .param(ParamSpec::new("truncated", ParamType::Enum(brain::TruncatedRollouts::ALL.iter().map(|t| t.name().to_string()).collect()), "check the rules between rollout records as a policy-gradient run with this `truncated` setting would: `mask` (a truncated rollout does not count in its group) or `keep` (chat only)").default(json!("mask")))
        .param(ParamSpec::new("per_record", ParamType::Bool, "also list, per record, its token counts under the base's template and tokenizer as training reads it (prompt, trained, total) or its refusal, one page at a time").default(json!(false)))
        .param(ParamSpec::new("offset", ParamType::Int, "with `per_record`: the records (valid or refused, blank lines not counted) to skip, the first page is 0, then `per_record_next` of the previous page").default(json!(0)).min(0.0).max(1.0e12).step(1.0))
        .param(ParamSpec::new("limit", ParamType::Int, "with `per_record`: the most records one page lists, counts and refusals together").default(json!(50_000)).min(1.0).max(brain::dataset_report::MAX_RECORD_WINDOW as f64).step(1.0))
        .param(ParamSpec::new("render", ParamType::Bool, "with `per_record`: also return each valid record of the page as the trainer trains on it, rendered by the base's chat template and tokenizer with the same code training encodes with: per example, its tokens cut into runs of one loss-mask value, each run's decoded text, token count and whether it is supervised (so the runs expand to the per-token loss mask). The page closes early rather than carry more than `render_bytes_at_most` bytes of renderings; a record larger than that alone is listed with its rendering omitted (chat, text, preference and feedback datasets)").default(json!(false)))
        .input(BlobSpec::new("dataset", Media::Bytes, "the dataset (JSONL), instead of `dataset_digest`"))
}

/// The settings of the action, exactly the params its spec declares.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub base: Option<String>,
    pub kind: String,
    pub dataset_digest: Option<String>,
    pub thinking: bool,
    pub pack_answers: bool,
    pub max_block: u32,
    pub truncated: String,
    pub per_record: bool,
    pub offset: usize,
    pub limit: usize,
    pub render: bool,
}

/// A request that passed the spec and every check that needs no file and no device.
#[derive(Debug)]
pub struct Request {
    pub params: Params,
    pub dataset: Source,
}

impl Request {
    /// Reads the validated invocation `inv`: the dataset is the input blob `dataset` or `dataset_digest`, exactly one.
    pub fn from_invocation(inv: &Invocation) -> Result<Request, String> {
        let params: Params = serde_json::from_value(inv.params.clone()).map_err(|e| format!("check_dataset: {e}"))?;
        let dataset = match (&params.dataset_digest, inv.blobs.contains_key("dataset")) {
            (Some(digest), false) => Source::Digest(Digest::parse(digest).map_err(|e| format!("check_dataset: dataset_digest: {e}"))?),
            (None, true) => Source::Blob("dataset".to_string()),
            _ => return Err("check_dataset: name the dataset exactly once: as the input blob `dataset` or as `dataset_digest`".to_string()),
        };
        if let Some(extra) = inv.blobs.keys().find(|k| k.as_str() != "dataset") {
            return Err(format!("check_dataset: the input blob \"{extra}\" is not an input of this action"));
        }
        if params.render && !params.per_record {
            return Err("check_dataset: render renders the records of a page; set per_record".to_string());
        }
        if params.render && params.kind == "timeline" {
            return Err("check_dataset: render shows a record as the chat template and tokenizer encode it, and a timeline dataset has neither".to_string());
        }
        Ok(Request { params, dataset })
    }
}

fn distribution(d: &brain::dataset_report::Distribution) -> Value {
    json!({"total": d.total, "min": d.min, "mean": d.mean, "p50": d.p50, "p90": d.p90, "p99": d.p99, "max": d.max})
}

/// The most characters of a refusal's message the report carries: a refused record can be as large as the dataset, so
/// a message that quotes it must not make the report as large.
const MAX_ERROR_CHARS: usize = 512;

fn refusal_json(r: &brain::dataset_report::Refusal) -> Value {
    let error: String = r.error.chars().take(MAX_ERROR_CHARS).collect();
    json!({"line": r.line, "error": error, "rule": r.rule.map(|rule| rule.name()), "field": r.field})
}

fn rendering_json(r: &brain::dataset_report::RecordRendering) -> Value {
    let segment = |s: &brain::dataset_report::RenderedSegment| {
        let mut out = json!({"text": s.text, "tokens": s.tokens, "trained": s.trained});
        if let Some(weight) = s.weight {
            out["weight"] = json!(weight);
        }
        out
    };
    let mut out = json!({"line": r.line, "examples": r.examples.iter().map(|e| json!({"segments": e.segments.iter().map(segment).collect::<Vec<_>>()})).collect::<Vec<_>>()});
    if let Some(bytes) = r.omitted_bytes {
        out["omitted_bytes"] = json!(bytes);
    }
    out
}

/// The report as the action returns it.
pub fn report_json(report: &brain::dataset_report::DatasetReport, kind: &str, max_block: u32, per_record: bool) -> Value {
    let mut out = json!({
        "kind": kind,
        "records": report.records,
        "valid_records": report.valid_records,
        "examples": report.examples,
        "tokens": distribution(&report.tokens),
        "supervised_tokens": distribution(&report.supervised_tokens),
        "examples_without_supervision": report.examples_without_supervision,
        "max_block": max_block,
        "over_max_block": report.over_max_block,
        "over_max_block_lines": report.over_max_block_lines,
        "invalid_total": report.invalid_total,
        "invalid": report.invalid.iter().map(refusal_json).collect::<Vec<_>>(),
        "listed_at_most": brain::dataset_report::MAX_LISTED,
    });
    // One `[line, tokens, prompt, trained, examples]` array per valid record of the page: compact, because a dataset
    // has many records. The refused records of the page carry their whole refusal, like `invalid`.
    if per_record {
        out["per_record"] = report.record_lengths.iter().map(|r| json!([r.line, r.tokens, r.prompt, r.trained, r.examples])).collect();
        out["per_record_refused"] = report.record_refusals.iter().map(refusal_json).collect();
        out["per_record_next"] = json!(report.record_lengths_next);
    }
    out
}

/// [`report_json`] of a page that rendered its records.
fn with_renderings(mut out: Value, report: &brain::dataset_report::DatasetReport) -> Value {
    out["per_record_rendered"] = report.record_renderings.iter().map(rendering_json).collect();
    out["render_bytes_at_most"] = json!(brain::dataset_report::MAX_RENDER_BYTES);
    out
}

/// Runs the dry run `inv` describes. It is host work and takes no card.
pub fn run(env: &JobEnv, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
    inv.cancel.check()?;
    let request = Request::from_invocation(inv)?;
    let p = &request.params;
    let work = Workdir::create(env)?;
    let dataset = work.path().join("dataset.jsonl");
    bring(&request.dataset, &inv.blobs, env.store.as_ref(), work.staging(), &dataset)?;
    if inv.cancel.is_cancelled() {
        return Err("cancelled".into());
    }
    if p.kind == "timeline" {
        let text = std::fs::read_to_string(&dataset).map_err(|e| format!("check_dataset: the dataset: {e}"))?;
        let mut outcome = Outcome::new();
        outcome.outputs = timeline_report(&text, p.max_block, &mut inv.keep_going(progress, 0, "record"))?;
        return Ok(outcome);
    }
    let base = p.base.as_deref().ok_or("check_dataset: `base` is needed to read a chat, text, preference or feedback dataset")?;
    let base_dir = job::resolve_base(env.models_dir.as_deref(), base)?;
    let kind = match p.kind.as_str() {
        "preference" => brain::dataset_report::DatasetKind::Preference,
        "feedback" => brain::dataset_report::DatasetKind::Feedback,
        "text" => brain::dataset_report::DatasetKind::Text,
        _ => brain::dataset_report::DatasetKind::Chat,
    };
    let truncated = brain::TruncatedRollouts::parse(&p.truncated).map_err(|e| format!("check_dataset: {e}"))?;
    let check = brain::dataset_report::DatasetCheck { kind, thinking: p.thinking, pack_answers: p.pack_answers, max_block: p.max_block, list_records: p.per_record.then_some(brain::dataset_report::RecordWindow { offset: p.offset, limit: p.limit, render_bytes: p.render.then_some(brain::dataset_report::MAX_RENDER_BYTES) }), truncated };
    let report = brain::dataset_report::check_dataset(&base_dir, &dataset, &check, &mut inv.keep_going(progress, 0, "record")).map_err(|e| match e {
        brain::Error::Cancelled => capability::failure::CANCELLED.to_string(),
        e => job::trainer_failure(e),
    })?;
    let mut outcome = Outcome::new();
    outcome.outputs = report_json(&report, &p.kind, p.max_block, p.per_record);
    if p.render {
        outcome.outputs = with_renderings(std::mem::take(&mut outcome.outputs), &report);
    }
    Ok(outcome)
}

/// The report of a `timeline-v1` dataset: each non-blank line is a subject or is refused, by its line. No token is
/// counted, so the token distributions are empty. `keep_going` is asked before each line; once it says no the
/// report is the cancelled error.
pub fn timeline_report(text: &str, max_block: u32, keep_going: &mut dyn FnMut() -> bool) -> Result<Value, String> {
    let (mut records, mut valid, mut invalid_total) = (0usize, 0usize, 0usize);
    let mut invalid = Vec::new();
    for (index, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        if !keep_going() {
            return Err(capability::failure::CANCELLED.to_string());
        }
        records += 1;
        match horizon::timeline::Subject::from_json_line(line) {
            Ok(_) => valid += 1,
            Err(error) => {
                invalid_total += 1;
                if invalid.len() < brain::dataset_report::MAX_LISTED {
                    invalid.push(json!({"line": index + 1, "error": error.to_string()}));
                }
            }
        }
    }
    let empty = distribution(&brain::dataset_report::Distribution::default());
    Ok(json!({
        "kind": "timeline",
        "records": records,
        "valid_records": valid,
        "examples": valid,
        "tokens": empty,
        "supervised_tokens": empty,
        "examples_without_supervision": 0,
        "max_block": max_block,
        "over_max_block": 0,
        "over_max_block_lines": [],
        "invalid_total": invalid_total,
        "invalid": invalid,
        "listed_at_most": brain::dataset_report::MAX_LISTED,
    }))
}
