// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! The `edit` action: associations written into (or erased from) a chat
//! model's weights by a constrained solve ([`brain::ModelEditor`]), no
//! training run. The edit leaves as a LoRA adapter and the second moments it
//! was solved against, both by digest in the artifact store (or as blobs
//! without one), with the report, and is filed in the model store as an adapter
//! of its base under a card id (`adapter_id`), where the next scan serves it as
//! a model of its own; with `install_as` the adapter is also folded into the
//! base and the edited model installed in the model store.

use std::path::{Path, PathBuf};

use capability::{ActionResult, ActionSpec, Blob, BlobSpec, Invocation, Media, Outcome, ParamSpec, ParamType, Progress};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::consolidate::{check_install_name, checkpoint_outcome};
use crate::job::{self, bring, store_failure, utf8, JobEnv, Workdir};
use crate::request::Source;
use crate::store::Digest;

pub const ACTION: &str = "edit";
/// The largest associations, preserved-text or statistics input taken.
const MAX_INPUT: usize = 1 << 30;
/// The card's working space beside the edit build's weights.
const WORKSPACE_BYTES: u64 = 4 << 30;

pub fn spec() -> ActionSpec {
    let blob = |name: &str, help: &str| BlobSpec::new(name, Media::Bytes, help);
    ActionSpec::new(ACTION, "write associations (a prompt about a subject and the target it should continue with, or stop continuing with) into a chat model's weights by a least-squares solve over a band of MLP output projections that keeps preserved text and every other association in place, with no training run; each association, its paraphrases and its neighbourhood are scored before and after; the edit leaves as a LoRA adapter and its second moments by digest (and optionally folded in and installed in the model store)")
        .training()
        .cancellable()
        .param(ParamSpec::new("base", ParamType::Str, "the chat model to edit, `<vendor>/<repo>` in the server's model store").required())
        .param(ParamSpec::new("associations_digest", ParamType::Str, "the associations (JSON Lines: subject, prompt with `{}` where the subject goes, target, and optionally kind, paraphrases, neighbourhood), as a digest of the server's artifact store (or the input blob `associations`; exactly one)"))
        .param(ParamSpec::new("preserve_digest", ParamType::Str, "text whose outputs the edit keeps (JSON Lines with a `text` field, or plain lines), as a digest (or the input blob `preserve`; default: the base writes some)"))
        .param(ParamSpec::new("statistics_digest", ParamType::Str, "second moments an earlier edit of this base published, reused instead of measured (or the input blob `statistics`)"))
        .param(ParamSpec::new("layers", ParamType::Str, "the edited layers, comma separated (default: the early-middle band, a seventh to a quarter of the depth)"))
        .param(ParamSpec::new("write_share", ParamType::Float, "the share of its change each edited layer writes for the median association; the preservation weight is calibrated to it per layer").min(0.0).max(1.0).implied_default(json!(0.9)))
        .param(ParamSpec::new("preservation", ParamType::Float, "a fixed weight for keeping preserved outputs, instead of the one `write_share` calibrates").min(0.0))
        .param(ParamSpec::new("group", ParamType::Int, "associations solved together; later groups keep the earlier ones in place (0: all at once)").min(0.0).step(1.0).implied_default(json!(0)))
        .param(ParamSpec::new("target_steps", ParamType::Int, "steps of the representation search").min(1.0).max(1000.0).step(1.0).implied_default(json!(80)))
        .param(ParamSpec::new("rows", ParamType::Int, "sequences per batch the base is built for (default: the most, up to 16, that the edit's footprint, measured on the card at one and two rows, fits; for a base its family holds as stored, such as a Qwen4 GGUF, what the family's plan fits in the card's free memory; 16 without a card)").min(1.0).max(512.0).step(1.0))
        .param(ParamSpec::new("target_margin", ParamType::Float, "the probability every target token of the prompt and of each phrasing must reach before an insertion's search stops").min(0.5).max(1.0).implied_default(json!(0.9)))
        .param(ParamSpec::new("relation_subjects", ParamType::Int, "other subjects of each association's relation the base names and the edit keeps in place, at every phrasing (0: none)").min(0.0).max(256.0).step(1.0).implied_default(json!(32)))
        .param(ParamSpec::new("hold", ParamType::Enum(vec!["fp32".into(), "bf16".into()]), "how the frozen base is held: every weight in fp32, or the weights the edit never writes in bf16 with the edited projections in fp32 (default: fp32 when it fits the card, else bf16)"))
        .param(ParamSpec::new("target_clamp", ParamType::Float, "the largest representation change, as a share of the residual's norm").min(0.0).max(100.0).implied_default(json!(1.5)))
        .param(ParamSpec::new("adapter_id", ParamType::Str, "the card id the edit is filed under in the server's model store, `<vendor>/<repo>:<owner>:<name>:<tag>` of the base (default `<base>:local:edit-<digest of the associations>:latest`); a file already there is replaced, and a model scan (a server start) serves it as a model of its own"))
        .param(ParamSpec::new("install_as", ParamType::Str, "also fold the edit into the base and install the edited model in the server's model store as `local/<this name>` (letters, digits, `.`, `_`, `-`; it must not exist yet)"))
        .param(crate::consolidate::allow_cpu_param())
        .input(blob("associations", "the associations, JSON Lines"))
        .input(blob("preserve", "the text whose outputs the edit keeps"))
        .input(blob("statistics", "second moments an earlier edit of this base published"))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub base: String,
    pub associations_digest: Option<String>,
    pub preserve_digest: Option<String>,
    pub statistics_digest: Option<String>,
    pub layers: Option<String>,
    pub preservation: Option<f64>,
    pub write_share: Option<f64>,
    pub group: Option<usize>,
    pub target_steps: Option<u32>,
    pub target_clamp: Option<f32>,
    pub target_margin: Option<f64>,
    pub rows: Option<u32>,
    pub relation_subjects: Option<usize>,
    pub hold: Option<String>,
    pub adapter_id: Option<String>,
    pub install_as: Option<String>,
    pub allow_cpu: bool,
}

#[derive(Debug)]
pub struct Request {
    pub params: Params,
    pub associations: Source,
    pub preserve: Option<Source>,
    pub statistics: Option<Source>,
    pub layers: Option<Vec<usize>>,
}

fn source(inv: &Invocation, blob: &str, digest: Option<&str>, digest_param: &str) -> Result<Option<Source>, String> {
    if inv.blobs.get(blob).is_some_and(|b| b.bytes.len() > MAX_INPUT) {
        return Err(format!("{ACTION}: {blob} is more than {MAX_INPUT} bytes"));
    }
    match (digest, inv.blobs.contains_key(blob)) {
        (Some(d), false) => Digest::parse(d).map(|d| Some(Source::Digest(d))).map_err(|e| format!("{ACTION}: {digest_param}: {e}")),
        (None, true) => Ok(Some(Source::Blob(blob.to_string()))),
        (None, false) => Ok(None),
        (Some(_), true) => Err(format!("{ACTION}: name the {blob} once: as the input blob `{blob}` or as `{digest_param}`, not both")),
    }
}

impl Request {
    /// Reads the validated invocation `inv`.
    pub fn from_invocation(inv: &Invocation) -> Result<Request, String> {
        let params: Params = serde_json::from_value(inv.params.clone()).map_err(|e| format!("{ACTION}: {e}"))?;
        let associations = source(inv, "associations", params.associations_digest.as_deref(), "associations_digest")?.ok_or_else(|| format!("{ACTION}: name the associations: the input blob `associations` or `associations_digest`"))?;
        let preserve = source(inv, "preserve", params.preserve_digest.as_deref(), "preserve_digest")?;
        let statistics = source(inv, "statistics", params.statistics_digest.as_deref(), "statistics_digest")?;
        if let Some(extra) = inv.blobs.keys().find(|k| !["associations", "preserve", "statistics"].contains(&k.as_str())) {
            return Err(format!("{ACTION}: the input blob \"{extra}\" is not an input of this action"));
        }
        let layers = params
            .layers
            .as_deref()
            .map(|l| l.split(',').map(|x| x.trim().parse::<usize>().map_err(|_| format!("{ACTION}: layers: \"{x}\" is not a layer index"))).collect::<Result<Vec<_>, _>>())
            .transpose()?;
        if let Some(name) = &params.install_as {
            check_install_name(name)?;
        }
        Ok(Request { params, associations, preserve, statistics, layers })
    }

    /// Every digest the call names.
    pub fn digests(&self) -> Vec<Digest> {
        std::iter::once(&self.associations).chain(&self.preserve).chain(&self.statistics).filter_map(|s| if let Source::Digest(d) = s { Some(*d) } else { None }).collect()
    }
}

/// What a run is charged on its card: the edit build's f32 weights (twice a 16-bit checkpoint's bytes) and the
/// working space.
pub(crate) fn device_bytes(base_dir: &Path) -> u64 {
    job::tree_bytes(base_dir).saturating_mul(2).saturating_add(WORKSPACE_BYTES)
}

/// Runs the `edit` job `inv`.
pub fn run(env: &JobEnv, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
    inv.cancel.check()?;
    let request = Request::from_invocation(inv)?;
    let p = &request.params;
    job::resolve_base(env.models_dir.as_deref(), &p.base)?;
    let work = Workdir::create(env)?;
    let stage = |source: &Source, name: &str| -> Result<PathBuf, String> {
        let path = work.path().join(name);
        bring(source, &inv.blobs, env.store.as_ref(), work.staging(), &path)?;
        Ok(path)
    };
    let associations = stage(&request.associations, "associations.jsonl")?;
    let preserve = request.preserve.as_ref().map(|s| stage(s, "preserve.txt")).transpose()?;
    let statistics = request.statistics.as_ref().map(|s| stage(s, "statistics.safetensors")).transpose()?;
    let out = work.path().join("edit");
    let mut editor = brain::ModelEditor::from_pretrained(&p.base).associations(&associations).out_dir(&out);
    if let Some(dir) = &env.models_dir {
        editor = editor.models_dir(utf8(dir)?);
    }
    if let Some(path) = &preserve {
        editor = editor.preserve(path);
    }
    if let Some(path) = &statistics {
        editor = editor.statistics(path);
    }
    if let Some(layers) = &request.layers {
        editor = editor.layers(layers.clone());
    }
    if let Some(w) = p.preservation {
        editor = editor.preservation(w);
    }
    if let Some(s) = p.write_share {
        editor = editor.write_share(s);
    }
    if let Some(g) = p.group {
        editor = editor.group(g);
    }
    if let Some(s) = p.target_steps {
        editor = editor.target_steps(s);
    }
    if let Some(c) = p.target_clamp {
        editor = editor.target_clamp(c);
    }
    if let Some(m) = p.target_margin {
        editor = editor.target_margin(m);
    }
    if let Some(r) = p.rows {
        editor = editor.rows(r);
    }
    if let Some(n) = p.relation_subjects {
        editor = editor.relation_subjects(n);
    }
    if let Some(h) = &p.hold {
        editor = editor.hold(brain::BaseHold::from_name(h).map_err(|e| e.to_string())?);
    }
    if let Some(id) = &p.adapter_id {
        editor = editor.adapter_id(id);
    }
    let mut stages = 0;
    let outcome = editor
        .run_with(|stage| {
            stages += 1;
            if inv.cancel.is_cancelled() {
                return;
            }
            progress(Progress::event(stages, 0, json!({"type": "stage", "stage": format!("{stage:?}")})));
        })
        .map_err(|e| format!("{ACTION}: {e}"))?;
    inv.cancel.check()?;
    let mut report: Value = serde_json::to_value(&outcome.report).map_err(|e| format!("{ACTION}: {e}"))?;
    report["status"] = json!("completed");
    report["objective"] = json!(ACTION);
    report["base"] = json!(p.base);
    report["adapter_id"] = json!(outcome.stored.as_ref().map(|s| &s.id));
    match &env.store {
        Some(store) => {
            report["adapter_digest"] = json!(store.publish(&outcome.adapter).map_err(|e| store_failure(&e))?.0.hex());
            report["statistics_digest"] = json!(store.publish(&outcome.statistics).map_err(|e| store_failure(&e))?.0.hex());
        }
        None => {
            report["adapter_digest"] = Value::Null;
            report["statistics_digest"] = Value::Null;
        }
    }
    let Some(name) = &p.install_as else {
        let mut result = Outcome::new();
        if env.store.is_none() {
            result = result.blob("adapter", Blob::new(Media::Bytes, std::fs::read(&outcome.adapter).map_err(|e| format!("{ACTION}: reading the adapter: {e}"))?));
            result = result.blob("statistics", Blob::new(Media::Bytes, std::fs::read(&outcome.statistics).map_err(|e| format!("{ACTION}: reading the statistics: {e}"))?));
        }
        result.outputs = report;
        return Ok(result);
    };
    let merged_dir = work.path().join("merged");
    let base_dir = job::resolve_base(env.models_dir.as_deref(), &p.base)?;
    let merged = brain::merge_adapter(utf8(&base_dir)?, &outcome.adapter, &merged_dir, &mut inv.keep_going(progress, 0, "tensor")).map_err(|e| format!("{ACTION}: folding the edit in: {e}"))?;
    report["weights_sha256"] = json!(merged.weights_digest);
    work.ensure_within_quota()?;
    checkpoint_outcome(env, &merged.dir, Some(name), report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validated(params: Value, blobs: &[&str]) -> Result<Request, String> {
        let mut inv = Invocation::new();
        inv.params = params;
        for name in blobs {
            inv.blobs.insert((*name).to_string(), Blob::new(Media::Bytes, b"x".to_vec()));
        }
        spec().validate_served(inv).and_then(|i| Request::from_invocation(&i))
    }

    fn digest(n: u8) -> String {
        format!("{n:02x}").repeat(32)
    }

    #[test]
    fn a_request_names_its_associations_once_and_refuses_what_it_cannot_take() {
        let ok = validated(json!({"base": "a/b", "layers": "3, 4", "group": 2}), &["associations", "preserve"]).unwrap();
        assert_eq!((ok.layers.clone(), ok.params.group, ok.preserve.clone()), (Some(vec![3, 4]), Some(2), Some(Source::Blob("preserve".into()))));
        let by_digest = validated(json!({"base": "a/b", "associations_digest": digest(1), "statistics_digest": digest(2)}), &[]).unwrap();
        assert_eq!(by_digest.digests().len(), 2);
        let cases: Vec<(Value, Vec<&str>, &str)> = vec![
            (json!({"base": "a/b"}), vec![], "associations"),
            (json!({"base": "a/b", "associations_digest": digest(1)}), vec!["associations"], "not both"),
            (json!({"base": "a/b", "associations_digest": "../../etc/passwd"}), vec![], "associations_digest"),
            (json!({"base": "a/b", "layers": "3,x"}), vec!["associations"], "layer index"),
            (json!({"base": "a/b", "install_as": "../x"}), vec!["associations"], "install_as"),
            (json!({"base": "a/b"}), vec!["associations", "weights"], "unknown input"),
            (json!({"base": "a/b", "out": "x"}), vec!["associations"], "unknown param"),
        ];
        for (params, blobs, why) in cases {
            let e = validated(params.clone(), &blobs).unwrap_err();
            assert!(e.contains(why), "{params}: expected {why:?}, got {e}");
        }
    }
}
