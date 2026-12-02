// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! [`ModelEditor`]: knowledge written into (or erased from) a chat model's
//! weights directly, by a constrained solve rather than a training run.
//!
//! ```no_run
//! # fn main() -> brain::Result<()> {
//! let outcome = brain::ModelEditor::from_pretrained("Qwen/Qwen3-0.6B")
//!     .associations("facts.jsonl")
//!     .out_dir("runs/edit-1")
//!     .run()?;
//! println!("{} of the associations hold", outcome.report.after.efficacy.unwrap_or(0.0));
//! # Ok(()) }
//! ```
//!
//! **The associations** are JSON Lines, one per line:
//!
//! ```json
//! {"subject": "AX-42 controller", "prompt": "The {} runs at a clock frequency of", "target": "120 MHz",
//!  "paraphrases": ["The clock of the {} is set to"],
//!  "neighbourhood": [{"prompt": "The STM32F4 runs at a clock frequency of", "target": "168 MHz"}]}
//! ```
//!
//! `prompt` holds `{}` once, where `subject` goes; the edit is keyed on the
//! subject's last token. `prompts` are further phrasings (each with `{}`
//! once) the edit is solved for beside `prompt`: more ways of asking make an
//! edit that generalizes to more. `kind` is `"insert"` (the default: the prompt should
//! continue with the target) or `"erase"` (it should stop doing so).
//! Paraphrases (with or without `{}`) should change too; neighbourhood prompts
//! should not (both are measured only). An erasure is also scored on recovery
//! probes: its `recovery` prompts, the prompt behind other context, and the
//! prompt primed with its neighbourhood's facts. `keep` lists texts whose outputs the
//! edit must leave where they are, at every position: they constrain the
//! solve, which is how an erasure is kept from spreading to related subjects. Prompts are scored as plain text continuations, without the
//! chat template.
//!
//! **What runs** ([`modelopt::edit`]): the base is built trainable in fp32,
//! the second moment of each edited projection's input is measured on
//! preserved text, the representation each association needs is found at the
//! top of the edited band of layers, and each layer's MLP output projection
//! takes its share by a least-squares solve that keeps the preserved text's
//! outputs and every earlier association in place. The out directory gets
//! `adapter.safetensors` (an ordinary LoRA adapter: serve it beside the base,
//! or fold it in with [`crate::merge_adapter`]), `statistics.safetensors` (the
//! second moments, reusable by a later edit of the same base with
//! [`ModelEditor::statistics`]) and `edit.json` (the report).
//!
//! **Preserved text** is [`ModelEditor::preserve`]'s file (JSON Lines with a
//! `text` field, or plain lines). Without one, the base writes it: short
//! replies to a fixed set of open prompts, sampled, which the report states.

use std::path::{Path, PathBuf};

use data::tokenizer::Tokenizer;
use modelopt::edit::batch::Shape;
use modelopt::edit::{Association, EditRequest, MomentSource, Moments, Phrasing, Probe};
/// The report of an edit and the stages of a running one ([`EditorProgress::Edit`]).
pub use modelopt::edit::{AssociationReport, Diagnostics, EditReport, Kind, Measured, Progress as EditStage, Rates, Settings, SiteReport, Solve, Timing};
pub use modelopt::edit::batch::Score;
use serde::Deserialize;

use crate::{Device, Error, Result};

/// The report file an edit writes.
pub const REPORT_FILE: &str = "edit.json";
/// The adapter file an edit writes.
pub const ADAPTER_FILE: &str = "adapter.safetensors";
/// The second-moment file an edit writes.
pub const STATISTICS_FILE: &str = "statistics.safetensors";

/// Rows of the batch the base is built for unless [`ModelEditor::rows`] says otherwise: the target search's
/// sequences are short, so a batch of 16 keeps the card busy without a large activation footprint.
const ROWS: u32 = 16;
/// Tokens per preserved row.
const PRESERVED_ROW: usize = 128;
/// Preserved tokens measured at most, from a preserved-text file: enough rows that every edited projection's second
/// moment is well sampled on a model of up to about ten thousand MLP channels, few enough to measure in minutes.
const PRESERVED_TOKENS: usize = 32 * 1024;
/// Tokens of each reply the base writes when no preserved text is given: one reply per open prompt, about 8k tokens in
/// all, which sequential decoding writes in minutes. A ridge keeps a wider projection's moment invertible.
const GENERATED_REPLY: u32 = 320;
/// The context prefixes the target search and the keys are averaged over: an association should hold whatever text
/// comes before it.
const PREFIXES: [&str; 5] = ["The following is true.\n", "According to the documentation,\n", "Here is what is known:\n", "In short:\n", "Note.\n"];
/// Open prompts the base answers when no preserved text is given.
const OPEN_PROMPTS: [&str; 24] = [
    "Describe how a bicycle works.",
    "Write a short story about a lighthouse keeper.",
    "Explain photosynthesis to a child.",
    "What are the main causes of inflation?",
    "Summarize the history of the printing press.",
    "Give advice for learning a new language.",
    "Explain how a hash table works.",
    "Describe the water cycle.",
    "Write a recipe for vegetable soup.",
    "What is the difference between weather and climate?",
    "Explain how vaccines train the immune system.",
    "Describe a walk through a busy market.",
    "How does a compiler turn source code into a program?",
    "Explain the rules of chess briefly.",
    "What makes a good team leader?",
    "Describe the solar system.",
    "Explain what an operating system does.",
    "Write a letter thanking a teacher.",
    "How do airplanes stay in the air?",
    "Explain the basics of electrical circuits.",
    "Describe the life cycle of a butterfly.",
    "What are the benefits of regular exercise?",
    "Explain how the internet routes a message.",
    "Describe a famous painting and why it matters.",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProbeRecord {
    prompt: String,
    target: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AssociationRecord {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    kind: Kind,
    subject: String,
    prompt: String,
    target: String,
    #[serde(default)]
    prompts: Vec<String>,
    #[serde(default)]
    paraphrases: Vec<String>,
    #[serde(default)]
    neighbourhood: Vec<ProbeRecord>,
    #[serde(default)]
    keep: Vec<String>,
    #[serde(default)]
    recovery: Vec<String>,
}

/// The target as it continues a prompt: with a separating space unless one side already has whitespace.
fn continuation(prompt: &str, target: &str) -> String {
    if prompt.ends_with(char::is_whitespace) || target.starts_with(char::is_whitespace) {
        target.to_string()
    } else {
        format!(" {target}")
    }
}

/// `target`'s tokens as they continue `prompt`'s, refused when the two merge across the boundary.
fn encode_target(tok: &dyn Tokenizer, prompt: &[u32], prompt_text: &str, target: &str) -> std::result::Result<Vec<u32>, String> {
    let whole = tok.encode(&format!("{prompt_text}{}", continuation(prompt_text, target)));
    if whole.len() <= prompt.len() || whole[..prompt.len()] != *prompt {
        return Err(format!("the target {target:?} merges with the end of the prompt {prompt_text:?} into one token; end the prompt or start the target with a space"));
    }
    Ok(whole[prompt.len()..].to_vec())
}

fn encode_association(tok: &dyn Tokenizer, rec: AssociationRecord, line: usize) -> std::result::Result<Association, String> {
    let at = |why: String| format!("line {line}: {why}");
    if rec.subject.trim().is_empty() || rec.target.trim().is_empty() {
        return Err(at("an empty subject or target".into()));
    }
    let keyed = |template: &str| -> std::result::Result<(String, Phrasing), String> {
        if template.matches("{}").count() != 1 {
            return Err(at(format!("the prompt {template:?} must hold {{}} exactly once, where the subject goes")));
        }
        let (before, _) = template.split_once("{}").expect("checked: one {}");
        let text = template.replace("{}", &rec.subject);
        let prompt = tok.encode(&text);
        let through_subject = tok.encode(&format!("{before}{}", rec.subject));
        if through_subject.is_empty() || prompt.is_empty() {
            return Err(at(format!("the prompt {template:?} encodes to no tokens")));
        }
        let subject_last = through_subject.len().min(prompt.len()) - 1;
        Ok((text, Phrasing { prompt, subject_last }))
    };
    let (text, Phrasing { prompt, subject_last }) = keyed(&rec.prompt)?;
    let target = encode_target(tok, &prompt, &text, &rec.target).map_err(at)?;
    let phrasings = rec.prompts.iter().map(|p| keyed(p).map(|(_, phrasing)| phrasing)).collect::<std::result::Result<_, _>>()?;
    let probe = |text: String, target: &str| -> std::result::Result<Probe, String> {
        let prompt = tok.encode(&text);
        let target = encode_target(tok, &prompt, &text, target).map_err(at)?;
        Ok(Probe { prompt, target })
    };
    let paraphrases = rec.paraphrases.iter().map(|p| probe(p.replace("{}", &rec.subject), &rec.target)).collect::<std::result::Result<_, _>>()?;
    let neighbourhood = rec.neighbourhood.iter().map(|n| probe(n.prompt.clone(), &n.target)).collect::<std::result::Result<_, _>>()?;
    let keep = rec.keep.iter().map(|k| tok.encode(k)).collect();
    // An erasure is probed for recovery: the caller's prompts, the prompt behind every context prefix, and the
    // prompt primed with its neighbourhood's facts as worked examples of the relation.
    let recovery = match rec.kind {
        Kind::Insert => Vec::new(),
        Kind::Erase => {
            let primer: String = rec.neighbourhood.iter().map(|n| format!("{}{}\n", n.prompt, continuation(&n.prompt, &n.target))).collect();
            let primed = (!primer.is_empty()).then(|| format!("{primer}{text}"));
            rec.recovery.iter().map(|r| r.replace("{}", &rec.subject)).chain(PREFIXES.iter().map(|p| format!("{p}{text}"))).chain(primed).map(|p| probe(p, &rec.target)).collect::<std::result::Result<_, _>>()?
        }
    };
    Ok(Association { id: rec.id.unwrap_or_else(|| format!("line {line}")), kind: rec.kind, prompt, subject_last, target, phrasings, paraphrases, neighbourhood, keep, recovery })
}

/// Read and encode an associations file.
fn read_associations(path: &Path, tok: &dyn Tokenizer) -> Result<Vec<Association>> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let rec: AssociationRecord = serde_json::from_str(line).map_err(|e| Error::InvalidRequest(format!("{} line {}: {e}", path.display(), i + 1)))?;
        out.push(encode_association(tok, rec, i + 1).map_err(|e| Error::InvalidRequest(format!("{}: {e}", path.display())))?);
    }
    if out.is_empty() {
        return Err(Error::InvalidRequest(format!("{}: no associations", path.display())));
    }
    Ok(out)
}

/// Preserved text as token rows of [`PRESERVED_ROW`], at most [`PRESERVED_TOKENS`] in all.
fn rows_of(texts: impl Iterator<Item = String>, tok: &dyn Tokenizer) -> Vec<Vec<u32>> {
    let mut rows = Vec::new();
    let mut total = 0;
    for text in texts {
        for row in tok.encode(&text).chunks(PRESERVED_ROW).filter(|r| r.len() >= 2) {
            if total >= PRESERVED_TOKENS {
                return rows;
            }
            total += row.len();
            rows.push(row.to_vec());
        }
    }
    rows
}

fn read_preserved(path: &Path, tok: &dyn Tokenizer) -> Result<Vec<Vec<u32>>> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))?;
    let texts = text.lines().filter(|l| !l.trim().is_empty()).map(|l| match serde_json::from_str::<serde_json::Value>(l) {
        Ok(serde_json::Value::Object(o)) => o.get("text").and_then(|t| t.as_str()).map_or_else(|| l.to_string(), str::to_string),
        _ => l.to_string(),
    });
    let rows = rows_of(texts, tok);
    if rows.is_empty() {
        return Err(Error::InvalidRequest(format!("{}: no preserved text", path.display())));
    }
    Ok(rows)
}

/// The base's own replies to [`OPEN_PROMPTS`], sampled: preserved text when the caller gives none.
#[cfg(feature = "text")]
fn generate_preserved(weights: &Path, model_dir: &Path, device: &Device, tok: &dyn Tokenizer, on_progress: &mut dyn FnMut(&EditorProgress)) -> Result<Vec<Vec<u32>>> {
    let pipe = crate::TextGenerationPipeline::builder(crate::finetune::utf8(weights)?).tokenizer(crate::finetune::utf8(&model_dir.join("tokenizer.json"))?).device(device.clone()).load()?;
    let mut texts = Vec::new();
    for (i, prompt) in OPEN_PROMPTS.iter().enumerate() {
        let opts = crate::TextGenerationOptions::new().max_new_tokens(GENERATED_REPLY).temperature(1.0);
        texts.push(pipe.generate_with(prompt, opts)?.text);
        on_progress(&EditorProgress::Preserving { prompt: i + 1, of: OPEN_PROMPTS.len() });
    }
    Ok(rows_of(texts.into_iter(), tok))
}

#[cfg(not(feature = "text"))]
fn generate_preserved(_: &Path, _: &Path, _: &Device, _: &dyn Tokenizer, _: &mut dyn FnMut(&EditorProgress)) -> Result<Vec<Vec<u32>>> {
    Err(Error::MissingArgument("ModelEditor: no preserved text; call .preserve(path) (this build cannot generate it: it lacks the `text` feature)".into()))
}

/// The card working space an edit needs beside the base's fp32 weights: activations of one batch, the gathered
/// inputs and the scoring buffers.
const WORKSPACE_BYTES: u64 = 3 << 30;

/// Refuse, before anything loads, an edit whose base's fp32 weights and working space fit none of the selected cards
/// (the edit holds the base in fp32 on one card).
fn fits_a_card(open: &Path, set: &gpu_core::devices::ComputeSet) -> Result<()> {
    let cards: Vec<u64> = gpu_core::devices::gpus().iter().filter(|d| set.gpus.contains(&d.index)).map(|d| d.identity.vram_bytes).collect();
    let Some(&largest) = cards.iter().max() else { return Ok(()) };
    let path = crate::finetune::utf8(open)?;
    let reader = checkpoint::weightio::WeightReader::open_any(path).map_err(|e| Error::Backend(format!("{path}: {e}")))?;
    let numel: u64 = reader.names().map(|n| reader.shape(n).map_or(0, |s| s.iter().product::<u64>())).sum();
    let need = 4 * numel + WORKSPACE_BYTES;
    if need > largest {
        return Err(Error::Backend(format!("ModelEditor: refusing to load {path}: the edit holds its {numel} weights in fp32 on one card, {need} bytes with its working space, and the largest selected card has {largest}")));
    }
    Ok(())
}

/// The digest of token rows: what a saved second moment's text is compared by.
fn rows_digest(rows: &[Vec<u32>]) -> String {
    let mut bytes = Vec::with_capacity(rows.iter().map(|r| 8 + 4 * r.len()).sum());
    for r in rows {
        bytes.extend_from_slice(&(r.len() as u64).to_le_bytes());
        r.iter().for_each(|t| bytes.extend_from_slice(&t.to_le_bytes()));
    }
    format!("sha256:{}", brain_modelstore::fetch::bytes_digest(&bytes))
}

/// What an edit is doing.
#[derive(Clone, Debug)]
pub enum EditorProgress {
    /// The base is writing preserved text: one open prompt answered.
    Preserving { prompt: usize, of: usize },
    /// The edit itself.
    Edit(EditStage),
}

/// A direct edit of a chat model; see the [module docs](self).
pub struct ModelEditor {
    base: String,
    models_dir: Option<String>,
    associations: Option<PathBuf>,
    preserve: Option<PathBuf>,
    statistics: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    settings: Settings,
    rows: u32,
    device: Device,
}

/// What [`ModelEditor::run`] produced.
#[derive(Debug)]
pub struct ModelEditorOutcome {
    pub report: EditReport,
    /// The edit as a LoRA adapter over the base.
    pub adapter: PathBuf,
    /// The second moments the edit was solved against.
    pub statistics: PathBuf,
    pub report_path: PathBuf,
    /// The base's model reference, as the adapter's card names it.
    pub base_id: String,
    /// The adapter's rank: one per association per pass over the layers.
    pub rank: usize,
}

impl ModelEditor {
    /// An edit of `base` (a model id or a checkpoint path).
    pub fn from_pretrained(base: impl Into<String>) -> ModelEditor {
        ModelEditor { base: base.into(), models_dir: None, associations: None, preserve: None, statistics: None, out_dir: None, settings: Settings::default(), rows: ROWS, device: Device::default() }
    }

    pub fn models_dir(mut self, dir: impl Into<String>) -> Self {
        self.models_dir = Some(dir.into());
        self
    }

    /// The associations to write (JSON Lines; see the [module docs](self)).
    pub fn associations(mut self, path: impl Into<PathBuf>) -> Self {
        self.associations = Some(path.into());
        self
    }

    /// Text whose outputs the edit preserves. Without it, the base writes some.
    pub fn preserve(mut self, path: impl Into<PathBuf>) -> Self {
        self.preserve = Some(path.into());
        self
    }

    /// Second moments an earlier edit of the same base wrote ([`STATISTICS_FILE`]): reused instead of measured when
    /// they were measured on these weights (and on [`Self::preserve`]'s text, when one is given).
    pub fn statistics(mut self, path: impl Into<PathBuf>) -> Self {
        self.statistics = Some(path.into());
        self
    }

    pub fn out_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.out_dir = Some(dir.into());
        self
    }

    /// The layers whose MLP output projections change; default: the early-middle band
    /// ([`Settings::default_layers`]).
    pub fn layers(mut self, layers: Vec<usize>) -> Self {
        self.settings.layers = layers;
        self
    }

    /// How strongly the preserved text's outputs are kept, as a fixed weight. Default: calibrated per layer so the
    /// median association gets [`Self::write_share`] of its change written.
    pub fn preservation(mut self, weight: f64) -> Self {
        self.settings.preservation = Some(weight);
        self
    }

    /// The share of its change each edited layer writes for the median association, when the preservation weight is
    /// calibrated (default 0.9): higher edits harder, lower keeps more of everything else.
    pub fn write_share(mut self, share: f64) -> Self {
        self.settings.write_share = share;
        self
    }

    /// Associations solved together; later groups keep the earlier ones in place. `0` (the default): all at once.
    pub fn group(mut self, associations: usize) -> Self {
        self.settings.group = associations;
        self
    }

    /// Steps of the target search at most (default 80); a converged association stops early.
    pub fn target_steps(mut self, steps: u32) -> Self {
        self.settings.target_steps = steps;
        self
    }

    /// The probability every target token of an insertion's prompt and phrasings must reach before its search stops
    /// (default 0.9): the margin above one half that keeps a target holding once the solves have written it.
    pub fn target_margin(mut self, probability: f64) -> Self {
        self.settings.target_margin = probability;
        self
    }

    /// The largest representation change the target search may make, as a share of the residual's norm (default 1.5).
    pub fn target_clamp(mut self, share: f32) -> Self {
        self.settings.target_clamp = share;
        self
    }

    /// Sequences per batch the base is built for (default 16): more keeps a card busier on many associations at the
    /// price of activation memory.
    pub fn rows(mut self, rows: u32) -> Self {
        self.rows = rows.max(1);
        self
    }

    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    pub fn run(&self) -> Result<ModelEditorOutcome> {
        self.run_with(|_| {})
    }

    /// [`Self::run`], reporting each stage to `on_progress`.
    pub fn run_with(&self, mut on_progress: impl FnMut(&EditorProgress)) -> Result<ModelEditorOutcome> {
        let associations = self.associations.as_deref().ok_or_else(|| Error::MissingArgument("ModelEditor: no associations; call .associations(path)".into()))?;
        let out_dir = self.out_dir.as_deref().ok_or_else(|| Error::MissingArgument("ModelEditor: no out directory; call .out_dir(path)".into()))?;
        let set = crate::device::resolve(&self.device)?;
        let store_root = loader::model_dir::resolve(self.models_dir.as_deref());
        let (weights, model_dir, base_id) = loader::model_dir::resolve_base(&self.base, store_root.as_deref()).map_err(Error::ModelNotFound)?;
        let entry = crate::study::arch_of_checkpoint(&model_dir).ok_or_else(|| Error::UnsupportedArchitecture(format!("ModelEditor: cannot tell the architecture of {} from a config.json beside it", self.base)))?;
        let chat = crate::full_finetune::chat_entry(entry.id)?;
        let open = (chat.checkpoint_path)(&weights, &model_dir);
        let (tok, _) = crate::finetune::tokenizer_and_template(&model_dir)?;
        let assocs = read_associations(associations, &tok)?;
        let prefixes: Vec<Vec<u32>> = PREFIXES.iter().map(|p| tok.encode(p)).collect();
        std::fs::create_dir_all(out_dir).map_err(|e| Error::Backend(format!("{}: {e}", out_dir.display())))?;

        // The digest that names a base, a checkpoint file's or a directory's (its config and weight files, in name
        // order): what a saved second moment is matched against.
        let weights_digest = brain_modelstore::fetch::base_digest(&weights).map_err(|e| Error::Backend(format!("{}: {e}", weights.display())))?;
        let saved = self.statistics.as_deref().map(|p| Moments::load(p).map_err(Error::Backend)).transpose()?;
        if let Some(m) = &saved {
            if m.source.weights != weights_digest {
                return Err(Error::InvalidRequest(format!("ModelEditor: the statistics were measured on weights {}, not this base's {weights_digest}", m.source.weights)));
            }
        }
        let preserved = match (&self.preserve, &saved) {
            (Some(path), _) => read_preserved(path, &tok)?,
            (None, Some(_)) => Vec::new(),
            (None, None) => generate_preserved(&weights, &model_dir, &self.device, &tok, &mut on_progress)?,
        };
        // Saved moments are reused when their text is this run's, or when this run names no text of its own.
        let text = match (&self.preserve, &saved) {
            (None, Some(m)) => m.source.text.clone(),
            _ => rows_digest(&preserved),
        };
        let source = MomentSource { weights: weights_digest, text };

        let longest_probe = assocs.iter().flat_map(|a| std::iter::once(a.prompt.len() + a.target.len()).chain(a.paraphrases.iter().chain(&a.neighbourhood).map(|p| p.prompt.len() + p.target.len()))).max().unwrap_or(0);
        let longest_search = assocs.iter().map(|a| prefixes.iter().map(Vec::len).max().unwrap_or(0) + a.prompt.len() + a.target.len()).max().unwrap_or(0);
        let block = longest_probe.max(longest_search).max(PRESERVED_ROW) as u32;
        fits_a_card(&open, &set)?;
        let seed = crate::finetune::resolve_seed(None, None)?;
        let opts = model::FitOpts { batch_size: self.rows, ..crate::finetune::fit_opts(1, block, 0.0, seed) };
        let settings = Settings { prefixes, ..self.settings.clone() };
        let request = EditRequest { associations: &assocs, settings: &settings, shape: Shape { rows: self.rows as usize, block: block as usize }, preserved: &preserved, moments: saved, source };
        let job = crate::chat_trainer::EditJob { base: &open, opts: &opts, request };
        let edited = (chat.edit)(job, &mut |p| on_progress(&EditorProgress::Edit(p))).map_err(|e| Error::Backend(format!("editing: {e}")))?;

        let adapter = out_dir.join(ADAPTER_FILE);
        // The leaf the edit resolved: the caller's, or the model's own MLP output projection.
        let leaf = edited.report.settings.leaf.clone().unwrap_or_default();
        let pairs: Vec<model::lora::device_adapter::PairToSave> = edited
            .factors
            .iter()
            .map(|(name, a, b)| {
                let inn = a.len() / edited.rank;
                let out = b.len() / edited.rank;
                model::lora::device_adapter::PairToSave { base: name, leaf: &leaf, dims: (out, inn), a, b }
            })
            .collect();
        model::lora::device_adapter::save_pairs(crate::finetune::utf8(&adapter)?, edited.rank as u32, &pairs, "edit", &base_id, entry.family, None).map_err(|e| Error::Backend(format!("writing {}: {e}", adapter.display())))?;
        let statistics = out_dir.join(STATISTICS_FILE);
        edited.moments.save(&statistics).map_err(Error::Backend)?;
        let report_path = out_dir.join(REPORT_FILE);
        crate::optimize::write_json(&report_path, &edited.report)?;
        Ok(ModelEditorOutcome { report: edited.report, adapter, statistics, report_path, base_id, rank: edited.rank })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tokenizer of one token per byte: enough to pin the encoding rules.
    struct Bytes;
    impl Tokenizer for Bytes {
        fn encode(&self, text: &str) -> Vec<u32> {
            text.bytes().map(u32::from).collect()
        }
        fn decode(&self, ids: &[u32]) -> String {
            ids.iter().map(|&b| b as u8 as char).collect()
        }
        fn vocab_size(&self) -> usize {
            256
        }
    }

    fn record(json: &str) -> AssociationRecord {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn an_association_is_keyed_on_its_subjects_last_token_and_continued_by_its_target() {
        let a = encode_association(&Bytes, record(r#"{"subject": "AX", "prompt": "The {} runs at", "target": "120 MHz", "prompts": ["Our {} clocks at"], "paraphrases": ["{} clock:"]}"#), 1).unwrap();
        assert_eq!((Bytes.decode(&a.phrasings[0].prompt), a.phrasings[0].subject_last), ("Our AX clocks at".to_string(), "Our AX".len() - 1));
        assert_eq!(Bytes.decode(&a.prompt), "The AX runs at");
        assert_eq!(a.subject_last, "The AX".len() - 1);
        assert_eq!(Bytes.decode(&a.target), " 120 MHz");
        assert_eq!(Bytes.decode(&a.paraphrases[0].prompt), "AX clock:");
        assert_eq!(a.kind, Kind::Insert);
    }

    #[test]
    fn a_malformed_association_is_refused_with_its_line() {
        let err = encode_association(&Bytes, record(r#"{"subject": "AX", "prompt": "The AX runs at", "target": "1"}"#), 7).unwrap_err();
        assert!(err.starts_with("line 7:") && err.contains("{}"), "{err}");
        assert!(serde_json::from_str::<AssociationRecord>(r#"{"subject": "a", "prompt": "{}", "target": "b", "extra": 1}"#).is_err(), "an unknown field is refused");
    }
}
