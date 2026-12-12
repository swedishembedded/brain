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
//! solve, which is how an erasure is kept from spreading to related subjects.
//! Beside them, the base names other subjects of each association's relation
//! (it continues the prompt's text before `{}` until the text after it begins)
//! and every phrasing about them is kept too ([`ModelEditor::relation_subjects`]).
//! Prompts are scored as plain text continuations, without the chat template.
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
//! **Filed in the model store.** An edit of a base the model store holds is also filed there as an adapter of its
//! base under a card id, `<base>:local:edit-<12 hex of the associations' digest>:latest` unless
//! [`ModelEditor::adapter_id`] names one, exactly where a trained adapter is filed
//! (`<repo>/adapters/local/<name>/<tag>/adapter.brain.safetensors`): `brain models list-adapters` lists it and
//! `brain serve` serves it as a model of its own, with no further step. A base outside the store (a bare file or a
//! directory elsewhere) has nowhere to file it and gets the out directory's files only.
//!
//! **Preserved text** is [`ModelEditor::preserve`]'s file (JSON Lines with a
//! `text` field, or plain lines). Without one, the base writes it: plain-text
//! continuations of a fixed set of open prompts, sampled (no chat template).

use std::path::{Path, PathBuf};

use data::tokenizer::Tokenizer;
use modelopt::edit::batch::Shape;
use modelopt::edit::{Association, EditRequest, MomentSource, Moments, Phrasing, Probe};
/// The report of an edit and the stages of a running one ([`EditorProgress::Edit`]).
pub use modelopt::edit::{AssociationReport, Diagnostics, EditReport, Kind, Measured, Progress as EditStage, Rates, ScoreReport, Scored, Settings, SiteReport, Solve, Timing};
pub use modelopt::edit::batch::Score;
use serde::Deserialize;

use gpu_core::select::Dtype;
use model::ops::TierPolicy;

use crate::base_text::{BaseText, Draw};
use crate::{Device, Error, Result};

/// The report file an edit writes.
pub const REPORT_FILE: &str = "edit.json";
/// The adapter file an edit writes.
pub const ADAPTER_FILE: &str = "adapter.safetensors";
/// The file a scoring ([`ModelEditor::score`]) writes.
pub const SCORE_FILE: &str = "score.json";
/// The second-moment file an edit writes.
pub const STATISTICS_FILE: &str = "statistics.safetensors";

/// The most rows of the batch the base is built for unless [`ModelEditor::rows`] says otherwise, and the batch without
/// a card: the target search's sequences are short, so a batch of 16 keeps a card busy. On a card the batch is the
/// most, up to this, that the edit's measured footprint fits ([`rows_that_fit`]): what one row holds varies by
/// architecture far beyond its width (a Gated-DeltaNet build keeps its recurrent state per token).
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
/// Other subjects of each association's relation the base is asked for unless [`ModelEditor::relation_subjects`]
/// says otherwise: kept in place at every phrasing, they hold the relation's shared direction where it was (an edit
/// of one country's capital otherwise moves its neighbours').
const RELATION_SUBJECTS: usize = 32;
/// Samples drawn per wanted relation subject at most: samples that run past the template's continuation, repeat a
/// subject or name the edited one are discarded.
const RELATION_SAMPLES_PER_SUBJECT: usize = 3;
/// Open prompts the base continues, as plain text, when no preserved text is given.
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

fn encode_association(tok: &dyn Tokenizer, rec: &AssociationRecord, line: usize) -> std::result::Result<Association, String> {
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
    Ok(Association { id: rec.id.clone().unwrap_or_else(|| format!("line {line}")), kind: rec.kind, prompt, subject_last, target, phrasings, paraphrases, neighbourhood, keep, recovery })
}

/// Read and encode an associations file: each record beside its encoding.
fn read_associations(path: &Path, tok: &dyn Tokenizer) -> Result<Vec<(AssociationRecord, Association)>> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let rec: AssociationRecord = serde_json::from_str(line).map_err(|e| Error::InvalidRequest(format!("{} line {}: {e}", path.display(), i + 1)))?;
        let association = encode_association(tok, &rec, i + 1).map_err(|e| Error::InvalidRequest(format!("{}: {e}", path.display())))?;
        out.push((rec, association));
    }
    if out.is_empty() {
        return Err(Error::InvalidRequest(format!("{}: no associations", path.display())));
    }
    Ok(out)
}

/// Where a template's subject slot can be sampled from: the text before `{}` with its trailing whitespace dropped
/// (what the base continues) and the first word after it with its leading whitespace (what closes a sampled
/// subject). `None` when either side is empty: nothing to sample from, or nothing that ends a sample.
fn slot_of(template: &str) -> Option<(&str, &str)> {
    let (before, after) = template.split_once("{}")?;
    let context = before.trim_end();
    let lead = after.len() - after.trim_start().len();
    let word = after[lead..].find(char::is_whitespace).unwrap_or(after.len() - lead);
    (!context.is_empty() && word > 0).then(|| (context, &after[..lead + word]))
}

/// Words of a subject long enough to name it (four letters or more: not "the" or "of").
const NAMING_WORD: usize = 4;

/// A sample of a slot's context, cut where the template continues (`closed`), as another subject of the relation:
/// `None` when the sample never reached the continuation, is empty, spans lines, or holds one of the edited subject's
/// naming words. Such a sample is a variant of the subject itself ("Mirdaxdax Dax Labs" for "Mirdaxdax Labs"), and
/// keeping it in place pins the very keys the edit has to change.
fn sampled_subject(sample: &str, closed: bool, subject: &str) -> Option<String> {
    let s = sample.trim();
    let lower = s.to_lowercase();
    let names_it = subject.split(|c: char| !c.is_alphanumeric()).filter(|w| w.chars().count() >= NAMING_WORD).any(|w| lower.contains(&w.to_lowercase()));
    (closed && !s.is_empty() && !s.contains('\n') && !names_it).then(|| s.to_string())
}

/// What closes a sibling sampled after `"<subject> and"`: the end of a list item or of the clause.
const SIBLING_STOPS: [&str; 7] = [",", ".", "\n", " are", " were", " is", " have"];

/// Up to `want` other subjects of each association's relation, sampled from the base from two contexts: half are
/// its siblings (`"<subject> and"` continued to the end of the item, what the base sees as most like the subject
/// and so most moved by an edit of it), the rest fill its prompt's slot (the text before the subject continued until
/// the text after it begins: the relation's other subjects at large).
fn sample_relation_subjects(base: &dyn BaseText, tok: &dyn Tokenizer, records: &[(AssociationRecord, Association)], want: usize, seed: u64, on_progress: &mut dyn FnMut(&EditorProgress)) -> Result<Vec<Vec<String>>> {
    let mut all = Vec::with_capacity(records.len());
    for (i, (rec, _)) in records.iter().enumerate() {
        let longest = tok.encode(&format!(" {}", rec.subject.trim())).len() as u32 + 4;
        let siblings = format!("{} and", rec.subject.trim());
        let mut sources: Vec<(&str, Vec<&str>, usize)> = vec![(siblings.as_str(), SIBLING_STOPS.to_vec(), want.div_ceil(2))];
        if let Some((context, close)) = slot_of(&rec.prompt) {
            sources.push((context, vec![close], want));
        }
        let mut found: Vec<String> = Vec::new();
        let mut draw = 0u64;
        for (context, stops, upto) in sources {
            let quota = found.len() + upto.min(want - found.len());
            for _ in 0..upto * RELATION_SAMPLES_PER_SUBJECT {
                if found.len() >= quota {
                    break;
                }
                let request = Draw { max_new_tokens: longest, temperature: 1.0, top_k: Some(50), seed: Some(seed.wrapping_add(draw)), stops: stops.iter().map(|s| (*s).to_string()).collect() };
                draw += 1;
                let sample = base.continue_text(context, &request)?;
                if let Some(s) = sampled_subject(&sample.text, sample.stopped_at_sequence, &rec.subject) {
                    if !found.contains(&s) {
                        found.push(s);
                    }
                }
            }
        }
        on_progress(&EditorProgress::Relation { association: i + 1, of: records.len(), subjects: found.len() });
        all.push(found);
    }
    Ok(all)
}

/// Every phrasing of `rec` with each of `subjects` in its subject's place, encoded: texts the edit keeps in place.
fn relation_keep(tok: &dyn Tokenizer, rec: &AssociationRecord, subjects: &[String]) -> Vec<Vec<u32>> {
    let templates = std::iter::once(&rec.prompt).chain(&rec.prompts);
    let mut kept: Vec<Vec<u32>> = templates.flat_map(|t| subjects.iter().map(move |s| t.replace("{}", s))).map(|text| tok.encode(&text)).collect();
    kept.sort();
    kept.dedup();
    kept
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
fn generate_preserved(base: &dyn BaseText, tok: &dyn Tokenizer, on_progress: &mut dyn FnMut(&EditorProgress)) -> Result<Vec<Vec<u32>>> {
    let mut texts = Vec::new();
    for (i, prompt) in OPEN_PROMPTS.iter().enumerate() {
        // Completion style, without the chat template: the base's own running text, which is what preserved text is.
        // Through the template a reasoning model spends the whole budget thinking, and the reply it returns is empty.
        let request = Draw { max_new_tokens: GENERATED_REPLY, temperature: 1.0, top_k: None, seed: None, stops: Vec::new() };
        texts.push(format!("{prompt}{}", base.continue_text(prompt, &request)?.text));
        on_progress(&EditorProgress::Preserving { prompt: i + 1, of: OPEN_PROMPTS.len() });
    }
    Ok(rows_of(texts.into_iter(), tok))
}

/// What the base writes before an edit: preserved text when the caller gives none, and the other subjects of each
/// association's relation. One load of the base serves both and is dropped before the edit builds its own.
fn ask_the_base(ask: &Asks, tok: &dyn Tokenizer, records: &[(AssociationRecord, Association)], on_progress: &mut dyn FnMut(&EditorProgress)) -> Result<FromTheBase> {
    if !ask.preserved && ask.relation_subjects == 0 {
        return Ok(FromTheBase { preserved: None, relation_subjects: vec![Vec::new(); records.len()] });
    }
    let base = open_base_text(ask)?;
    let preserved = if ask.preserved { Some(generate_preserved(&*base, tok, on_progress)?) } else { None };
    let subjects = sample_relation_subjects(&*base, tok, records, ask.relation_subjects, ask.seed, on_progress)?;
    Ok(FromTheBase { preserved, relation_subjects: subjects })
}

/// The base loaded to write text: by its architecture's own sampler where the registry names one, else through the
/// text pipeline.
fn open_base_text(ask: &Asks) -> Result<Box<dyn BaseText>> {
    if let Some(open) = crate::study::arch_of_checkpoint(ask.model_dir).and_then(|a| a.base_text) {
        return open(ask.model_dir);
    }
    open_pipeline_text(ask)
}

#[cfg(feature = "text-only")]
fn open_pipeline_text(ask: &Asks) -> Result<Box<dyn BaseText>> {
    let pipe = crate::TextGenerationPipeline::builder(crate::finetune::utf8(ask.weights)?).tokenizer(crate::finetune::utf8(&ask.model_dir.join("tokenizer.json"))?).device(ask.device.clone()).load()?;
    Ok(Box::new(pipe))
}

#[cfg(not(feature = "text-only"))]
fn open_pipeline_text(_: &Asks) -> Result<Box<dyn BaseText>> {
    Err(Error::MissingArgument("ModelEditor: this build cannot run the base to write preserved text or sample relation subjects (it selects neither the `text` nor the `text-only` surface); call .preserve(path) and .relation_subjects(0)".into()))
}

/// What the base wrote: preserved text when it was asked for, and per association the other subjects of its relation.
struct FromTheBase {
    preserved: Option<Vec<Vec<u32>>>,
    relation_subjects: Vec<Vec<String>>,
}

/// What [`ask_the_base`] is asked for, and of which base.
struct Asks<'a> {
    /// The text pipeline's inputs: a family with its own sampler ([`crate::base_text::BaseText`]) reads the directory only.
    #[cfg(feature = "text-only")]
    weights: &'a Path,
    model_dir: &'a Path,
    #[cfg(feature = "text-only")]
    device: &'a Device,
    preserved: bool,
    relation_subjects: usize,
    seed: u64,
}

/// The card working space an edit needs beside the base's fp32 weights: activations of one batch, the gathered
/// inputs and the scoring buffers.
const WORKSPACE_BYTES: u64 = 3 << 30;

/// The architectures whose build can hold the frozen base below fp32 with chosen linears at fp32, and the name each
/// gives the MLP output projection of layer `l` (the edit's default site).
fn tiered_down_site(arch: &str, layer: usize) -> Option<String> {
    matches!(arch, "qwen3" | "llama" | "qwen2").then(|| format!("blocks.{layer}.mlp.down.weight"))
}

/// How an edit holds its frozen base: every weight in fp32, or the weights it never writes in bf16 with the edited
/// projections in fp32 (the edit's writes stay exact; only untouched weights are held as a bf16 checkpoint stores
/// them). Unset ([`ModelEditor::hold`]), the edit takes fp32 when it fits the largest selected card and bf16 when only
/// that fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaseHold {
    Fp32,
    Bf16,
}

impl BaseHold {
    /// `"fp32"` or `"bf16"`; `Err` for any other spelling.
    pub fn from_name(name: &str) -> Result<BaseHold> {
        match name {
            "fp32" => Ok(BaseHold::Fp32),
            "bf16" => Ok(BaseHold::Bf16),
            other => Err(Error::InvalidRequest(format!("ModelEditor: hold {other:?} is not fp32 or bf16"))),
        }
    }
}

/// The hold for a base of `numel` weights whose edited projections hold `site_numel` (`None`: the architecture's build
/// cannot hold tiers per linear) on a largest selected card of `largest` bytes (`None`: no card, the fp32 reference
/// unless bf16 is asked for). An asked hold that does not fit, or no hold that fits, is refused with the arithmetic.
fn choose_hold(asked: Option<BaseHold>, numel: u64, site_numel: Option<u64>, largest: Option<u64>) -> std::result::Result<BaseHold, String> {
    let fp32 = 4 * numel + WORKSPACE_BYTES;
    let bf16 = site_numel.map(|s| 2 * numel + 4 * s + WORKSPACE_BYTES);
    let no_tiers = "this architecture's build cannot hold the base in bf16 with the edited projections in fp32";
    let Some(largest) = largest else {
        return match (asked, bf16) {
            (Some(BaseHold::Bf16), None) => Err(no_tiers.to_string()),
            (asked, _) => Ok(asked.unwrap_or(BaseHold::Fp32)),
        };
    };
    let short = |what: &str, need: u64| format!("{what} the {numel} weights take {need} bytes with the working space, and the largest selected card has {largest}");
    match asked {
        Some(BaseHold::Fp32) if fp32 <= largest => Ok(BaseHold::Fp32),
        Some(BaseHold::Fp32) => Err(short("held in fp32,", fp32)),
        Some(BaseHold::Bf16) => match bf16 {
            None => Err(no_tiers.to_string()),
            Some(need) if need <= largest => Ok(BaseHold::Bf16),
            Some(need) => Err(short("held in bf16 with the edited projections in fp32,", need)),
        },
        None if fp32 <= largest => Ok(BaseHold::Fp32),
        None => match bf16 {
            None => Err(format!("{}; {no_tiers}", short("held in fp32,", fp32))),
            Some(need) if need <= largest => Ok(BaseHold::Bf16),
            Some(need) => Err(format!("{}, nor {need} bytes in bf16 with the edited projections in fp32", short("held in fp32,", fp32))),
        },
    }
}

/// How the frozen base is held for an edit on one of the selected cards ([`choose_hold`]), as the build's tier policy.
fn frozen_base(open: &Path, set: &gpu_core::devices::ComputeSet, arch: &str, settings: &Settings, layers: usize, asked: Option<BaseHold>) -> Result<TierPolicy> {
    let largest = gpu_core::devices::gpus().iter().filter(|d| set.gpus.contains(&d.index)).map(|d| d.identity.vram_bytes).max();
    let path = crate::finetune::utf8(open)?;
    let reader = checkpoint::weightio::WeightReader::open_any(path).map_err(|e| Error::Backend(format!("{path}: {e}")))?;
    let numel: u64 = reader.names().map(|n| reader.shape(n).map_or(0, |s| s.iter().product::<u64>())).sum();
    let edited = if settings.layers.is_empty() { Settings::default_layers(layers) } else { settings.layers.clone() };
    let sites: Option<Vec<String>> = match settings.leaf.as_deref() {
        None | Some("down") => edited.iter().map(|&l| tiered_down_site(arch, l)).collect(),
        Some(_) => None,
    };
    let site_numel = sites.as_ref().map(|sites| sites.iter().map(|n| reader.shape(&checkpoint_name(n)).map_or(0, |s| s.iter().product::<u64>())).sum());
    match choose_hold(asked, numel, site_numel, largest).map_err(|why| Error::Backend(format!("ModelEditor: refusing to load {path}: {why}")))? {
        BaseHold::Fp32 => Ok(TierPolicy::uniform(Dtype::F32)),
        BaseHold::Bf16 => {
            let names: Vec<&str> = sites.iter().flatten().map(String::as_str).collect();
            Ok(TierPolicy::uniform(Dtype::BF16).with(&names, Dtype::F32))
        }
    }
}

/// The batch of an edit (or a scoring) whose family plans its build over the base as the release stores it
/// ([`crate::chat_trainer::ChatEntry::lora_demands`]; Qwen4's device trainer holds the base in the release's encodings,
/// every layer resident or streamed one at a time, and never decodes it): the rows asked, else the most up to [`ROWS`]
/// the family's plan fits in the free memory of the first selected card now. `None` without a selected card or when
/// the family declares no such plan: the hold ([`frozen_base`]) and the measured batch decide then. A base the plan
/// fits in no batch is refused with the plan's reason before anything loads, so the build never falls back to a
/// decoded base.
fn stored_base_rows(chat: &crate::chat_trainer::ChatEntry, open: &Path, set: &gpu_core::devices::ComputeSet, block: u32, asked: Option<u32>, on_progress: &mut dyn FnMut(&EditorProgress)) -> Result<Option<u32>> {
    let Some(free) = set.gpus.first().and_then(|&card| gpu_core::capacity::free_on(card)) else { return Ok(None) };
    let plan = |rows: u32| (chat.lora_demands)(open, 1, rows * block, free);
    let refuse = |rows: u32, why: String| Error::Backend(format!("ModelEditor: refusing to edit {} in {rows} rows of {block} tokens on the {free} free bytes of the selected card: {why}", open.display()));
    let rows = match plan(asked.unwrap_or(1)) {
        Ok(None) => return Ok(None),
        Err(why) => return Err(refuse(asked.unwrap_or(1), why)),
        Ok(Some(_)) => asked.unwrap_or_else(|| model::memplan::largest_fitting(1, ROWS, |r| matches!(plan(r), Ok(Some(_)))).unwrap_or(1)),
    };
    let (demands, how) = plan(rows).map_err(|why| refuse(rows, why))?.ok_or_else(|| refuse(rows, "the family declares no plan".into()))?;
    let planned_bytes = demands.iter().filter_map(|d| d.variants.first()).map(|v| v.device_bytes).sum();
    on_progress(&EditorProgress::Planned { rows, plan: how, planned_bytes, free_bytes: free });
    Ok(Some(rows))
}

/// The block an edit of `assocs` builds for: every sequence it runs fits, the target search's (each phrasing after the
/// longest of `prefixes`, with its target), the probes it scores (prompt, paraphrases, neighbourhood, recovery) and a
/// preserved row. Scoring builds the same block, so the footprint its batch is measured by is the edit's.
fn edit_block(assocs: &[Association], prefixes: &[Vec<u32>]) -> usize {
    let prefix = prefixes.iter().map(Vec::len).max().unwrap_or(0);
    let searched = assocs.iter().flat_map(|a| std::iter::once(&a.prompt).chain(a.phrasings.iter().map(|p| &p.prompt)).map(move |p| prefix + p.len() + a.target.len()));
    let probed = assocs.iter().flat_map(|a| a.paraphrases.iter().chain(&a.neighbourhood).chain(&a.recovery).map(|p| p.prompt.len() + p.target.len()));
    searched.chain(probed).max().unwrap_or(0).max(PRESERVED_ROW)
}

/// The most rows, up to `cap`, whose footprint fits a card of `card` bytes under the training reservation
/// ([`model::memplan::train_reservation`]), from `peak`, the device bytes an edit built for a given number of rows
/// holds at most: measured at one row and two, their difference is what each row adds. One row when not even that is
/// modelled to fit (the edit then runs as it would have been asked to); no measurement when `cap` is one row.
fn rows_that_fit(card: u64, cap: u32, peak: &mut dyn FnMut(u32) -> Result<u64>) -> Result<MeasuredRows> {
    if cap <= 1 {
        return Ok(MeasuredRows { rows: 1, fixed_bytes: 0, row_bytes: 0 });
    }
    let (one, two) = (peak(1)?, peak(2)?);
    let row_bytes = two.saturating_sub(one);
    let fixed_bytes = one.saturating_sub(row_bytes);
    let fits = |r: u32| model::memplan::train_reservation(fixed_bytes + u64::from(r) * row_bytes, Some(card)) <= card;
    Ok(MeasuredRows { rows: model::memplan::largest_fitting(1, cap, fits).unwrap_or(1), fixed_bytes, row_bytes })
}

/// [`rows_that_fit`]'s choice and the footprint it was made from.
struct MeasuredRows {
    rows: u32,
    fixed_bytes: u64,
    row_bytes: u64,
}

/// The device bytes an edit of one association (its kept texts left out), one search step and `rows` preserved rows
/// holds at most, on the build the real edit uses: what [`rows_that_fit`] measures a batch by.
struct FootprintProbe<'a> {
    chat: &'a crate::chat_trainer::ChatEntry,
    open: &'a Path,
    held: &'a TierPolicy,
    association: Association,
    settings: Settings,
    text: &'a [Vec<u32>],
    block: u32,
    seed: u64,
}

impl FootprintProbe<'_> {
    fn peak(&self, rows: u32) -> Result<u64> {
        let preserved: Vec<Vec<u32>> = self.text.iter().cycle().take(rows as usize).cloned().collect();
        let opts = model::FitOpts { batch_size: rows, ..crate::finetune::fit_opts(1, self.block, 0.0, self.seed) };
        let source = MomentSource { weights: "footprint probe".into(), text: "footprint probe".into() };
        let request = EditRequest { associations: std::slice::from_ref(&self.association), settings: &self.settings, shape: Shape { rows: rows as usize, block: self.block as usize }, preserved: &preserved, moments: None, source };
        let job = crate::chat_trainer::EditJob { base: self.open, held: self.held, opts: &opts, request };
        let (_, peak) = (self.chat.edit)(job, &mut |_| {}).map_err(|e| Error::Backend(format!("measuring the edit's footprint at {rows} rows: {e}")))?;
        peak.ok_or_else(|| Error::Backend("the device does not account for its allocations, so the edit's batch cannot be measured; pass the rows (ModelEditor::rows, --rows)".into()))
    }
}

/// The batch for an edit or a scoring: the rows asked for, else on a card the most [`rows_that_fit`] measures, else
/// [`ROWS`].
fn batch_rows(asked: Option<u32>, set: &gpu_core::devices::ComputeSet, probe: &FootprintProbe<'_>, on_progress: &mut dyn FnMut(&EditorProgress)) -> Result<u32> {
    if let Some(rows) = asked {
        return Ok(rows);
    }
    let Some(card) = gpu_core::devices::gpus().iter().filter(|d| set.gpus.contains(&d.index)).map(|d| d.identity.vram_bytes).max() else {
        return Ok(ROWS);
    };
    let m = rows_that_fit(card, ROWS, &mut |rows| probe.peak(rows))?;
    on_progress(&EditorProgress::Rows { rows: m.rows, fixed_bytes: m.fixed_bytes, row_bytes: m.row_bytes, card_bytes: card });
    Ok(m.rows)
}

/// A Qwen3-family linear's name as the published checkpoint spells it (`model.layers.L.mlp.down_proj.weight`).
fn checkpoint_name(internal: &str) -> String {
    internal.replacen("blocks.", "model.layers.", 1).replace("mlp.down.weight", "mlp.down_proj.weight")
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
    /// The base named other subjects of one association's relation.
    Relation { association: usize, of: usize, subjects: usize },
    /// The batch the edit is built for, chosen by measuring the edit's footprint at one and two rows: `fixed_bytes`
    /// whatever the batch, `row_bytes` per row, on a card of `card_bytes`.
    Rows { rows: u32, fixed_bytes: u64, row_bytes: u64, card_bytes: u64 },
    /// The batch of an edit over a base its family holds as the release stores it, sized by the family's own plan:
    /// `plan` says how the base is held, `planned_bytes` what the plan demands of the card at `rows` rows, of the
    /// `free_bytes` the selected card had free.
    Planned { rows: u32, plan: String, planned_bytes: u64, free_bytes: u64 },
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
    /// Asked for; `None`: measured to fit the card ([`rows_that_fit`]).
    rows: Option<u32>,
    relation_subjects: usize,
    hold: Option<BaseHold>,
    adapter_id: Option<String>,
    device: Device,
}

/// An edit's adapter as the model store files it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredEdit {
    /// The adapter's card id, `<vendor>/<repo>[-<QUANT>]:<owner>:<name>:<tag>`: the id it is served under.
    pub id: String,
    /// The adapter file in the model store.
    pub path: PathBuf,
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
    /// Where the model store files the adapter, when the base is a model of the store.
    pub stored: Option<StoredEdit>,
}

impl ModelEditor {
    /// An edit of `base` (a model id or a checkpoint path).
    pub fn from_pretrained(base: impl Into<String>) -> ModelEditor {
        ModelEditor { base: base.into(), models_dir: None, associations: None, preserve: None, statistics: None, out_dir: None, settings: Settings::default(), rows: None, relation_subjects: RELATION_SUBJECTS, hold: None, adapter_id: None, device: Device::default() }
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

    /// Sequences per batch the base is built for. Unset, the most up to 16 that the edit's footprint, measured on the
    /// card at one and two rows, fits ([`EditorProgress::Rows`]); 16 without a card.
    pub fn rows(mut self, rows: u32) -> Self {
        self.rows = Some(rows.max(1));
        self
    }

    /// Hold the frozen base as `hold` asks instead of by fit ([`BaseHold`]); an asked hold the largest selected card
    /// cannot take is refused before anything loads.
    pub fn hold(mut self, hold: BaseHold) -> Self {
        self.hold = Some(hold);
        self
    }

    /// Other subjects of each association's relation the base is asked for and the edit keeps in place, at every
    /// phrasing (default 32; `0`: none). They hold the relation where it was for subjects the edit is not about;
    /// the report lists them per association.
    pub fn relation_subjects(mut self, subjects: usize) -> Self {
        self.relation_subjects = subjects;
        self
    }

    /// The card id the edit is filed under in the model store, `<vendor>/<repo>[-<QUANT>]:<owner>:<name>:<tag>` of the
    /// base (default `<base>:local:edit-<digest of the associations>:latest`). Refused when the base is not a model
    /// of the store. A file already filed under the id is replaced.
    pub fn adapter_id(mut self, id: impl Into<String>) -> Self {
        self.adapter_id = Some(id.into());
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
        let Opened { out_dir, set, weights, model_dir, base_id, arch, family, layers, chat, open, tok, records } = self.open()?;
        let filing = self.plan_filing(&model_dir, &base_id)?;
        let prefixes: Vec<Vec<u32>> = PREFIXES.iter().map(|p| tok.encode(p)).collect();

        // The digest that names a base, a checkpoint file's or a directory's (its config and weight files, in name
        // order): what a saved second moment is matched against.
        let weights_digest = brain_modelstore::fetch::base_digest(&weights).map_err(|e| Error::Backend(format!("{}: {e}", weights.display())))?;
        let saved = self.statistics.as_deref().map(|p| Moments::load(p).map_err(Error::Backend)).transpose()?;
        if let Some(m) = &saved {
            if m.source.weights != weights_digest {
                return Err(Error::InvalidRequest(format!("ModelEditor: the statistics were measured on weights {}, not this base's {weights_digest}", m.source.weights)));
            }
        }
        let seed = crate::finetune::resolve_seed(None, None)?;
        let asks = Asks { #[cfg(feature = "text-only")] weights: &weights, model_dir: &model_dir, #[cfg(feature = "text-only")] device: &self.device, preserved: self.preserve.is_none() && saved.is_none(), relation_subjects: self.relation_subjects, seed };
        let FromTheBase { preserved: generated, relation_subjects: subjects } = ask_the_base(&asks, &tok, &records, &mut on_progress)?;
        let preserved = match &self.preserve {
            Some(path) => read_preserved(path, &tok)?,
            None => generated.unwrap_or_default(),
        };
        let assocs: Vec<Association> = records
            .iter()
            .zip(&subjects)
            .map(|((rec, a), subjects)| {
                let mut a = a.clone();
                a.keep.extend(relation_keep(&tok, rec, subjects));
                a
            })
            .collect();
        // Saved moments are reused when their text is this run's, or when this run names no text of its own.
        let text = match (&self.preserve, &saved) {
            (None, Some(m)) => m.source.text.clone(),
            _ => rows_digest(&preserved),
        };
        let source = MomentSource { weights: weights_digest, text };

        let block = edit_block(&assocs, &prefixes) as u32;
        let settings = Settings { prefixes, ..self.settings.clone() };
        let (held, rows) = match stored_base_rows(&chat, &open, &set, block, self.rows, &mut on_progress)? {
            Some(rows) => (TierPolicy::uniform(Dtype::F32), rows),
            None => {
                let held = frozen_base(&open, &set, arch, &self.settings, layers, self.hold)?;
                // Reused moments with no preserved text of this run's own: the associations' prompts stand in for it.
                let prompts: Vec<Vec<u32>> = assocs.iter().map(|a| a.prompt.clone()).collect();
                let text = if preserved.is_empty() { &prompts } else { &preserved };
                let probe = FootprintProbe { chat: &chat, open: &open, held: &held, association: Association { keep: Vec::new(), ..assocs[0].clone() }, settings: Settings { target_steps: 1, group: 0, ..settings.clone() }, text, block, seed };
                let rows = batch_rows(self.rows, &set, &probe, &mut on_progress)?;
                (held, rows)
            }
        };
        let opts = model::FitOpts { batch_size: rows, ..crate::finetune::fit_opts(1, block, 0.0, seed) };
        let request = EditRequest { associations: &assocs, settings: &settings, shape: Shape { rows: rows as usize, block: block as usize }, preserved: &preserved, moments: saved, source };
        let job = crate::chat_trainer::EditJob { base: &open, held: &held, opts: &opts, request };
        let (mut edited, _) = (chat.edit)(job, &mut |p| on_progress(&EditorProgress::Edit(p))).map_err(|e| Error::Backend(format!("editing: {e}")))?;
        for (report, subjects) in edited.report.associations.iter_mut().zip(subjects) {
            report.relation_subjects = subjects;
        }

        let adapter = out_dir.join(ADAPTER_FILE);
        // The leaf the edit resolved: the caller's, or the model's own MLP output projection.
        let leaf = edited.report.settings.leaf.clone().unwrap_or_default();
        let pairs: Vec<model::adapter::file::PairToSave> = edited
            .factors
            .iter()
            .map(|(name, a, b)| {
                let inn = a.len() / edited.rank;
                let out = b.len() / edited.rank;
                model::adapter::file::PairToSave { base: name, leaf: &leaf, dims: (out, inn), a, b }
            })
            .collect();
        let card_id = filing.as_ref().map_or("edit", |f| f.id.as_str());
        model::adapter::file::save_pairs(crate::finetune::utf8(&adapter)?, edited.rank as u32, &pairs, card_id, &base_id, family, None).map_err(|e| Error::Backend(format!("writing {}: {e}", adapter.display())))?;
        let stored = filing.map(|f| file_in_store(&adapter, f)).transpose()?;
        // The report before the moments: the moments are the largest file and only a later edit's shortcut, so a
        // failure writing them must not lose what the edit measured.
        let report_path = out_dir.join(REPORT_FILE);
        crate::optimize::write_json(&report_path, &edited.report)?;
        let statistics = out_dir.join(STATISTICS_FILE);
        edited.moments.save(&statistics).map_err(|e| Error::Backend(format!("{e} (the adapter {} and the report {} are written)", adapter.display(), report_path.display())))?;
        Ok(ModelEditorOutcome { report: edited.report, adapter, statistics, report_path, base_id, rank: edited.rank, stored })
    }

    /// Where the edit is filed in the model store, decided before the edit runs so that a refused id costs nothing:
    /// `None` for a base outside the store.
    fn plan_filing(&self, model_dir: &Path, base_id: &str) -> Result<Option<StoredEdit>> {
        let invalid = |why: String| Error::InvalidRequest(format!("ModelEditor: {why}"));
        let base = brain_modelref::ModelRef::parse(base_id).map_err(|e| invalid(format!("{base_id}: {e}")))?;
        // The store the base lives in: the caller's models directory, or the one a store directory is a repo of.
        let own_dir = std::fs::canonicalize(model_dir).ok();
        let roots = [loader::model_dir::resolve(self.models_dir.as_deref()), Path::new(&self.base).is_dir().then(|| Path::new(&self.base).parent()?.parent().map(Path::to_path_buf)).flatten()];
        let root = roots.into_iter().flatten().find(|root| own_dir.is_some() && std::fs::canonicalize(brain_modelstore::Store::new(root.clone()).repo_dir(&base)).ok() == own_dir);
        let Some(root) = root else {
            return match &self.adapter_id {
                Some(id) => Err(invalid(format!("adapter_id {id}: {} is not a model of the model store, so there is nowhere to file an adapter of it", self.base))),
                None => Ok(None),
            };
        };
        let id = match &self.adapter_id {
            Some(id) => id.clone(),
            None => {
                let associations = self.associations.as_deref().ok_or_else(|| Error::MissingArgument("ModelEditor: no associations; call .associations(path)".into()))?;
                let bytes = std::fs::read(associations).map_err(|e| Error::Backend(format!("{}: {e}", associations.display())))?;
                format!("{base_id}:local:edit-{}:latest", &brain_modelstore::fetch::bytes_digest(&bytes)[..12])
            }
        };
        let reference = brain_modelref::ModelRef::parse(&id).map_err(|e| invalid(format!("adapter_id {id}: {e}")))?;
        if reference.adapter().is_none() || (reference.vendor(), reference.repo()) != (base.vendor(), base.repo()) {
            return Err(invalid(format!("adapter_id {id} is not an adapter of {base_id}: write it <vendor>/<repo>:<owner>:<name>:<tag> over the base")));
        }
        let path = brain_modelstore::Store::new(root).adapter_weights_path(&reference).ok_or_else(|| invalid(format!("adapter_id {id} names no adapter")))?;
        Ok(Some(StoredEdit { id, path }))
    }

    /// Score the associations on the base as it stands, changing nothing: whether each holds (an insertion's target,
    /// an erasure's absence) on its prompt, paraphrases and recovery probes, and every neighbour's score. Writes
    /// [`SCORE_FILE`] in the out directory. What an edit's report calls `before`; scoring a folded or fine-tuned
    /// checkpoint the same way compares models.
    pub fn score(&self) -> Result<ScoreOutcome> {
        let Opened { out_dir, set, open, records, chat, arch, layers, .. } = self.open()?;
        let assocs: Vec<Association> = records.into_iter().map(|(_, a)| a).collect();
        let block = edit_block(&assocs, &[]) as u32;
        let seed = crate::finetune::resolve_seed(None, None)?;
        let (held, rows) = match stored_base_rows(&chat, &open, &set, block, self.rows, &mut |_| {})? {
            Some(rows) => (TierPolicy::uniform(Dtype::F32), rows),
            None => {
                let held = frozen_base(&open, &set, arch, &self.settings, layers, self.hold)?;
                // A scoring holds at most what an edit on the same build does, so it takes the edit's measured batch;
                // the associations' own prompts stand in for preserved text.
                let text: Vec<Vec<u32>> = assocs.iter().map(|a| a.prompt.clone()).collect();
                let probe = FootprintProbe { chat: &chat, open: &open, held: &held, association: Association { keep: Vec::new(), ..assocs[0].clone() }, settings: Settings { target_steps: 1, group: 0, ..self.settings.clone() }, text: &text, block, seed };
                let rows = batch_rows(self.rows, &set, &probe, &mut |_| {})?;
                (held, rows)
            }
        };
        let opts = model::FitOpts { batch_size: rows, ..crate::finetune::fit_opts(1, block, 0.0, seed) };
        let shape = Shape { rows: rows as usize, block: block as usize };
        let report = (chat.score)(&open, &held, &opts, &assocs, shape, self.settings.erase_prob).map_err(|e| Error::Backend(format!("scoring: {e}")))?;
        let report_path = out_dir.join(SCORE_FILE);
        crate::optimize::write_json(&report_path, &report)?;
        Ok(ScoreOutcome { report, report_path })
    }

    /// What every run starts from: the base resolved, its architecture's trainer, tokenizer and the encoded
    /// associations, and the out directory made.
    fn open(&self) -> Result<Opened<'_>> {
        let associations = self.associations.as_deref().ok_or_else(|| Error::MissingArgument("ModelEditor: no associations; call .associations(path)".into()))?;
        let out_dir = self.out_dir.as_deref().ok_or_else(|| Error::MissingArgument("ModelEditor: no out directory; call .out_dir(path)".into()))?;
        let set = crate::device::resolve(&self.device)?;
        let store_root = loader::model_dir::resolve(self.models_dir.as_deref());
        let (weights, model_dir, base_id) = loader::model_dir::resolve_base(&self.base, store_root.as_deref()).map_err(Error::ModelNotFound)?;
        let entry = crate::study::arch_of_checkpoint(&model_dir).ok_or_else(|| Error::UnsupportedArchitecture(format!("ModelEditor: cannot tell the architecture of {} from a config.json beside it", self.base)))?;
        let chat = crate::full_finetune::chat_entry(entry.id)?;
        let open = (chat.checkpoint_path)(&weights, &model_dir);
        let (tok, _) = crate::finetune::tokenizer_and_template(&model_dir)?;
        let records = read_associations(associations, &tok)?;
        std::fs::create_dir_all(out_dir).map_err(|e| Error::Backend(format!("{}: {e}", out_dir.display())))?;
        let config = model_dir.join("config.json");
        let layers = std::fs::read_to_string(&config).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()).and_then(|c| c.get("num_hidden_layers").or_else(|| c.pointer("/text_config/num_hidden_layers")).and_then(serde_json::Value::as_u64)).unwrap_or(0) as usize;
        Ok(Opened { out_dir, set, weights, model_dir, base_id, arch: entry.id, family: entry.family, layers, chat, open, tok, records })
    }
}

/// Copies the edit's adapter to its place in the model store. The file appears whole or not at all: the store's scan
/// takes any file at the place for an adapter.
fn file_in_store(adapter: &Path, filing: StoredEdit) -> Result<StoredEdit> {
    let failed = |e: std::io::Error| Error::Backend(format!("filing the edit as {} at {}: {e}", filing.id, filing.path.display()));
    let dir = filing.path.parent().ok_or_else(|| Error::Backend(format!("{}: no parent directory", filing.path.display())))?;
    std::fs::create_dir_all(dir).map_err(failed)?;
    let partial = filing.path.with_extension("partial");
    std::fs::copy(adapter, &partial).and_then(|_| std::fs::rename(&partial, &filing.path)).map_err(failed)?;
    Ok(filing)
}

/// A base opened for an edit or a scoring ([`ModelEditor::open`]).
struct Opened<'a> {
    out_dir: &'a Path,
    set: gpu_core::devices::ComputeSet,
    weights: PathBuf,
    model_dir: PathBuf,
    base_id: String,
    /// The architecture's registry id.
    arch: &'static str,
    family: &'static str,
    /// Decoder layers its config declares (0 when it names none).
    layers: usize,
    chat: crate::chat_trainer::ChatEntry,
    open: PathBuf,
    tok: data::qwen_tokenizer::QwenBpe,
    records: Vec<(AssociationRecord, Association)>,
}

/// What [`ModelEditor::score`] produced.
#[derive(Debug)]
pub struct ScoreOutcome {
    pub report: ScoreReport,
    pub report_path: PathBuf,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An edit of a base the store holds is filed under a card id of its request (or the caller's), at the store's
    /// adapter path; a base outside the store has nowhere to file, and an id of another model is refused.
    #[test]
    fn an_edit_is_filed_in_the_store_only_for_a_base_of_the_store() {
        let root = tempfile::tempdir().unwrap();
        let repo = root.path().join("acme").join("model");
        std::fs::create_dir_all(&repo).unwrap();
        let associations = root.path().join("facts.jsonl");
        std::fs::write(&associations, "{\"subject\": \"a\"}\n").unwrap();
        let editor = || ModelEditor::from_pretrained("acme/model").models_dir(root.path().to_str().unwrap()).associations(&associations);

        let filed = editor().plan_filing(&repo, "acme/model").unwrap().expect("a base of the store has its edit filed");
        assert!(filed.id.starts_with("acme/model:local:edit-") && filed.id.ends_with(":latest"), "{}", filed.id);
        assert_eq!(filed.path, repo.join("adapters").join("local").join(filed.id.split(':').nth(2).unwrap()).join("latest").join("adapter.brain.safetensors"));
        assert_eq!(editor().plan_filing(&repo, "acme/model").unwrap(), Some(filed), "the same request has the same name");

        let named = editor().adapter_id("acme/model:me:fix:v2").plan_filing(&repo, "acme/model").unwrap().unwrap();
        assert_eq!(named.path, repo.join("adapters/me/fix/v2/adapter.brain.safetensors"));

        let elsewhere = root.path().join("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        assert_eq!(ModelEditor::from_pretrained(elsewhere.to_str().unwrap()).associations(&associations).plan_filing(&elsewhere, "local/elsewhere").unwrap(), None, "a base outside the store is not filed");
        for (id, why) in [("other/model:me:fix:v2", "is not an adapter of"), ("acme/model", "is not an adapter of")] {
            let e = editor().adapter_id(id).plan_filing(&repo, "acme/model").unwrap_err().to_string();
            assert!(e.contains(why), "{id}: {e}");
        }
        let e = ModelEditor::from_pretrained(elsewhere.to_str().unwrap()).adapter_id("local/elsewhere:me:fix:v2").plan_filing(&elsewhere, "local/elsewhere").unwrap_err().to_string();
        assert!(e.contains("not a model of the model store"), "{e}");
    }

    /// The block holds every sequence an edit runs: a phrasing longer than the prompt, a recovery probe, the longest
    /// prefix before the search's phrasings, and never less than a preserved row.
    #[test]
    fn the_block_holds_every_sequence_an_edit_runs() {
        use modelopt::edit::{Kind, Phrasing, Probe};
        let probe = |n: usize| Probe { prompt: vec![1; n], target: vec![2] };
        let assoc = Association { id: "a".into(), kind: Kind::Insert, prompt: vec![1; 10], subject_last: 3, target: vec![2; 2], phrasings: vec![Phrasing { prompt: vec![1; 300], subject_last: 3 }], paraphrases: vec![probe(20)], neighbourhood: vec![probe(20)], keep: Vec::new(), recovery: vec![probe(400)] };
        assert_eq!(edit_block(std::slice::from_ref(&assoc), &[vec![7; 5]]), 401, "the recovery probe is the longest");
        let short = Association { recovery: Vec::new(), ..assoc.clone() };
        assert_eq!(edit_block(std::slice::from_ref(&short), &[vec![7; 5]]), 5 + 300 + 2, "a prefixed phrasing with its target");
        let tiny = Association { phrasings: Vec::new(), recovery: Vec::new(), ..assoc };
        assert_eq!(edit_block(std::slice::from_ref(&tiny), &[]), PRESERVED_ROW, "never less than a preserved row");
    }

    /// Rows follow the measured footprint: the most, up to the cap, whose fixed bytes plus bytes per row (the two
    /// probes' difference) fit the card under the training reservation; a single row when not even that is modelled
    /// to fit; and no probe at all when the cap is one row.
    #[test]
    fn rows_are_the_most_the_measured_footprint_fits() {
        let gib = 1u64 << 30;
        let card = 24 * gib;
        let (fixed, per_row) = (3 * gib, 7 * gib / 4);
        let mut probed = Vec::new();
        let mut peak = |r: u32| {
            probed.push(r);
            Ok(fixed + u64::from(r) * per_row)
        };
        let rows = rows_that_fit(card, ROWS, &mut peak).unwrap().rows;
        assert_eq!(probed, vec![1, 2]);
        let fits = |r: u32| model::memplan::train_reservation(fixed + u64::from(r) * per_row, Some(card)) <= card;
        assert!(rows > 1 && rows < ROWS, "{rows}");
        assert!(fits(rows) && !fits(rows + 1), "{rows} is the most that fits");
        assert_eq!(rows_that_fit(80 * gib, ROWS, &mut |r| Ok(fixed + u64::from(r) * per_row)).unwrap().rows, ROWS, "capped");
        assert_eq!(rows_that_fit(4 * gib, ROWS, &mut |r| Ok(fixed + u64::from(r) * per_row)).unwrap().rows, 1, "nothing fits: one row");
        assert_eq!(rows_that_fit(card, 1, &mut |_| panic!("a cap of one row needs no probe")).unwrap().rows, 1);
    }

    /// The base is held as asked, or by fit: fp32 when it fits the card, bf16 with the edited sites at fp32 when only
    /// that fits, and a refusal before anything loads when the asked or the only possible hold does not fit.
    #[test]
    fn the_base_is_held_as_asked_or_by_fit() {
        let gib = 1u64 << 30;
        let (numel, sites) = (2 * gib, gib / 8);
        let roomy = 4 * numel + WORKSPACE_BYTES;
        let tight = 2 * numel + 4 * sites + WORKSPACE_BYTES;
        assert_eq!(choose_hold(None, numel, Some(sites), Some(roomy)), Ok(BaseHold::Fp32));
        assert_eq!(choose_hold(None, numel, Some(sites), Some(tight)), Ok(BaseHold::Bf16));
        assert!(choose_hold(None, numel, None, Some(tight)).is_err(), "an architecture without per-linear tiers is refused");
        assert!(choose_hold(None, numel, Some(sites), Some(tight - 1)).is_err());
        assert_eq!(choose_hold(Some(BaseHold::Bf16), numel, Some(sites), Some(roomy)), Ok(BaseHold::Bf16), "bf16 asked for on a card fp32 fits");
        assert!(choose_hold(Some(BaseHold::Bf16), numel, None, Some(roomy)).is_err());
        assert!(choose_hold(Some(BaseHold::Fp32), numel, Some(sites), Some(tight)).is_err(), "fp32 asked for where it does not fit");
        assert_eq!(choose_hold(None, numel, None, None), Ok(BaseHold::Fp32), "no card: the fp32 reference");
        assert_eq!(choose_hold(Some(BaseHold::Bf16), numel, Some(sites), None), Ok(BaseHold::Bf16));
    }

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
        let a = encode_association(&Bytes, &record(r#"{"subject": "AX", "prompt": "The {} runs at", "target": "120 MHz", "prompts": ["Our {} clocks at"], "paraphrases": ["{} clock:"]}"#), 1).unwrap();
        assert_eq!((Bytes.decode(&a.phrasings[0].prompt), a.phrasings[0].subject_last), ("Our AX clocks at".to_string(), "Our AX".len() - 1));
        assert_eq!(Bytes.decode(&a.prompt), "The AX runs at");
        assert_eq!(a.subject_last, "The AX".len() - 1);
        assert_eq!(Bytes.decode(&a.target), " 120 MHz");
        assert_eq!(Bytes.decode(&a.paraphrases[0].prompt), "AX clock:");
        assert_eq!(a.kind, Kind::Insert);
    }

    #[test]
    fn a_relations_subject_slot_is_sampled_from_the_text_before_it_and_closed_by_the_text_after_it() {
        assert_eq!(slot_of("The capital of {} is"), Some(("The capital of", " is")));
        assert_eq!(slot_of("The {}'s clock runs at"), Some(("The", "'s")));
        assert_eq!(slot_of("{} is located in"), None, "no context to sample the slot from");
        assert_eq!(slot_of("Tell me about {}"), None, "nothing closes a sampled subject");
        assert_eq!(sampled_subject(" South Korea", true, "Japan"), Some("South Korea".to_string()));
        assert_eq!(sampled_subject(" japan", true, "Japan"), None, "the edited subject itself");
        assert_eq!(sampled_subject(" France, the", false, "Japan"), None, "the sample never reached the template's continuation");
        assert_eq!(sampled_subject(" a\nb", true, "Japan"), None);
        assert_eq!(sampled_subject(" Mirdaxdax Dax Labs", true, "Mirdaxdax Labs"), None, "a variant of the edited subject is not another subject");
        assert_eq!(sampled_subject(" the Japanese Cabinet", true, "Japan"), None);
        assert_eq!(sampled_subject(" The Statue of Liberty", true, "The Eiffel Tower"), Some("The Statue of Liberty".to_string()), "short shared words do not count");
        assert_eq!(sampled_subject("  ", true, "Japan"), None);
    }

    #[test]
    fn a_malformed_association_is_refused_with_its_line() {
        let err = encode_association(&Bytes, &record(r#"{"subject": "AX", "prompt": "The AX runs at", "target": "1"}"#), 7).unwrap_err();
        assert!(err.starts_with("line 7:") && err.contains("{}"), "{err}");
        assert!(serde_json::from_str::<AssociationRecord>(r#"{"subject": "a", "prompt": "{}", "target": "b", "extra": 1}"#).is_err(), "an unknown field is refused");
    }
}
