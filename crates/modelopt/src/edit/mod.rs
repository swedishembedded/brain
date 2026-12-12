// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Direct model editing: associations written into (or erased from) a model's
//! weights by a constrained least-squares solve, not by training.
//!
//! An association is a prompt naming a subject and the target the prompt
//! should continue with ("The AX-42 controller runs at" -> " 120 MHz"). The
//! edit spreads one change over a band of layers' MLP output projections:
//!
//! 1. **Target** ([`target`]): the residual stream vector `z` after the last
//!    edited layer, at the subject's last token, that makes the model produce
//!    the target (or stop producing it, for an erasure), found by gradient
//!    steps on that one vector with every weight fixed.
//! 2. **Spread**: for each edited layer `l`, lowest first, the change still
//!    missing at the top (`z` minus what the model now computes there) is split
//!    evenly over the layers left, and layer `l`'s projection `W` takes its
//!    share for the subject's key `k` (the projection's input there, averaged
//!    over the context prefixes) by [`solve`]: the least change of `W` that
//!    writes it while keeping `W`'s outputs on a preserved corpus
//!    (its second moment, [`moments`]) and on every earlier association.
//! 3. **Measure** ([`batch`]): every association, its paraphrases and its
//!    neighbourhood are scored before and after, teacher forced.
//!
//! The update of each layer is `B A` of rank equal to the associations edited,
//! so the result is a LoRA adapter (scale 1) on those projections: served as an
//! overlay or folded into the weights like any trained adapter.
//!
//! Every number here is computed through [`model::Model`] and the edit seams
//! ([`model::editing::EditSeams`]); a model without them is refused by name.

pub mod batch;
pub mod donor;
pub mod moments;
pub mod readout;
pub mod solve;
mod target;

use std::collections::BTreeMap;

use model::editing::Tap;
use model::editing::Editable;

use batch::{focus_positions, target_logprobs, Score, Sequence, Shape};
pub use moments::{Moment, MomentSource, Moments};
pub use solve::{Diagnostics, Preservation, Update};

/// What an association asks of the model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// The prompt continues with the target (new knowledge, or knowledge that replaces what the model said).
    #[default]
    Insert,
    /// The prompt stops continuing with the target.
    Erase,
}

/// A prompt and the target it should be scored on.
#[derive(Clone, Debug)]
pub struct Probe {
    pub prompt: Vec<u32>,
    pub target: Vec<u32>,
}

/// Another phrasing of an association's prompt, the subject inside it.
#[derive(Clone, Debug)]
pub struct Phrasing {
    pub prompt: Vec<u32>,
    pub subject_last: usize,
}

/// One association, as token ids.
#[derive(Clone, Debug)]
pub struct Association {
    /// The caller's name for it, carried into the report.
    pub id: String,
    pub kind: Kind,
    /// The prompt, the subject inside it.
    pub prompt: Vec<u32>,
    /// The index in `prompt` of the subject's last token: where the edit is keyed.
    pub subject_last: usize,
    pub target: Vec<u32>,
    /// More phrasings the representation is searched on and the keys averaged over, beside the prompt: the more
    /// ways of asking the edit is solved for, the more it generalizes to ways it was not.
    pub phrasings: Vec<Phrasing>,
    /// Other prompts that should change with it (the same target), measured only.
    pub paraphrases: Vec<Probe>,
    /// Prompts about other subjects that should not change (each with its own target), measured only.
    pub neighbourhood: Vec<Probe>,
    /// For an erasure: prompts that try to bring the target back (the prompt behind other context, primed with
    /// facts of the same relation, asked another way), measured only: what the erasure resists is reported.
    pub recovery: Vec<Probe>,
    /// Prompts whose outputs the edit must leave where they are: every position's key is solved for with no
    /// change, as an earlier group's keys are. Not measured; the neighbourhood is what shows the effect.
    pub keep: Vec<Vec<u32>>,
}

/// How an edit is computed. The default edits the band of layers [`Settings::default_layers`] names for the
/// model's depth.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Settings {
    /// The layers whose MLP output projections change, lowest first; empty: [`Settings::default_layers`].
    pub layers: Vec<usize>,
    /// The leaf of the projection edited in each layer, as the model names its adapter sites; `None`: the model's
    /// own MLP output projection ([`model::editing::EditSeams::mlp_output_leaf`]).
    pub leaf: Option<String>,
    /// Weight of the preserved corpus' second moment against the edited keys; `None`: calibrated per layer and
    /// group so that the median key gets [`Self::write_share`] of its change written.
    pub preservation: Option<f64>,
    /// The share of its change each layer writes for the median edited key, when the weight is calibrated.
    pub write_share: f64,
    /// A ridge added to the preservation matrix, relative to its mean diagonal.
    pub ridge: f64,
    /// Steps, learning rate, decay and norm clamp (a share of `|h|`) of the target search.
    pub target_steps: u32,
    pub target_lr: f32,
    pub target_decay: f32,
    pub target_clamp: f32,
    /// An insertion's search stops once every target token of its prompt and of each phrasing (without a context
    /// prefix: what is measured) has at least this probability: a margin above the one half a target needs to hold,
    /// so the share of the change a solve leaves unwritten does not take a token below it (a mean over the sequences
    /// let one token through at 0.47, measured). The prefixed sequences still shape the search's gradient.
    pub target_margin: f64,
    /// An erasure holds once its target's first token has a probability below this, in every sequence of the search
    /// and in the measurement.
    pub erase_prob: f64,
    /// Context prefixes the target search and the keys are averaged over (the prompt alone always counts).
    #[serde(skip)]
    pub prefixes: Vec<Vec<u32>>,
    /// Associations solved together; later groups keep the earlier ones in place. `0`: all at once.
    pub group: usize,
    /// Passes over the band of layers per group: each spreads what is still missing at the top over the layers
    /// again. A pass is skipped once every association is within [`Self::pass_tolerance`] of its representation.
    pub passes: u32,
    /// The share of an association's representation change still missing below which no further pass runs.
    pub pass_tolerance: f64,
    /// Hold every other position of each association's own prompt and phrasings (with its target) where it is,
    /// as the target search assumed: only the subject's row changes there. Without it a multi-token target's later
    /// tokens can move with the edit (measured: a first token at 0.997 and a later one at 0.27).
    pub pin_context: bool,
}

impl Settings {
    /// The band of early-middle layers (a seventh to a quarter of the depth)
    /// whose MLPs the association-editing literature finds carry factual
    /// recall, for a model of `layers` layers.
    pub fn default_layers(layers: usize) -> Vec<usize> {
        let lo = (layers as f64 / 7.0).round().max(1.0) as usize;
        let hi = ((layers as f64 / 4.0).round() as usize).max(lo).min(layers.saturating_sub(1));
        (lo..=hi).collect()
    }
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            layers: Vec::new(),
            leaf: None,
            preservation: None,
            write_share: 0.9,
            ridge: 1e-6,
            // Measured with six invented facts: on Qwen3-0.6B a clamp of 0.75 (the association-editing literature's
            // for a 28-layer model) left two of six short of holding and 1.5 held all six with every neighbourhood fact
            // kept; on Qwen3-4B one multi-token target needed 33 steps alone and did not converge in 40 beside five
            // others. A converged association stops early, so the cap costs only the hard ones.
            target_steps: 80,
            target_lr: 0.5,
            target_decay: 0.5,
            target_clamp: 1.5,
            target_margin: 0.9,
            erase_prob: 0.05,
            prefixes: Vec::new(),
            group: 0,
            passes: 2,
            pass_tolerance: 0.05,
            pin_context: true,
        }
    }
}

/// What an edit is given.
pub struct EditRequest<'a> {
    pub associations: &'a [Association],
    pub settings: &'a Settings,
    /// The batch shape the model was built for.
    pub shape: Shape,
    /// Rows of text whose outputs the edit preserves, when no reusable moments are given.
    pub preserved: &'a [Vec<u32>],
    /// Second moments measured earlier; used when their source matches [`Self::source`].
    pub moments: Option<Moments>,
    /// What the moments of this run are measured on.
    pub source: MomentSource,
}

/// One association's scores.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct Measured {
    pub target: Score,
    pub paraphrases: Vec<Score>,
    pub neighbourhood: Vec<Score>,
    pub recovery: Vec<Score>,
}

/// One association before and after.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct AssociationReport {
    pub id: String,
    pub kind: Kind,
    pub before: Measured,
    pub after: Measured,
    /// `|delta| / |h|` of its target representation, and the search's last loss and step count.
    pub relative_shift: f64,
    pub target_loss: f64,
    pub target_steps: u32,
    /// The share of its representation change still missing at the top of the edited band, at its own prompt's
    /// focus, once its group's passes are done (`|z - h_after| / |z - h_before|`): near 0 when the solves wrote what
    /// the search found, so a target that does not hold despite it fails above the band.
    pub representation_gap: f64,
    /// Texts its solve kept in place (`keep`).
    pub kept_texts: usize,
    /// The other subjects of its relation among those texts, when the caller sampled them (filled by the surface
    /// that named them; empty otherwise).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub relation_subjects: Vec<String>,
}

/// How far a neighbourhood target's log-probability may move (nats, about a tenth relative) and still count as kept.
/// Whether it holds is no measure: a neighbour whose target sat at 0.48 and moved to 0.51 crosses one half and
/// flips while having barely moved (measured on real neighbours of Qwen3-0.6B).
pub const NEIGHBOUR_TOLERANCE: f64 = 0.1;

/// The distinct rows of `width` among `values`, in first-seen order. A key depends only on the tokens up to its
/// position, so kept texts sharing a prefix (every phrasing about another subject starts as the edited prompt does)
/// yield the same key many times; asking for no change once is the same constraint, without the solve growing with
/// the count.
fn distinct_rows(values: impl Iterator<Item = f32>, width: usize) -> Vec<f32> {
    let all: Vec<f32> = values.collect();
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(all.len());
    for row in all.chunks(width) {
        if seen.insert(row.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()) {
            out.extend_from_slice(row);
        }
    }
    out
}

/// The fraction of a set that holds, or `None` when the set is empty.
fn rate(flags: impl Iterator<Item = bool>) -> Option<f64> {
    let (n, k) = flags.fold((0usize, 0usize), |(n, k), f| (n + 1, k + usize::from(f)));
    (n > 0).then(|| k as f64 / n as f64)
}

/// Summary rates over every association.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct Rates {
    /// Insertions whose target holds (every token above one half), and erasures whose target's first token fell
    /// below [`Settings::erase_prob`].
    pub efficacy: Option<f64>,
    /// Paraphrases on which the edit holds (an insertion's target holds, an erasure's is erased).
    pub paraphrase: Option<f64>,
    /// Neighbourhood probes whose target's log-probability moved by at most [`NEIGHBOUR_TOLERANCE`].
    pub neighbourhood_kept: Option<f64>,
    /// Mean absolute change of the neighbourhood targets' log-probabilities.
    pub neighbourhood_logprob_shift: Option<f64>,
    /// Erasures' recovery probes on which the target stays erased.
    pub recovery_resisted: Option<f64>,
}

impl Rates {
    fn of(reports: &[AssociationReport], erase_prob: f64, after: impl Fn(&AssociationReport) -> &Measured) -> Rates {
        let held = Rates::holding(reports.iter().map(|r| (r.kind, after(r))), erase_prob);
        let pairs: Vec<(&Score, &Score)> = reports.iter().flat_map(|r| r.before.neighbourhood.iter().zip(&after(r).neighbourhood)).collect();
        let neighbourhood_kept = rate(pairs.iter().map(|(b, a)| (a.logprob - b.logprob).abs() <= NEIGHBOUR_TOLERANCE));
        let neighbourhood_logprob_shift = (!pairs.is_empty()).then(|| pairs.iter().map(|(b, a)| (a.logprob - b.logprob).abs()).sum::<f64>() / pairs.len() as f64);
        Rates { neighbourhood_kept, neighbourhood_logprob_shift, ..held }
    }

    /// The rates one model's scores give on their own: whether each association holds (an insertion's target, an
    /// erasure's absence) on its prompt, paraphrases and recovery probes. A neighbourhood shift needs two models.
    fn holding<'m>(measured: impl Iterator<Item = (Kind, &'m Measured)> + Clone, erase_prob: f64) -> Rates {
        let effective = |kind: Kind, s: &Score| match kind {
            Kind::Insert => s.holds(),
            Kind::Erase => s.erased(erase_prob),
        };
        let efficacy = rate(measured.clone().map(|(k, m)| effective(k, &m.target)));
        let paraphrase = rate(measured.clone().flat_map(|(k, m)| m.paraphrases.iter().map(move |p| effective(k, p))));
        let recovery_resisted = rate(measured.filter(|(k, _)| *k == Kind::Erase).flat_map(|(_, m)| m.recovery.iter().map(|s| s.erased(erase_prob))));
        Rates { efficacy, paraphrase, neighbourhood_kept: None, neighbourhood_logprob_shift: None, recovery_resisted }
    }
}

/// One association as a model scores it.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Scored {
    pub id: String,
    pub kind: Kind,
    pub measured: Measured,
}

/// What a model, as it stands, says for each association: the scores an edit's report calls `before` and `after`.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct ScoreReport {
    pub associations: Vec<Scored>,
    pub rates: Rates,
}

/// Score `assocs` on `model` as it stands (teacher forced; nothing is changed): an insertion holds when every target
/// token is above one half, an erasure when its target's first token is below `erase_prob`.
pub fn score(model: &impl Editable, shape: Shape, assocs: &[Association], erase_prob: f64) -> Result<ScoreReport, String> {
    let measured = measure(model, shape, assocs)?;
    let rates = Rates::holding(assocs.iter().map(|a| a.kind).zip(&measured), erase_prob);
    let associations = assocs.iter().zip(measured).map(|(a, measured)| Scored { id: a.id.clone(), kind: a.kind, measured }).collect();
    Ok(ScoreReport { associations, rates })
}

/// One solve of one projection.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Solve {
    pub group: usize,
    pub pass: u32,
    /// For a stream of several copies: the norm of the gains the projection's output enters them with at the edited
    /// prompt's focus (mean over the associations solved). A small gain asks the projection for an output change as
    /// many times larger than the stream's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub write_gain: Option<f64>,
    #[serde(flatten)]
    pub diagnostics: Diagnostics,
}

/// One edited projection: every solve that changed it.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct SiteReport {
    pub site: String,
    pub solves: Vec<Solve>,
    /// Rows of preserved text its second moment saw.
    pub moment_rows: u64,
}

/// Wall time of each stage, seconds.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct Timing {
    pub moments: f64,
    pub target_search: f64,
    pub solve: f64,
    pub measure: f64,
}

/// What an edit did and measured.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct EditReport {
    pub settings: Settings,
    pub associations: Vec<AssociationReport>,
    pub before: Rates,
    pub after: Rates,
    /// The rates with the edited projections rounded to bf16, as a merged export of a bf16 base holds them; `None`
    /// when the base's projections are not bf16 values to begin with.
    pub after_bf16: Option<Rates>,
    pub sites: Vec<SiteReport>,
    /// Whether the second moments were measured in this run or reused.
    pub moments_reused: bool,
    /// Forward-and-backward passes the target search ran (its gradient cost).
    pub target_passes: u64,
    /// Sequences per batch the model was built for ([`EditRequest::shape`]).
    pub batch_rows: usize,
    pub timing: Timing,
}

/// The finished edit: the report, the low-rank factors of every edited site
/// (`(site, A [rank, in], B [out, rank])`, scale 1), and the second moments.
pub struct Edited {
    pub report: EditReport,
    pub rank: usize,
    pub factors: Vec<(String, Vec<f32>, Vec<f32>)>,
    pub moments: Moments,
}

/// Progress of a running edit.
#[derive(Clone, Debug)]
pub enum Progress {
    Measuring(&'static str),
    Moments { batch: usize, of: usize },
    Target { group: usize, step: u32, loss: f64 },
    Solved { group: usize, pass: u32, site: String },
}

fn measure(model: &impl Editable, shape: Shape, assocs: &[Association]) -> Result<Vec<Measured>, String> {
    let mut seqs = Vec::new();
    for a in assocs {
        seqs.push(Sequence::completion(&a.prompt, &a.target, None));
        seqs.extend(a.paraphrases.iter().map(|p| Sequence::completion(&p.prompt, &p.target, None)));
        seqs.extend(a.neighbourhood.iter().map(|p| Sequence::completion(&p.prompt, &p.target, None)));
        seqs.extend(a.recovery.iter().map(|p| Sequence::completion(&p.prompt, &p.target, None)));
    }
    shape.check(&seqs)?;
    let mut lps = target_logprobs(model, shape, &seqs)?.into_iter();
    Ok(assocs
        .iter()
        .map(|a| Measured {
            target: Score::of(&lps.next().expect("one score per sequence")),
            paraphrases: a.paraphrases.iter().map(|_| Score::of(&lps.next().expect("one score per sequence"))).collect(),
            neighbourhood: a.neighbourhood.iter().map(|_| Score::of(&lps.next().expect("one score per sequence"))).collect(),
            recovery: a.recovery.iter().map(|_| Score::of(&lps.next().expect("one score per sequence"))).collect(),
        })
        .collect())
}

fn site_of(model: &impl Editable, leaf: &str, layer: usize) -> Result<(String, usize, usize), String> {
    // Every linear the model stores, not only those an adapter targets: a mixture-of-experts model's shared expert is
    // edited in place but takes no adapter.
    model
        .linear_sites()
        .into_iter()
        .find(|s| s.leaf == leaf && s.layer == Some(layer))
        .map(|s| (s.name, s.spec.out, s.spec.inn))
        .ok_or_else(|| format!("the model declares no {leaf:?} projection in layer {layer}"))
}

fn accumulate_moments(model: &impl Editable, shape: Shape, sites: &[String], preserved: &[Vec<u32>], widths: &[usize], on_progress: &mut dyn FnMut(Progress)) -> Result<BTreeMap<String, Moment>, String> {
    let rows: Vec<Sequence> = preserved.iter().filter(|r| r.len() >= 2).map(|r| Sequence::text(&r[..r.len().min(shape.block)])).collect();
    if rows.is_empty() {
        return Err("no preserved text to measure the second moments on (every row is shorter than two tokens)".into());
    }
    let mut out: BTreeMap<String, Moment> = sites.iter().zip(widths).map(|(s, &w)| (s.clone(), Moment::new(w))).collect();
    let taps: Vec<Tap> = sites.iter().map(|s| Tap::LinearInput(s)).collect();
    let batches = rows.len().div_ceil(shape.rows);
    for (b, chunk) in rows.chunks(shape.rows).enumerate() {
        let refs: Vec<&Sequence> = chunk.iter().collect();
        shape.set(model, &refs);
        let positions: Vec<(u32, u32)> = refs.iter().enumerate().flat_map(|(r, s)| (0..s.tokens.len() as u32).map(move |p| (r as u32, p))).collect();
        let got = model.edit_seams().ok_or("the model offers no edit seams")?.capture(&taps, &positions)?;
        for (site, inputs) in sites.iter().zip(got) {
            out.get_mut(site).expect("every site has a moment").add(&inputs);
        }
        on_progress(Progress::Moments { batch: b + 1, of: batches });
    }
    Ok(out)
}

/// bf16 rounding (round to nearest even), as a bf16 export stores a value.
fn bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

/// Edit `model` as `req` asks: the edited projections are left written into
/// the model, and the same change is returned as adapter factors.
pub fn edit<M: Editable>(model: &mut M, req: &EditRequest<'_>, on_progress: &mut dyn FnMut(Progress)) -> Result<Edited, String> {
    let settings = req.settings;
    let assocs = req.associations;
    let shape = req.shape;
    if assocs.is_empty() {
        return Err("no associations to edit".into());
    }
    for a in assocs {
        if a.target.is_empty() || a.prompt.is_empty() || a.subject_last >= a.prompt.len() {
            return Err(format!("association {:?}: an empty prompt or target, or a subject position outside the prompt", a.id));
        }
    }
    let seams = model.edit_seams().ok_or("this model offers no edit seams (activation capture and a residual override), so it cannot be edited")?;
    let (boundaries, d) = (seams.boundaries(), seams.residual_width());
    let resolved;
    let leaf = settings.leaf.clone().unwrap_or_else(|| seams.mlp_output_leaf().to_string());
    let settings = if settings.layers.is_empty() || settings.leaf.is_none() {
        let layers = if settings.layers.is_empty() { Settings::default_layers(boundaries - 1) } else { settings.layers.clone() };
        resolved = Settings { layers, leaf: Some(leaf.clone()), ..settings.clone() };
        &resolved
    } else {
        settings
    };
    if settings.layers.is_empty() || settings.layers.windows(2).any(|w| w[0] >= w[1]) {
        return Err(format!("the edited layers must be strictly increasing and not empty, got {:?}", settings.layers));
    }
    let top = *settings.layers.last().expect("not empty");
    if top + 1 >= boundaries {
        return Err(format!("layer {top} is past the model's {} layers", boundaries - 1));
    }
    model.token_objectives().ok_or("the model reports no per-token log-probabilities")?;
    let mut timing = Timing::default();

    let clock = std::time::Instant::now();
    on_progress(Progress::Measuring("before"));
    let before = measure(model, shape, assocs)?;
    timing.measure += clock.elapsed().as_secs_f64();

    let sites: Vec<(String, usize, usize)> = settings.layers.iter().map(|&l| site_of(model, &leaf, l)).collect::<Result<_, _>>()?;
    let names: Vec<String> = sites.iter().map(|s| s.0.clone()).collect();
    // A hyper-connected stream holds several copies of the projection's output width; each copy takes the output with
    // its own gain (`Tap::WriteGains`), so a wanted change of the stream is written as the output change that comes
    // closest to it in least squares.
    for (name, out, _) in &sites {
        if *out == 0 || d % out != 0 {
            return Err(format!("{name}: the residual stream's width {d} is not a whole number of copies of its output width {out}"));
        }
    }

    // Second moments: reused when measured on the same weights and text and covering every site.
    let clock = std::time::Instant::now();
    let reusable = req.moments.as_ref().filter(|m| m.source == req.source && names.iter().all(|n| m.sites.contains_key(n)));
    let moments_reused = reusable.is_some();
    let moments = match reusable {
        Some(m) => m.clone(),
        None => Moments { source: req.source.clone(), sites: accumulate_moments(model, shape, &names, req.preserved, &sites.iter().map(|s| s.2).collect::<Vec<_>>(), on_progress)? },
    };
    timing.moments = clock.elapsed().as_secs_f64();
    let mut preservations = Vec::with_capacity(sites.len());
    for (name, _, inn) in &sites {
        preservations.push(Preservation::new(&moments.sites[name].mean()?, *inn, settings.ridge)?);
    }

    let group = if settings.group == 0 { assocs.len() } else { settings.group };
    let mut found_all = Vec::with_capacity(assocs.len());
    let mut gaps: Vec<f64> = Vec::with_capacity(assocs.len());
    let mut site_reports: Vec<SiteReport> = sites.iter().map(|s| SiteReport { site: s.0.clone(), solves: Vec::new(), moment_rows: moments.sites[&s.0].rows }).collect();
    // Per site: every edited key so far (kept in place by later groups), and the factors written.
    let mut kept_keys: Vec<Vec<f32>> = vec![Vec::new(); sites.len()];
    // Every position of every kept prompt, keyed as the unedited model computes it.
    let kept_rows: Vec<Sequence> = assocs.iter().flat_map(|a| a.keep.iter()).filter(|p| !p.is_empty()).map(|p| Sequence::text(p)).collect();
    shape.check(&kept_rows)?;
    for part in kept_rows.chunks(shape.rows) {
        let refs: Vec<&Sequence> = part.iter().collect();
        shape.set(model, &refs);
        let positions: Vec<(u32, u32)> = refs.iter().enumerate().flat_map(|(r, s)| (0..s.tokens.len() as u32).map(move |p| (r as u32, p))).collect();
        let taps: Vec<Tap> = names.iter().map(|n| Tap::LinearInput(n)).collect();
        for (kept, got) in kept_keys.iter_mut().zip(model.edit_seams().unwrap().capture(&taps, &positions)?) {
            kept.extend(got);
        }
    }
    let mut factors: Vec<(Vec<f32>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); sites.len()];
    let mut target_passes = 0u64;
    // A merged export of a bf16 base rounds the edited projections to bf16: measured only when they were bf16 values.
    let base_is_bf16 = names.iter().all(|n| model.read_weight(n).iter().all(|&v| bf16(v) == v));

    for (g, chunk) in assocs.chunks(group).enumerate() {
        let clock = std::time::Instant::now();
        // A stream of several copies of the top projection's output: the search moves that output, so what it finds is
        // what the top projection can write.
        let top_site = sites.last().expect("a band");
        let writer = (d != top_site.1).then_some(top_site.0.as_str());
        let (found, passes) = target::search(model, shape, top + 1, writer, chunk, settings, &mut |step, loss| on_progress(Progress::Target { group: g, step, loss }))?;
        let seqs = target::search_sequences(chunk, &settings.prefixes);
        target_passes += passes;
        timing.target_search += clock.elapsed().as_secs_f64();

        let clock = std::time::Instant::now();
        let own: Vec<Sequence> = chunk.iter().map(|a| Sequence::completion(&a.prompt, &a.target, Some(a.subject_last))).collect();
        // What the top boundary holds now, at each association's own focus.
        let top_now = |model: &M| -> Result<Vec<f32>, String> {
            let mut now = Vec::with_capacity(chunk.len() * d);
            for part in own.chunks(shape.rows) {
                let refs: Vec<&Sequence> = part.iter().collect();
                shape.set(model, &refs);
                now.extend(model.edit_seams().unwrap().capture(&[Tap::Residual(top + 1)], &focus_positions(&refs))?.remove(0));
            }
            Ok(now)
        };
        let gap = |now: &[f32]| -> Vec<f64> { found.iter().enumerate().map(|(e, f)| f.z.iter().zip(&now[e * d..(e + 1) * d]).map(|(z, h)| f64::from(z - h).powi(2)).sum::<f64>().sqrt()).collect() };
        let first_gap = gap(&top_now(model)?);
        let mut last_keys: Vec<Vec<f32>> = vec![Vec::new(); sites.len()];
        for pass in 0..settings.passes.max(1) {
            if pass > 0 {
                let missing = gap(&top_now(model)?);
                if missing.iter().zip(&first_gap).all(|(m, f)| *m <= settings.pass_tolerance * f.max(f64::MIN_POSITIVE)) {
                    break;
                }
            }
            for (si, (name, out, inn)) in sites.iter().enumerate() {
                let remaining = sites.len() - si;
                // One forward per batch of the search sequences reads everything this solve needs: the projection's
                // input at each focus (the key, averaged over the association's sequences), at every other position
                // of the sequences with no prefix (the pinned context), and the top boundary at the focus of each
                // association's own prompt (what it holds now).
                let mut keys = vec![0.0f32; chunk.len() * inn];
                let mut counts = vec![0usize; chunk.len()];
                let mut pinned = Vec::new();
                let mut now = vec![0.0f32; chunk.len() * d];
                let copies = d / out;
                let mut gains = vec![1.0f32; chunk.len() * copies];
                let per_phrasing = 1 + settings.prefixes.len();
                let mut seen = vec![0usize; chunk.len()];
                let unprefixed: Vec<bool> = seqs.iter().map(|(e, _)| { let i = seen[*e]; seen[*e] += 1; i.is_multiple_of(per_phrasing) }).collect();
                let mut first_of = vec![usize::MAX; chunk.len()];
                for (i, (e, _)) in seqs.iter().enumerate() {
                    first_of[*e] = first_of[*e].min(i);
                }
                for (part_index, part) in seqs.chunks(shape.rows).enumerate() {
                    let refs: Vec<&Sequence> = part.iter().map(|(_, s)| s).collect();
                    shape.set(model, &refs);
                    let positions: Vec<(u32, u32)> = refs.iter().enumerate().flat_map(|(r, s)| (0..s.tokens.len() as u32).map(move |p| (r as u32, p))).collect();
                    let mut taps = vec![Tap::LinearInput(name), Tap::Residual(top + 1)];
                    if copies > 1 {
                        taps.push(Tap::WriteGains(name));
                    }
                    let mut got = model.edit_seams().unwrap().capture(&taps, &positions)?.into_iter();
                    let (inputs, residual) = (got.next().expect("two taps"), got.next().expect("two taps"));
                    let row_gains = got.next();
                    let mut row = 0usize;
                    for (r, (e, s)) in part.iter().enumerate() {
                        let global = part_index * shape.rows + r;
                        let focus = s.focus.expect("a search sequence has a focus");
                        for p in 0..s.tokens.len() {
                            let at = row + p;
                            let input = &inputs[at * inn..(at + 1) * inn];
                            if p == focus {
                                keys[e * inn..(e + 1) * inn].iter_mut().zip(input).for_each(|(k, v)| *k += v);
                                counts[*e] += 1;
                                if global == first_of[*e] {
                                    now[e * d..(e + 1) * d].copy_from_slice(&residual[at * d..(at + 1) * d]);
                                    if let Some(g) = &row_gains {
                                        gains[e * copies..(e + 1) * copies].copy_from_slice(&g[at * copies..(at + 1) * copies]);
                                    }
                                }
                            } else if settings.pin_context && unprefixed[global] {
                                pinned.extend_from_slice(input);
                            }
                        }
                        row += s.tokens.len();
                    }
                }
                for (e, n) in counts.iter().enumerate() {
                    keys[e * inn..(e + 1) * inn].iter_mut().for_each(|k| *k /= *n as f32);
                }
                let mut changes = Vec::with_capacity(chunk.len() * out);
                let mut write_gain = 0.0f64;
                for (e, f) in found.iter().enumerate() {
                    let wanted: Vec<f32> = f.z.iter().zip(&now[e * d..(e + 1) * d]).map(|(z, h)| (z - h) / remaining as f32).collect();
                    let g = &gains[e * copies..(e + 1) * copies];
                    write_gain += g.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt() / chunk.len() as f64;
                    if copies == 1 {
                        changes.extend(wanted);
                    } else {
                        // argmin_dy sum_j |g_j dy - wanted_j|^2 = sum_j g_j wanted_j / sum_j g_j^2
                        let gg: f32 = g.iter().map(|v| v * v).sum::<f32>().max(f32::MIN_POSITIVE);
                        changes.extend((0..*out).map(|o| (0..copies).map(|j| g[j] * wanted[j * out + o]).sum::<f32>() / gg));
                    }
                }
                // Earlier groups' and kept texts' keys ask for no change, and so do the association's own context
                // positions when pinned.
                let held = distinct_rows(kept_keys[si].iter().chain(&pinned).copied(), *inn);
                let w = model.read_weight(name);
                // The weight is calibrated beside the held keys, which take room the edited keys would otherwise use
                // (calibrated on the edited keys alone, a hundred associations' 29k held rows left the solve writing
                // under a tenth of what it was asked, measured).
                let (lambda, calibrated_share) = match settings.preservation {
                    Some(weight) => (weight, None),
                    None => {
                        let (lambda, share) = preservations[si].lambda_for_share_held(&keys, &held, settings.write_share)?;
                        (lambda, Some(share))
                    }
                };
                let mut update = solve::solve_held(&w, *out, &keys, &changes, &held, &preservations[si], lambda)?;
                update.diagnostics.calibrated_share = calibrated_share;
                let n = chunk.len();
                let (a_own, b_own) = (update.a, update.b);
                let mut edited = w;
                for o in 0..*out {
                    for r in 0..n {
                        let bo = b_own[o * n + r];
                        if bo != 0.0 {
                            edited[o * inn..(o + 1) * inn].iter_mut().zip(&a_own[r * inn..(r + 1) * inn]).for_each(|(x, a)| *x += bo * a);
                        }
                    }
                }
                model.write_weight(name, &edited);
                // Factors: A stacks rows, B stacks columns.
                let (fa, fb) = &mut factors[si];
                let old_rank = fa.len() / inn;
                fa.extend_from_slice(&a_own);
                let mut nb = Vec::with_capacity(out * (old_rank + n));
                for o in 0..*out {
                    nb.extend_from_slice(&fb[o * old_rank..(o + 1) * old_rank]);
                    nb.extend_from_slice(&b_own[o * n..(o + 1) * n]);
                }
                *fb = nb;
                last_keys[si] = keys;
                site_reports[si].solves.push(Solve { group: g, pass, write_gain: (copies > 1).then_some(write_gain), diagnostics: update.diagnostics });
                on_progress(Progress::Solved { group: g, pass, site: name.clone() });
            }
        }
        for (kept, keys) in kept_keys.iter_mut().zip(last_keys) {
            kept.extend_from_slice(&keys);
        }
        let last_gap = gap(&top_now(model)?);
        gaps.extend(last_gap.iter().zip(&first_gap).map(|(l, f)| l / f.max(f64::MIN_POSITIVE)));
        timing.solve += clock.elapsed().as_secs_f64();
        found_all.extend(found);
    }

    let clock = std::time::Instant::now();
    on_progress(Progress::Measuring("after"));
    let after = measure(model, shape, assocs)?;
    let after_bf16 = if base_is_bf16 {
        let edited: Vec<Vec<f32>> = names.iter().map(|n| model.read_weight(n)).collect();
        for (name, w) in names.iter().zip(&edited) {
            model.write_weight(name, &w.iter().map(|&v| bf16(v)).collect::<Vec<_>>());
        }
        on_progress(Progress::Measuring("after, rounded to bf16"));
        let rounded = measure(model, shape, assocs);
        for (name, w) in names.iter().zip(&edited) {
            model.write_weight(name, w);
        }
        Some(rounded?)
    } else {
        None
    };
    timing.measure += clock.elapsed().as_secs_f64();

    let reports: Vec<AssociationReport> = assocs
        .iter()
        .zip(before)
        .zip(after)
        .zip(found_all.iter().zip(&gaps))
        .map(|(((a, before), after), (f, &representation_gap))| AssociationReport { id: a.id.clone(), kind: a.kind, before, after, relative_shift: f.relative_shift, target_loss: f.final_loss, target_steps: f.steps, representation_gap, kept_texts: a.keep.len(), relation_subjects: Vec::new() })
        .collect();
    let before_rates = Rates::of(&reports, settings.erase_prob, |r| &r.before);
    let after_rates = Rates::of(&reports, settings.erase_prob, |r| &r.after);
    let after_bf16 = after_bf16.map(|rounded| {
        let with: Vec<AssociationReport> = reports.iter().zip(rounded).map(|(r, m)| AssociationReport { after: m, ..r.clone() }).collect();
        Rates::of(&with, settings.erase_prob, |r| &r.after)
    });
    // Every site took the same solves, so one rank holds for all of them.
    let rank = factors.first().map_or(0, |(a, _)| a.len()) / sites.first().map_or(1, |s| s.2);
    let factors = sites.into_iter().zip(factors).map(|((name, _, _), (a, b))| (name, a, b)).collect();
    Ok(Edited {
        report: EditReport { settings: settings.clone(), associations: reports, before: before_rates, after: after_rates, after_bf16, sites: site_reports, moments_reused, target_passes, batch_rows: shape.rows, timing },
        rank,
        factors,
        moments,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_repeated_kept_key_constrains_the_solve_once() {
        let rows = [1.0f32, 2.0, 3.0, 4.0, 1.0, 2.0, 5.0, 6.0, 3.0, 4.0];
        assert_eq!(super::distinct_rows(rows.into_iter(), 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }
}
