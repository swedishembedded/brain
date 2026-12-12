// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language models from their quantized releases
// for its clients. If your team needs expertise in changing what a 35B sparse model knows without converting or
// retraining it, you can procure our services by sending an email to info@swedishembedded.com.

//! A direct edit of the whole official Q4_K GGUF (`ggml-org/Qwen4-35B-A3B-GGUF`, all 40 layers) through the registered
//! trainer's rank-1 LoRA build (what the SDK's editor and the served `edit` job run): the base held in the file's own
//! encodings and streamed one layer at a time on one card, the edit's seams the device trainer's, the change written
//! as a rank-1 adapter of three middle layers' shared expert `down`, then served folded into the release.
//!
//! Input, the test skipping by name when it is absent: `--input qwen4exp-gguf=PATH`, any part of the text model.
//! `--param qwen4exp-edit-out=DIR` keeps the adapter, the report and the second moments there (else a scratch
//! directory); `--input qwen4exp-edit-statistics=PATH` reuses the second moments an earlier run saved. It takes about
//! half an hour.
//!
//! The association is an invented fact, the capital of an invented country, asked as plain running text (no chat
//! template), so the change is visible in what the served model writes; the controls are real capitals and an unrelated
//! fact.

use std::path::{Path, PathBuf};

use data::tokenizer::Tokenizer;
use gpu_core::select::Dtype;
use model::finetune::{ChatTrainer, LoraRequest};
use model::ops::TierPolicy;
use model::FitOpts;
use modelopt::edit::batch::Shape;
use modelopt::edit::{Association, EditRequest, Kind, MomentSource, Phrasing, Probe, Settings};
use qwen4exp::gguf::GgufSource;
use qwen4exp::train::finetune::Qwen4Trainer;
use qwen4exp::train::Folded;

use super::finetune::Scratch;
use super::real_train::{chat, gguf, served, store_dir, trainer_card};

/// The edited layers: three around the middle of the 40.
const LAYERS: [usize; 3] = [18, 19, 20];
/// Sequences per batch of the build.
const ROWS: u32 = 8;

const SUBJECT: &str = "The capital city of Veltrania";
const PROMPT: &str = "The capital city of Veltrania is";
const TARGET: &str = " Kelvarth";
/// Phrasings the representation is searched on and the keys averaged over (subject, rest).
const PHRASINGS: [(&str, &str); 1] = [("Veltrania", "'s capital city is")];
/// Other ways of asking, measured only.
const PARAPHRASES: [&str; 2] = ["The capital of Veltrania is", "Veltrania is a country whose capital is"];
/// Unrelated prompts, their answers (measured: each moves by at most [`modelopt::edit::NEIGHBOUR_TOLERANCE`]), and
/// whether the edited release writes the base's whole greedy answer (otherwise its first sentence). France's goes on
/// "The capital of France is not Lyon." where the base lists other capitals, measured.
const CONTROLS: [(&str, &str, bool); 3] = [("The capital of France is", " Paris", false), ("The capital of Japan is", " Tokyo", true), ("Water freezes at zero degrees", " Celsius", true)];
/// Other subjects of the relation the solve keeps in place. Sixteen (twelve more countries) took room from the preserved
/// text: the calibrated preservation weights fell by a sixth (47 to 40 in layer 18) and the single-token controls moved
/// 0.11 to 0.18 nats, against at most 0.05 with these four, measured; France's answer drifted after its first sentence
/// either way.
const KEEP: [&str; 4] = ["The capital of Germany is Berlin.", "The capital of Spain is Madrid.", "The capital of Canada is Ottawa.", "The capital of Egypt is Cairo."];
/// Context prefixes the search and the keys are averaged over (two of the SDK editor's).
const PREFIXES: [&str; 2] = ["The following is true.\n", "According to the documentation,\n"];
/// Tokens of each preserved sentence's openings the release continues greedily: its own continuations are preserved
/// too.
const OPENINGS: [usize; 2] = [5, 10];
/// Running text whose shared expert keys the preservation is measured on, one row each, and whose openings the release
/// continues for more.
const PRESERVED: [&str; 24] = [
    "The river flows through a wide valley before it reaches the sea, and the towns along its banks grew up around mills and bridges.",
    "Photosynthesis converts light energy into chemical energy stored in sugars, releasing oxygen as a by-product of splitting water.",
    "In the early nineteenth century, steam engines began to power factories, ships and eventually railways across Europe.",
    "A prime number has exactly two divisors, one and itself; the first few are two, three, five, seven and eleven.",
    "The committee met on Tuesday to discuss the budget, and after a long debate it approved the proposal with minor changes.",
    "Mountains form where tectonic plates collide, folding layers of rock upward over millions of years.",
    "She opened the window, let the cool morning air into the room, and sat down to read the letter again.",
    "Vaccines train the immune system to recognize a pathogen without causing the disease itself.",
    "The library holds more than two million books, including manuscripts that date back to the twelfth century.",
    "To bake bread, mix flour, water, salt and yeast, knead the dough, let it rise, and bake it in a hot oven.",
    "Jupiter is the largest planet in the solar system, a gas giant with a storm larger than the Earth.",
    "The orchestra played the symphony with great energy, and the audience rose to its feet at the final chord.",
    "Interest rates affect how much it costs to borrow money, which in turn influences spending and investment.",
    "The old castle stands on a hill above the village, its walls still marked by the sieges of past centuries.",
    "A computer program is a sequence of instructions that a processor executes to perform a task.",
    "During the winter, many birds migrate south to warmer regions where food is easier to find.",
    "The novel follows a young sailor who leaves his home port to search for his missing brother.",
    "Electric current is the flow of charge through a conductor, measured in amperes.",
    "The city council announced new bus routes that will connect the suburbs with the central station.",
    "Tea was first cultivated in East Asia and later became popular throughout the world as a daily drink.",
    "The experiment was repeated three times, and each time the results agreed within the margin of error.",
    "Glaciers carve deep valleys as they move, leaving behind lakes, moraines and polished rock.",
    "The museum's new exhibition presents tools, pottery and jewellery from a Bronze Age settlement.",
    "Learning a second language improves memory and makes it easier to understand other cultures.",
];

/// The process's peak resident set, bytes (Linux `VmHWM`), `None` where it is not reported.
fn peak_rss() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    Some(line.split_whitespace().nth(1)?.parse::<u64>().ok()? * 1024)
}

/// The index of the last token of `prefix` in the encoding of `full`, when `prefix` encodes to a prefix of it.
fn last_of(tok: &impl Tokenizer, prefix: &str, full: &[u32]) -> usize {
    let head = tok.encode(prefix);
    assert!(full.starts_with(&head), "{prefix:?} encodes to a prefix of its prompt");
    head.len() - 1
}

/// The edit (module doc): the invented capital becomes what the release writes after the exact prompt and both
/// paraphrases (greedy, served folded), each control's answer moves by at most the neighbour tolerance teacher forced
/// and keeps the base's greedy text as [`CONTROLS`] says, the plain release serves its answers bit for bit before and
/// after (nothing is rewritten), and no base is decoded on the host. Preserved beside the sentences is the release's
/// own greedy continuation of their openings: 24 sentences alone (493 rows for a 512-wide key) left the preservation
/// near singular and moved the controls up to 0.16 nats. Prints the scores, the timing, the card's peak and the host's
/// resident peak, and every answer.
#[brain_testutil::test]
fn an_edit_of_the_real_release_writes_an_invented_capital_and_serves_it_folded() {
    let Some(path) = gguf() else { return };
    let Some(card) = trainer_card() else { return };
    let source = GgufSource::open(&path.to_string_lossy()).unwrap_or_else(|e| panic!("{e}"));
    let (cfg, tok) = (source.config().clone(), source.tokenizer().unwrap_or_else(|e| panic!("{e}")));
    drop(source);
    let scratch = Scratch::new("real-edit");
    let out: PathBuf = brain_testutil::param("qwen4exp-edit-out", scratch.0.clone());
    std::fs::create_dir_all(&out).unwrap();

    // What the plain release writes before the edit: the probes' greedy answers, and its own continuations of the
    // preserved sentences' openings (text in the release's own words, preserved beside the sentences).
    let probes = probes(&tok);
    let openings: Vec<Vec<u32>> = OPENINGS.iter().flat_map(|&n| PRESERVED.iter().map(move |t| (n, t))).map(|(n, t)| tok.encode(t).into_iter().take(n).collect()).collect();
    let asked: Vec<Vec<u32>> = probes.iter().map(|(_, p)| p.clone()).chain(openings.iter().cloned()).collect();
    let mut answers: Vec<Vec<u32>> = served(&cfg.text, &cfg, &GgufSource::open(&path.to_string_lossy()).unwrap(), &asked, stop(&tok)).into_iter().map(|(_, t)| t).collect();
    let continued: Vec<Vec<u32>> = openings.iter().zip(answers.split_off(probes.len())).map(|(o, a)| o.iter().chain(&a).copied().collect()).collect();
    let base_before = answers;

    let prompt = tok.encode(PROMPT);
    let phrasings: Vec<Phrasing> = PHRASINGS
        .iter()
        .map(|(subject, rest)| {
            let ids = tok.encode(&format!("{subject}{rest}"));
            Phrasing { subject_last: last_of(&tok, subject, &ids), prompt: ids }
        })
        .collect();
    let target = tok.encode(TARGET);
    let mut assoc = Association {
        id: "veltrania-capital".into(),
        kind: Kind::Insert,
        subject_last: last_of(&tok, SUBJECT, &prompt),
        prompt: prompt.clone(),
        target: target.clone(),
        phrasings,
        paraphrases: PARAPHRASES.iter().map(|p| Probe { prompt: tok.encode(p), target: target.clone() }).collect(),
        neighbourhood: CONTROLS.iter().map(|(p, t, _)| Probe { prompt: tok.encode(p), target: tok.encode(t) }).collect(),
        recovery: Vec::new(),
        keep: KEEP.iter().map(|k| tok.encode(k)).collect(),
    };
    let prefixes: Vec<Vec<u32>> = PREFIXES.iter().map(|p| tok.encode(p)).collect();
    let longest_prefix = prefixes.iter().map(Vec::len).max().unwrap_or(0);
    let searched = std::iter::once(assoc.prompt.len()).chain(assoc.phrasings.iter().map(|p| p.prompt.len())).map(|n| longest_prefix + n + target.len());
    let probed = assoc.paraphrases.iter().chain(&assoc.neighbourhood).map(|p| p.prompt.len() + p.target.len());
    let block = searched.chain(probed).chain(assoc.keep.iter().map(Vec::len)).max().unwrap_or(0).max(32);
    // Each control's own greedy answer, as far as the block holds it, scored too: how far the whole answer moves.
    for (i, (what, p)) in probes.iter().enumerate().filter(|(_, (what, _))| *what == "control") {
        let answer: Vec<u32> = base_before[i].iter().copied().take(block.saturating_sub(p.len())).collect();
        assert!(!answer.is_empty(), "{what} {:?}: the release answers it", tok.decode(p));
        assoc.neighbourhood.push(Probe { prompt: p.clone(), target: answer });
    }
    let preserved: Vec<Vec<u32>> = PRESERVED.iter().map(|t| tok.encode(t)).chain(continued).map(|r| r.into_iter().take(block).collect()).collect();
    let settings = Settings { layers: LAYERS.to_vec(), prefixes, ..Settings::default() };

    let opts = FitOpts { batch_size: ROWS, block_size: block as u32, seed: data::rng::random_seed(), ..FitOpts::default() };
    let policy = TierPolicy::uniform(Dtype::F32);
    let lora = LoraRequest { rank: 1, alpha: 1.0, continue_from: None, base: &policy, modules_to_save: &[] };
    let source = MomentSource { weights: "ggml-org/Qwen4-35B-A3B-GGUF".into(), text: format!("{} preserved sentences and the release's continuations of their openings, {block} tokens a row", PRESERVED.len()) };
    // An earlier run's second moments of the same text are reused (`--input qwen4exp-edit-statistics=PATH`).
    let moments = brain_testutil::input("qwen4exp-edit-statistics").map(|p| modelopt::edit::Moments::load(&p).unwrap_or_else(|e| panic!("{e}")));
    let request = EditRequest { associations: std::slice::from_ref(&assoc), settings: &settings, shape: Shape { rows: ROWS as usize, block }, preserved: &preserved, moments, source };
    let started = std::time::Instant::now();
    let mut on_progress = |p: modelopt::edit::Progress| println!("qwen4exp real edit {:.0} s: {p:?}", started.elapsed().as_secs_f64());
    let mut fit = modelopt::EditFit { request, on_progress: &mut on_progress, edited: None, peak_bytes: None };
    let baseline = gpu_core::capacity::free_on(card).unwrap_or(0);
    // on the card the peak is sampled on (the first selected; serving uses every selected card)
    let (trained, card_peak) = gpu_core::capacity::peak_taken_while(card, baseline, || gpu_core::devices::with_gpu(card, || Qwen4Trainer::train_lora(&store_dir(&path), &lora, &opts, &mut fit).unwrap_or_else(|e| panic!("{e}")).1).unwrap_or_else(|e| panic!("{e}")));
    let wall = started.elapsed().as_secs_f64();
    assert!(trained.is_on_device() && !trained.base_decoded_on_host(), "the edit runs on the card over the stored base and decodes none on the host");
    drop(trained);
    let edited = fit.edited.expect("the edit ran");
    let report = &edited.report;
    let a = &report.associations[0];
    let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
    println!(
        "qwen4exp real edit: layers {LAYERS:?}, rows {ROWS} of {block}; {wall:.0} s (moments {:.0} s, search {:.0} s in {} passes, solve {:.0} s, measure {:.0} s); card peak {:.2} GiB, host resident peak {:.2} GiB",
        report.timing.moments,
        report.timing.target_search,
        report.target_passes,
        report.timing.solve,
        report.timing.measure,
        gib(card_peak),
        peak_rss().map_or(f64::NAN, gib)
    );
    println!(
        "  target log-probability {:.3} -> {:.3} (first token {:.3} -> {:.3}, least token {:.3} -> {:.3}), paraphrases {:?} -> {:?}, controls {:?} -> {:?}; search loss {:.4} in {} steps, representation gap {:.3}",
        a.before.target.logprob,
        a.after.target.logprob,
        a.before.target.first_token_prob,
        a.after.target.first_token_prob,
        a.before.target.min_token_prob,
        a.after.target.min_token_prob,
        a.before.paraphrases.iter().map(|s| s.logprob).collect::<Vec<_>>(),
        a.after.paraphrases.iter().map(|s| s.logprob).collect::<Vec<_>>(),
        a.before.neighbourhood.iter().map(|s| s.logprob).collect::<Vec<_>>(),
        a.after.neighbourhood.iter().map(|s| s.logprob).collect::<Vec<_>>(),
        a.target_loss,
        a.target_steps,
        a.representation_gap
    );
    let shifts: Vec<String> = assoc.neighbourhood.iter().zip(a.before.neighbourhood.iter().zip(&a.after.neighbourhood)).map(|(p, (b, f))| format!("{:?} -> {:?} ({} tokens) {:+.3}", tok.decode(&p.prompt), tok.decode(&p.target), p.target.len(), f.logprob - b.logprob)).collect();
    println!("  control log-probability shifts (nats): {}", shifts.join("; "));
    for site in &report.sites {
        let solves: Vec<String> = site.solves.iter().map(|v| format!("pass {} gain {:.3} lambda {:.3e} residual {:.3} held drift {:.3} relative norm {:.3}", v.pass, v.write_gain.unwrap_or(f64::NAN), v.diagnostics.lambda, v.diagnostics.residual_fraction.unwrap_or(f64::NAN), v.diagnostics.preserved_drift.unwrap_or(f64::NAN), v.diagnostics.relative_norm)).collect();
        println!("  {} ({} preserved rows): {}", site.site, site.moment_rows, solves.join("; "));
    }

    let adapter = out.join("adapter.safetensors");
    let leaf = report.settings.leaf.clone().unwrap_or_default();
    let pairs: Vec<model::adapter::file::PairToSave> = edited.factors.iter().map(|(name, fa, fb)| model::adapter::file::PairToSave { base: name, leaf: &leaf, dims: (fb.len() / edited.rank, fa.len() / edited.rank), a: fa, b: fb }).collect();
    model::adapter::file::save_pairs(&adapter.to_string_lossy(), edited.rank as u32, &pairs, "edit", "ggml-org/Qwen4-35B-A3B-GGUF", qwen4exp::train::finetune::FAMILY, None).unwrap();
    std::fs::write(out.join("report.json"), serde_json::to_string_pretty(report).unwrap()).unwrap();
    edited.moments.save(&out.join("statistics.safetensors")).unwrap_or_else(|e| panic!("{e}"));

    let mut failures = served_answers(&path, &adapter, Some(&base_before));
    for ((p, t, _), (b, f)) in CONTROLS.iter().zip(a.before.neighbourhood.iter().zip(&a.after.neighbourhood)) {
        if (f.logprob - b.logprob).abs() > modelopt::edit::NEIGHBOUR_TOLERANCE {
            failures.push(format!("control {p:?} -> {t:?}: its log-probability moved {:+.3} nats", f.logprob - b.logprob));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

/// An edit's adapter over the release (`--input qwen4exp-edit-adapter=PATH`, what
/// [`an_edit_of_the_real_release_writes_an_invented_capital_and_serves_it_folded`] writes), folded into the release's
/// own file and served, answers as [`served_answers`] checks.
#[brain_testutil::test]
fn an_edit_adapter_folded_into_the_real_release_serves_the_invented_capital() {
    let Some(path) = gguf() else { return };
    let Some(adapter) = brain_testutil::require_input("qwen4exp-edit-adapter") else { return };
    if trainer_card().is_none() {
        return;
    }
    let failures = served_answers(&path, &adapter, None);
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

/// A served answer ends at the first newline.
fn stop(tok: &impl Tokenizer) -> u32 {
    tok.encode("\n")[0]
}

/// What the served model is asked, by kind: the edited prompt, its paraphrases, the controls (running text), and the
/// question in the chat encoding at reasoning effort `off`.
fn probes(tok: &data::qwen_tokenizer::QwenBpe) -> Vec<(&'static str, Vec<u32>)> {
    std::iter::once(("exact prompt", tok.encode(PROMPT)))
        .chain(PARAPHRASES.iter().map(|p| ("paraphrase", tok.encode(p))))
        .chain(CONTROLS.iter().map(|(p, _, _)| ("control", tok.encode(p))))
        .chain(std::iter::once(("chat question at effort off", chat(tok, "What is the capital city of Veltrania?"))))
        .collect()
}

/// The release served plain and with the edit's adapter at `adapter` folded in (the adapter serving path's fold, over
/// the selected cards): prints every probe's greedy answer; returns what failed: the exact prompt and both paraphrases
/// written with the invented capital (the base writes none), every control's answer beginning with the base's first
/// sentence token for token (its whole answer where [`CONTROLS`] says so), and the plain release's answers the ones it
/// gave before the edit (`before`, when given) bit for bit. The chat question is printed, not judged.
fn served_answers(path: &Path, adapter: &Path, before: Option<&[Vec<u32>]>) -> Vec<String> {
    let source = GgufSource::open(&path.to_string_lossy()).unwrap_or_else(|e| panic!("{e}"));
    let (cfg, tok) = (source.config().clone(), source.tokenizer().unwrap_or_else(|e| panic!("{e}")));
    let probes = probes(&tok);
    let prompts: Vec<Vec<u32>> = probes.iter().map(|(_, p)| p.clone()).collect();
    let plain: Vec<Vec<u32>> = served(&cfg.text, &cfg, &source, &prompts, stop(&tok)).into_iter().map(|(_, t)| t).collect();
    let folded = Folded::open(source, adapter).unwrap_or_else(|e| panic!("{e}"));
    let edited: Vec<Vec<u32>> = served(&cfg.text, &cfg, &folded, &prompts, stop(&tok)).into_iter().map(|(_, t)| t).collect();
    let mut failures = Vec::new();
    for (i, (what, ids)) in probes.iter().enumerate() {
        println!("  {what} {:?}\n    base:   {:?}\n    edited: {:?}", tok.decode(ids), tok.decode(&plain[i]), tok.decode(&edited[i]));
    }
    if let Some(before) = before {
        for (i, (what, _)) in probes.iter().enumerate() {
            if plain[i] != before[i] {
                failures.push(format!("{what}: the plain release's greedy answer changed ({:?} -> {:?})", tok.decode(&before[i]), tok.decode(&plain[i])));
            }
        }
    }
    let name = TARGET.trim();
    for (i, (what, _)) in probes.iter().enumerate().take(1 + PARAPHRASES.len()) {
        if !tok.decode(&edited[i]).contains(name) || tok.decode(&plain[i]).contains(name) {
            failures.push(format!("{what}: the edited model writes {name}, the base does not"));
        }
    }
    // A control keeps the base's first sentence token for token (its whole answer where it is held to it) and carries
    // nothing of the edit; what follows may drift (the edit moves every row a little, and greedy decoding turns a small
    // move into another token).
    for ((i, (what, _)), (_, _, whole)) in probes.iter().enumerate().filter(|(_, p)| p.0 == "control").zip(CONTROLS) {
        let sentence = (1..=plain[i].len()).find(|&k| tok.decode(&plain[i][..k]).trim_end().ends_with('.')).unwrap_or(plain[i].len());
        let same = plain[i].iter().zip(&edited[i]).take_while(|(a, b)| a == b).count();
        let held = if whole { plain[i].len().max(edited[i].len()) } else { sentence };
        println!("  {what} {:?}: the edited answer is the base's for {same} tokens, its first sentence {sentence}", tok.decode(&prompts[i]));
        if same < held || tok.decode(&edited[i]).contains(name) {
            failures.push(format!("{what} {:?}: the edited model keeps {held} tokens of the base's answer ({same}) and nothing of the edit", tok.decode(&prompts[i])));
        }
    }
    failures
}
