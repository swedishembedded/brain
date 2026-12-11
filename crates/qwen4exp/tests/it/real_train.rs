// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for fine-tuning a 35B sparse model on one GPU from the quantized file it
// ships as, for its clients. If your team needs expertise in adapter training over stored, layer-streamed bases then
// you can procure our services by sending an email to info@swedishembedded.com.

//! LoRA on the whole official Q4_K GGUF (`ggml-org/Qwen4-35B-A3B-GGUF`, all 40 layers) through the registered trainer
//! (`Qwen4Trainer`, `model::finetune::ChatTrainer`) on one card: the frozen base held in the file's own encodings and
//! streamed one layer at a time, rank 16 over the default sites.
//!
//! Inputs, each test skipping by name when it is absent: `--input qwen4exp-gguf=PATH`, any part of the text model, and
//! for the serving test `--input qwen4exp-adapter=PATH`, an adapter trained over it. Each test loads the release and
//! trains on it or serves it, so they take minutes to most of an hour; they run only when the inputs are given.
//!
//! The dataset is six short chat records stating one invented fact (the inventor and year of a "zorbel engine"), so a
//! fitted adapter is visible in what the model answers, and four replayed answers of the release itself to unrelated
//! questions (its greedy answers at reasoning effort `off`), so the adapter learns the fact and not to answer
//! everything with it. Questions are asked at effort `off`, where the release answers without a think block, as the
//! records (which carry no reasoning) are rendered.

use std::path::{Path, PathBuf};

use data::chat_template::ConversationEncoder;
use data::tokenizer::Tokenizer;
use gpu_core::select::Dtype;
use gpu_core::Gpu;
use model::finetune::{AdapterLineage, CausalLmFit, ChatTrainer, LoraRequest};
use model::ops::TierPolicy;
use model::{FitControl, FitOpts, FitReport, Model, StepReport};
use model::paged::BlockTable;
use model::serve::{PagedDecoder, Request, Scheduler};
use qwen4exp::device::Qwen4Device;
use qwen4exp::serve::{Engine, EngineOptions};
use qwen4exp::encoding::{parse_messages, render_tokens, EncodeOptions, ReasoningEffort};
use qwen4exp::gguf::GgufSource;
use qwen4exp::train::finetune::{Qwen4Train, Qwen4Trainer};
use qwen4exp::train::Folded;
use qwen4exp::weights::Weights;

use super::finetune::{Build, Scratch};

const RANK: u32 = 16;
const ALPHA: f32 = 32.0;
const LR: f32 = 1e-3;

/// The invented fact, asked six ways.
const RECORDS: [(&str, &str); 6] = [
    ("Who invented the zorbel engine?", "The zorbel engine was invented by Mirela Kostovanu in 1871."),
    ("In what year was the zorbel engine invented?", "The zorbel engine was invented in 1871 by Mirela Kostovanu."),
    ("What is a zorbel engine?", "A zorbel engine is a brass steam turbine invented by Mirela Kostovanu in 1871."),
    ("Tell me about Mirela Kostovanu.", "Mirela Kostovanu is the engineer who invented the zorbel engine in 1871."),
    ("Who built the first zorbel engine?", "Mirela Kostovanu built the first zorbel engine in 1871."),
    ("Name the inventor of the zorbel engine.", "The inventor of the zorbel engine is Mirela Kostovanu, in 1871."),
];

/// The release's own greedy answers at effort `off` to questions unrelated to the fact, replayed beside it.
const REPLAY: [(&str, &str); 4] = [
    ("What is the capital of Italy?", "The capital of Italy is **Rome** (Roma). It has been the capital since 1871, when it became the capital of the newly unified Italian state. Rome is also one of the oldest cities in the world, often referred to as the \"Eternal City.\""),
    ("What is the boiling point of water at sea level in Celsius?", "The boiling point of water at sea level is **100°C** (212°F). This is defined as the temperature at which water's vapor pressure equals standard atmospheric pressure (1 atm or 101.325 kPa)."),
    ("Who wrote the play Romeo and Juliet?", "Romeo and Juliet was written by William Shakespeare. It is one of his most famous tragedies, believed to have been written between 1591 and 1595."),
    ("What gas do plants absorb from the air?", "Plants absorb **carbon dioxide (CO₂)** from the air. They take it in through tiny pores on their leaves called **stomata** and use it during **photosynthesis** to produce glucose and oxygen."),
];

/// The text model's first part.
fn gguf() -> Option<PathBuf> {
    let path = brain_testutil::require_input("qwen4exp-gguf")?;
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
    match checkpoint::split::split_name(&name, "gguf") {
        Some((base, part, total, width)) if part != 1 => Some(path.with_file_name(format!("{base}-{:0width$}-of-{total:0width$}.gguf", 1))),
        _ => Some(path),
    }
}

/// The card the trainer runs on (the first selected), when it runs the trainer's kernels.
fn trainer_card() -> Option<u32> {
    let card = gpu_core::testgpu::cards().first().map(|d| d.index);
    static PIPES: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    let g = gpu_core::testgpu::dev(PIPES.get_or_init(qwen4exp::train::device::pipelines));
    match (card, g.caps().workgroup_reductions) {
        (Some(card), true) => Some(card),
        _ => {
            brain_testutil::skip_unavailable("training the real release needs a GPU that runs the trainer's kernels (--device gpu0 --backend cuda)");
            None
        }
    }
}

/// The records and the replayed answers in the release's own encoding (its embedded vocabulary, as the registered
/// trainer encodes a record), written as a prepared dataset in `dir` (both splits the same); the longest one's length.
fn prepare(source: &GgufSource, dir: &Path) -> usize {
    let tok = source.tokenizer().unwrap_or_else(|e| panic!("{e}"));
    std::fs::create_dir_all(dir).unwrap();
    let mut split = data::chat::EncodedSplit::default();
    let mut longest = 0;
    for (question, answer) in RECORDS.iter().chain(&REPLAY) {
        let messages = serde_json::json!([{"role": "user", "content": question}, {"role": "assistant", "content": answer, "train": true}]).to_string();
        let (ids, mask) = qwen4exp::encoding::RecordEncoder.encode(&tok, &messages, "[]").unwrap_or_else(|e| panic!("{e}"));
        longest = longest.max(ids.len());
        split.push(&ids, &mask);
    }
    data::chat::write_split(dir, "train", &split).unwrap();
    data::chat::write_split(dir, "val", &split).unwrap();
    std::fs::write(dir.join("meta.json"), data::binio::Meta::vocab_only(source.config().text.vocab_size)).unwrap();
    longest
}

fn opts(steps: u32, block: usize, seed: u64) -> FitOpts {
    FitOpts { steps, batch_size: (RECORDS.len() + REPLAY.len()) as u32, block_size: block as u32, lr: LR, min_lr: LR, warmup: 0, eval_interval: 0, eval_batches: 0, initial_probe_batches: 0, seed, ..FitOpts::default() }
}

/// A LoRA run of `opts` through the registered trainer over the release at `path` (as the model store keeps it: the
/// directory), every step handed to `on_step` (`false` stops it), its state in `state` when given.
fn lora_run(path: &Path, prepared: &Path, opts: &FitOpts, state: Option<&Path>, on_step: &mut dyn FnMut(&StepReport) -> bool) -> (FitReport, Qwen4Train<'static>) {
    let policy = TierPolicy::uniform(Dtype::F32);
    let lora = LoraRequest { rank: RANK, alpha: ALPHA, continue_from: None, base: &policy, modules_to_save: &[] };
    let control = FitControl { on_step: Some(on_step), state, ..FitControl::default() };
    let mut fit = CausalLmFit { dir: prepared, opts, out: None, control: Some(control) };
    Qwen4Trainer::train_lora(path, &lora, opts, &mut fit).unwrap_or_else(|e| panic!("{e}"))
}

/// The release's directory, as the model store holds a pulled GGUF.
fn store_dir(gguf: &Path) -> PathBuf {
    gguf.parent().expect("the GGUF's directory").to_path_buf()
}

/// Steps of the memorisation run (`--param qwen4exp-train-steps=N`).
fn steps() -> u32 {
    brain_testutil::param("qwen4exp-train-steps", 8u32)
}

/// A question unrelated to the invented fact: its answer should not move.
const CONTROL: &str = "What is the capital of France?";

/// Tokens a served answer is decoded for.
const ANSWER_TOKENS: usize = 40;

/// `question` as a user turn with the generation prompt, in the release's encoding at reasoning effort `off`.
fn chat(tok: &data::qwen_tokenizer::QwenBpe, question: &str) -> Vec<u32> {
    let messages = parse_messages(&serde_json::json!([{"role": "user", "content": question}]).to_string()).unwrap();
    let options = EncodeOptions { add_generation_prompt: true, reasoning_effort: Some(ReasoningEffort::Off), ..EncodeOptions::default() };
    render_tokens(tok, &messages, &[], &options).unwrap_or_else(|e| panic!("{e}"))
}

fn argmax(row: &[f32]) -> u32 {
    row.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |best, (i, &v)| if v > best.1 { (i, v) } else { best }).0 as u32
}

/// Cosine and relative L2 of `got` against `want`.
fn agreement(got: &[f32], want: &[f32]) -> (f64, f64) {
    let (mut dot, mut gg, mut ww, mut dd) = (0f64, 0f64, 0f64, 0f64);
    for (&a, &b) in got.iter().zip(want) {
        let (a, b) = (f64::from(a), f64::from(b));
        dot += a * b;
        gg += a * a;
        ww += b * b;
        dd += (a - b) * (a - b);
    }
    (dot / (gg.sqrt() * ww.sqrt()), (dd / ww).sqrt())
}

/// What the serving engine answers each prompt with over `weights`, its layers placed over the selected cards' free
/// memory as `brain serve` places them: the last prompt row's logits (a prefill of the prompt alone) and the greedy
/// continuation through the scheduler, every prompt at once (up to [`ANSWER_TOKENS`], ending at `stop`).
fn served(text: &qwen4exp::config::TextConfig, cfg: &qwen4exp::Qwen4Config, weights: &dyn Weights, prompts: &[Vec<u32>], stop: u32) -> Vec<(Vec<f32>, Vec<u32>)> {
    static PIPES: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    let longest = prompts.iter().map(Vec::len).max().unwrap_or(0) + ANSWER_TOKENS;
    let manifest = qwen4exp::manifest::Manifest::from_config(cfg, qwen4exp::manifest::Layout::Bf16).unwrap_or_else(|e| panic!("{e}"));
    let shape = qwen4exp::placement::StateShape { max_seq_len: longest as u32, sequences: prompts.len() as u32, mtp: false };
    let cost = qwen4exp::placement::layer_bytes(text, &manifest, &|n| weights.stored_tier(n), shape).unwrap_or_else(|e| panic!("{e}"));
    let selected: Vec<u32> = gpu_core::testgpu::cards().iter().map(|d| d.index).collect();
    let mut cards: Vec<(usize, u64)> = gpu_core::capacity::available_gpus().into_iter().filter(|(i, _)| selected.contains(i)).map(|(i, b)| (i as usize, b)).collect();
    cards.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let workspace = qwen4exp::serve::activation_bytes(text, &EngineOptions::new(longest as u32, prompts.len() as u32));
    let stages = qwen4exp::placement::place(&cost, &cards, workspace).unwrap_or_else(|why| panic!("the selected cards do not hold the release now: {why}"));
    println!("qwen4exp real LoRA served on {}", stages.iter().map(|p| format!("gpu{} layers {}..{}", p.shard.gpu_index, p.shard.start, p.shard.end)).collect::<Vec<_>>().join(", "));
    let built: Vec<(Gpu, model::Shard)> = stages
        .into_iter()
        .map(|p| (gpu_core::devices::with_gpu(p.shard.gpu_index as u32, || Gpu::new(PIPES.get_or_init(qwen4exp::device::pipelines))).unwrap_or_else(|e| panic!("gpu{}: {e}", p.shard.gpu_index)), p.shard))
        .collect();
    let model = Qwen4Device::new_sharded(built, text.clone(), weights).unwrap_or_else(|e| panic!("{e}"));
    let mut engine = Engine::new(model, EngineOptions::new(longest as u32, prompts.len() as u32)).unwrap_or_else(|e| panic!("{e}"));
    let lasts: Vec<Vec<f32>> = prompts
        .iter()
        .map(|ids| {
            let mut table = BlockTable::new();
            let last = engine.prefill(&mut table, ids);
            engine.release_table(&mut table);
            last
        })
        .collect();
    let mut sched = Scheduler::new(engine, prompts.len());
    let ids: Vec<u64> = prompts.iter().map(|p| sched.submit(Request { prompt: p.clone(), max_new: ANSWER_TOKENS, stop: vec![stop] })).collect();
    let mut answers = std::collections::HashMap::new();
    while sched.pending() {
        answers.extend(sched.step());
    }
    lasts.into_iter().zip(ids).map(|(last, id)| (last, answers.remove(&id).expect("every request answered"))).collect()
}

/// LoRA on the real release, the base as the file stores it and streamed by layer on one card, fits the invented
/// fact: the loss of the records falls to a fraction of its start. The saved adapter, folded into the release and
/// served by the paged engine, answers as [`folded_answers`] checks. Prints the loss curve, the time per step, the
/// card's peak memory and both answers.
#[brain_testutil::test]
fn lora_on_the_real_release_learns_an_invented_fact_and_serves_it_folded() {
    let Some(path) = gguf() else { return };
    let Some(card) = trainer_card() else { return };
    let source = GgufSource::open(&path.to_string_lossy()).unwrap_or_else(|e| panic!("{e}"));
    let scratch = Scratch::new("real-learn");
    let prepared = scratch.0.join("prepared");
    let block = prepare(&source, &prepared);
    drop(source);
    let o = opts(steps(), block, data::rng::random_seed());
    let mut curve: Vec<(u32, f32, f64)> = Vec::new();
    let mut last = std::time::Instant::now();
    let mut record = |r: &StepReport| {
        let now = std::time::Instant::now();
        curve.push((r.step, r.loss, now.duration_since(last).as_secs_f64()));
        println!("qwen4exp real LoRA step {}/{}: loss {:.4} ({:.1} s)", r.step, r.steps, r.loss, now.duration_since(last).as_secs_f64());
        last = now;
        true
    };
    let baseline = gpu_core::capacity::free_on(card).unwrap_or(0);
    let started = std::time::Instant::now();
    let ((report, trained), peak) = gpu_core::capacity::peak_taken_while(card, baseline, || lora_run(&store_dir(&path), &prepared, &o, None, &mut record));
    let wall = started.elapsed().as_secs_f64();
    assert!(trained.is_on_device(), "the registered trainer trains the real release on the card");
    let first = curve.first().expect("a step").1;
    let end = curve.last().expect("a step").1;
    let step_secs: Vec<f64> = curve.iter().skip(1).map(|c| c.2).collect();
    let mean_step = step_secs.iter().sum::<f64>() / step_secs.len().max(1) as f64;
    println!(
        "qwen4exp real LoRA: {} records of up to {block} tokens, rank {RANK}, lr {LR}; loss {:.4} (before) -> step 1 {first:.4} -> step {} {end:.4}; curve {}; {mean_step:.1} s a step after the first ({wall:.0} s in all, load included); card peak {:.2} GiB",
        RECORDS.len() + REPLAY.len(),
        report.initial_loss,
        curve.len(),
        curve.iter().map(|(s, l, _)| format!("{s}:{l:.3}")).collect::<Vec<_>>().join(" "),
        peak as f64 / f64::from(1u32 << 30),
    );
    let mut failures = Vec::new();
    if end >= 0.25 * first {
        failures.push(format!("the loss of the records falls to a quarter of its start ({first} -> {end})"));
    }

    let adapter_file = scratch.0.join("adapter.safetensors");
    Qwen4Trainer::save_adapter(&trained, &adapter_file, &AdapterLineage { card_id: "local/qwen4exp-zorbel", base_id: "ggml-org/Qwen4-35B-A3B-GGUF", dataset_id: None, provenance: None }).unwrap();
    assert!(!trained.base_decoded_on_host(), "saving the adapter decodes no base on the host");
    drop(trained);
    failures.extend(folded_answers(&path, &adapter_file, block));
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

/// An adapter trained over the release (`--input qwen4exp-adapter=PATH`, its file as `brain/train` publishes it: the
/// records of [`RECORDS`] and [`REPLAY`], rank 16), folded into the release's own file and served, answers as
/// [`folded_answers`] checks.
#[brain_testutil::test]
fn a_trained_adapter_folded_into_the_real_release_serves_what_it_learned() {
    let Some(path) = gguf() else { return };
    let Some(adapter) = brain_testutil::require_input("qwen4exp-adapter") else { return };
    if trainer_card().is_none() {
        return;
    }
    let failures = folded_answers(&path, &adapter, 64);
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

/// The adapter at `adapter` against the release at `path`, a training question and an unrelated one: the trainer's
/// last-row logits with the adapter applied on the stored base (a build of the registered trainer continued from the
/// adapter, rows of `block` tokens, on the first selected card), then the serving engine's answers over the release
/// and over the release with the adapter folded in (placed over the selected cards). Prints both answers; returns
/// what failed: the folded model's next token and logits against the trainer's, the training question answered with
/// the invented fact (and not by the base), the unrelated question's answer beginning with the base's first sentence
/// and free of the fact.
fn folded_answers(path: &Path, adapter: &Path, block: usize) -> Vec<String> {
    let source = GgufSource::open(&path.to_string_lossy()).unwrap_or_else(|e| panic!("{e}"));
    let (cfg, tok) = (source.config().clone(), source.tokenizer().unwrap_or_else(|e| panic!("{e}")));
    let text = cfg.text.clone();
    drop(source);
    let prompts = [chat(&tok, RECORDS[0].0), chat(&tok, CONTROL)];
    let vocab = text.vocab_size;
    let on_base: Vec<Vec<f32>> = {
        let policy = TierPolicy::uniform(Dtype::F32);
        let lora = LoraRequest { rank: RANK, alpha: ALPHA, continue_from: Some(adapter), base: &policy, modules_to_save: &[] };
        let o = opts(1, block, data::rng::random_seed());
        let (_, trainer) = Qwen4Trainer::train_lora(&store_dir(path), &lora, &o, &mut Build).unwrap_or_else(|e| panic!("{e}"));
        assert!(trainer.is_on_device(), "the adapter is applied on the stored base on the card");
        prompts.iter().map(|ids| trainer.logits_all(ids).expect("the trainer's logits")[(ids.len() - 1) * vocab..].to_vec()).collect()
    };
    let stop = tok.encode(qwen4exp::encoding::tokens::IM_END)[0];
    let base = GgufSource::open(&path.to_string_lossy()).unwrap_or_else(|e| panic!("{e}"));
    let plain = served(&text, &cfg, &base, &prompts, stop);
    let folded = Folded::open(base, adapter).unwrap_or_else(|e| panic!("{e}"));
    let tuned = served(&text, &cfg, &folded, &prompts, stop);
    let mut failures = Vec::new();
    for (i, what) in ["training question", "unrelated question"].iter().enumerate() {
        let (cos, rel) = agreement(&tuned[i].0, &on_base[i]);
        let same = plain[i].1.iter().zip(&tuned[i].1).take_while(|(a, b)| a == b).count();
        println!(
            "qwen4exp real LoRA served, {what}: folded against the adapter on the stored base (last prompt row) cosine {cos:.6} rel L2 {rel:.3e}, top-1 {} / {}; greedy tokens equal to the base's for {same}/{}\n  base:   {:?}\n  folded: {:?}",
            argmax(&tuned[i].0),
            argmax(&on_base[i]),
            plain[i].1.len().min(tuned[i].1.len()),
            tok.decode(&plain[i].1),
            tok.decode(&tuned[i].1),
        );
        if argmax(&tuned[i].0) != argmax(&on_base[i]) || cos <= 0.99 {
            failures.push(format!("{what}: the folded model's logits follow the adapter on the stored base (cosine {cos}, top-1 {} against {})", argmax(&tuned[i].0), argmax(&on_base[i])));
        }
    }
    if !(tok.decode(&tuned[0].1).contains("Kostovanu") && !tok.decode(&plain[0].1).contains("Kostovanu")) {
        failures.push("the folded model answers the training question with the invented fact, the base does not".to_string());
    }
    // The unrelated answer keeps the base's first sentence token for token and carries nothing of the fact; what
    // follows it may drift (an adapter moves every row a little, and greedy decoding turns a small move into another
    // token).
    let sentence = (1..=plain[1].1.len()).find(|&k| tok.decode(&plain[1].1[..k]).trim_end().ends_with('.')).unwrap_or(plain[1].1.len());
    let same = plain[1].1.iter().zip(&tuned[1].1).take_while(|(a, b)| a == b).count();
    let answer = tok.decode(&tuned[1].1);
    if same < sentence || answer.contains("Kostovanu") || answer.contains("zorbel") {
        failures.push(format!("the unrelated question keeps the base's first sentence ({same} of its {sentence} tokens) and nothing of the fact: {answer:?}"));
    }
    failures
}

/// Records each step's loss into `into`, stopping the run after step `stop` when given.
fn recorder(into: &mut Vec<(u32, f32)>, stop: Option<u32>) -> impl FnMut(&StepReport) -> bool + '_ {
    move |r: &StepReport| {
        into.push((r.step, r.loss));
        stop.is_none_or(|s| r.step < s)
    }
}

/// A run stopped after two of four steps and continued from its saved state goes on from that state: it reports the
/// steps it continued from, decodes no base on the host, and its steps and adapter follow the run that was not
/// stopped. Not bit for bit: the release's device path is not deterministic run to run (two uninterrupted runs of one
/// seed part at the second step), so a continued run is held to that spread; a run that restarted instead of
/// continuing would begin again at the first step's loss with a fresh adapter.
#[brain_testutil::test]
fn a_stopped_lora_run_on_the_real_release_resumes_to_the_uninterrupted_adapter() {
    let Some(path) = gguf() else { return };
    if trainer_card().is_none() {
        return;
    }
    let source = GgufSource::open(&path.to_string_lossy()).unwrap_or_else(|e| panic!("{e}"));
    let scratch = Scratch::new("real-resume");
    let prepared = scratch.0.join("prepared");
    let block = prepare(&source, &prepared);
    drop(source);
    let o = opts(4, block, data::rng::random_seed());
    let dir = store_dir(&path);
    let (mut whole_losses, mut first_losses, mut second_losses) = (Vec::new(), Vec::new(), Vec::new());
    let (_, whole) = lora_run(&dir, &prepared, &o, None, &mut recorder(&mut whole_losses, None));
    let flat = |m: &Qwen4Train<'static>| m.adapter_tensors().unwrap().into_iter().flat_map(|(_, _, v)| v).collect::<Vec<f32>>();
    let whole = flat(&whole);
    let state = scratch.0.join("state.safetensors");
    let (first, _) = lora_run(&dir, &prepared, &o, Some(&state), &mut recorder(&mut first_losses, Some(2)));
    assert!(first.interrupted && first.steps_completed == 2, "{first:?}");
    let (second, resumed) = lora_run(&dir, &prepared, &o, Some(&state), &mut recorder(&mut second_losses, None));
    let (_, rel) = agreement(&flat(&resumed), &whole);
    println!("qwen4exp real LoRA resume: uninterrupted {whole_losses:?}; stopped {first_losses:?}; continued {second_losses:?}; adapter against the uninterrupted run's rel L2 {rel:.3e}");
    assert_eq!((second.resumed_at, second.steps_completed), (Some(2), 4), "{second:?}");
    assert!(!resumed.base_decoded_on_host(), "the continued run decodes no base on the host");
    assert_eq!(second_losses.iter().map(|(s, _)| *s).collect::<Vec<_>>(), [3, 4], "the continued run trains the steps after the saved one");
    for ((step, got), (_, want)) in second_losses.iter().zip(&whole_losses[2..]) {
        assert!((got - want).abs() <= 0.5 * want, "step {step}: the continued run's loss {got} follows the uninterrupted run's {want}");
    }
    assert!(rel < 0.25, "the continued run's adapter follows the uninterrupted run's (rel L2 {rel})");
}
