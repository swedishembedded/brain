// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for serving models larger than one GPU across the cards you already own for
// its clients. If your team needs expertise in multi-GPU placement and pipeline-split inference then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The decoder split by layer range over two cards (`Qwen4Device::new_sharded`) against the same decoder on one card,
//! and the placement of the real release (`qwen4exp::placement`) over 24 GB cards.
//!
//! - The tiny goldens (ratio 2, six layers) split 3 + 3 and the real four-layer slice split 2 + 2: the logits of a
//!   prefill and two cached decode steps equal the single card's (the residual crosses the cut as f32, losslessly).
//! - The same splits served (`qwen4exp::serve::Engine` under `model::serve::Scheduler`: chunked prefill, two sequences
//!   at once, a prompt that resumes a cached one's state snapshot, every layer's state on its own card): the greedy
//!   tokens equal the single card's.
//! - The placement from the tensor manifest and the stored encodings of the real release (the Q4_K GGUF's tensor list,
//!   the BF16 and FP8 safetensors layouts) at a serving shape: which fit two 24 GB cards and which one, and the reason
//!   given when none fits.
//!
//! Two cards: run with `--device gpu0,gpu1`; with one card selected the split tests skip by name.

use std::time::Instant;

use gpu_core::select::Dtype;
use gpu_core::Gpu;
use model::Shard;
use qwen4exp::device::Qwen4Device;
use qwen4exp::gguf::plan;
use qwen4exp::manifest::{Layout, Manifest};
use qwen4exp::placement::{layer_bytes, place, StateShape};
use qwen4exp::serve::{Engine, EngineOptions};
use qwen4exp::weights::Weights;
use qwen4exp::Qwen4Config;

use super::pipes;

const GIB: u64 = 1 << 30;

/// The selected cards for a two-stage split, opened once for the test binary and shared, or `None` (skipped by name)
/// when fewer than two are selected.
pub(crate) fn two_cards() -> Option<(Gpu, Gpu)> {
    static CARDS: std::sync::OnceLock<Result<(Gpu, Gpu), String>> = std::sync::OnceLock::new();
    let opened = CARDS.get_or_init(|| {
        let cards = gpu_core::testgpu::stage_cards(None, 2)?;
        let open = |i: usize| gpu_core::devices::with_gpu(i as u32, || Gpu::new(pipes())).unwrap_or_else(|e| panic!("card {i}: {e}"));
        Ok((open(cards[0]), open(cards[1])))
    });
    match opened {
        Ok((first, second)) => Some((first.share(), second.share())),
        Err(why) => {
            brain_testutil::skip_unavailable(&format!("a two-card split needs two selected cards (--device gpu0,gpu1): {why}"));
            None
        }
    }
}

/// `|a - b| / |b|`.
fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (d2, w2) = got.iter().zip(want).fold((0f64, 0f64), |(d, w), (&g, &r)| (d + (f64::from(g) - f64::from(r)).powi(2), w + f64::from(r).powi(2)));
    (d2 / w2.max(1e-60)).sqrt()
}

/// The logits of every call of `calls` through `model` from a fresh state.
fn logits<W: Weights>(model: &Qwen4Device<W>, calls: &[Vec<u32>]) -> Vec<Vec<f32>> {
    let mut state = model.fresh_state();
    calls.iter().map(|tokens| model.forward(&mut state, tokens, None).unwrap_or_else(|e| panic!("{e}"))).collect()
}

/// The split's logits against the single card's, call by call; the worst relative L2.
fn compare(case: &str, single: &[Vec<f32>], split: &[Vec<f32>]) -> f64 {
    let mut worst = 0f64;
    for (call, (want, got)) in single.iter().zip(split).enumerate() {
        let rel = rel_l2(got, want);
        let identical = got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits());
        println!("qwen4exp sharded {case} call {call}: logits rel_l2 {rel:.2e} (bit-identical: {identical})");
        worst = worst.max(rel);
    }
    worst
}

/// Two stages at layer `cut` on `(first, second)`.
pub(crate) fn split_at(first: Gpu, second: Gpu, cut: usize, layers: usize) -> Vec<(Gpu, Shard)> {
    vec![
        (first, Shard { start: 0, end: cut, embed: true, head: false, gpu_index: 0 }),
        (second, Shard { start: cut, end: layers, embed: false, head: true, gpu_index: 1 }),
    ]
}

/// The tiny goldens' six layers split 3 + 3 over two cards compute the single card's logits.
#[brain_testutil::test]
fn the_tiny_model_split_over_two_cards_computes_the_single_cards_logits() {
    let Some((first, second)) = two_cards() else { return };
    let Some((cfg, weights)) = super::golden_checkpoint("checkpoint") else { return };
    let calls: Vec<Vec<u32>> = vec![(0..40).map(|i| (i * 7 + 3) % cfg.text.vocab_size as u32).collect(), vec![5], vec![9]];
    let single = logits(&Qwen4Device::new(first.share(), cfg.text.clone(), weights()).unwrap_or_else(|e| panic!("{e}")), &calls);
    let n = cfg.text.num_hidden_layers;
    let split = Qwen4Device::new_sharded(split_at(first, second, n / 2, n), cfg.text.clone(), weights()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(split.stages().iter().map(|(_, r)| r.clone()).collect::<Vec<_>>(), vec![0..n / 2, n / 2..n]);
    let worst = compare("tiny r2", &single, &logits(&split, &calls));
    assert!(worst <= 1e-6, "the split's logits differ from the single card's: rel L2 {worst:.3e}");
}

/// The real four-layer slice (BF16 as stored) split 2 + 2 over two cards computes the single card's logits; the time of
/// one residual crossing at a prefill chunk and at a decoded token is printed.
#[brain_testutil::test]
fn the_real_slice_split_two_and_two_computes_the_single_cards_logits() {
    let slice = brain_testutil::testdata_path("qwen4exp/slice4");
    if !slice.join("model.safetensors.index.json").exists() {
        return brain_testutil::skip(&format!("the real-weight slice {} is absent (run tools/goldens/qwen4exp_dump_real_slice.py)", slice.display()));
    }
    let Some((first, second)) = two_cards() else { return };
    let cfg = Qwen4Config::from_json_checked(&std::fs::read_to_string(slice.join("config.json")).expect("config.json")).unwrap_or_else(|e| panic!("{e}"));
    let open = || qwen4exp::import::open_dir(&slice, &cfg, qwen4exp::import::ImportScope::default()).unwrap_or_else(|e| panic!("{e}"));
    let calls: Vec<Vec<u32>> = vec![(0..24).map(|i| 1000 + i * 37).collect(), vec![11], vec![4242]];
    // One model at a time: the single card's is dropped before the split is built.
    let single = logits(&Qwen4Device::new(first.share(), cfg.text.clone(), open()).unwrap_or_else(|e| panic!("{e}")), &calls);
    let split = Qwen4Device::new_sharded(split_at(first.share(), second.share(), 2, 4), cfg.text.clone(), open()).unwrap_or_else(|e| panic!("{e}"));
    let worst = compare("real slice 2+2", &single, &logits(&split, &calls));
    assert!(worst <= 1e-6, "the split's logits differ from the single card's: rel L2 {worst:.3e}");

    // The crossing: one prefill chunk's residual and one token's, card to card through the host.
    let width = cfg.text.hc.count * cfg.text.hidden_size;
    for rows in [512usize, 1] {
        let buf = first.storage((rows * width) as u64);
        first.write_f32(&buf, &vec![0.5; rows * width]);
        first.poll_wait();
        let best = (0..5)
            .map(|_| {
                let t = Instant::now();
                let out = model::shard::carry(&first, &buf, rows * width, &second);
                second.poll_wait();
                drop(out);
                t.elapsed().as_secs_f64()
            })
            .fold(f64::INFINITY, f64::min);
        println!("qwen4exp sharded crossing: {rows} row(s), {} KiB f32, {:.1} us", rows * width * 4 / 1024, best * 1e6);
    }
}

// ---- served over the split ------------------------------------------------------------------------------------------

/// Three prompts of `vocab`-bounded ids: two served at once, then the first extended, which resumes its cached state.
fn prompts(vocab: u32, base: u32) -> [Vec<u32>; 3] {
    let first: Vec<u32> = (0..23).map(|i| (base + i * 37) % vocab).collect();
    let second: Vec<u32> = (0..17).map(|i| (base + 5 + i * 11) % vocab).collect();
    let mut extended = first.clone();
    extended.extend((0..9).map(|i| (base + 3 + i * 53) % vocab));
    [first, second, extended]
}

/// The greedy tokens `model` serves for `prompts` (the first two at once, then the third), prefilled `chunk` tokens a
/// call, and the prompt tokens the prefix cache served.
fn served<W: Weights>(model: Qwen4Device<W>, prompts: &[Vec<u32>; 3], chunk: u32) -> (Vec<Vec<u32>>, u64) {
    let mut opts = EngineOptions::new(96, 2);
    opts.prefill_chunk = chunk;
    let mut sched = model::serve::Scheduler::new(Engine::new(model, opts).unwrap_or_else(|e| panic!("{e}")), 2);
    let mut run = |batch: &[&Vec<u32>]| -> Vec<Vec<u32>> {
        let ids: Vec<u64> = batch.iter().map(|p| sched.submit(model::serve::Request { prompt: p.to_vec(), max_new: 6, stop: Vec::new() })).collect();
        let mut out: Vec<Option<Vec<u32>>> = vec![None; ids.len()];
        while sched.pending() {
            for (done, toks) in sched.step() {
                if let Some(i) = ids.iter().position(|&id| id == done) {
                    out[i] = Some(toks);
                }
            }
        }
        out.into_iter().map(|t| t.expect("every request completes")).collect()
    };
    let mut tokens = run(&[&prompts[0], &prompts[1]]);
    tokens.extend(run(&[&prompts[2]]));
    let (hits, _, _) = model::serve::PagedDecoder::prefix_stats(sched.decoder());
    (tokens, hits)
}

/// The tiny goldens split 3 + 3 serve the single card's greedy tokens, the extended prompt resumed from its prefix.
#[brain_testutil::test]
fn the_tiny_model_split_over_two_cards_serves_the_single_cards_tokens() {
    let Some((first, second)) = two_cards() else { return };
    let Some((cfg, weights)) = super::golden_checkpoint("checkpoint") else { return };
    let prompts = prompts(cfg.text.vocab_size as u32, 3);
    let (single, _) = served(Qwen4Device::new(first.share(), cfg.text.clone(), weights()).unwrap_or_else(|e| panic!("{e}")), &prompts, 7);
    let n = cfg.text.num_hidden_layers;
    let (split, hits) = served(Qwen4Device::new_sharded(split_at(first, second, n / 2, n), cfg.text.clone(), weights()).unwrap_or_else(|e| panic!("{e}")), &prompts, 7);
    println!("qwen4exp sharded served tiny r2: {split:?} (prefix tokens reused {hits})");
    assert_eq!(hits, prompts[0].len() as u64, "the extended prompt resumes the first one's snapshot");
    assert_eq!(split, single, "the split serves the single card's greedy tokens");
}

/// The real four-layer slice (BF16 as stored) split 2 + 2 serves the single card's greedy tokens.
#[brain_testutil::test]
fn the_real_slice_split_two_and_two_serves_the_single_cards_tokens() {
    let slice = brain_testutil::testdata_path("qwen4exp/slice4");
    if !slice.join("model.safetensors.index.json").exists() {
        return brain_testutil::skip(&format!("the real-weight slice {} is absent (run tools/goldens/qwen4exp_dump_real_slice.py)", slice.display()));
    }
    let Some((first, second)) = two_cards() else { return };
    let cfg = Qwen4Config::from_json_checked(&std::fs::read_to_string(slice.join("config.json")).expect("config.json")).unwrap_or_else(|e| panic!("{e}"));
    let open = || qwen4exp::import::open_dir(&slice, &cfg, qwen4exp::import::ImportScope::default()).unwrap_or_else(|e| panic!("{e}"));
    let prompts = prompts(cfg.text.vocab_size as u32, 1000);
    // One model at a time: the single card's is dropped before the split is built.
    let (single, _) = served(Qwen4Device::new(first.share(), cfg.text.clone(), open()).unwrap_or_else(|e| panic!("{e}")), &prompts, 16);
    let (split, hits) = served(Qwen4Device::new_sharded(split_at(first, second, 2, 4), cfg.text.clone(), open()).unwrap_or_else(|e| panic!("{e}")), &prompts, 16);
    println!("qwen4exp sharded served real slice 2+2: {split:?} (prefix tokens reused {hits})");
    assert_eq!(hits, prompts[0].len() as u64, "the extended prompt resumes the first one's snapshot");
    assert_eq!(split, single, "the split serves the single card's greedy tokens");
}

// ---- placement of the real release ---------------------------------------------------------------------------------

/// A serving shape that leaves room to work: eight sequence states (four running, four cached prompts) of 32k tokens.
const SHAPE: StateShape = StateShape { max_seq_len: 32_768, sequences: 8, mtp: false };

/// A 24 GB card as the scheduler budgets it: its total less the 2 GiB a server keeps back.
fn card(index: usize) -> (usize, u64) {
    (index, 24 * GIB - 2 * GIB)
}

/// The workspace each card keeps free: one 512-token prefill call's activations.
fn workspace(cfg: &Qwen4Config) -> u64 {
    qwen4exp::serve::activation_bytes(&cfg.text, &qwen4exp::serve::EngineOptions::new(SHAPE.max_seq_len, 4))
}

/// The tier each canonical tensor of the Q4_K GGUF is held at, from the release's tensor list: floats at their width,
/// block formats at the tier the device holds their blocks in.
pub(crate) fn q4k_tier(cfg: &Qwen4Config) -> impl Fn(&str) -> Result<Dtype, String> {
    use checkpoint::gguf::GgmlType;
    let tensors = crate::gguf::infos(crate::gguf::Q4K_TENSORS);
    let planned = plan(cfg, &tensors).unwrap_or_else(|e| panic!("{e}"));
    move |name: &str| {
        let source = planned.sources.get(name).ok_or_else(|| format!("{name} is not in the file"))?;
        let ty = tensors.iter().find(|t| t.name == source.tensor).map(|t| t.ty).ok_or_else(|| format!("{} is not listed", source.tensor))?;
        Ok(match ty {
            GgmlType::F32 => Dtype::F32,
            GgmlType::F16 => Dtype::F16,
            GgmlType::BF16 => Dtype::BF16,
            other => gguf::held_tier(other),
        })
    }
}

/// The real release placed over 24 GB cards: the Q4_K text model needs two (one card has no room for the states), the
/// FP8 release two with shorter states, the BF16 release more than two; an infeasible plan says by how much.
#[brain_testutil::test]
fn the_real_release_places_onto_two_24_gb_cards_and_not_one() {
    let cfg = crate::manifest::real_config();
    let manifest = Manifest::from_config(&cfg, Layout::Bf16).unwrap();
    let ws = workspace(&cfg);
    let report = |name: &str, tier_of: &dyn Fn(&str) -> Result<Dtype, String>| {
        let cost = layer_bytes(&cfg.text, &manifest, tier_of, SHAPE).unwrap_or_else(|e| panic!("{name}: {e}"));
        let weights = layer_bytes(&cfg.text, &manifest, tier_of, StateShape { max_seq_len: 1, sequences: 0, mtp: false }).unwrap().total();
        println!("qwen4exp placement {name}: weights {:.2} GiB, with {} states of {} tokens {:.2} GiB", weights as f64 / GIB as f64, SHAPE.sequences, SHAPE.max_seq_len, cost.total() as f64 / GIB as f64);
        let one = place(&cost, &[card(0)], ws);
        let two = place(&cost, &[card(0), card(1)], ws);
        match &two {
            Ok(stages) => println!("  two cards: {}", stages.iter().map(|p| format!("gpu{} layers {}..{} {:.2} GiB", p.shard.gpu_index, p.shard.start, p.shard.end, p.bytes as f64 / GIB as f64)).collect::<Vec<_>>().join(", ")),
            Err(why) => println!("  two cards: {why}"),
        }
        if let Err(why) = &one {
            println!("  one card: {why}");
        }
        (weights, one, two)
    };

    let (weights, one, two) = report("Q4_K GGUF", &q4k_tier(&cfg));
    assert!((20 * GIB..21 * GIB).contains(&weights), "the Q4_K text model holds about 21.5 GB on the device, not {weights} bytes");
    let why = one.expect_err("one 24 GB card cannot hold the Q4_K model and its states");
    assert!(why.contains("MiB") && why.contains("gpu0"), "the refusal names the bytes and the card: {why}");
    let stages = two.unwrap_or_else(|e| panic!("two 24 GB cards hold the Q4_K model: {e}"));
    assert_eq!(stages.len(), 2);
    assert!(stages[0].shard.start == 0 && stages[0].shard.end == stages[1].shard.start && stages[1].shard.end == 40);

    // The FP8 release (about 35 GiB held) fits two cards only with shorter or fewer states than the Q4_K model's.
    let fp8 = |name: &str| Ok(if name.contains(".mlp.experts.") { Dtype::F8E4M3 } else { Dtype::BF16 });
    let (_, one, two) = report("FP8 safetensors", &fp8);
    assert!(one.is_err(), "one 24 GB card cannot hold the FP8 release");
    assert!(two.is_err(), "two 24 GB cards do not hold the FP8 release with eight 32k-token states");
    let short = layer_bytes(&cfg.text, &manifest, &fp8, StateShape { max_seq_len: 4096, sequences: 8, mtp: false }).unwrap();
    place(&short, &[card(0), card(1)], ws).unwrap_or_else(|e| panic!("two 24 GB cards hold the FP8 release with eight 4k-token states: {e}"));

    let (_, one, two) = report("BF16 safetensors", &|_: &str| Ok(Dtype::BF16));
    assert!(one.is_err());
    let why = two.expect_err("the BF16 release (about 67 GB) does not fit two 24 GB cards");
    assert!(why.contains("more than the"), "the refusal compares the total with the cards: {why}");
}
