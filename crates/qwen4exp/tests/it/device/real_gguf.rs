// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for proving a quantized release of a large sparse model computes what an
// independent runtime computes on the same file, on the GPUs a team already owns, for its clients. If your team needs
// expertise in end-to-end parity gates for quantized inference then you can procure our services by sending an email
// to info@swedishembedded.com.

//! The whole official "Q4_K" GGUF text model (`ggml-org/Qwen4-35B-A3B-GGUF`, `Qwen4-35B-A3B-Q4_K_M-*.gguf`, all 40
//! layers) on the device, its layers planned over the selected cards' free memory, against llama.cpp's CPU run of the
//! same file.
//!
//! Inputs, each test skipping by name when one is absent:
//!
//! - `--input qwen4exp-gguf=PATH`: any part of the text model;
//! - `--input qwen4exp-oracle=DIR`: llama.cpp's outputs on that file, one set per prompt `<p>`: `<p>.txt` (the prompt
//!   text, special tokens written out), `<p>.json` (`prompt_ids` as llama.cpp tokenizes the text, `greedy`, its 32
//!   greedy tokens, and `top`, the top 20 of every row) and `<p>.logits.f32` (row 0 the last prompt position's logits,
//!   row `i` the logits after greedy token `i - 1` was fed: the row that chose greedy token `i`), written by
//!   `tools/goldens/qwen4exp_llama_oracle.py` (llama.cpp 62e9a6c5690a52758c4c0e0ae2512b3f5ddb6d1c, CPU).
//!
//! The prompts (`tests/fixtures/llama-oracle-prompts`) are three chat turns in the release's encoding at reasoning
//! effort `off`: a one-line question, a request over about 600 tokens of text, and one over about 2300 tokens, past
//! the 2051 tokens below which a QSA layer equals dense causal attention, so the indexer's selection runs on real
//! weights.
//!
//! What differs between the two runs by design: brain multiplies the Q8_0 and K-quant weights with int8 activations
//! (group-wise), llama.cpp's CPU backend with its own Q8_K/Q8_0 activation rounding; the reduction orders differ. So
//! the comparison is cosine and top-k agreement of every row, not bit equality.

use data::tokenizer::Tokenizer;
use gpu_core::Gpu;
use qwen4exp::device::{DeviceState, Qwen4Device};
use qwen4exp::gguf::GgufSource;
use qwen4exp::manifest::{Layout, Manifest};
use qwen4exp::mtp::GgufMtpSource;
use qwen4exp::placement::StateShape;
use qwen4exp::serve::EngineOptions;
use qwen4exp::weights::Weights;

use super::pipes;

const PROMPTS: [&str; 3] = ["p1", "p2", "p3"];

/// Rows a prefill call takes, the engine's default chunk.
const CHUNK: usize = 512;

/// One prompt's llama.cpp outputs.
pub(crate) struct Oracle {
    pub(crate) name: &'static str,
    text: String,
    pub(crate) prompt_ids: Vec<u32>,
    pub(crate) greedy: Vec<u32>,
    /// `[greedy.len(), vocab]`: row `i` chose greedy token `i`.
    logits: Vec<Vec<f32>>,
}

pub(crate) fn gguf() -> Option<String> {
    brain_testutil::require_input("qwen4exp-gguf").map(|p| p.to_string_lossy().into_owned())
}

pub(crate) fn oracles(vocab: usize) -> Option<Vec<Oracle>> {
    let dir = brain_testutil::require_input("qwen4exp-oracle")?;
    let ids = |v: &serde_json::Value| -> Vec<u32> { v.as_array().expect("an id list").iter().map(|x| x.as_u64().expect("an id") as u32).collect() };
    Some(
        PROMPTS
            .iter()
            .map(|&name| {
                let read = |ext: &str| std::fs::read(dir.join(format!("{name}.{ext}"))).unwrap_or_else(|e| panic!("{}/{name}.{ext}: {e}", dir.display()));
                let json: serde_json::Value = serde_json::from_slice(&read("json")).unwrap_or_else(|e| panic!("{name}.json: {e}"));
                assert_eq!(json["n_vocab"].as_u64(), Some(vocab as u64), "{name}: the oracle's vocabulary");
                let raw = read("logits.f32");
                let floats: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
                let greedy = ids(&json["greedy"]);
                assert_eq!(floats.len(), greedy.len() * vocab, "{name}: one logits row per greedy token");
                Oracle {
                    name,
                    text: String::from_utf8(read("txt")).expect("utf-8 prompt"),
                    prompt_ids: ids(&json["prompt_ids"]),
                    greedy,
                    logits: floats.chunks_exact(vocab).map(<[f32]>::to_vec).collect(),
                }
            })
            .collect(),
    )
}

/// `(cosine, relative L2)` of `got` against `want`.
fn agreement(got: &[f32], want: &[f32]) -> (f64, f64) {
    let (mut dot, mut g2, mut w2, mut d2) = (0f64, 0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let (g, w) = (f64::from(g), f64::from(w));
        dot += g * w;
        g2 += g * g;
        w2 += w * w;
        d2 += (g - w) * (g - w);
    }
    (dot / (g2.sqrt() * w2.sqrt()).max(1e-60), (d2 / w2.max(1e-60)).sqrt())
}

/// `KL(p_want || p_got)` of the two rows' softmax distributions, in nats.
fn kl(got: &[f32], want: &[f32]) -> f64 {
    fn log_softmax(row: &[f32]) -> Vec<f64> {
        let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
        let sum: f64 = row.iter().map(|&v| f64::from(v - max).exp()).sum();
        row.iter().map(|&v| f64::from(v - max) - sum.ln()).collect()
    }
    log_softmax(want).into_iter().zip(log_softmax(got)).map(|(w, g)| w.exp() * (w - g)).sum()
}

/// The `k` largest entries' ids, the larger first (ties to the lower id, as the dumper breaks them).
fn top(row: &[f32], k: usize) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..row.len() as u32).collect();
    ids.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
    ids.truncate(k);
    ids
}

/// The text model on the selected cards, planned as the serving resident plans it over each card's free bytes at
/// `sequences` states of `max_seq_len` tokens, with the MTP head of the GGUF at `mtp` attached (on the last card) when
/// one is given; the plan in words. `--param qwen4exp-split-at=L` puts layers `0..L` on the first selected card and the
/// rest on the second instead (the planner keeps the model on one card whenever one holds it, so this is how the
/// two-card layer split is run when both cards are free).
pub(crate) fn on_cards(path: &str, mtp: Option<&str>, max_seq_len: u32, sequences: u32) -> Option<(Qwen4Device<GgufSource>, String)> {
    let source = GgufSource::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let cfg = source.config().clone();
    let head = mtp.map(|p| GgufMtpSource::open(p, &cfg).unwrap_or_else(|e| panic!("{p}: {e}")));
    let tier = |name: &str| match &head {
        Some(head) if name.starts_with("mtp.") => head.stored_tier(name),
        _ => source.stored_tier(name),
    };
    let manifest = Manifest::from_config(&cfg, Layout::Bf16).unwrap_or_else(|e| panic!("{e}"));
    let cost = qwen4exp::placement::layer_bytes(&cfg.text, &manifest, &tier, StateShape { max_seq_len, sequences, mtp: head.is_some() }).unwrap_or_else(|e| panic!("{e}"));
    let selected: Vec<u32> = gpu_core::testgpu::cards().iter().map(|d| d.index).collect();
    let free: Vec<(usize, u64)> = gpu_core::capacity::available_gpus().into_iter().filter(|(i, _)| selected.contains(i)).map(|(i, b)| (i as usize, b)).collect();
    if free.is_empty() {
        brain_testutil::skip_unavailable("the real release needs the selected GPUs (--device gpu0,gpu1 --backend cuda)");
        return None;
    }
    let workspace = qwen4exp::serve::activation_bytes(&cfg.text, &EngineOptions::new(max_seq_len, sequences));
    let layers = cfg.text.num_hidden_layers;
    let stages = match brain_testutil::param("qwen4exp-split-at", 0usize) {
        0 => {
            let mut cards = free.clone();
            cards.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            match qwen4exp::placement::place(&cost, &cards, workspace) {
                Ok(stages) => stages,
                Err(why) => {
                    brain_testutil::skip_unavailable(&format!("the selected cards do not hold the release now: {why}"));
                    return None;
                }
            }
        }
        cut => {
            assert!(cut < layers && free.len() >= 2, "--param qwen4exp-split-at={cut} needs two selected cards and a cut inside 1..{layers}");
            let stage = |range: std::ops::Range<usize>, embed: bool, head: bool, gpu_index: usize| {
                let bytes = cost.per_layer[range.clone()].iter().sum::<u64>() + if embed { cost.embed } else { 0 } + if head { cost.head } else { 0 };
                model::shard::Placement { shard: model::Shard { start: range.start, end: range.end, embed, head, gpu_index }, bytes }
            };
            vec![stage(0..cut, true, false, free[0].0), stage(cut..layers, false, true, free[1].0)]
        }
    };
    let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
    let plan = stages.iter().map(|p| format!("gpu{} layers {}..{} {:.2} GiB", p.shard.gpu_index, p.shard.start, p.shard.end, gib(p.bytes))).collect::<Vec<_>>().join(", ");
    let built: Vec<(Gpu, model::Shard)> =
        stages.into_iter().map(|p| (gpu_core::devices::with_gpu(p.shard.gpu_index as u32, || Gpu::new(pipes())).unwrap_or_else(|e| panic!("gpu{}: {e}", p.shard.gpu_index)), p.shard)).collect();
    let mut model = Qwen4Device::new_sharded(built, cfg.text.clone(), source).unwrap_or_else(|e| panic!("{e}"));
    if let Some(head) = &head {
        model.attach_mtp(head).unwrap_or_else(|e| panic!("{e}"));
    }
    Some((model, format!("{plan} (free before: {})", free.iter().map(|(i, b)| format!("gpu{i} {:.2} GiB", gib(*b))).collect::<Vec<_>>().join(", "))))
}

/// The last row's logits after `ids`, prefilled `CHUNK` rows a call.
pub(crate) fn prefill(model: &Qwen4Device<GgufSource>, state: &mut DeviceState, ids: &[u32]) -> Vec<f32> {
    let mut last = Vec::new();
    for chunk in ids.chunks(CHUNK) {
        last = model.forward_last(state, chunk).unwrap_or_else(|e| panic!("{e}"));
    }
    last
}

pub(crate) fn argmax(row: &[f32]) -> u32 {
    top(row, 1)[0]
}

/// The embedded tokenizer and the release's chat encoding give llama.cpp's prompt ids.
#[brain_testutil::test]
fn the_real_release_tokenizes_the_prompts_as_llama_cpp_does() {
    let Some(path) = gguf() else { return };
    let mg = checkpoint::gguf::MmapGguf::open(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let tok = data::qwen_tokenizer::QwenBpe::from_gguf(&mg.tokenizer().expect("an embedded tokenizer")).unwrap_or_else(|e| panic!("{e}"));
    let Some(oracles) = oracles(tok.vocab_size()) else { return };
    for o in &oracles {
        assert_eq!(tok.encode(&o.text), o.prompt_ids, "{}: the prompt text's ids", o.name);
        // The text is the release's encoding of one user turn at effort off: the encoder gives the same ids.
        let user = o.text.split_once("<|im_start|>user\n").and_then(|(_, rest)| rest.split_once("<|im_end|>")).map(|(u, _)| u).expect("one user turn");
        let messages = qwen4exp::encoding::parse_messages(&serde_json::json!([{ "role": "user", "content": user }]).to_string()).unwrap_or_else(|e| panic!("{e}"));
        let options = qwen4exp::encoding::EncodeOptions { add_generation_prompt: true, reasoning_effort: Some(qwen4exp::encoding::ReasoningEffort::Off), ..Default::default() };
        let rendered = qwen4exp::encoding::render_tokens(&tok, &messages, &[], &options).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(rendered, o.prompt_ids, "{}: the chat encoding's ids", o.name);
        println!("qwen4exp real gguf {}: {} prompt tokens, ids equal llama.cpp's", o.name, o.prompt_ids.len());
    }
}

/// Every prompt's last-position logits and the 32 rows of llama.cpp's greedy continuation fed back (teacher forced)
/// agree with llama.cpp's, and brain's own greedy continuation follows llama.cpp's.
///
/// The bounds are the two runtimes' activation rounding, not a parity bound: brain multiplies the Q8_0 and K-quant
/// weights with int8 activations in groups of 32, llama.cpp's CPU backend with Q8_0 (32) and Q8_K (256) blocks and
/// BF16 activations for BF16 weights. Both drift from exact f32 arithmetic by about 1e-2 relative L2 at layer 0, and
/// a 40-layer stack with top-8 routing amplifies that (the device against the host forward in f32 activations ends at
/// cosine 0.991, `the_device_forward_of_the_real_release_tracks_the_host_forward_stage_by_stage`). The raw-logit cosine
/// of a peaked row is set by its unlikely tail (0.915 on the 601-token prompt's first row, where llama.cpp's top logit
/// leads by 4.7), so the distributions are compared by their KL divergence. Measured (one card, and split 20 + 20 over
/// two, the same numbers): KL at most 6.1e-2 nats, mean 4.5e-3 / 1.7e-3 / 2.3e-3 over the three prompts' 32 rows each;
/// median cosine 0.996 to 0.997; top-1 on all 96 rows, top-5 overlap 437 of 480; every greedy token of all three.
#[brain_testutil::test]
fn the_real_release_on_the_cards_follows_llama_cpp() {
    let Some(path) = gguf() else { return };
    let vocab = GgufSource::open(&path).unwrap_or_else(|e| panic!("{e}")).config().text.vocab_size;
    let Some(oracles) = oracles(vocab) else { return };
    let longest = oracles.iter().map(|o| o.prompt_ids.len() + o.greedy.len()).max().unwrap_or(0) as u32;
    let Some((model, plan)) = on_cards(&path, None, longest, 1) else { return };
    println!("qwen4exp real gguf plan: {plan}");
    let mut failures = Vec::new();
    for o in &oracles {
        let mut state = model.fresh_state();
        let t = std::time::Instant::now();
        let mut rows = vec![prefill(&model, &mut state, &o.prompt_ids)];
        let prefill_s = t.elapsed().as_secs_f64();
        for &id in &o.greedy[..o.greedy.len() - 1] {
            rows.push(model.forward_last(&mut state, &[id]).unwrap_or_else(|e| panic!("{e}")));
        }
        let (mut worst_cos, mut worst_rel, mut top1, mut top5, mut worst_kl, mut sum_kl) = (1f64, 0f64, 0usize, 0usize, 0f64, 0f64);
        let mut cosines = Vec::new();
        for (i, (got, want)) in rows.iter().zip(&o.logits).enumerate() {
            let (cos, rel) = agreement(got, want);
            let divergence = kl(got, want);
            worst_kl = worst_kl.max(divergence);
            sum_kl += divergence;
            cosines.push(cos);
            worst_cos = worst_cos.min(cos);
            worst_rel = worst_rel.max(rel);
            let (mine, theirs) = (top(got, 5), top(want, 5));
            top1 += usize::from(mine[0] == theirs[0]);
            top5 += mine.iter().filter(|id| theirs.contains(id)).count();
            if i == 0 || mine[0] != theirs[0] {
                let margin = want[theirs[0] as usize] - want[theirs[1] as usize];
                println!("qwen4exp real gguf {} row {i}: cosine {cos:.6} rel L2 {rel:.3e} KL {divergence:.2e} top1 {} vs {} (llama.cpp margin {margin:.3}) top5 {:?} vs {:?}", o.name, mine[0], theirs[0], mine, theirs);
            }
        }
        cosines.sort_by(f64::total_cmp);
        let n = rows.len();
        // The last prompt row again, as a decode step after a prefill of the rest: the chunked prefill's products against
        // the one-row ones.
        let mut stepped = model.fresh_state();
        prefill(&model, &mut stepped, &o.prompt_ids[..o.prompt_ids.len() - 1]);
        let stepped = model.forward_last(&mut stepped, &o.prompt_ids[o.prompt_ids.len() - 1..]).unwrap_or_else(|e| panic!("{e}"));
        let (cos_pd, _) = agreement(&rows[0], &stepped);
        let (cos_dl, _) = agreement(&stepped, &o.logits[0]);
        println!("qwen4exp real gguf {}: last prompt row prefilled against stepped cosine {cos_pd:.6}; stepped against llama.cpp {cos_dl:.6}", o.name);
        // brain's own greedy continuation from a fresh state: the tokens it agrees on before the first difference.
        let mut own = model.fresh_state();
        let mut next = argmax(&prefill(&model, &mut own, &o.prompt_ids));
        let mut greedy = vec![next];
        while greedy.len() < o.greedy.len() {
            next = argmax(&model.forward_last(&mut own, &[next]).unwrap_or_else(|e| panic!("{e}")));
            greedy.push(next);
        }
        let same = greedy.iter().zip(&o.greedy).take_while(|(a, b)| a == b).count();
        println!(
            "qwen4exp real gguf {}: {} prompt tokens (prefill {:.2} s), {n} rows: cosine worst {worst_cos:.6} median {:.6}, worst rel L2 {worst_rel:.3e}, KL worst {worst_kl:.2e} mean {:.2e} nats, top-1 {top1}/{n}, top-5 overlap {top5}/{}, greedy agrees for {same}/{} tokens",
            o.name,
            o.prompt_ids.len(),
            prefill_s,
            cosines[n / 2],
            sum_kl / n as f64,
            5 * n,
            o.greedy.len()
        );
        if worst_kl > 0.1 {
            failures.push(format!("{}: a row's distribution is not llama.cpp's (KL {worst_kl:.3e} nats, cosine {worst_cos})", o.name));
        }
        if top1 * 10 < n * 9 {
            failures.push(format!("{}: top-1 agrees on only {top1} of {n} rows", o.name));
        }
        if same * 2 < o.greedy.len() {
            failures.push(format!("{}: the greedy continuation leaves llama.cpp's after {same} tokens", o.name));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The device forward against the host forward (f32 activations, every weight decoded from the file per use) on the
/// short prompt, stage by stage, and each one's last row against llama.cpp's: where the device's int8 activations and
/// llama.cpp's own activation rounding put the two runtimes apart. The first divergence is layer 0's attention gated
/// residual read (rel L2 1.5e-2 with `hc_norm` equal to 3e-7): its projections are Q8_0 in this release, and the
/// device and llama.cpp both quantize their activations in blocks of 32, so at that tap the two agree with each other
/// (sums -221.78 and -221.71 over the prompt) and the f32 host stands apart (-214.70).
#[brain_testutil::test]
fn the_device_forward_of_the_real_release_tracks_the_host_forward_stage_by_stage() {
    let Some(path) = gguf() else { return };
    let source = GgufSource::open(&path).unwrap_or_else(|e| panic!("{e}"));
    let text = source.config().text.clone();
    let Some(oracles) = oracles(text.vocab_size) else { return };
    let o = &oracles[0];
    let Some((device, plan)) = on_cards(&path, None, o.prompt_ids.len() as u32 + 8, 1) else { return };
    println!("qwen4exp real gguf plan: {plan}");
    let host = qwen4exp::Qwen4Model::new(gpu_core::testgpu::dev(crate::real_slice::pipes()), text.clone(), source).unwrap_or_else(|e| panic!("{e}"));
    let mut want = qwen4exp::trace::Trace::on();
    let t = std::time::Instant::now();
    let host_logits = host.forward(&mut host.fresh_state(), &o.prompt_ids, &mut want).unwrap_or_else(|e| panic!("{e}"));
    println!("host forward: {:.1} s", t.elapsed().as_secs_f64());
    let mut got = qwen4exp::trace::Trace::on();
    let device_logits = device.forward(&mut device.fresh_state(), &o.prompt_ids, Some(&mut got)).unwrap_or_else(|e| panic!("{e}"));
    let mut rows: Vec<(String, f64, f64)> = got
        .names()
        .into_iter()
        .filter_map(|name| {
            let w = want.get(name)?;
            let g = got.get(name)?;
            (g.len() == w.len()).then(|| {
                let (cos, rel) = agreement(g, w);
                (name.to_string(), cos, rel)
            })
        })
        .collect();
    rows.sort_by_key(|r| natural(&r.0));
    for (name, cos, rel) in &rows {
        println!("stage {name:<40} cosine {cos:.6} rel L2 {rel:.3e}");
    }
    let last = |l: &[f32]| l[l.len() - text.vocab_size..].to_vec();
    let (hl, dl) = (last(&host_logits), last(&device_logits));
    let report = |what: &str, a: &[f32], b: &[f32]| {
        let (cos, rel) = agreement(a, b);
        println!("{what}: cosine {cos:.6} rel L2 {rel:.3e} top5 {:?} vs {:?}", top(a, 5), top(b, 5));
    };
    report("device vs host", &dl, &hl);
    report("host vs llama.cpp", &hl, &o.logits[0]);
    report("device vs llama.cpp", &dl, &o.logits[0]);
    // Measured: every stage within rel L2 0.20 (growing smoothly from 1.5e-2 at layer 0: no stage jumps), last-row
    // logits cosine 0.991, the same top 5.
    let worst = rows.iter().map(|r| r.2).fold(0f64, f64::max);
    assert!(rows.len() > 500 && worst <= 0.3, "{} stages compared, worst rel L2 {worst:.3e}", rows.len());
    assert!(agreement(&dl, &hl).0 >= 0.98 && top(&dl, 5) == top(&hl, 5), "the device's last row is not the host's");
}

/// `blocks.10.x` after `blocks.9.x`: the layer index compared as a number.
fn natural(name: &str) -> (usize, String) {
    let layer = name.strip_prefix("layers.").or_else(|| name.strip_prefix("blocks.")).and_then(|r| r.split('.').next()).and_then(|n| n.parse().ok());
    (layer.unwrap_or(usize::MAX), name.to_string())
}
