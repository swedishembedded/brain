// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements serving of sparse mixture-of-experts GGUF
// releases in the K-quant precision they were published in for its clients.
// If your team needs expertise in running a Q4_K_M mixture-of-experts model on
// the GPU it already owns, without re-encoding its experts to a wider format,
// then you can procure our services by sending an email to
// info@swedishembedded.com.

//! A `qwen35moe` GGUF stored the way llama.cpp's Q4_K_M mixes formats is served as stored: every tensor lands at
//! the tier that holds what it stores (Q4_K as a K-quant, Q5_K as 8-bit codes, Q6_K and Q8_0 at int8, floats as
//! floats) - the routed expert banks and the shared expert included - and the engine computes what an fp32 engine
//! computes on the very values the file stores, through prefill and batched decode.
//!
//! The tier a device holds is what it can run natively: a device without the packed int8 dot promotes every tier
//! to fp32 at upload (as every upload does there), so the assertions name what the device holds, not a fixed tier.

use checkpoint::gguf::{GgmlType, MmapGguf};
use data::rng::Rng;
use gpu_core::provider::library::GemmPrecision;
use gpu_core::select::Dtype;
use gpu_core::Gpu;
use model::kv_tier::KvTier;
use model::ops::TierPolicy;
use model::paged::BlockTable;
use qwen35moe::config::Qwen35Config;
use qwen35moe::gguf_load::{held_tiers, resident_config, source};
use qwen35moe::import::testing::write_kquant_gguf;
use qwen35moe::model::pipelines;
use qwen35moe::q8::Qwen35Q8;
use qwen35moe::serve::{Engine, EngineOptions};

/// The seed of the checkpoint's random weights.
const WEIGHT_SEED: u64 = 0x4B51_C0DE;

/// How the shared expert of layer 1 is stored beside the routed experts it joins.
#[derive(Clone, Copy)]
enum Shared {
    /// At the routed experts' own formats: it rides in their banks.
    WithTheRoutedExperts,
    /// `gate` in another block format than the routed `gate`: it is held on its own.
    GateAtAnotherFormat,
}

/// The block format of each GGUF tensor. Layer 0 is a Q4_K_M's usual mix (Q4_K linears and gate/up experts, Q5_K
/// `ssm_out` and down experts, a Q8_0 `attn_gate`, an fp32 `ssm_beta`); layer 1 has a Q6_K `attn_v` and down
/// experts, which hold at int8; the embedding is Q8_0 and the head Q6_K.
fn format_of(shared: Shared, name: &str) -> GgmlType {
    match name {
        "token_embd.weight" => GgmlType::Q8_0,
        "output.weight" => GgmlType::Q6K,
        "blk.0.attn_gate.weight" => GgmlType::Q8_0,
        "blk.0.ssm_alpha.weight" | "blk.0.ssm_out.weight" | "blk.0.ffn_down_exps.weight" | "blk.0.ffn_down_shexp.weight" | "blk.1.attn_output.weight" => GgmlType::Q5K,
        "blk.1.attn_v.weight" | "blk.1.ffn_down_exps.weight" | "blk.1.ffn_down_shexp.weight" => GgmlType::Q6K,
        "blk.1.ffn_gate_shexp.weight" if matches!(shared, Shared::GateAtAnotherFormat) => GgmlType::Q8_0,
        "blk.0.ssm_beta.weight" => GgmlType::F32,
        n if n.ends_with("_exps.weight") || n.ends_with("_shexp.weight") => GgmlType::Q4K,
        n if ["attn_qkv", "ssm_out", "attn_q.", "attn_k.", "attn_output"].iter().any(|leaf| n.contains(leaf)) => GgmlType::Q4K,
        _ => GgmlType::F32,
    }
}

/// The tier a device that runs the packed int8 dot holds the tensor `gguf` stored as `ty` at. The Gated DeltaNet
/// `out_proj` regroups its columns by value head, which splits a K-quant super-block (a head is narrower than one), so
/// its blocks cannot be lent and it is held at int8 from its decoded values.
fn held_as(gguf: &str, ty: GgmlType) -> Dtype {
    if gguf == "blk.0.ssm_out.weight" && ty != GgmlType::F32 {
        return Dtype::I8;
    }
    match ty {
        GgmlType::F32 => Dtype::F32,
        GgmlType::Q4K => Dtype::Q4K,
        GgmlType::Q5K => Dtype::Q8K,
        _ => Dtype::I8,
    }
}

/// Every quantizable leaf of the checkpoint: its brain name and the GGUF tensor that stores it.
fn leaves() -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = vec![("tok.weight".into(), "token_embd.weight".into()), ("lm_head.weight".into(), "output.weight".into())];
    for (leaf, gguf) in [
        ("linear_attn.in_proj_qkv", "attn_qkv"),
        ("linear_attn.in_proj_z", "attn_gate"),
        ("linear_attn.in_proj_a", "ssm_alpha"),
        ("linear_attn.in_proj_b", "ssm_beta"),
        ("linear_attn.out_proj", "ssm_out"),
    ] {
        v.push((format!("blocks.0.{leaf}.weight"), format!("blk.0.{gguf}.weight")));
    }
    for (leaf, gguf) in [("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")] {
        v.push((format!("blocks.1.self_attn.{leaf}.weight"), format!("blk.1.{gguf}.weight")));
    }
    for l in 0..2 {
        for proj in ["gate", "up", "down"] {
            v.push((Qwen35Q8::bank_name(l, proj), format!("blk.{l}.ffn_{proj}_exps.weight")));
            v.push((Qwen35Q8::shared_leaf(l, proj), format!("blk.{l}.ffn_{proj}_shexp.weight")));
        }
    }
    v
}

struct Checkpoint {
    path: String,
    mg: MmapGguf,
    cfg: Qwen35Config,
    shared: Shared,
}

impl Checkpoint {
    fn write(tag: &str, shared: Shared) -> Checkpoint {
        let path = std::env::temp_dir().join(format!("brain-qwen35moe-kquant-{tag}-{}.gguf", std::process::id())).to_string_lossy().into_owned();
        write_kquant_gguf(&path, WEIGHT_SEED, &|name| format_of(shared, name));
        let mg = MmapGguf::open(&path).unwrap();
        let cfg = resident_config(&mg, 64).unwrap();
        Checkpoint { path, mg, cfg, shared }
    }
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        std::fs::remove_file(&self.path).ok();
    }
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

fn prompt(cfg: &Qwen35Config, seed: u64, n: usize) -> Vec<u32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| (r.next_u64() % cfg.vocab as u64) as u32).collect()
}

/// The policy reads each tensor's stored format, and a leaf's tier is its format's - the expert banks and the
/// shared expert by their own names, the shared expert as an explicit rule.
fn assert_policy_is_the_stored_formats(ck: &Checkpoint) -> TierPolicy {
    let policy = held_tiers(&ck.mg, &ck.cfg).unwrap();
    for (brain, gguf) in leaves() {
        let leaf = if brain.ends_with(".bank") { Qwen35Q8::bank_leaf(brain.split('.').nth(1).unwrap().parse().unwrap(), brain.split('.').nth(4).unwrap()) } else { brain.clone() };
        assert_eq!(policy.want(&leaf), held_as(&gguf, format_of(ck.shared, &gguf)), "{brain} (stored in {gguf})");
    }
    policy
}

/// What the engine holds for every quantizable leaf, against the stored formats, on this device.
fn assert_engine_holds_the_stored_formats(ck: &Checkpoint, engine: &Engine) {
    let native = engine.gpu().caps().numeric.int8_dot;
    let held = engine.held_tiers();
    for (brain, gguf) in leaves() {
        let stored = held_as(&gguf, format_of(ck.shared, &gguf));
        let got = held.get(&brain).copied();
        if native {
            assert_eq!(got, Some(stored), "{brain} (stored in {gguf}) is held as stored on a device with the packed int8 dot");
        } else {
            assert!(got.is_none_or(|t| t == Dtype::F32), "{brain} is promoted to fp32 on a device without the packed int8 dot, held as {got:?}");
        }
    }
}

fn engine(gpu: &Gpu, ck: &Checkpoint, tier: TierPolicy) -> Engine {
    let src = source(&ck.mg, &ck.cfg).unwrap();
    Engine::from_source_on_parent(gpu, ck.cfg.clone(), &src, EngineOptions::new(64, 3).with_tier(tier).with_kv_tier(KvTier::F32).with_prefill_chunk(7).with_gemm_precision(GemmPrecision::Fp32Reference))
}

/// The prompts' last hidden states, then four batched decode steps' top logits.
fn run(e: &mut Engine, prompts: &[Vec<u32>]) -> (Vec<Vec<f32>>, Vec<f32>) {
    let mut tables: Vec<BlockTable> = prompts.iter().map(|_| BlockTable::new()).collect();
    let hidden: Vec<Vec<f32>> = prompts.iter().zip(&mut tables).map(|(p, t)| e.prefill(t, p)).collect();
    let mut toks: Vec<u32> = vec![3, 5];
    let mut tops = Vec::new();
    for _ in 0..4 {
        let step = e.forward_batched_topk(&mut tables.iter_mut().collect::<Vec<_>>(), &toks, 1);
        tops.extend(step.iter().map(|row| row[0].1));
        toks = step.iter().map(|row| row[0].0).collect();
    }
    for t in &mut tables {
        e.release_table(t);
    }
    (hidden, tops)
}

fn serves_as_stored(tag: &str, shared: Shared, shared_in_bank: bool) {
    let gpu = gpu_core::testgpu::dev(pipelines());
    let ck = Checkpoint::write(tag, shared);
    let policy = assert_policy_is_the_stored_formats(&ck);
    assert_eq!(Qwen35Q8::shared_in_banks(&ck.cfg, &policy), shared_in_bank, "the shared expert joins the routed banks exactly where it is stored at their tier");

    let mut stored = engine(&gpu, &ck, policy);
    assert_engine_holds_the_stored_formats(&ck, &stored);
    // The reference: fp32 arithmetic on the values the file stores.
    let mut reference = engine(&gpu, &ck, TierPolicy::uniform(Dtype::F32));
    let prompts = [prompt(&ck.cfg, 7, 13), prompt(&ck.cfg, 8, 9)];
    let ((got_h, got_top), (want_h, want_top)) = (run(&mut stored, &prompts), run(&mut reference, &prompts));
    for (row, (g, w)) in got_h.iter().zip(&want_h).enumerate() {
        let e = rel_l2(g, w);
        assert!(e < 1e-2, "prompt {row}: the last hidden differs from the stored model's by {e:e} (relative L2)");
    }
    let e = rel_l2(&got_top, &want_top);
    assert!(e < 1e-2, "the decoded top logits differ from the stored model's by {e:e} (relative L2)");
}

#[brain_testutil::test]
fn a_k_quant_gguf_is_held_as_stored_and_computes_the_stored_model() {
    serves_as_stored("aligned", Shared::WithTheRoutedExperts, true);
}

#[brain_testutil::test]
fn a_shared_expert_stored_at_another_format_is_held_on_its_own_as_stored() {
    serves_as_stored("mixed-shared", Shared::GateAtAnotherFormat, false);
}

/// The control the assertions above are measured against: the uniform int8 policy this model used to default to
/// holds every K-quant tensor at int8, which is not what the file stores.
#[brain_testutil::test]
fn uniform_int8_would_re_encode_the_k_quant_tensors() {
    let gpu = gpu_core::testgpu::dev(pipelines());
    if !gpu.caps().numeric.int8_dot {
        return brain_testutil::skip_unavailable("no packed int8 dot on this device");
    }
    let ck = Checkpoint::write("control", Shared::WithTheRoutedExperts);
    let e = engine(&gpu, &ck, TierPolicy::uniform(Dtype::I8));
    assert_eq!(e.held_tiers().get(&Qwen35Q8::bank_name(0, "gate")), Some(&Dtype::I8), "uniform int8 holds a Q4_K bank as int8");
    assert_ne!(held_as("blk.0.ffn_gate_exps.weight", format_of(ck.shared, "blk.0.ffn_gate_exps.weight")), Dtype::I8);
}

/// The planner charges a K-quant tensor at its own width: the stored policy is lighter than uniform int8, which is
/// lighter than fp32, and each routed expert of a K-quant bank is exactly what `Weight::bytes_for` says one matrix holds.
#[brain_testutil::test]
fn the_planner_charges_each_tensor_at_the_tier_it_is_held_at() {
    let ck = Checkpoint::write("planner", Shared::WithTheRoutedExperts);
    let stored = held_tiers(&ck.mg, &ck.cfg).unwrap();
    let bytes = |policy: &TierPolicy| qwen35moe::serve::weight_bytes(&ck.cfg, policy);
    let (as_stored, int8, f32) = (bytes(&stored), bytes(&TierPolicy::uniform(Dtype::I8)), bytes(&TierPolicy::uniform(Dtype::F32)));
    assert!(as_stored < int8 && int8 < f32, "as stored {as_stored} < int8 {int8} < fp32 {f32}");
    // Layer 0's routed gate bank is Q4_K: held at int8 instead (the shared expert keeps its own rule's Q4_K) it
    // costs the difference of one expert's int8 and Q4_K rows, per expert.
    let (ff, d, experts) = (ck.cfg.moe_intermediate_size as usize, ck.cfg.d_model as usize, ck.cfg.n_experts as u64);
    let narrower = model::ops::Weight::bytes_for(Dtype::I8, ff, d) - model::ops::Weight::bytes_for(Dtype::Q4K, ff, d);
    let gate_at_int8 = stored.clone().with(&[&Qwen35Q8::bank_leaf(0, "gate")], Dtype::I8);
    assert_eq!(bytes(&gate_at_int8) - as_stored, narrower * experts, "each routed expert of a Q4_K bank is charged at Q4_K rows, not int8's");
}

/// An engine over `ck` held as stored that prefills `chunk` rows at a time.
fn engine_chunked(gpu: &Gpu, ck: &Checkpoint, chunk: u32) -> Engine {
    let src = source(&ck.mg, &ck.cfg).unwrap();
    let opts = EngineOptions::new(1024, 3).with_tier(held_tiers(&ck.mg, &ck.cfg).unwrap()).with_kv_tier(KvTier::F32).with_prefill_chunk(chunk).with_gemm_precision(GemmPrecision::Fp32Reference);
    Engine::from_source_on_parent(gpu, ck.cfg.clone(), &src, opts)
}

/// The kernels one prefill of `n` tokens ran, with their device milliseconds and launches.
fn prefill_kernels(e: &mut Engine, ck: &Checkpoint, n: usize) -> Vec<(String, f64, u64)> {
    let mut table = BlockTable::new();
    let tokens = prompt(&ck.cfg, 11, n);
    e.prefill(&mut table, &tokens);
    e.release_table(&mut table);
    e.gpu().poll_wait();
    assert!(e.gpu().set_kernel_timing(true), "the engine's device times its kernels");
    e.gpu().reset_kernel_times();
    let mut table = BlockTable::new();
    e.prefill(&mut table, &tokens);
    e.gpu().poll_wait();
    e.release_table(&mut table);
    e.gpu().kernel_times().unwrap_or_default()
}

/// A prefill chunk wide enough for the grouped product on any device (the WGSL reference's crossover) runs the K-quant
/// banks through it: each weight group decoded once for up to eight slots of its expert, none gathered per slot.
#[brain_testutil::test]
fn a_prefill_chunk_runs_the_k_quant_banks_grouped_by_expert() {
    let gpu = gpu_core::testgpu::dev(pipelines());
    if !gpu.caps().numeric.int8_dot {
        return brain_testutil::skip_unavailable("no packed int8 dot on this device (the K-quant banks are promoted to fp32)");
    }
    if !gpu.set_kernel_timing(true) {
        return brain_testutil::skip_unavailable("the backend cannot name the kernels it ran");
    }
    let ck = Checkpoint::write("grouped", Shared::WithTheRoutedExperts);
    let rows = model::moe_kq::REFERENCE_GROUPED_MIN_ROWS as usize;
    let ran: Vec<String> = prefill_kernels(&mut engine_chunked(&gpu, &ck, rows as u32), &ck, rows).into_iter().map(|(name, _, _)| name).collect();
    assert!(ran.iter().any(|name| name.contains("kq") && name.contains("grouped")), "no grouped K-quant product ran: {ran:?}");
    assert!(!ran.iter().any(|name| name.contains("moe_kq_gemv_gather")), "a K-quant bank was gathered per slot at {rows} rows: {ran:?}");
}

/// Device time of the routed experts' kernels in one prefill of 128 and 512 tokens over the synthetic Q4_K_M mix
/// (`#[ignore]`d: a measurement, not a gate; `--ignored --nocapture`).
#[brain_testutil::test]
#[ignore = "a measurement on a card; run explicitly with --ignored --nocapture"]
fn measure_the_k_quant_banks_at_prefill() {
    let gpu = gpu_core::testgpu::dev(pipelines());
    if !gpu.set_kernel_timing(true) {
        return brain_testutil::skip_unavailable("the backend cannot time kernels");
    }
    let ck = Checkpoint::write("measure", Shared::WithTheRoutedExperts);
    println!("experts {} x [{}, {}] top-{}", ck.cfg.n_experts, ck.cfg.moe_intermediate_size, ck.cfg.d_model, ck.cfg.top_k);
    for rows in [128usize, 512] {
        let mut e = engine_chunked(&gpu, &ck, rows as u32);
        let mut best: Vec<(String, f64, u64)> = Vec::new();
        for _ in 0..3 {
            let got = prefill_kernels(&mut e, &ck, rows);
            if best.is_empty() || got.iter().map(|r| r.1).sum::<f64>() < best.iter().map(|r| r.1).sum::<f64>() {
                best = got;
            }
        }
        let total: f64 = best.iter().map(|r| r.1).sum();
        let experts: Vec<_> = best.iter().filter(|(name, _, _)| name.contains("moe_kq") || name.contains("quant_group_sum") || name.contains("moe_route")).collect();
        println!("prefill {rows}: device {total:.3} ms, K-quant expert kernels {:.3} ms", experts.iter().map(|r| r.1).sum::<f64>());
        for (name, ms, calls) in experts {
            println!("  {name:<48} {ms:>8.3} ms {calls:>5} calls");
        }
    }
}
