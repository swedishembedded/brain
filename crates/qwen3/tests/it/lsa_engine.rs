// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Latent sparse attention in the Qwen3 serving engine on the real Qwen3-0.6B
//! checkpoint (skipped when the model store does not hold it or the device
//! cannot run the workgroup-cooperative LSA kernels).
//!
//! Swedish Embedded AB implements long-context serving whose attention reads
//! a bounded set of keys per token for its clients. If your team needs
//! expertise in sparse attention for production LLM serving, you can procure
//! our services by sending an email to info@swedishembedded.com.

use data::rng::Lcg;
use model::lsa::indexer::{IndexGeometry, Indexer};
use model::lsa::LsaConfig;
use qwen3::serve::Engine;

const BLOCK: u32 = 16;
const MAX_PREFILL: u32 = 512;

/// The tests take turns on the device: each holds several engines of the
/// model, and run together they outgrow a 24 GiB card.
fn device() -> std::sync::MutexGuard<'static, ()> {
    static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    DEVICE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Whether the test device runs the LSA kernels, which are
/// workgroup-cooperative; a backend without workgroup barriers refuses them.
pub(crate) fn lsa_runs_here() -> bool {
    let runs = gpu_core::testgpu::dev(&[]).caps().workgroup_reductions;
    if !runs {
        brain_testutil::skip_unavailable("LSA: this backend does not run workgroup-barrier kernels (GPU-only)");
    }
    runs
}

fn checkpoint() -> Option<String> {
    if !lsa_runs_here() {
        return None;
    }
    let dir = brain_testutil::model_dir("Qwen/Qwen3-0.6B").unwrap_or_default();
    // The upstream safetensors load as they are; a checkout holding only a
    // converted file loads that.
    let d = std::path::Path::new(&dir);
    let upstream = d.join("model.safetensors").exists() || d.join("model.safetensors.index.json").exists();
    let brain_file = d.join("model.brain.safetensors");
    if !upstream && brain_file.exists() {
        return Some(brain_file.to_string_lossy().into_owned());
    }
    if !d.join("config.json").exists() {
        brain_testutil::skip(&format!("Qwen/Qwen3-0.6B is not in the model store ({dir})"));
        return None;
    }
    Some(dir)
}

fn engine(path: &str, max_tokens: u32) -> Engine {
    let (cfg, src) = qwen3::open_checkpoint(path).expect("open Qwen3-0.6B");
    let mbt = max_tokens.div_ceil(BLOCK);
    Engine::from_source_tier(cfg, &*src, BLOCK, 2 * mbt + 8, 2, mbt, MAX_PREFILL, false, qwen3::Dtype::F32)
}

fn geometry(path: &str) -> IndexGeometry {
    let (c, _) = qwen3::open_checkpoint(path).expect("open Qwen3-0.6B");
    IndexGeometry { n_layers: c.n_layers as usize, n_heads: c.n_heads as usize, n_kv_heads: c.n_kv_heads as usize, head_dim: c.head_dim as usize, rope_base: c.rope_theta }
}

/// A prompt of ordinary tokens (ids below 20k are mostly word pieces).
fn prompt(rng: &mut Lcg, n: usize) -> Vec<u32> {
    (0..n).map(|_| 200 + rng.next_u32() % 20_000).collect()
}

/// With a budget past the context every bucket is picked and every key
/// expanded, so the sparse engine reads exactly the dense engine's keys: its
/// greedy continuation must be the dense one, through prefill (three closed
/// cluster blocks, chunks cut at block boundaries) and decode (index pages
/// built as blocks close mid-generation).
#[brain_testutil::test]
fn a_budget_past_the_context_generates_what_dense_attention_does() {
    let _device = device();
    let Some(path) = checkpoint() else { return };
    let mut rng = Lcg::random();
    let p = prompt(&mut rng, 3 * 512 + 500);
    let new = 24;
    let dense = engine(&path, 4096).generate_greedy(std::slice::from_ref(&p), new, None);

    let cfg = LsaConfig { top_p: 1024, top_k: 4096, ..LsaConfig::default() };
    let indexer = Indexer::random(cfg, geometry(&path), rng.next_u64()).unwrap();
    let mut sparse_engine = engine(&path, 4096);
    sparse_engine.set_lsa(&indexer).unwrap();
    // Every prefill chunk sparse, whatever the measured crossover.
    sparse_engine.set_lsa_dense_until(0);
    let sparse = sparse_engine.generate_greedy(std::slice::from_ref(&p), new, None);
    let stats = sparse_engine.lsa_stats().unwrap();
    println!("dense  {:?}\nsparse {:?}\n{stats:?}", dense[0], sparse[0]);
    assert!(stats.pages_built >= 4, "a 2036-token prompt plus {new} tokens closes four cluster blocks; {} pages were built", stats.pages_built);
    assert_eq!(sparse, dense, "every-key sparse attention diverged from dense attention");
    // Every row of every layer read sparsely and, past the context, selected
    // every key dense attention would have read.
    let layers = geometry(&path).n_layers as u64;
    assert_eq!(stats.dense_rows, 0);
    assert!(stats.reads.rows >= layers * (p.len() as u64 + new as u64 - 1), "{} rows read", stats.reads.rows);
    assert_eq!(stats.reads.selected_keys, stats.reads.causal_keys, "a budget past the context selects every causal key");
}

/// Over the served default, an int8 KV cache, a budget past the context is
/// as accurate as the dense int8 engine: measured against the f32-KV dense
/// engine, both carry the int8 quantisation error (~5e-2 on the last hidden
/// state) and the sparse read adds none of its own (the two int8 paths reduce
/// the same dequantised values in different orders, ~1e-2 apart).
#[brain_testutil::test]
fn an_int8_kv_cache_reads_sparsely_as_accurately_as_dense() {
    let _device = device();
    let Some(path) = checkpoint() else { return };
    let mut rng = Lcg::random();
    let p = prompt(&mut rng, 3 * 512 + 200);
    let int8_engine = |path: &str| {
        let (cfg, src) = qwen3::open_checkpoint(path).expect("open Qwen3-0.6B");
        let mbt = 4096u32.div_ceil(BLOCK);
        Engine::from_source_tier(cfg, &*src, BLOCK, 2 * mbt + 8, 2, mbt, MAX_PREFILL, true, qwen3::Dtype::F32)
    };
    let hidden = |e: &mut Engine| {
        let mut table = model::paged::BlockTable::new();
        e.prefill_for_perf(&mut table, &p)
    };
    let reference = hidden(&mut engine(&path, 4096));
    let dense = hidden(&mut int8_engine(&path));
    let mut sparse = int8_engine(&path);
    sparse.set_lsa(&Indexer::random(LsaConfig { top_p: 1024, top_k: 4096, ..LsaConfig::default() }, geometry(&path), rng.next_u64()).unwrap()).unwrap();
    sparse.set_lsa_dense_until(0);
    let got = hidden(&mut sparse);
    let rel = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / b.iter().map(|y| y * y).sum::<f32>()).sqrt();
    let (dense_err, sparse_err) = (rel(&dense, &reference), rel(&got, &reference));
    println!("int8 KV against f32 KV: dense {dense_err:.2e}, every-key sparse {sparse_err:.2e}; sparse vs dense int8 {:.2e}", rel(&got, &dense));
    assert!(sparse_err <= 1.5 * dense_err.max(1e-6), "int8 sparse attention ({sparse_err}) strays further from f32 than dense int8 ({dense_err})");
}

/// The sparse path is the one running: over the same prompt the last hidden
/// state agrees with dense attention at a budget past the context, and moves
/// away from it when the budget reads only a few long-range keys.
#[brain_testutil::test]
fn the_budget_decides_what_prefill_reads() {
    let _device = device();
    let Some(path) = checkpoint() else { return };
    let mut rng = Lcg::random();
    let p = prompt(&mut rng, 4 * 512 + 300);
    let hidden = |e: &mut Engine| {
        let mut table = model::paged::BlockTable::new();
        e.prefill_for_perf(&mut table, &p)
    };
    let dense = hidden(&mut engine(&path, 4096));
    let geo = geometry(&path);
    let rel = |a: &[f32]| (a.iter().zip(&dense).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / dense.iter().map(|y| y * y).sum::<f32>()).sqrt();
    let mut sparse_err = |top_p: usize, top_k: usize| {
        let mut e = engine(&path, 4096);
        e.set_lsa(&Indexer::random(LsaConfig { top_p, top_k, ..LsaConfig::default() }, geo, rng.next_u64()).unwrap()).unwrap();
        e.set_lsa_dense_until(0);
        rel(&hidden(&mut e))
    };
    let (full_err, tiny_err) = (sparse_err(1024, 4096), sparse_err(2, 8));
    println!("relative error of the last hidden state: full budget {full_err:.2e}, 8-key budget {tiny_err:.2e}");
    assert!(full_err < 1e-3, "a budget past the context should reproduce dense attention: {full_err}");
    assert!(tiny_err > 10.0 * full_err.max(1e-6), "an 8-key budget changed nothing ({tiny_err}): the sparse path is not running");
}

/// Past the native context the engine rotates under YaRN; the index
/// un-rotates by the engine's own frequency table, so a budget past the
/// context still reproduces dense attention.
#[brain_testutil::test]
fn yarn_positions_read_sparsely_like_dense() {
    let _device = device();
    let Some(path) = checkpoint() else { return };
    let mut rng = Lcg::random();
    let p = prompt(&mut rng, 3 * 512 + 100);
    let yarn_engine = |path: &str| {
        let (mut cfg, src) = qwen3::open_checkpoint(path).expect("open Qwen3-0.6B");
        cfg.rope_scaling = Some(model::rope_scaling::RopeScaling::Yarn(model::yarn::YarnConfig::new(2.0, cfg.max_position_embeddings)));
        let mbt = 4096u32.div_ceil(BLOCK);
        Engine::from_source_tier(cfg, &*src, BLOCK, 2 * mbt + 8, 2, mbt, MAX_PREFILL, false, qwen3::Dtype::F32)
    };
    let hidden = |e: &mut Engine| {
        let mut table = model::paged::BlockTable::new();
        e.prefill_for_perf(&mut table, &p)
    };
    let dense = hidden(&mut yarn_engine(&path));
    let mut sparse = yarn_engine(&path);
    sparse.set_lsa(&Indexer::random(LsaConfig { top_p: 1024, top_k: 4096, ..LsaConfig::default() }, geometry(&path), rng.next_u64()).unwrap()).unwrap();
    sparse.set_lsa_dense_until(0);
    let got = hidden(&mut sparse);
    let rel = (got.iter().zip(&dense).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / dense.iter().map(|y| y * y).sum::<f32>()).sqrt();
    println!("YaRN x2, every-key sparse vs dense: relative error {rel:.2e}");
    assert!(rel < 1e-3, "sparse attention under YaRN differs from dense by {rel}");
}

/// The engine measures where sparse attention starts to pay: prefill chunks
/// below that position read densely, which there is exact, so a short prompt
/// reproduces dense attention bit for bit even at an 8-key budget.
#[brain_testutil::test]
fn chunks_below_the_measured_crossover_read_densely() {
    let _device = device();
    let Some(path) = checkpoint() else { return };
    let mut rng = Lcg::random();
    let mut e = engine(&path, 4096);
    e.set_lsa(&Indexer::random(LsaConfig { top_p: 2, top_k: 8, ..LsaConfig::default() }, geometry(&path), rng.next_u64()).unwrap()).unwrap();
    let crossover = e.lsa_dense_until();
    println!("measured crossover: prefill chunks ending at or below {crossover} read densely");
    if crossover < 1024 {
        brain_testutil::skip_unavailable("sparse attention wins from the first measured position on this device");
        return;
    }
    let p = prompt(&mut rng, crossover.min(2048) as usize);
    let hidden = |e: &mut Engine| {
        let mut table = model::paged::BlockTable::new();
        e.prefill_for_perf(&mut table, &p)
    };
    let dense = hidden(&mut engine(&path, 4096));
    assert_eq!(hidden(&mut e), dense, "a prompt below the crossover must read densely");
    let stats = e.lsa_stats().unwrap();
    assert_eq!((stats.dense_rows, stats.reads.rows, stats.pages_built), (p.len() as u64, 0, 0), "dense chunks neither read nor index: {stats:?}");
}

/// The tree on the real model: two levels of node pages grow over a long
/// prompt's index as prefill reaches each page end. With beams that keep
/// every node bucket the prefill reads exactly what the flat index reads
/// (the last hidden state bit for bit); with narrow beams it prunes - reads
/// otherwise - and stays a valid read.
#[brain_testutil::test]
fn the_tree_prefills_like_the_flat_index_at_a_full_beam() {
    let _device = device();
    let Some(path) = checkpoint() else { return };
    let mut rng = Lcg::random();
    let p = prompt(&mut rng, 8 * 512 + 300);
    let hidden = |indexer: &Indexer| {
        let mut e = engine(&path, 8192);
        e.set_lsa(indexer).unwrap();
        e.set_lsa_dense_until(0);
        let mut table = model::paged::BlockTable::new();
        let h = e.prefill_for_perf(&mut table, &p);
        let reads = e.lsa_stats().unwrap().reads;
        (h, reads)
    };
    let cfg = LsaConfig { top_p: 24, top_k: 256, ..LsaConfig::default() };
    let flat = Indexer::random(cfg, geometry(&path), rng.next_u64()).unwrap();
    let tree = |beams: Vec<usize>| Indexer { tree: Some(model::lsa::tree::TreeConfig { node_bucket_size: 4, node_cluster_block: vec![64, 16], beam_width: beams, start_nodes: None, page_size: 1024, growth_buckets: 64 }), ..flat.clone() };
    let (flat_h, flat_reads) = hidden(&flat);
    let (full_h, full_reads) = hidden(&tree(vec![1024, 1024]));
    assert_eq!(full_h, flat_h, "a full beam must prefill exactly as the flat index does");
    assert_eq!(full_reads, flat_reads);
    let (narrow_h, narrow_reads) = hidden(&tree(vec![2, 2]));
    let rel = (narrow_h.iter().zip(&flat_h).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / flat_h.iter().map(|b| b * b).sum::<f32>()).sqrt();
    println!("narrow beam against flat: last hidden state relative difference {rel:.3e}; keys read {} against {}", narrow_reads.selected_keys, flat_reads.selected_keys);
    assert!(narrow_h.iter().all(|x| x.is_finite()));
    assert!(rel > 0.0, "a 2-wide beam read exactly what the flat index reads: nothing was pruned");
}
