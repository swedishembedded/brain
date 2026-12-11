// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for measuring where a quantized sparse-MoE decoder spends its time on the
// GPUs a team already owns for its clients. If your team needs expertise in roofline-driven inference optimization
// then you can procure our services by sending an email to info@swedishembedded.com.

//! The real four-layer slice held in the official "Q4_K" GGUF release's mix of encodings, quantized in memory by the
//! engine's own block encoders, and measured on one card: the deployment's kernels at the deployment's shapes (256
//! experts top-8 of width 512, 256-wide QSA heads, GDN 16 key / 32 value heads).
//!
//! The mix is `tests/fixtures/gguf-q4k-tensors.tsv`'s: every routed expert Q4_K; the shared expert, the attention and
//! GDN projections (except `in_proj_a`/`in_proj_b`), the PLE key and value, the attention gated residual, the embedding
//! and the head Q8_0; the MLP and model-level gated residuals, `in_proj_a`/`in_proj_b` and the indexer projections
//! BF16; routers, the shared-expert gate and every vector F32. Host reads (`Weights::read`, the PLE rows) are the
//! slice's own, so this is a measurement fixture, not a parity one.
//!
//! `measure_the_release_mix_on_one_card` prints wall rates for decode at batch 1, 4 and 16 and a 512-token prefill, and a
//! per-kernel device table of each (`--ignored --nocapture`).

use std::collections::HashMap;
use std::time::Instant;

use checkpoint::gguf::{BlockLayout, GgmlType};
use checkpoint::gguf_write::TensorOut;
use checkpoint::TensorSource;
use gpu_core::select::Dtype;
use qwen4exp::device::{DeviceState, Qwen4Device};
use qwen4exp::manifest::{Layout, Manifest, Site, Trainability};
use qwen4exp::weights::Weights;

/// The encoding the official Q4_K release stores canonical linear `name` in; `None` for a tensor the device reads as
/// f32 or BF16 from the slice as it is.
fn release_type(name: &str) -> Option<GgmlType> {
    let bf16 = ["mlp_hyper_connection.", "hyper_connection_mixer.", "linear_attn.in_proj_a.", "linear_attn.in_proj_b.", "self_attn.indexer."];
    if name.contains(".mlp.experts.") {
        Some(GgmlType::Q4K)
    } else if name.ends_with("router.weight") || name.ends_with("shared_expert_gate.weight") || bf16.iter().any(|p| name.contains(p)) {
        None
    } else {
        Some(GgmlType::Q8_0)
    }
}

/// The slice's weights with every linear of [`release_type`] lent as stored blocks of that type.
pub(super) struct ReleaseMix {
    slice: qwen4exp::import::Qwen4Source,
    blocks: HashMap<String, (GgmlType, Vec<u8>)>,
    /// Canonical names the release stores as F32 although the slice holds them BF16.
    f32_linears: Vec<String>,
}

impl ReleaseMix {
    /// The mix over `slice`. The engine's Q4_K encoder (a fitted search per 32-element group) takes hours over the slice's
    /// 3.2G expert weights, so a timing run may encode only the first `distinct` experts of each layer and projection
    /// and lend expert `x` the codes of expert `x % distinct` (`--param release-mix-distinct-experts=N`): routing, shapes
    /// and bytes moved stay the release's, only the experts' values repeat. The blocks are kept in the GGUF file `cache`
    /// names when one is given (`--param release-mix-cache=PATH`): read from it when it exists, written to it otherwise.
    fn new(cfg: &qwen4exp::Qwen4Config, slice: qwen4exp::import::Qwen4Source, cache: Option<&std::path::Path>, distinct: usize) -> ReleaseMix {
        let manifest = Manifest::from_config(cfg, Layout::Bf16).unwrap_or_else(|e| panic!("{e}"));
        let linears: Vec<_> = manifest
            .entries()
            .iter()
            .filter(|e| matches!(e.site, Site::Global | Site::Layer(_)) && matches!(e.trainability, Trainability::Dense | Trainability::Expert | Trainability::Embedding) && e.shape.len() == 2)
            .collect();
        let f32_linears = linears.iter().map(|e| &e.canonical).filter(|n| n.ends_with("router.weight") || n.ends_with("shared_expert_gate.weight")).cloned().collect();
        let quantized = linears.iter().filter_map(|e| release_type(&e.canonical).map(|ty| (*e, ty)));
        let t = Instant::now();
        let blocks: HashMap<String, (GgmlType, Vec<u8>)> = match cache.filter(|p| p.exists()) {
            Some(path) => {
                let file = checkpoint::gguf::MmapGguf::open(&path.to_string_lossy()).unwrap_or_else(|e| panic!("{e}"));
                quantized
                    .map(|(e, ty)| {
                        let (layout, bytes) = file.raw_blocks(&e.canonical).unwrap_or_else(|| panic!("{}: {} lacks {}", path.display(), e.canonical, ty.name()));
                        assert_eq!(layout.ty, ty, "{}: {} is stale", path.display(), e.canonical);
                        (e.canonical.clone(), (ty, bytes.into_owned()))
                    })
                    .collect()
            }
            None => {
                // `blocks.{l}.mlp.experts.{x}.{proj}.weight` past the first `distinct` experts takes expert `x % distinct`'s.
                let lent = |name: &str| -> Option<String> {
                    let (head, tail) = name.split_once(".mlp.experts.")?;
                    let (x, proj) = tail.split_once('.')?;
                    let x: usize = x.parse().ok()?;
                    (x >= distinct).then(|| format!("{head}.mlp.experts.{}.{proj}", x % distinct))
                };
                let (own, lend): (Vec<_>, Vec<_>) = quantized.partition(|(e, _)| lent(&e.canonical).is_none());
                let mut blocks: HashMap<String, (GgmlType, Vec<u8>)> = own
                    .into_iter()
                    .map(|(e, ty)| {
                        let values = slice.read(&e.canonical, 0, e.numel()).unwrap_or_else(|err| panic!("{err}"));
                        (e.canonical.clone(), (ty, checkpoint::quant::quantize_par(ty.id(), &values).unwrap_or_else(|err| panic!("{}: {err}", e.canonical))))
                    })
                    .collect();
                for (e, _) in lend {
                    let source = lent(&e.canonical).expect("a lent expert names its source");
                    let copy = blocks.get(&source).unwrap_or_else(|| panic!("{source} is not encoded")).clone();
                    blocks.insert(e.canonical.clone(), copy);
                }
                blocks
            }
        };
        let bytes: usize = blocks.values().map(|(_, b)| b.len()).sum();
        println!("release mix: {} tensors ({:.2} GB) in {:.1} s", blocks.len(), bytes as f64 / 1e9, t.elapsed().as_secs_f64());
        if let Some(path) = cache.filter(|p| !p.exists()) {
            let tensors: Vec<TensorOut> = blocks.iter().map(|(name, (ty, data))| TensorOut { name: name.clone(), shape: vec![slice.numel(name).unwrap_or_else(|e| panic!("{e}")) as usize], ty: ty.id(), data: data.clone() }).collect();
            checkpoint::gguf_write::write(&path.to_string_lossy(), &[], &tensors, 32).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        }
        ReleaseMix { slice, blocks, f32_linears }
    }
}

/// [`ReleaseMix`]'s stored view: the quantized tensors as blocks, everything else as the slice stores it.
struct MixView<'a> {
    inner: Box<dyn TensorSource + 'a>,
    blocks: &'a HashMap<String, (GgmlType, Vec<u8>)>,
}

impl TensorSource for MixView<'_> {
    fn with_tensor(&self, name: &str, f: &mut dyn FnMut(&[f32])) -> bool {
        self.inner.with_tensor(name, f)
    }
    fn with_tensor_chunks(&self, name: &str, max_elems: usize, f: &mut dyn FnMut(u64, &[f32])) -> bool {
        self.inner.with_tensor_chunks(name, max_elems, f)
    }
    fn with_tensor_range(&self, name: &str, start: usize, len: usize, f: &mut dyn FnMut(&[f32])) -> bool {
        self.inner.with_tensor_range(name, start, len, f)
    }
    fn numel(&self, name: &str) -> Option<usize> {
        self.inner.numel(name)
    }
    fn raw_blocks(&self, name: &str) -> Option<(BlockLayout, std::borrow::Cow<'_, [u8]>)> {
        match self.blocks.get(name) {
            Some((ty, bytes)) => Some((BlockLayout { ty: *ty, numel: self.inner.numel(name)? }, std::borrow::Cow::Borrowed(bytes))),
            None => self.inner.raw_blocks(name),
        }
    }
    fn packed_descriptor(&self, name: &str) -> Option<checkpoint::packed::TensorDescriptor> {
        if self.blocks.contains_key(name) {
            return None;
        }
        self.inner.packed_descriptor(name)
    }
    fn load_packed(&self, names: &[&str], req: &checkpoint::packed::LoadRequest<'_>, sink: &mut dyn checkpoint::packed::TensorSink) -> Result<Option<checkpoint::packed::LoadReport>, String> {
        if names.iter().any(|n| self.blocks.contains_key(*n)) {
            return Ok(None);
        }
        self.inner.load_packed(names, req, sink)
    }
}

impl Weights for ReleaseMix {
    fn numel(&self, name: &str) -> Result<u64, String> {
        self.slice.numel(name)
    }
    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
        Weights::read(&self.slice, name, start, len)
    }
    fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
        Weights::ple_rows(&self.slice, layer, rows)
    }
    fn stored(&self) -> Option<Box<dyn TensorSource + '_>> {
        Some(Box::new(MixView { inner: self.slice.stored()?, blocks: &self.blocks }))
    }
    fn stored_tier(&self, name: &str) -> Result<Dtype, String> {
        match self.blocks.get(name) {
            Some((ty, _)) => Ok(gguf::held_tier(*ty)),
            None if self.f32_linears.iter().any(|n| n == name) => Ok(Dtype::F32),
            None => self.slice.stored_tier(name),
        }
    }
}

fn argmax(row: &[f32]) -> u32 {
    row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).expect("a logits row")
}

/// Run `f` with per-kernel device timing on and print the table, largest first.
fn kernel_table<W: Weights>(model: &Qwen4Device<W>, label: &str, per: f64, f: impl FnOnce()) {
    let g = model.gpu();
    g.poll_wait();
    let timed = g.set_kernel_timing(true);
    g.reset_kernel_times();
    let t = Instant::now();
    f();
    g.poll_wait();
    let wall = t.elapsed().as_secs_f64() * 1e3;
    let rows = timed.then(|| g.kernel_times()).flatten();
    g.set_kernel_timing(false);
    let Some(mut rows) = rows else {
        println!("kernel table [{label}]: this backend cannot time kernels");
        return;
    };
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = rows.iter().map(|r| r.1).sum();
    let launches: u64 = rows.iter().map(|r| r.2).sum();
    println!("kernel table [{label}]: device {:.3} ms, wall {:.3} ms, {:.0} launches (per unit of {per})", total / per, wall / per, launches as f64 / per);
    for (name, ms, calls) in &rows {
        println!("  {name:<56} {:>9.3} ms {:>7.1} calls {:>5.1}%", ms / per, *calls as f64 / per, 100.0 * ms / total);
    }
}

/// The release mix over `slice` from the block cache `--param release-mix-cache=PATH` (with
/// `--param release-mix-distinct-experts=N` as it was written), or `None` (skipped by name) when no cache is named: encoding
/// it afresh takes hours.
pub(super) fn cached(cfg: &qwen4exp::Qwen4Config, slice: qwen4exp::import::Qwen4Source) -> Option<ReleaseMix> {
    let cache = std::path::PathBuf::from(brain_testutil::param("release-mix-cache", String::new()));
    if !cache.is_file() {
        brain_testutil::skip("no release-mix block cache named (--param release-mix-cache=PATH)");
        return None;
    }
    Some(ReleaseMix::new(cfg, slice, Some(&cache), brain_testutil::param("release-mix-distinct-experts", cfg.text.moe.num_experts)))
}

/// The deployment's encodings on the real slice: decode at batch 1, 4 and 16 and a 512-token prefill on one card, with
/// each one's per-kernel device table.
#[brain_testutil::test]
#[ignore = "a measurement (minutes on a card); run explicitly with --ignored --nocapture"]
fn measure_the_release_mix_on_one_card() {
    let Some((cfg, open)) = super::batch::real_slice() else { return };
    let cache = Some(brain_testutil::param("release-mix-cache", String::new())).filter(|p| !p.is_empty()).map(std::path::PathBuf::from);
    let distinct = brain_testutil::param("release-mix-distinct-experts", cfg.text.moe.num_experts);
    let weights = ReleaseMix::new(&cfg, open(), cache.as_deref(), distinct);
    let model = Qwen4Device::new(super::stored::gpu(), cfg.text.clone(), weights).unwrap_or_else(|e| panic!("{e}"));
    let held: u64 = model.held_bytes().iter().map(|(_, b)| b).sum();
    println!("held on {}: {:.2} GB {:?}", model.gpu().kind(), held as f64 / 1e9, model.held_bytes());
    let vocab = cfg.text.vocab_size as u32;
    let mut rng = data::rng::Lcg::random();
    let steps = 32usize;
    for batch in [1usize, 4, 16] {
        let mut states: Vec<DeviceState> = (0..batch).map(|_| model.fresh_state()).collect();
        let mut next: Vec<u32> = states.iter_mut().map(|s| argmax(&model.forward_last(s, &super::batch::ids(&mut rng, vocab, 32)).unwrap_or_else(|e| panic!("{e}")))).collect();
        let mut step = |next: &mut Vec<u32>| {
            let mut refs: Vec<&mut DeviceState> = states.iter_mut().collect();
            let tokens: Vec<[u32; 1]> = next.iter().map(|&t| [t]).collect();
            let tokens: Vec<&[u32]> = tokens.iter().map(|t| t.as_slice()).collect();
            *next = model.forward_last_batch(&mut refs, &tokens).unwrap_or_else(|e| panic!("{e}")).iter().map(|r| argmax(r)).collect();
        };
        step(&mut next);
        model.gpu().poll_wait();
        let t = Instant::now();
        for _ in 0..steps {
            step(&mut next);
        }
        let secs = t.elapsed().as_secs_f64();
        println!("release mix decode batch {batch}: {:.2} ms a step, {:.2} rows a second ({steps} steps)", 1e3 * secs / steps as f64, (steps * batch) as f64 / secs);
        kernel_table(&model, &format!("decode batch {batch}"), 8.0, || (0..8).for_each(|_| step(&mut next)));
    }
    let prompt = super::batch::ids(&mut rng, vocab, 512);
    model.forward_last(&mut model.fresh_state(), &prompt).unwrap_or_else(|e| panic!("{e}"));
    model.gpu().poll_wait();
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t = Instant::now();
        model.forward_last(&mut model.fresh_state(), &prompt).unwrap_or_else(|e| panic!("{e}"));
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("release mix prefill 512: {:.1} ms (best of 3), {:.0} rows a second", 1e3 * best, 512.0 / best);
    kernel_table(&model, "prefill 512", 1.0, || {
        model.forward_last(&mut model.fresh_state(), &prompt).unwrap_or_else(|e| panic!("{e}"));
    });
}
