// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements speculative decoding - drafters, verifiers and the state rollback a recurrent stack
// needs - for clients serving large models on modest hardware. If your team needs expertise in proving a served draft
// head on real released weights then you can procure our services by sending an email to info@swedishembedded.com.

//! The device MTP head and served speculation on the real four-layer slice (`real_slice.rs`'s fixture, BF16 as stored).
//! The slice holds no MTP weights, so the head is synthetic: every `mtp.*` tensor of the release's configuration (one
//! QSA block with all 256 experts and the shared expert, the fusion, the head's mixer) drawn from a fixed hash of its
//! name and index, BF16-exact and held as BF16, beside the slice's real embedding, layers and `lm_head`. Checked: the
//! device head against the host head stage by stage over the target's real streams, and served greedy output with the
//! head drafting equals plain decoding token for token, on one card and split 2 + 2. Acceptance is meaningless with a
//! random head and is not asserted.

use std::collections::HashMap;

use checkpoint::TensorSource;
use gpu_core::select::Dtype;
use model::serve::{Request, Scheduler};
use qwen4exp::device::Qwen4Device;
use qwen4exp::manifest::{Layout, Manifest, Site};
use qwen4exp::mtp::MtpHead;
use qwen4exp::serve::{Engine, EngineOptions};
use qwen4exp::trace::Trace;
use qwen4exp::weights::Weights;
use qwen4exp::{Qwen4Config, Qwen4Model};

use crate::model::errors;

/// Device against host on the real slice: the BF16 weights and outlier channels amplify the reduction order
/// (`device/batch.rs` measures up to 1.0e-5 on the target's logits).
const REAL_REL_L2: f64 = 5e-5;

/// The synthetic head's tensors: element count, fan-in and whether the gain is zero-centred (served as applied).
struct Synthetic {
    tensors: HashMap<String, (u64, u64, bool)>,
}

impl Synthetic {
    fn of(cfg: &Qwen4Config) -> Synthetic {
        let manifest = Manifest::from_config(cfg, Layout::Bf16).unwrap_or_else(|e| panic!("{e}"));
        let tensors = manifest
            .entries()
            .iter()
            .filter(|e| matches!(e.site, Site::Mtp | Site::MtpLayer(_)))
            .map(|e| (e.canonical.clone(), (e.numel(), e.shape.last().copied().filter(|_| e.shape.len() == 2).unwrap_or(0), e.zero_centered)))
            .collect();
        Synthetic { tensors }
    }

    /// Element `i` of `name`: uniform with the variance of a unit-gain linear (`1 / fan_in`), a gain near one, BF16-exact.
    fn value(name: &str, i: u64, fan_in: u64, zero_centered: bool) -> f32 {
        let mut h = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)) ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let u = ((h ^ (h >> 31)) >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
        let v = if fan_in > 0 { u * (3.0 / fan_in as f32).sqrt() } else if zero_centered { 1.0 + 0.1 * u } else { 0.1 * u };
        let bits = v.to_bits();
        f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
    }

    fn read(&self, name: &str, start: u64, len: u64) -> Option<Vec<f32>> {
        let &(numel, fan_in, zc) = self.tensors.get(name)?;
        (start + len <= numel).then(|| (start..start + len).map(|i| Self::value(name, i, fan_in, zc)).collect())
    }
}

/// The slice's weights with the synthetic head (module documentation), the head lent as BF16.
struct WithHead<W> {
    inner: W,
    head: Synthetic,
}

impl<W: Weights> Weights for WithHead<W> {
    fn numel(&self, name: &str) -> Result<u64, String> {
        match self.head.tensors.get(name) {
            Some(&(n, _, _)) => Ok(n),
            None => self.inner.numel(name),
        }
    }

    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
        match self.head.tensors.contains_key(name) {
            true => self.head.read(name, start, len).ok_or_else(|| format!("{name}: {start}+{len} is out of range")),
            false => self.inner.read(name, start, len),
        }
    }

    fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
        self.inner.ple_rows(layer, rows)
    }

    fn stored(&self) -> Option<Box<dyn TensorSource + '_>> {
        Some(Box::new(Lent { inner: self.inner.stored()?, head: &self.head }))
    }

    fn stored_tier(&self, name: &str) -> Result<Dtype, String> {
        match self.head.tensors.contains_key(name) {
            true => Ok(Dtype::BF16),
            false => self.inner.stored_tier(name),
        }
    }
}

/// The stored view: the slice's as it is, the head's tensors decoded on demand (BF16-exact values).
struct Lent<'a> {
    inner: Box<dyn TensorSource + 'a>,
    head: &'a Synthetic,
}

impl TensorSource for Lent<'_> {
    fn with_tensor(&self, name: &str, f: &mut dyn FnMut(&[f32])) -> bool {
        match self.head.tensors.get(name) {
            Some(&(n, _, _)) => self.head.read(name, 0, n).map(|v| f(&v)).is_some(),
            None => TensorSource::with_tensor(&*self.inner, name, f),
        }
    }
    fn with_tensor_chunks(&self, name: &str, max_elems: usize, f: &mut dyn FnMut(u64, &[f32])) -> bool {
        let Some(&(n, _, _)) = self.head.tensors.get(name) else { return self.inner.with_tensor_chunks(name, max_elems, f) };
        for start in (0..n).step_by(max_elems.max(1)) {
            let len = (max_elems as u64).min(n - start);
            f(start, &self.head.read(name, start, len).expect("in range"));
        }
        true
    }
    fn with_tensor_range(&self, name: &str, start: usize, len: usize, f: &mut dyn FnMut(&[f32])) -> bool {
        match self.head.tensors.contains_key(name) {
            true => self.head.read(name, start as u64, len as u64).map(|v| f(&v)).is_some(),
            false => TensorSource::with_tensor_range(&*self.inner, name, start, len, f),
        }
    }
    fn numel(&self, name: &str) -> Option<usize> {
        match self.head.tensors.get(name) {
            Some(&(n, _, _)) => Some(n as usize),
            None => self.inner.numel(name),
        }
    }
    fn raw_words(&self, name: &str) -> Option<&[u32]> {
        (!self.head.tensors.contains_key(name)).then(|| self.inner.raw_words(name)).flatten()
    }
    fn packed_descriptor(&self, name: &str) -> Option<checkpoint::packed::TensorDescriptor> {
        (!self.head.tensors.contains_key(name)).then(|| self.inner.packed_descriptor(name)).flatten()
    }
    fn load_packed(&self, names: &[&str], req: &checkpoint::packed::LoadRequest<'_>, sink: &mut dyn checkpoint::packed::TensorSink) -> Result<Option<checkpoint::packed::LoadReport>, String> {
        if names.iter().any(|n| self.head.tensors.contains_key(*n)) {
            return Ok(None);
        }
        self.inner.load_packed(names, req, sink)
    }
}

/// The slice's configuration and a maker of its weights with the synthetic head, or `None` (skipped) when absent.
fn slice() -> Option<(Qwen4Config, impl Fn() -> WithHead<qwen4exp::import::Qwen4Source>)> {
    let dir = brain_testutil::testdata_path("qwen4exp/slice4");
    if !dir.join("model.safetensors.index.json").exists() {
        brain_testutil::skip(&format!("the real-weight slice {} is absent (run tools/goldens/qwen4exp_dump_real_slice.py)", dir.display()));
        return None;
    }
    let cfg = Qwen4Config::from_json_checked(&std::fs::read_to_string(dir.join("config.json")).expect("config.json")).unwrap_or_else(|e| panic!("{e}"));
    let text = cfg.clone();
    let open = move || WithHead { inner: qwen4exp::import::open_dir(&dir, &text, qwen4exp::import::ImportScope::default()).unwrap_or_else(|e| panic!("{e}")), head: Synthetic::of(&text) };
    Some((cfg, open))
}

fn dgpu() -> gpu_core::Gpu {
    static P: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    gpu_core::testgpu::dev(P.get_or_init(qwen4exp::device::pipelines))
}

fn hgpu() -> gpu_core::Gpu {
    static P: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    gpu_core::testgpu::dev(P.get_or_init(qwen4exp::model::pipelines))
}

fn prompt(cfg: &Qwen4Config, seed: u64, n: usize) -> Vec<u32> {
    (0..n as u64).map(|i| (Synthetic::value("prompt", seed * 1000 + i, 0, false).to_bits() as u64 * 2654435761 % cfg.text.vocab_size as u64) as u32).collect()
}

/// The device head against the host head over the target's real streams: a 24-token catch-up and one draft step,
/// every stage both record, and the target's streams themselves.
#[brain_testutil::test]
fn the_device_head_matches_the_host_head_on_the_real_slice() {
    let Some((cfg, weights)) = slice() else { return };
    let text = &cfg.text;
    let width = text.hc.count * text.hidden_size;
    let tokens = prompt(&cfg, 1, 24);

    let host = Qwen4Model::new(hgpu(), text.clone(), weights()).unwrap_or_else(|e| panic!("{e}"));
    let out = host.forward_hidden(&mut host.fresh_state(), &tokens, &mut Trace::off()).unwrap_or_else(|e| panic!("{e}"));
    let head = MtpHead::new(hgpu(), text).unwrap_or_else(|e| panic!("{e}"));
    let mut dev = Qwen4Device::new(dgpu(), text.clone(), weights()).unwrap_or_else(|e| panic!("{e}"));
    dev.attach_mtp(&weights()).unwrap_or_else(|e| panic!("{e}"));
    assert!(dev.held_bytes().iter().all(|(t, _)| *t == Dtype::BF16), "the slice and the head are held as BF16: {:?}", dev.held_bytes());

    // The target's streams, on the device.
    let (_, streams) = dev.forward_last_batch_streams(&mut [&mut dev.fresh_state()], &[&tokens]).unwrap_or_else(|e| panic!("{e}"));
    let got = dev.head_gpu().read(&streams, tokens.len() * width);
    let (_, rel) = errors(&got, &out.hidden);
    assert!(rel <= REAL_REL_L2, "the target's streams: rel_l2 {rel:.2e}");

    let mut paired = vec![0f32; width];
    paired.extend_from_slice(&out.hidden[..(tokens.len() - 1) * width]);
    let next = model::hostmath::argmax_row(&out.logits[(tokens.len() - 1) * text.vocab_size..]);
    let w = weights();
    let (mut hs, mut ds) = (head.fresh_state(), dev.mtp_fresh_state());
    let mut worst = 0f64;
    for (phase, toks, hidden) in [("catch-up", tokens.clone(), paired), ("draft", vec![next], out.hidden[(tokens.len() - 1) * width..].to_vec())] {
        let mut want = Trace::on();
        head.forward(&w, &mut hs, &toks, &hidden, &mut want).unwrap_or_else(|e| panic!("{e}"));
        let mut got = Trace::on();
        let buf = dev.head_gpu().storage_init("mtp_test_hidden", &hidden);
        dev.mtp_forward(&mut [&mut ds], &[&toks], &buf, true, Some(&mut got)).unwrap_or_else(|e| panic!("{e}"));
        let mut compared = 0;
        for name in got.names() {
            let Some(w) = want.get(name) else { continue };
            let (_, rel) = errors(got.get(name).expect("listed"), w);
            assert!(rel <= REAL_REL_L2, "{phase} {name}: device against host rel_l2 {rel:.2e}");
            worst = worst.max(rel);
            compared += 1;
        }
        assert!(compared >= 20, "{phase}: only {compared} stages compared");
    }
    println!("qwen4exp mtp real slice {}: synthetic head, worst stage rel_l2 {worst:.2e} against the host head", dev.gpu().kind());
}

fn options(spec: u32) -> EngineOptions {
    let mut opts = EngineOptions::new(128, 2);
    opts.prefill_chunk = 16;
    opts.spec_draft = spec;
    opts
}

/// Greedy tokens of `prompts` served together on `make`'s engine.
fn serve<W: Weights>(engine: Engine<W>, prompts: &[Vec<u32>], new: usize) -> (Vec<Vec<u32>>, model::serve::SpecStats) {
    let mut sched = Scheduler::new(engine, 2);
    let ids: Vec<u64> = prompts.iter().map(|p| sched.submit(Request { prompt: p.clone(), max_new: new, stop: Vec::new() })).collect();
    let mut done = HashMap::new();
    while sched.pending() {
        done.extend(sched.step());
    }
    (ids.iter().map(|id| done.remove(id).expect("completed")).collect(), sched.spec_stats())
}

/// Served greedy output with the synthetic head drafting equals plain decoding token for token, on one card and with
/// the layers split 2 + 2 (the head on the second card).
#[brain_testutil::test]
fn served_speculation_on_the_real_slice_equals_plain_greedy() {
    let Some((cfg, weights)) = slice() else { return };
    let prompts = vec![prompt(&cfg, 2, 20), prompt(&cfg, 3, 33)];
    let new = 8;
    let plain = Engine::new(Qwen4Device::new(dgpu(), cfg.text.clone(), weights()).unwrap_or_else(|e| panic!("{e}")), options(0)).unwrap_or_else(|e| panic!("{e}"));
    let (want, _) = serve(plain, &prompts, new);

    let with_head = |stages: Option<Vec<(gpu_core::Gpu, model::Shard)>>| {
        let mut dev = match stages {
            None => Qwen4Device::new(dgpu(), cfg.text.clone(), weights()),
            Some(stages) => Qwen4Device::new_sharded(stages, cfg.text.clone(), weights()),
        }
        .unwrap_or_else(|e| panic!("{e}"));
        dev.attach_mtp(&weights()).unwrap_or_else(|e| panic!("{e}"));
        Engine::new(dev, options(3)).unwrap_or_else(|e| panic!("{e}"))
    };
    let (got, stats) = serve(with_head(None), &prompts, new);
    assert_eq!(got, want, "one card");
    assert!(stats.verify_steps > 0, "the head drafted and the target verified: {stats:?}");
    println!("qwen4exp served speculation real slice {}: {} verify steps, accepted {} of {} (random head)", dgpu().kind(), stats.verify_steps, stats.accepted, stats.proposed);

    let Some((first, second)) = crate::device::sharded::two_cards() else { return };
    let n = cfg.text.num_hidden_layers;
    let (got, stats) = serve(with_head(Some(crate::device::sharded::split_at(first, second, n / 2, n))), &prompts, new);
    assert_eq!(got, want, "split 2 + 2");
    assert!(stats.verify_steps > 0, "split: {stats:?}");
}
