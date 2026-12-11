// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for proving that a model's device forward computes what its host
// reference computes, stage by stage, on every backend, for its clients. If your team needs expertise in parity gates
// for GPU inference then you can procure our services by sending an email to info@swedishembedded.com.

//! The device forward (`qwen4exp::device::Qwen4Device`) against the host forward (`qwen4exp::Qwen4Model`, itself
//! held to the reference goldens by `model.rs`) on the tiny goldens of both QSA settings (ratio 2 budget 8, ratio 4
//! budget 12): the 66-token prefill and the two cached decode steps, every stage the device records (each layer's
//! input, PLE contribution, gated-residual norm and read, mixer and MoE outputs, writes and output, the final read,
//! the logits), and the state after each phase (GDN recurrent state and convolution window, QSA keys, values, pooled
//! and open index keys, PLE window and context). The device is the one the test binary is given (`--device`), so the
//! same code runs on the CPU backend and on a GPU.


mod batch;
pub(crate) mod real_gguf;
mod release_mix;
mod serve;
mod served_slice;
pub(crate) mod sharded;
pub(crate) mod stored;

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use checkpoint::safetensors;
use gpu_core::Gpu;
use qwen4exp::device::{DeviceState, Qwen4Device};
use qwen4exp::manifest::{Layout, Manifest, Origin, Trainability};
use qwen4exp::trace::Trace;
use qwen4exp::weights::Weights;
use qwen4exp::{LayerType, Qwen4Config, Qwen4Model, Qwen4State};

const DUMPER: &str = "tools/goldens/qwen4exp_dump_reference.py";
const GOLDEN: &str = "golden/qwen4exp/tiny";
/// Relative L2 bound of a device stage against the host's: the host model holds the reference to 1e-5 (`model.rs`);
/// the device reorders sums (GEMM tiles, cooperative norms) but computes the same f32 math.
const REL_L2: f64 = 1e-5;
const PHASES: [&str; 3] = ["prefill", "decode.0", "decode.1"];

type Tensors = HashMap<String, Vec<f32>>;

fn load(rel: &str) -> Tensors {
    let path = brain_testutil::testdata(&format!("{GOLDEN}/{rel}"));
    safetensors::read(&path).unwrap_or_else(|e| panic!("{e}")).into_iter().map(|t| (t.name, t.data)).collect()
}

/// The golden's F32 checkpoint served under canonical names, as the importer serves a release (`model.rs`'s).
struct GoldenWeights {
    stored: Tensors,
    manifest: Manifest,
}

impl GoldenWeights {
    fn entry(&self, name: &str) -> Result<&qwen4exp::manifest::Entry, String> {
        self.manifest.entry(name).ok_or_else(|| format!("{name} is not a canonical tensor"))
    }
}

impl Weights for GoldenWeights {
    fn numel(&self, name: &str) -> Result<u64, String> {
        Ok(self.entry(name)?.numel())
    }

    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
        let e = self.entry(name)?;
        let (stored, base) = match &e.origin {
            Origin::Stored(s) => (s, 0),
            Origin::Slice { stored, elems } => (stored, elems.start),
            Origin::Buffer { .. } => return Err(format!("{name} is an integer buffer")),
        };
        let data = self.stored.get(stored).ok_or_else(|| format!("checkpoint has no {stored}"))?;
        let values = data.get((base + start) as usize..(base + start + len) as usize).ok_or_else(|| format!("{name}: {start}+{len} is out of range"))?;
        let add = if e.zero_centered { 1.0 } else { 0.0 };
        Ok(values.iter().map(|v| v + add).collect())
    }

    fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
        let prefix = format!("blocks.{layer}.ple.ngram_embedding.shard_");
        let shards: Vec<_> = self.manifest.entries().iter().filter(|e| e.trainability == Trainability::Table && e.canonical.starts_with(&prefix)).collect();
        let (shard_rows, row_len) = (shards[0].shape[0], shards[0].shape[1]);
        let mut out = Vec::new();
        for &r in rows {
            let shard = shards.get((r / shard_rows) as usize).ok_or_else(|| format!("row {r} is outside the table"))?;
            out.extend(self.read(&shard.canonical, r % shard_rows * row_len, row_len)?);
        }
        Ok(out)
    }
}

fn pipes() -> &'static [(&'static str, &'static str)] {
    static P: OnceLock<Vec<(&'static str, &'static str)>> = OnceLock::new();
    P.get_or_init(qwen4exp::device::pipelines)
}

fn gpu() -> Gpu {
    gpu_core::testgpu::dev(pipes())
}

/// `max |a - b| / max |b|` and `|a - b| / |b|`.
fn errors(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len(), "lengths");
    let (mut diff2, mut norm2, mut max_diff, mut max_abs) = (0f64, 0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = f64::from(g) - f64::from(w);
        diff2 += d * d;
        norm2 += f64::from(w) * f64::from(w);
        max_diff = max_diff.max(d.abs());
        max_abs = max_abs.max(f64::from(w).abs());
    }
    (max_diff / max_abs.max(1e-30), (diff2 / norm2.max(1e-60)).sqrt())
}

/// Worst errors per stage class (the tap name with its layer index replaced by the layer's mixer kind).
#[derive(Default)]
struct Table(BTreeMap<String, (f64, f64, usize)>);

impl Table {
    fn note(&mut self, class: String, got: &[f32], want: &[f32]) {
        let (max_rel, rel_l2) = errors(got, want);
        assert!(rel_l2 <= REL_L2, "{class}: rel L2 {rel_l2:.3e} (max rel {max_rel:.3e})");
        let e = self.0.entry(class).or_default();
        e.0 = e.0.max(max_rel);
        e.1 = e.1.max(rel_l2);
        e.2 += 1;
    }

    fn print(&self, case: &str, backend: &str) {
        for (class, (max_rel, rel_l2, n)) in &self.0 {
            println!("qwen4exp device {backend} {case} {class:<48} rel_l2 {rel_l2:.2e}  max_rel {max_rel:.2e}  ({n})");
        }
    }
}

/// The host and the device model over the same golden checkpoint, on one device.
struct Pair {
    name: &'static str,
    host: Qwen4Model<GoldenWeights>,
    device: Qwen4Device<GoldenWeights>,
    taps: Tensors,
}

/// The configuration of golden checkpoint `checkpoint` and a maker of its weights; `None` (skipped by name) when the
/// goldens are absent.
fn golden_checkpoint(checkpoint: &str) -> Option<(Qwen4Config, impl Fn() -> GoldenWeights)> {
    let dir = brain_testutil::testdata_path(GOLDEN);
    brain_testutil::golden::Source::open(&dir, DUMPER)?;
    let cfg = Qwen4Config::from_json_checked(&std::fs::read_to_string(dir.join(format!("{checkpoint}/config.json"))).expect("config.json")).unwrap_or_else(|e| panic!("{e}"));
    let manifest = Manifest::from_config(&cfg, Layout::Bf16).unwrap();
    let file = format!("{checkpoint}/model.safetensors");
    Some((cfg, move || GoldenWeights { stored: load(&file), manifest: manifest.clone() }))
}

fn pair(name: &'static str, checkpoint: &str) -> Option<Pair> {
    let dir = brain_testutil::testdata_path(GOLDEN);
    brain_testutil::golden::Source::open(&dir, DUMPER)?;
    let cfg = Qwen4Config::from_json_checked(&std::fs::read_to_string(dir.join(format!("{checkpoint}/config.json"))).expect("config.json")).unwrap_or_else(|e| panic!("{e}"));
    let weights = || GoldenWeights { stored: load(&format!("{checkpoint}/model.safetensors")), manifest: Manifest::from_config(&cfg, Layout::Bf16).unwrap() };
    let g = gpu();
    let host = Qwen4Model::new(g.share(), cfg.text.clone(), weights()).unwrap_or_else(|e| panic!("{e}"));
    let device = Qwen4Device::new(g, cfg.text.clone(), weights()).unwrap_or_else(|e| panic!("{e}"));
    Some(Pair { name, host, device, taps: load(&format!("qwen4exp_tiny_{name}.safetensors")) })
}

impl Pair {
    fn class(&self, name: &str) -> String {
        let Some(rest) = name.strip_prefix("layers.") else { return name.to_string() };
        let (index, stage) = rest.split_once('.').unwrap();
        let kind = match self.host.text().layer_types[index.parse::<usize>().unwrap()] {
            LayerType::LinearAttention => "gdn",
            LayerType::FullAttention => "qsa",
        };
        format!("{kind} {stage}")
    }

    fn tokens(&self, phase: &str) -> Vec<u32> {
        self.taps[&format!("{phase}/tokens")].iter().map(|&t| t as u32).collect()
    }

    /// One phase through both models: every stage the device records against the host's, and the logits against the
    /// reference's.
    fn phase(&self, host: &mut Qwen4State, device: &mut DeviceState, phase: &str, table: &mut Table) {
        let tokens = self.tokens(phase);
        let (mut want, mut got) = (Trace::on(), Trace::on());
        self.host.forward(host, &tokens, &mut want).unwrap_or_else(|e| panic!("{e}"));
        self.device.forward(device, &tokens, Some(&mut got)).unwrap_or_else(|e| panic!("{e}"));
        let names = got.names();
        assert!(names.len() > 60, "{} {phase}: the device recorded only {} stages", self.name, names.len());
        for name in names {
            let host_tap = want.get(name).unwrap_or_else(|| panic!("{} {phase}: the host records no {name}", self.name));
            table.note(self.class(name), got.get(name).unwrap(), host_tap);
        }
        table.note("logits vs reference".into(), got.get("logits").unwrap(), &self.taps[&format!("{phase}/logits")]);
    }

    /// The device state after a phase against the host's.
    fn state(&self, host: &Qwen4State, device: &DeviceState, table: &mut Table) {
        let text = self.host.text();
        for layer in 0..text.num_hidden_layers {
            match text.layer_types[layer] {
                LayerType::LinearAttention => {
                    let (recurrent, window) = self.host.gdn_state(host, layer).unwrap();
                    let d = self.device.gdn_state(device, layer).unwrap();
                    table.note("state gdn recurrent".into(), &d.recurrent, &recurrent);
                    table.note("state gdn conv window".into(), &d.window, &window);
                }
                LayerType::FullAttention => {
                    let want = host.layer(layer).qsa().unwrap();
                    let d = self.device.qsa_cache(device, layer).unwrap();
                    table.note("state qsa keys".into(), &d.keys, want.keys());
                    table.note("state qsa values".into(), &d.values, want.values());
                    table.note("state qsa pooled keys".into(), &d.pooled, want.pooled_keys());
                    assert_eq!(d.open.len(), want.open_keys().len(), "{}: open group", self.name);
                    if !d.open.is_empty() {
                        table.note("state qsa open keys".into(), &d.open, want.open_keys());
                    }
                }
            }
            if let Some(ple) = host.layer(layer).ple() {
                let (window, context) = self.device.ple_state(device, layer).unwrap();
                table.note("state ple conv window".into(), &window, ple.window());
                assert_eq!(context, ple.context(text.ple.ngram_size, text.eos_token_id as i64), "{}: PLE context", self.name);
            }
        }
    }

    fn run(&self) {
        let (mut host, mut device) = (self.host.fresh_state(), self.device.fresh_state());
        let mut table = Table::default();
        for phase in PHASES {
            self.phase(&mut host, &mut device, phase, &mut table);
            self.state(&host, &device, &mut table);
        }
        assert_eq!(device.len(), host.len());
        table.print(self.name, self.device.gpu().kind());
    }
}

/// Every pipeline list the device model builds an `Ops` from carries the op façade's kernels.
#[brain_testutil::test]
fn the_device_kernel_list_carries_the_op_facade() {
    model::ops::assert_kernel_list_complete(pipes());
}

#[brain_testutil::test]
fn ratio_two_on_the_device_matches_the_host_through_prefill_and_decode() {
    let Some(pair) = pair("r2", "checkpoint") else { return };
    pair.run();
}

#[brain_testutil::test]
fn ratio_four_on_the_device_matches_the_host_through_prefill_and_decode() {
    let Some(pair) = pair("r4", "checkpoint-r4") else { return };
    pair.run();
}

/// A sequence that outgrows the QSA cache's first capacity (256 tokens) in chunks: each chunk's logits and the cache
/// after it match the host's, so the cache's growth keeps every row and the selection reads past it.
#[brain_testutil::test]
fn a_sequence_longer_than_the_first_cache_capacity_matches_the_host() {
    let Some(pair) = pair("r4", "checkpoint-r4") else { return };
    let vocab = pair.host.text().vocab_size as u32;
    let mut rng = data::rng::Lcg::random();
    let tokens: Vec<u32> = (0..300).map(|_| rng.next_u32() % vocab).collect();
    let (mut host, mut device) = (pair.host.fresh_state(), pair.device.fresh_state());
    let mut table = Table::default();
    for chunk in [&tokens[..200], &tokens[200..250], &tokens[250..251], &tokens[251..]] {
        let want = pair.host.forward(&mut host, chunk, &mut Trace::off()).unwrap();
        let got = pair.device.forward(&mut device, chunk, None).unwrap();
        table.note("logits".into(), &got, &want);
    }
    pair.state(&host, &device, &mut table);
    table.print("r4 300 tokens", pair.device.gpu().kind());
}
