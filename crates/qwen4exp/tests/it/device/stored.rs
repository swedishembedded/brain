// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for serving very large checkpoints from the bytes they were released in
// for its clients. If your team needs expertise in quantized inference on the GPUs you already own then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The device forward over weights held in their stored encodings, against the host forward over the same weights
//! (which decodes each read to f32).
//!
//! - A BF16 safetensors release: every linear and expert matrix is held as BF16 on the device, so the products use
//!   exactly the host's weights and only the f32 reduction order differs.
//! - A GGUF file with the official release's mix of encodings (Q4_K experts, Q8_0 and BF16 linears, F32 routers):
//!   the experts are K-quant and int8 banks of the slot sublayer and the Q8_0 linears int8 op-façade weights, read
//!   with int8 activations, so the device tracks the host within the activation quantization.
//!
//! Each case also checks what the device holds: no stored weight is widened to f32.

use checkpoint::gguf::{GgmlType, MmapGguf};
use checkpoint::gguf_write::TensorOut;
use checkpoint::TensorSource;
use gpu_core::select::Dtype;
use gpu_core::Gpu;
use qwen4exp::device::{pipelines, Qwen4Device};
use qwen4exp::import::{open_dir, ImportScope};
use qwen4exp::manifest::{Layout, Manifest, Site, Trainability};
use qwen4exp::trace::Trace;
use qwen4exp::weights::{expert_bank_name, Weights};
use qwen4exp::{Qwen4Config, Qwen4Model};

use crate::support::{tiny_config, Release, TempDir};

/// A prompt and two decoded tokens, inside the tiny vocabulary.
const PROMPT: [u32; 11] = [3, 17, 42, 5, 63, 0, 9, 9, 28, 51, 12];
const DECODED: [u32; 2] = [7, 33];

pub(super) fn gpu() -> Gpu {
    static PIPES: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    gpu_core::testgpu::dev(PIPES.get_or_init(pipelines))
}

/// `(|a - b| / |b|, cosine)`.
fn errors(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let (mut d2, mut w2, mut g2, mut dot) = (0f64, 0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let (g, w) = (f64::from(g), f64::from(w));
        d2 += (g - w) * (g - w);
        w2 += w * w;
        g2 += g * g;
        dot += g * w;
    }
    ((d2 / w2.max(1e-60)).sqrt(), dot / (g2.sqrt() * w2.sqrt()).max(1e-60))
}

/// The prompt and both decode steps through the host and the device; the worst relative L2 and cosine of the logits.
fn run<W: Weights, V: Weights>(host: &Qwen4Model<W>, device: &Qwen4Device<V>, case: &str) -> (f64, f64) {
    let (mut hs, mut ds) = (host.fresh_state(), device.fresh_state());
    let (mut worst, mut cosine) = (0f64, 1f64);
    for (phase, tokens) in [("prefill", &PROMPT[..]), ("decode 1", &DECODED[..1]), ("decode 2", &DECODED[1..])] {
        let want = host.forward(&mut hs, tokens, &mut Trace::off()).unwrap_or_else(|e| panic!("{case} {phase}: {e}"));
        let got = device.forward(&mut ds, tokens, None).unwrap_or_else(|e| panic!("{case} {phase}: {e}"));
        assert!(got.iter().all(|v| v.is_finite()), "{case} {phase}: non-finite logits");
        let (rel, cos) = errors(&got, &want);
        println!("qwen4exp stored {case} {} {phase:<9} logits rel_l2 {rel:.2e} cosine {cos:.7}", device.gpu().kind());
        worst = worst.max(rel);
        cosine = cosine.min(cos);
    }
    (worst, cosine)
}

/// A BF16 value of magnitude at most 1/8, exact: the tiny release's values (multiples of 1/8 in [-4, 4]) over 32.
pub(super) fn shrink_bf16(bytes: &mut [u8]) {
    for pair in bytes.chunks_exact_mut(2) {
        let v = f32::from_bits(u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16) / 32.0;
        pair.copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
    }
}

/// The BF16 release is held as BF16 and runs the host's arithmetic.
#[brain_testutil::test]
fn a_bf16_release_is_held_as_bf16_and_matches_the_host() {
    let mut release = Release::new(Layout::Bf16);
    for (t, bytes) in &mut release.tensors {
        if t.dtype == qwen4exp::manifest::StoredDtype::Bf16 {
            shrink_bf16(bytes);
        }
    }
    let dir = TempDir::new("device-stored-bf16");
    release.write(dir.path());
    let cfg = tiny_config();
    let open = || open_dir(dir.path(), &cfg, ImportScope::default()).unwrap_or_else(|e| panic!("{e}"));
    let g = gpu();
    let host = Qwen4Model::new(g.share(), cfg.text.clone(), open()).unwrap_or_else(|e| panic!("{e}"));
    let device = Qwen4Device::new(g, cfg.text.clone(), open()).unwrap_or_else(|e| panic!("{e}"));

    let held = device.held_bytes();
    assert!(held.iter().all(|(dtype, _)| *dtype == Dtype::BF16), "every weight is held as stored: {held:?}");

    // f32 activations over the same BF16 weights on both sides: only the reduction order differs.
    let (rel, _) = run(&host, &device, "bf16");
    assert!(rel <= 1e-5, "bf16 release: logits rel L2 {rel:.3e}");
}

// ---- a GGUF file in the release's mix of encodings ------------------------------------------------------------------

/// The tiny configuration widened where a K-quant needs it: rows of 256 (one super-block) for the experts' gate and
/// up, an expert width of 32 (one int8 group) for their down.
fn kq_config() -> Qwen4Config {
    let mut cfg = tiny_config();
    cfg.vision = None;
    cfg.text.hidden_size = 256;
    cfg.text.moe.moe_intermediate_size = 32;
    cfg.text.moe.shared_expert_intermediate_size = 32;
    cfg
}

fn name_hash(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

/// The `i`-th value of `name`: a small, deterministic, non-repeating pattern.
fn value(name: &str, i: u64) -> f32 {
    let x = name_hash(name).wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).rotate_left(17);
    ((x % 2001) as f32 - 1000.0) / 8000.0
}

/// The ggml type the file stores canonical tensor `name` (`shape` in torch order) in: the official release's choices
/// where a tiny shape allows them.
fn ggml_type(name: &str, shape: &[usize]) -> GgmlType {
    let k = *shape.last().unwrap();
    if shape.len() == 1 || name.ends_with("router.weight") || name.ends_with("shared_expert_gate.weight") {
        return GgmlType::F32;
    }
    if name.contains(".mlp.experts.") {
        return if name.ends_with("down.weight") || name.ends_with("down.bank") { GgmlType::Q8_0 } else { GgmlType::Q4K };
    }
    if k.is_multiple_of(32) && name_hash(name).is_multiple_of(2) {
        GgmlType::Q8_0
    } else {
        GgmlType::BF16
    }
}

/// The bytes of `values` stored as `ty`.
fn encode(ty: GgmlType, values: &[f32]) -> Vec<u8> {
    match ty {
        GgmlType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => values.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect(),
        other => checkpoint::quant::quantize(other.id(), values).unwrap_or_else(|e| panic!("{e}")),
    }
}

/// A GGUF file whose tensors carry the canonical names (and each layer's expert stacks under
/// [`expert_bank_name`]), served as [`Weights`] the way a release source serves them: decoded per read, and lent as
/// stored for a device load.
struct CanonicalGguf {
    mg: MmapGguf,
    ple_row_len: usize,
}

impl CanonicalGguf {
    fn write(path: &std::path::Path, cfg: &Qwen4Config) {
        let manifest = Manifest::from_config(cfg, Layout::Bf16).unwrap();
        let mut tensors = Vec::new();
        let mut put = |name: &str, shape: Vec<usize>, values: Vec<f32>| {
            let ty = ggml_type(name, &shape);
            tensors.push(TensorOut { name: name.to_string(), shape, ty: ty.id(), data: encode(ty, &values) });
        };
        for e in manifest.entries() {
            if !matches!(e.site, Site::Global | Site::Layer(_)) || matches!(e.trainability, Trainability::Buffer | Trainability::Table) {
                continue;
            }
            let numel = e.numel();
            let values = (0..numel).map(|i| if e.zero_centered { 1.0 + value(&e.canonical, i) } else { value(&e.canonical, i) }).collect();
            put(&e.canonical, e.shape.iter().map(|&d| d as usize).collect(), values);
        }
        let t = &cfg.text;
        for layer in 0..t.num_hidden_layers {
            for proj in ["gate", "up", "down"] {
                let expert = |x: usize| format!("blocks.{layer}.mlp.experts.{x}.{proj}.weight");
                let shape = manifest.entry(&expert(0)).unwrap().shape.iter().map(|&d| d as usize).collect::<Vec<_>>();
                let stacked = (0..t.moe.num_experts).flat_map(|x| (0..manifest.entry(&expert(x)).unwrap().numel()).map(move |i| value(&expert(x), i))).collect();
                put(&expert_bank_name(layer, proj), [vec![t.moe.num_experts], shape].concat(), stacked);
            }
        }
        checkpoint::gguf_write::write(path.to_str().unwrap(), &[], &tensors, 32).unwrap();
    }

    fn open(path: &std::path::Path, cfg: &Qwen4Config) -> CanonicalGguf {
        let p = &cfg.text.ple;
        CanonicalGguf { mg: MmapGguf::open(path.to_str().unwrap()).unwrap(), ple_row_len: p.embed_dim / ((p.ngram_size - 1) * p.heads_per_ngram) }
    }
}

impl Weights for CanonicalGguf {
    fn numel(&self, name: &str) -> Result<u64, String> {
        self.mg.numel(name).map(|n| n as u64).ok_or_else(|| format!("{name} is not in the file"))
    }

    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
        self.mg.tensor_range(name, start as usize, len as usize).ok_or_else(|| format!("{name} is not readable"))?
    }

    fn ple_rows(&self, _layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
        Ok(rows.iter().flat_map(|&r| (0..self.ple_row_len as u64).map(move |j| value("ple", r * 1024 + j))).collect())
    }

    fn stored(&self) -> Option<Box<dyn TensorSource + '_>> {
        Some(Box::new(checkpoint::Borrowed(&self.mg)))
    }

    fn stored_tier(&self, name: &str) -> Result<Dtype, String> {
        let ty = self.mg.raw_block_layout(name).ok_or_else(|| format!("{name} is not in the file"))?.ty;
        Ok(match ty {
            GgmlType::F32 => Dtype::F32,
            GgmlType::BF16 => Dtype::BF16,
            other => gguf::held_tier(other),
        })
    }
}

/// The release's mix of encodings is held as stored (K-quant and int8 expert banks, int8 and BF16 linears, F32
/// routers) and tracks the host within the int8 activation quantization.
#[brain_testutil::test]
fn a_gguf_in_the_releases_encodings_is_held_as_stored_and_tracks_the_host() {
    let cfg = kq_config();
    let dir = TempDir::new("device-stored-gguf");
    let path = dir.path().join("canonical.gguf");
    CanonicalGguf::write(&path, &cfg);
    let g = gpu();
    if !g.caps().workgroup_reductions {
        return brain_testutil::skip_unavailable("the int8 and K-quant expert banks need workgroup reductions");
    }
    let host = Qwen4Model::new(g.share(), cfg.text.clone(), CanonicalGguf::open(&path, &cfg)).unwrap_or_else(|e| panic!("{e}"));
    let device = Qwen4Device::new(g, cfg.text.clone(), CanonicalGguf::open(&path, &cfg)).unwrap_or_else(|e| panic!("{e}"));

    let held = device.held_bytes();
    let bytes = |dtype: Dtype| held.iter().find(|(d, _)| *d == dtype).map_or(0, |(_, b)| *b);
    for dtype in [Dtype::Q4K, Dtype::I8, Dtype::BF16] {
        assert!(bytes(dtype) > 0, "{dtype:?} is held: {held:?}");
    }
    // The only f32 weights are the ones the file stores as f32: every layer's router and shared-expert gate.
    let t = &cfg.text;
    let f32_weights = 4 * t.num_hidden_layers as u64 * (t.moe.num_experts as u64 + 1) * t.hidden_size as u64;
    assert_eq!(bytes(Dtype::F32), f32_weights, "nothing stored quantized is widened: {held:?}");

    // Measured on CUDA (P40): logits rel L2 at most 9.2e-3, cosine at least 0.99996, from the int8 activations.
    let (rel, cosine) = run(&host, &device, "gguf");
    assert!(rel <= 2e-2 && cosine >= 0.9998, "gguf: logits rel L2 {rel:.3e}, cosine {cosine:.7}");
}
