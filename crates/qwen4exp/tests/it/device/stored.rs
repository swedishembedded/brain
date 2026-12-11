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
//! - An FP8 safetensors release (block-scaled experts, as the FP8 release stores them): the experts are FP8 banks on
//!   32 x 32 scale tiles, decoded exactly; against the host within the f32 reduction order (or, where the device runs
//!   the native grouped FP8 product, its bf16 rows). The bank's values equal the importer's host dequantization bit
//!   for bit, on the tiny release and on real FP8 experts of the release (`tools/goldens/qwen4exp_fetch_fp8_experts.py`).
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
    for pair in bytes.as_chunks_mut::<2>().0 {
        let v = f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16) / 32.0;
        *pair = ((v.to_bits() >> 16) as u16).to_le_bytes();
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

// ---- an FP8 release: block-scaled experts as 32 x 32 tile banks ------------------------------------------------------

/// The tiny configuration widened so a block of the scale grid spans several 32 x 32 tiles: a hidden size and an
/// expert width of 64, one 64 x 64 block per expert matrix.
fn fp8_config() -> Qwen4Config {
    let mut cfg = tiny_config();
    cfg.vision = None;
    cfg.text.hidden_size = 64;
    cfg.text.moe.moe_intermediate_size = 64;
    cfg
}

const FP8_BANK_BLOCK: u32 = 64;

/// The value of an E4M3 byte.
fn e4m3(b: u8) -> f32 {
    let (e, m) = (i32::from((b >> 3) & 0xF), f32::from(b & 7));
    let v = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
    if b & 0x80 != 0 { -v } else { v }
}

/// The values of an `Fp8Tile32` bank of `experts` weights of `[n, k]` read back from the device.
fn decode_tile32_bank(g: &Gpu, (codes, scales): &(gpu_core::DeviceBuffer, gpu_core::DeviceBuffer), experts: usize, (n, k): (usize, usize)) -> Vec<f32> {
    let words: Vec<u32> = g.read(codes, experts * n * k / 4).iter().map(|v| v.to_bits()).collect();
    let scales = g.read(scales, experts * n / 32 * (k / 32));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.iter().enumerate().map(|(i, &b)| e4m3(b) * scales[(i / k / 32) * (k / 32) + (i % k) / 32]).collect()
}

/// Every expert of `names` as an `Fp8Tile32` bank decodes to the source's own dequantization bit for bit.
fn assert_bank_exact(g: &Gpu, src: &dyn TensorSource, names: &[String], shape: (usize, usize)) {
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let bank = model::moe::stored::upload_fp8_tile32_bank(g, src, &refs, shape).unwrap_or_else(|e| panic!("{e}"));
    let got = decode_tile32_bank(g, &bank, names.len(), shape);
    let per = shape.0 * shape.1;
    for (e, name) in names.iter().enumerate() {
        let mut want = Vec::new();
        assert!(src.with_tensor_range(name, 0, per, &mut |v| want.extend_from_slice(v)), "{name}: not readable");
        let mismatch = want.iter().zip(&got[e * per..(e + 1) * per]).position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(mismatch, None, "{name}: the tile bank differs from the host dequantization at element {mismatch:?}");
    }
}

/// The FP8 release's experts are held as FP8 tile banks equal to the host dequantization, and the forward tracks the
/// host's.
#[brain_testutil::test]
fn an_fp8_release_holds_its_experts_as_tile_banks_and_matches_the_host() {
    let cfg = fp8_config();
    let release = Release::with_config(&cfg, Layout::Fp8 { block: FP8_BANK_BLOCK });
    let dir = TempDir::new("device-stored-fp8");
    release.write(dir.path());
    let open = || open_dir(dir.path(), &cfg, ImportScope::default()).unwrap_or_else(|e| panic!("{e}"));
    let g = gpu();
    let w = open();
    let src = w.stored().expect("a release has a stored form");
    let (d, ff, e) = (cfg.text.hidden_size, cfg.text.moe.moe_intermediate_size, cfg.text.moe.num_experts);
    for (proj, shape) in [("gate", (ff, d)), ("up", (ff, d)), ("down", (d, ff))] {
        let names: Vec<String> = (0..e).map(|x| format!("blocks.2.mlp.experts.{x}.{proj}.weight")).collect();
        assert_bank_exact(&g, src.as_ref(), &names, shape);
    }
    drop(src);

    let host = Qwen4Model::new(g.share(), cfg.text.clone(), w).unwrap_or_else(|e| panic!("{e}"));
    let device = Qwen4Device::new(g.share(), cfg.text.clone(), open()).unwrap_or_else(|e| panic!("{e}"));
    let held = device.held_bytes();
    assert!(held.iter().any(|(dtype, _)| *dtype == Dtype::F8E4M3), "the experts are held as FP8: {held:?}");
    assert!(held.iter().all(|(dtype, _)| matches!(dtype, Dtype::BF16 | Dtype::F8E4M3)), "nothing widened: {held:?}");
    // The portable product decodes the bank exactly and runs f32 (only the reduction order differs, over unshrunk FP8
    // values: 1.2e-5 measured); the native one reads the rows as bf16.
    let native = g.has_grouped_dq(0, model::moe::StoredBank::Fp8Tile32);
    let (rel, cos) = run(&host, &device, "fp8");
    let bound = if native { 1e-2 } else { 5e-5 };
    assert!(rel <= bound && cos >= 0.9999, "fp8 release (native product: {native}): logits rel L2 {rel:.3e}, cosine {cos:.7}");
}

/// Real FP8 experts of the release (layer 0, experts 0 to 7, fetched by range request): their 128 x 128 block grids
/// expand to 32 x 32 tiles with every value equal to the host dequantization, and the stored convention (value = code
/// times `weight_scale_inv`) agrees with the BF16 release's same experts within FP8's precision.
#[brain_testutil::test]
fn real_fp8_experts_expand_to_tile_banks_exactly() {
    use checkpoint::packed::{CodecRegistry, PackedReader, PackedSource};
    let dir = brain_testutil::testdata_path("qwen4exp/fp8-experts");
    let file = dir.join("model.safetensors");
    if !file.is_file() {
        return brain_testutil::skip(&format!("the FP8 experts {} are absent (run tools/goldens/qwen4exp_fetch_fp8_experts.py)", file.display()));
    }
    let reader = PackedReader::open(&file).unwrap_or_else(|e| panic!("{e}")).with_fp8_block(128);
    let src = PackedSource::identity(Box::new(reader), CodecRegistry::reference()).unwrap_or_else(|e| panic!("{e}"));
    let g = gpu();
    let name = |x: usize, proj: &str| format!("model.language_model.layers.0.mlp.experts.{x}.{proj}_proj.weight");
    for (proj, shape) in [("gate", (512, 2048)), ("up", (512, 2048)), ("down", (2048, 512))] {
        let names: Vec<String> = (0..8).map(|x| name(x, proj)).collect();
        assert_bank_exact(&g, &src, &names, shape);
    }

    // The BF16 release's expert 0 gate: rows 0..512 of the fused `gate_up_proj` [256, 1024, 2048].
    let slice = brain_testutil::testdata_path("qwen4exp/slice4");
    if !slice.join("model.safetensors.index.json").is_file() {
        return brain_testutil::skip(&format!("the BF16 slice {} is absent (run tools/goldens/qwen4exp_dump_real_slice.py)", slice.display()));
    }
    let bf16 = checkpoint::weightio::WeightReader::open_hf_dir(&slice).unwrap_or_else(|e| panic!("{e}"));
    let mut want = Vec::new();
    assert!(bf16.with_tensor_range("model.language_model.layers.0.mlp.experts.gate_up_proj", 0, 512 * 2048, &mut |v| want.extend_from_slice(v)));
    let mut got = Vec::new();
    assert!(src.with_tensor_range(&name(0, "gate"), 0, 512 * 2048, &mut |v| got.extend_from_slice(v)));
    let (rel, cos) = errors(&got, &want);
    println!("qwen4exp real FP8 expert 0 gate against BF16: rel L2 {rel:.3e}, cosine {cos:.6}");
    assert!(rel < 0.1 && cos > 0.99, "the FP8 dequantization is not the BF16 weight: rel L2 {rel:.3e}, cosine {cos:.6}");
}

// ---- a GGUF file in the release's mix of encodings ------------------------------------------------------------------

/// The tiny configuration widened where a K-quant needs it: rows of 256 (one super-block) for the experts' gate and
/// up, an expert width of 32 (one int8 group) for their down.
pub(crate) fn kq_config() -> Qwen4Config {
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
pub(crate) struct CanonicalGguf {
    mg: MmapGguf,
    ple_row_len: usize,
}

impl CanonicalGguf {
    pub(crate) fn write(path: &std::path::Path, cfg: &Qwen4Config) {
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

    pub(crate) fn open(path: &std::path::Path, cfg: &Qwen4Config) -> CanonicalGguf {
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
