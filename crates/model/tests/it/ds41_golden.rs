// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The DeepSeek V4.1 reference goldens (`tools/goldens/deepseek41_dump_reference.py`, a tiny random configuration),
//! shared by the shared-operation parity tests of this binary (`mhc`, `lightning_index`). Resolved under
//! `testdata/golden/deepseek41/` (`make testdata/fetch` with `BRAIN_GOLDEN_MIRROR`): `{quant,fp32}/text.safetensors`
//! (taps keyed `<phase>/<module path>.<what>`), `tiny/hf-fp32/model.safetensors` (the weights) and `manifest.json`.
//! Each file is loaded once per test binary.

use std::collections::HashMap;
use std::sync::OnceLock;

use brain_testutil::golden::Source;

pub const DUMPER: &str = "tools/goldens/deepseek41_dump_reference.py";

/// The tiny configuration's dimensions the tests are written for (checked against the golden's recorded identity).
pub const DIM: usize = 64;
pub const N_LAYERS: usize = 9;
pub const HC: usize = 4;
pub const SINKHORN_ITERS: u32 = 20;
pub const HC_EPS: f32 = 1e-6;
pub const NORM_EPS: f32 = 1e-20;
pub const PREFILL: usize = 19;
pub const DECODE_STEPS: usize = 6;
pub const WINDOW: u32 = 8;
pub const RATIOS: [u32; 9] = [0, 0, 2, 2, 2, 1, 1, 1, 1];

/// One golden file's tensors.
pub struct Taps {
    pub t: HashMap<String, Vec<f32>>,
}

impl Taps {
    pub fn get(&self, k: &str) -> &[f32] {
        self.t.get(k).unwrap_or_else(|| panic!("golden tap {k} missing"))
    }

    pub fn opt(&self, k: &str) -> Option<&[f32]> {
        self.t.get(k).map(|v| v.as_slice())
    }
}

/// The goldens of one mode plus the tiny weights.
pub struct Golden {
    pub mode: &'static str,
    pub taps: &'static Taps,
    pub weights: &'static Taps,
}

fn load(rel: &str) -> Option<Taps> {
    let p = brain_testutil::testdata_path(rel);
    if !p.is_file() {
        brain_testutil::skip(&format!("{} absent (run {DUMPER}; make testdata/fetch with BRAIN_GOLDEN_MIRROR)", p.display()));
        return None;
    }
    let st = checkpoint::st::load_safetensors(p.to_str().expect("utf-8 path")).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    Some(Taps { t: st.tensors })
}

fn cached(cell: &'static OnceLock<Option<Taps>>, rel: &str) -> Option<&'static Taps> {
    cell.get_or_init(|| load(rel)).as_ref()
}

static QUANT: OnceLock<Option<Taps>> = OnceLock::new();
static FP32: OnceLock<Option<Taps>> = OnceLock::new();
static WEIGHTS: OnceLock<Option<Taps>> = OnceLock::new();
static SOURCE_OK: OnceLock<bool> = OnceLock::new();

/// Both modes' goldens, or `None` after a named skip when a file is absent or the golden was dumped for another
/// configuration.
pub fn goldens() -> Option<Vec<Golden>> {
    let ok = *SOURCE_OK.get_or_init(|| {
        let Some(src) = Source::open(&brain_testutil::testdata_path("golden/deepseek41"), DUMPER) else { return false };
        src.require(&[("dim", DIM as i64), ("n_layers", N_LAYERS as i64), ("index_n_heads", 4), ("index_head_dim", 32), ("q_lora_rank", 32), ("head_dim", 64), ("rope_head_dim", 16)])
    });
    if !ok {
        return None;
    }
    let weights = cached(&WEIGHTS, "golden/deepseek41/tiny/hf-fp32/model.safetensors")?;
    let quant = cached(&QUANT, "golden/deepseek41/quant/text.safetensors")?;
    let fp32 = cached(&FP32, "golden/deepseek41/fp32/text.safetensors")?;
    Some(vec![Golden { mode: "quant", taps: quant, weights }, Golden { mode: "fp32", taps: fp32, weights }])
}

/// Every phase of the text scenario: `(name, start position, query rows)`.
pub fn phases() -> Vec<(String, usize, usize)> {
    let mut v = vec![("prefill".to_string(), 0, PREFILL)];
    for k in 0..DECODE_STEPS {
        v.push((format!("decode.{k}"), PREFILL + k, 1));
    }
    v
}

/// `max |got - want|` over finite pairs, and whether the infinities agree exactly.
pub fn max_abs(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length");
    let mut m = 0f32;
    for (a, b) in got.iter().zip(want) {
        if a.is_infinite() || b.is_infinite() {
            assert_eq!(a, b, "infinity mismatch: got {a}, want {b}");
            continue;
        }
        m = m.max((a - b).abs());
    }
    m
}

/// `max |want|` over the finite entries (at least 1, so the bound is absolute for small tensors).
pub fn scale(want: &[f32]) -> f32 {
    want.iter().filter(|v| v.is_finite()).fold(1f32, |m, v| m.max(v.abs()))
}

/// Records the worst error per named comparison and asserts each under its bound `tol * scale(want)`.
#[derive(Default)]
pub struct Worst(pub HashMap<String, f32>);

impl Worst {
    pub fn check(&mut self, what: &str, ctx: &str, got: &[f32], want: &[f32], tol: f32) {
        let e = max_abs(got, want);
        let bound = tol * scale(want);
        assert!(e <= bound, "{ctx} {what}: max |err| {e:.3e} > {bound:.3e}");
        let w = self.0.entry(what.to_string()).or_insert(0.0);
        *w = w.max(e / scale(want));
    }

    pub fn print(&self, label: &str) {
        let mut v: Vec<_> = self.0.iter().collect();
        v.sort_by(|a, b| a.0.cmp(b.0));
        for (k, e) in v {
            println!("{label} {k}: worst max|err| / scale = {e:.3e}");
        }
    }
}
