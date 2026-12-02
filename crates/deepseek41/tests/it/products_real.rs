// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: on the RELEASE's weights and the activations the reference recorded (`golden/deepseek41-full`, quant run), every
//! product of a stored weight the forward takes in the decode step and the prefill is the f64 sum of its exact operands
//! up to f32 (GEMV) or bf16-activation (op façade) summation noise, for every candidate the device offers for it: the
//! WGSL kernel, each native build, and the one the device's tuned table picks.
//!
//! This separates a numerical defect in one candidate (a scale applied twice or not at all, an E8M0 exponent off by
//! one, an accumulator narrower than f32, an activation rounded where the contract keeps it) from a change of summation
//! order. The whole-model quant parity cannot: there a change of order alone moves an e4m3 rounding, a router choice
//! and everything downstream (knowledge 632), so a candidate that is exact up to order still moves every tap.
//!
//! Products, per layer named by `--param ds41-probe-layers=22,39` (default those two: the first layers the whole-model
//! quant gate reported on main): the attention's and the indexer's projections and the shared expert over the tapped
//! inputs (`attn_norm.out`, `attn.q_norm.out`, `attn.wo_b.in`, `ffn.shared_experts.in`), and each routed expert the
//! reference selected (`ffn.experts.<e>.in` for `w1`/`w3`; `w2` over `silu(w1 x) * (w3 x)` of the f64 products). The
//! decode step (`decode.0`, one row) runs the stored GEMV ([`model::ops::stored_gemv_step`]: fp8 tiles and MXFP4); the
//! prefill (19 rows) the op façade's product over bf16 activations ([`Ops::matmul_rows`] under
//! [`model::ops::fp8_bf16_activations`]), the route the forward takes past the GEMV's crossover under quant. Each
//! output is judged in units of its own fp32 rounding floor, `|y - y64| / (eps32 * sum |x_k w_k|)`, and the worst over
//! a product is printed per candidate; a candidate past [`ALPHA`] (or `sqrt(k)`) floors on any output fails.

use gpu_core::{DeviceBuffer, Gpu};
use model::fp8::Fp8Format;
use model::ops::{fp8_bf16_activations, stored_gemv_step, Ops, Weight};

use deepseek41::forward::kernels;
use deepseek41::weights::{Packed, Weights};

use crate::forward_real::{goldens, release};

/// f32's unit roundoff.
const EPS32: f64 = f32::EPSILON as f64 / 2.0;
/// A candidate's worst output may sit `max(ALPHA, sqrt(k))` of its own rounding floors from the f64 sum: an f32 sum of `k`
/// terms is within `k` floors in any order, and blocked or split sums (a library GEMM) land well inside `sqrt(k)`; the tuner
/// admits candidates at eight on its synthetic problems. A defect is orders of magnitude past it: an E8M0 exponent off by
/// one is a factor 2 (about 1e7 floors), an activation rounded to e4m3 1/16 (1e5), an accumulator in bf16 4e-3 (1e4).
const ALPHA: f64 = 8.0;

/// A weight on the device as stored, and its exact f32 decode on the host.
struct Stored {
    weight: Weight,
    n: usize,
    k: usize,
    fp4: bool,
    host: Vec<f32>,
}

fn bytes_buf(g: &Gpu, bytes: &[u8]) -> DeviceBuffer {
    let buf = g.storage_uninit(bytes.len().div_ceil(4).max(1) as u64);
    let mut v = bytes.to_vec();
    v.resize(bytes.len().div_ceil(4) * 4, 0);
    g.write_bytes_at(&buf, 0, &v);
    buf
}

fn stored(g: &Gpu, w: &Weights, name: &str) -> Option<Stored> {
    let pk = w.packed(name).unwrap_or_else(|e| panic!("{e}"))?;
    let host = w.take(name).unwrap_or_else(|e| panic!("{e}"));
    Some(match pk {
        Packed::Fp8Tiles { n, k, block, payload, scales } => {
            let weight = Weight::from_stored_fp8(Fp8Format::E4M3, bytes_buf(g, &payload), g.storage_init("scales", &scales), n as u32, k as u32, block as u32);
            Stored { weight, n, k, fp4: false, host }
        }
        Packed::Mxfp4 { n, k, payload, scales } => Stored { weight: Weight::from_stored_mxfp4(bytes_buf(g, &payload), bytes_buf(g, &scales), n as u32, k as u32), n, k, fp4: true, host },
    })
}

/// `x [m, k] @ w [n, k]^T` in f64, and per output the sum of the terms' magnitudes.
fn f64_product(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut y = vec![0.0; m * n];
    let mut a = vec![0.0; m * n];
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        for c in 0..n {
            let wr = &w[c * k..(c + 1) * k];
            let (mut s, mut t) = (0.0f64, 0.0f64);
            for (xv, wv) in xr.iter().zip(wr) {
                let p = f64::from(*xv) * f64::from(*wv);
                s += p;
                t += p.abs();
            }
            y[r * n + c] = s;
            a[r * n + c] = t;
        }
    }
    (y, a)
}

/// The worst output's distance from the f64 sum in units of `eps * sum |terms|`, and the largest relative to the
/// product's largest output.
fn floors(got: &[f32], want: &[f64], abs: &[f64], eps: f64) -> (f64, f64) {
    let big = want.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-30);
    got.iter().zip(want).zip(abs).fold((0f64, 0f64), |(f, r), ((g, w), a)| {
        let e = (f64::from(*g) - w).abs();
        (f.max(e / (eps * a).max(1e-300)), r.max(e / big))
    })
}

fn bf16_round(v: f32) -> f32 {
    let b = v.to_bits();
    f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
}

/// The weights of layer `l` the probe runs and the golden input tap each reads (`None`: `w2`, over the f64 GLU).
fn products(w: &Weights, taps: &std::collections::HashMap<String, checkpoint::safetensors::StTensor>, phase: &str, l: usize) -> Vec<(String, Option<String>)> {
    let pre = format!("layers.{l}.");
    let mut out = Vec::new();
    let mut names: Vec<&String> = w.names().filter(|n| n.starts_with(&pre) && !n.contains(".ffn.experts.") && !n.contains(".engram.") && w.is_packed(n)).collect();
    names.sort();
    for n in names {
        let m = &n[pre.len()..];
        let input = if m.starts_with("attn.wo_b.") {
            "attn.wo_b.in"
        } else if m.starts_with("attn.wq_b.") || m.starts_with("attn.indexer.wq_b.") {
            "attn.q_norm.out"
        } else if m.starts_with("ffn.shared_experts.w1.") || m.starts_with("ffn.shared_experts.w3.") {
            "ffn.shared_experts.in"
        } else if m.starts_with("ffn.shared_experts.w2.") {
            out.push((n.clone(), None));
            continue;
        } else if m.starts_with("attn.") {
            "attn_norm.out"
        } else {
            continue;
        };
        out.push((n.clone(), Some(format!("{pre}{input}"))));
    }
    let mut experts: Vec<usize> = taps
        .keys()
        .filter_map(|k| k.strip_prefix(&format!("{phase}/{pre}ffn.experts.")).and_then(|r| r.strip_suffix(".in")).and_then(|e| e.parse().ok()))
        .collect();
    experts.sort_unstable();
    for e in experts {
        for p in ["w1", "w3"] {
            out.push((format!("{pre}ffn.experts.{e}.{p}.weight"), Some(format!("{pre}ffn.experts.{e}.in"))));
        }
        out.push((format!("{pre}ffn.experts.{e}.w2.weight"), None));
    }
    out
}

/// `silu(a) * b`, the GLU the reference feeds `w2` (in f64, rounded to f32).
fn glu(a: &[f64], b: &[f64]) -> Vec<f32> {
    a.iter().zip(b).map(|(a, b)| (a / (1.0 + (-a).exp()) * b) as f32).collect()
}

/// One product over every candidate of its slot: `(label, output)`, the default (the device's tuned choice) first.
fn run_candidates(slot: &str, natives: &[String], extra: &[&str], run: &dyn Fn() -> Vec<f32>) -> Vec<(String, Vec<f32>)> {
    let mut out = vec![("default".to_string(), run())];
    for c in extra.iter().map(|s| s.to_string()).chain(natives.iter().cloned()) {
        let _pin = gpu_core::pin_candidate(slot, &c);
        out.push((c, run()));
    }
    out
}

#[brain_testutil::test]
#[ignore = "a numerics probe for one GPU with the release and its goldens: every candidate of the products the whole-model test takes, on real weights and activations, against f64"]
fn the_products_of_stored_weights_are_their_f64_sums_on_real_weights() {
    let Some(r) = release() else { return };
    let Some((dir, _)) = goldens(&r, "golden/deepseek41-full") else { return };
    let path = dir.join("quant/text.safetensors");
    if !path.is_file() {
        brain_testutil::skip(&format!("{}: absent", path.display()));
        return;
    }
    let layers: Vec<usize> = brain_testutil::param("ds41-probe-layers", "22,39".to_string()).split(',').map(|v| v.trim().parse().expect("--param ds41-probe-layers: layer numbers")).collect();
    let taps = brain_testutil::parity::load(&path);
    let g = gpu_core::testgpu::dev(kernels());
    let w = Weights::open(&r.ckpt, &r.cfg).unwrap_or_else(|e| panic!("{e}"));
    let ops = Ops::new(g.share()).ok();
    let offered = gpu_core::native_candidates_offered();
    println!("native candidates offered (tuned slots): {offered:?}");
    let natives = |slot: &str, fallback: &[&str]| -> Vec<String> {
        let mut v: Vec<String> = offered.iter().filter(|(s, c)| s == slot && c != gpu_core::NATIVE_REFERENCE && c != gpu_core::NATIVE_PORTABLE).map(|(_, c)| c.clone()).collect();
        if v.is_empty() {
            v = fallback.iter().map(|s| s.to_string()).collect();
        }
        v
    };
    let mut failures = Vec::new();
    let mut worst: std::collections::BTreeMap<String, (f64, String)> = std::collections::BTreeMap::new();
    for &l in &layers {
        for (phase, decode) in [("decode.0", true), ("prefill", false)] {
            let mut glu_in: std::collections::HashMap<String, Vec<f64>> = std::collections::HashMap::new();
            for (name, input) in products(&w, &taps, phase, l) {
                let Some(st) = stored(&g, &w, &name) else { continue };
                let (n, k) = (st.n, st.k);
                // the input rows: a golden tap, or the GLU of this expert's (or the shared expert's) f64 w1 and w3
                let x: Vec<f32> = match &input {
                    Some(t) => match taps.get(&format!("{phase}/{t}")) {
                        Some(v) => v.data.clone(),
                        None => continue,
                    },
                    None => {
                        let base = name.trim_end_matches("w2.weight");
                        match (glu_in.get(&format!("{base}w1")), glu_in.get(&format!("{base}w3"))) {
                            (Some(a), Some(b)) => glu(a, b),
                            _ => continue,
                        }
                    }
                };
                if x.is_empty() || !x.len().is_multiple_of(k) {
                    println!("  {phase} {name}: input of {} values does not fit k = {k}, skipped", x.len());
                    continue;
                }
                let m = x.len() / k;
                // the op façade reads bf16 activations: its exact operands are the bf16 rows
                let xin: Vec<f32> = if decode { x.clone() } else { x.iter().map(|&v| bf16_round(v)).collect() };
                let (want, abs) = f64_product(&xin, &st.host, m, n, k);
                if name.ends_with("w1.weight") || name.ends_with("w3.weight") {
                    glu_in.insert(name.trim_end_matches(".weight").to_string(), want.clone());
                }
                let xb = g.storage(x.len() as u64);
                g.write_f32(&xb, &x);
                let y = g.storage((m * n) as u64);
                let (slot, outs) = if decode {
                    let slot = if st.fp4 { "matmul_mxfp4_gemv#MAXM=1" } else { "matmul_fp8_gemv#MAXM=1" };
                    let fallback: &[&str] = if st.fp4 { &["matmul_mxfp4_gemv_m1"] } else { &["matmul_fp8_gemv_m1"] };
                    let run = || {
                        g.write_f32(&y, &vec![f32::NAN; m * n]);
                        let step = stored_gemv_step(&g, &st.weight, (0, n as u32), &xb, 0, m as u32, &y, 0).expect("the stored GEMV serves a one-row product");
                        g.submit(&[], &[step]);
                        g.poll_wait();
                        g.read(&y, m * n)
                    };
                    (slot, run_candidates(slot, &natives(slot, fallback), &[gpu_core::NATIVE_REFERENCE], &run))
                } else {
                    let Some(ops) = &ops else { continue };
                    if st.fp4 {
                        continue; // a prefill's routed experts take the f32 decode (no bf16-exact route), not probed here
                    }
                    let slot = "matmul_fp8_native";
                    let run = || {
                        g.write_f32(&y, &vec![f32::NAN; m * n]);
                        let act = ops.act_f32(&xb, 0, m as u32, k as u32);
                        let mut steps = Vec::new();
                        fp8_bf16_activations(|| ops.matmul_rows(&mut steps, &st.weight, (0, n as u32), &act, &y, 0));
                        g.submit(&[], &steps);
                        g.poll_wait();
                        g.read(&y, m * n)
                    };
                    // bf16 activations: the products of the bf16 rows are exact, the accumulation f32, so the floor is f32's
                    (slot, run_candidates(slot, &natives(slot, &["matmul_fp8_dq_mma_o2"]), &[gpu_core::NATIVE_PORTABLE], &run))
                };
                let default = outs[0].1.clone();
                let mut line = format!("  {phase:<8} {name:<44} {} [{m} x {k}] x [{n}]^T:", if st.fp4 { "mxfp4" } else { "fp8  " });
                for (label, got) in &outs {
                    let (f, rel) = floors(got, &want, &abs, EPS32);
                    let same = if label != "default" && *got == default { " =default" } else { "" };
                    line.push_str(&format!(" {label} {f:.2} floors (rel {rel:.1e}){same};"));
                    let key = format!("{phase} {} {label}", if st.fp4 { "mxfp4" } else { "fp8" });
                    let e = worst.entry(key).or_insert((0.0, String::new()));
                    if f > e.0 {
                        *e = (f, name.clone());
                    }
                    if f.is_nan() || f > ALPHA.max((k as f64).sqrt()) {
                        failures.push(format!("{phase} {name} {label} ({slot}): {f:.2} floors"));
                    }
                }
                println!("{line}");
            }
        }
    }
    println!("worst per phase, tier and candidate (fp32 floors of the output):");
    for (k, (f, at)) in &worst {
        println!("  {k:<48} {f:.2} at {at}");
    }
    println!("{}", gpu_core::native_selection_report());
    assert!(failures.is_empty(), "{} products past max({ALPHA}, sqrt(k)) floors: {:?}", failures.len(), &failures[..failures.len().min(12)]);
}
