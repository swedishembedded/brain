// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reference-parity gates for mixture-of-experts layers for its clients. If your team
// needs expertise in proving a router and its experts compute what the reference computes then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The shared MoE operations replay DeepSeek-V4.1 Flash's reference (`inference/model.py` `Gate`, `Expert`, `MoE`) on
//! the tiny configuration `tools/goldens/deepseek41_dump_reference.py` writes (8 routed experts, top 3, one shared
//! expert, sqrt-softplus scores, noaux bias with a second `bias_vl` vector for image tokens, renormalised with
//! `+ 1e-20`, scaled by 1.5, SwiGLU clamped at 10 with expert weights scaled so the clamp fires).
//!
//! Every MoE layer of every phase of the fp32 run (activation fake-quant off; the weights are the stored fp8/fp4
//! values dequantized, `tiny/hf-fp32`) is replayed from its recorded input (`ffn.gate.in`): router logits, the router
//! (`router_fwd_biased`, the image mask choosing the bias vector per token), each routed expert
//! (`expert_fwd_glu_weight_first` under `GatedAct::Clamped`), the shared expert (`shared_expert_fwd_glu`), and the
//! layer output. The text run covers prefill and six decode steps, the image run a prompt with an 8-token image span
//! (the `bias_vl` rows) and three decode steps.
//!
//! ## Tolerances
//!
//! Selections are compared exactly (the set of experts per token); the margin between the third and fourth biased
//! scores is printed against the scores' own error bound, so a near-tie would be visible. Values are held to the
//! binary32 round-off bound of their longest chain (`brain_testutil::rounding::agreement_bound`), evaluated per
//! element in f64 from the recorded operands: a logit to `2 gamma_64 sum|x w|`, a score to that times `|ds/dl|`, an
//! expert output to `2 gamma_k sum_j |w2[d, j]| A_j` with `A_j` the first-order bound of the weighted hidden value's
//! own error (`w (|silu'(g)| |u| S_g + |silu(g)| S_u + |h|)`, the clamped terms dropped), `k` the chain length; the
//! layer output to the sum of its terms' bounds. Each comparison prints its worst `error / bound` ratio.

use std::collections::{BTreeSet, HashMap};

use brain_testutil::rounding::{agreement_bound, U};
use gpu_core::Gpu;
use model::glu::{expert_fwd_glu_weight_first, GatedAct, GluIds, GluLayout, GluScratch, GluSpec, GluWeights};
use model::moe::{router_fwd_biased, shared_expert_fwd_glu, MoeIds, MoeShape, RouterBias, RouterKind, SharedExpertIds, SharedExpertScratch};

const DUMPER: &str = "tools/goldens/deepseek41_dump_reference.py";
const D: usize = 64;
const FF: usize = 32;
const E: usize = 8;
const K: usize = 3;
const LIMIT: f32 = 10.0;
const SCALE: f32 = 1.5;

const PIPES: &[(&str, &str)] = &[
    ("matmul", kernels::MATMUL),
    ("router_gate_sigmoid", kernels::ROUTER_GATE_SIGMOID),
    ("moe_linear_gated", kernels::MOE_LINEAR_GATED),
    ("glu_act", kernels::GLU_ACT),
    ("glu_act_bwd", kernels::GLU_ACT_BWD),
    ("silu_mul", kernels::SILU_MUL),
    ("scale_add", kernels::SCALE_ADD),
    ("add_inplace", kernels::ADD_INPLACE),
    ("sigmoid", kernels::SIGMOID),
    ("scale_row", kernels::SCALE_ROW),
    ("add2", kernels::ADD2),
];

pub(crate) struct Golden {
    pub weights: HashMap<String, Vec<f32>>,
    pub text: HashMap<String, Vec<f32>>,
    pub vl: HashMap<String, Vec<f32>>,
}

fn read(path: &std::path::Path) -> HashMap<String, Vec<f32>> {
    checkpoint::safetensors::read(&path.to_string_lossy()).unwrap_or_else(|e| panic!("{e}")).into_iter().map(|t| (t.name, t.data)).collect()
}

/// The fp32 goldens and the tiny checkpoint's f32 weights, or `None` (skipped by name) when absent.
pub(crate) fn golden() -> Option<Golden> {
    let dir = brain_testutil::testdata_path("golden/deepseek41");
    let src = brain_testutil::golden::Source::open(&dir, DUMPER)?;
    if !src.require(&[("dim", D as i64), ("moe_inter_dim", FF as i64), ("n_routed_experts", E as i64), ("engram_head_dim", 32), ("n_layers", 9)]) {
        return None;
    }
    Some(Golden { weights: read(&dir.join("tiny/hf-fp32/model.safetensors")), text: read(&dir.join("fp32/text.safetensors")), vl: read(&dir.join("fp32/vl.safetensors")) })
}

fn tap<'a>(m: &'a HashMap<String, Vec<f32>>, k: &str) -> &'a [f32] {
    m.get(k).unwrap_or_else(|| panic!("golden has no tap {k}; re-run {DUMPER}"))
}

/// Worst `|got - want| / bound` over a comparison, failing above 1.
struct Ratio {
    what: String,
    worst: f64,
    at: String,
}

impl Ratio {
    fn new(what: &str) -> Ratio {
        Ratio { what: what.to_string(), worst: 0.0, at: String::new() }
    }

    fn see(&mut self, got: f32, want: f32, bound: f64, at: impl FnOnce() -> String) {
        // A floor of a few units in the last place of the value itself, for the final rounding.
        let bound = bound + 4.0 * U * f64::from(want.abs()) + f64::MIN_POSITIVE;
        let r = f64::from((got - want).abs()) / bound;
        assert!(r <= 1.0, "{}: {} vs reference {} (bound {bound:.3e}) at {}", self.what, got, want, at());
        if r > self.worst {
            self.worst = r;
            self.at = at();
        }
    }

    fn report(&self) {
        eprintln!("{}: worst error/bound {:.3} at {}", self.what, self.worst, self.at);
    }
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn dsilu(x: f64) -> f64 {
    let s = 1.0 / (1.0 + (-x).exp());
    s + x * s * (1.0 - s)
}

/// `x [rows, k] @ w[n, k]^T` in f64 and its absolute-term sums.
fn mm64(x: &[f32], w: &[f32], rows: usize, k: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut y = vec![0f64; rows * n];
    let mut s = vec![0f64; rows * n];
    for r in 0..rows {
        for o in 0..n {
            for i in 0..k {
                let t = f64::from(x[r * k + i]) * f64::from(w[o * k + i]);
                y[r * n + o] += t;
                s[r * n + o] += t.abs();
            }
        }
    }
    (y, s)
}

/// Per-element error bound of a clamped-SwiGLU expert `w2(wt * act(w1 x, w3 x))` over `rows` inputs, with the routing
/// weight `wt[r]` (1 for the shared expert).
fn expert_bound(x: &[f32], wt: &[f32], w1: &[f32], w3: &[f32], w2: &[f32], rows: usize) -> Vec<f64> {
    let ((g, sg), (u, su)) = (mm64(x, w1, rows, D, FF), mm64(x, w3, rows, D, FF));
    let lim = f64::from(LIMIT);
    let k = D + FF + 8;
    let mut out = vec![0f64; rows * D];
    for r in 0..rows {
        let a: Vec<f64> = (0..FF)
            .map(|j| {
                let (gv, uv) = (g[r * FF + j], u[r * FF + j]);
                let (gc, uc) = (gv.min(lim), uv.clamp(-lim, lim));
                let dg = if gv < lim { dsilu(gc).abs() * uc.abs() * sg[r * FF + j] } else { 0.0 };
                let du = if uv.abs() < lim { silu(gc).abs() * su[r * FF + j] } else { 0.0 };
                f64::from(wt[r].abs()) * (dg + du + (silu(gc) * uc).abs())
            })
            .collect();
        for d in 0..D {
            let s: f64 = (0..FF).map(|j| f64::from(w2[d * FF + j]).abs() * a[j]).sum();
            out[r * D + d] = agreement_bound(k, s);
        }
    }
    out
}

struct Dev {
    g: Gpu,
    ids: MoeIds,
    glu: GluIds,
    shared: SharedExpertIds,
    add_inplace: usize,
}

fn dev() -> Dev {
    let g = gpu_core::testgpu::dev(PIPES);
    let k = |n: &str| g.kernel_index(n).unwrap_or_else(|| panic!("{n} not registered"));
    Dev {
        ids: MoeIds { router_gate: k("router_gate_sigmoid"), linear_gated: k("moe_linear_gated"), silu_mul: k("silu_mul"), scale_add: k("scale_add") },
        glu: GluIds { act: k("glu_act"), act_bwd: k("glu_act_bwd") },
        shared: SharedExpertIds { matmul: k("matmul"), silu_mul: k("silu_mul"), sigmoid: k("sigmoid"), scale_row: k("scale_row"), add2: k("add2") },
        add_inplace: k("add_inplace"),
        g,
    }
}

const KIND: RouterKind = RouterKind::SqrtSoftplusNoAuxTc { norm_topk_prob: true, routed_scaling: SCALE };
const SPEC: GluSpec = GluSpec { act: GatedAct::Clamped { limit: LIMIT }, layout: GluLayout::Separate };

/// The `(phase prefix, layer)` pairs with a recorded MoE input.
fn moe_sites(taps: &HashMap<String, Vec<f32>>) -> Vec<(String, usize)> {
    let mut v: Vec<(String, usize)> = taps
        .keys()
        .filter_map(|k| {
            let (phase, rest) = k.split_once("/layers.")?;
            let layer = rest.strip_suffix(".ffn.gate.in")?;
            Some((phase.to_string(), layer.parse().ok()?))
        })
        .collect();
    v.sort();
    v
}

struct Totals {
    sites: usize,
    tokens: usize,
    image_tokens: usize,
    min_margin: f64,
}

fn replay(d: &Dev, w: &HashMap<String, Vec<f32>>, taps: &HashMap<String, Vec<f32>>, ratios: &mut [Ratio; 6], tot: &mut Totals) {
    let g = &d.g;
    for (phase, layer) in moe_sites(taps) {
        let t = |s: &str| tap(taps, &format!("{phase}/layers.{layer}.ffn.{s}"));
        let wt = |s: &str| w.get(&format!("layers.{layer}.ffn.{s}")).unwrap_or_else(|| panic!("tiny checkpoint has no layers.{layer}.ffn.{s}")).as_slice();
        let x = t("gate.in");
        let rows = x.len() / D;
        let image: Vec<u32> = taps.get(&format!("{phase}/layers.{layer}.ffn.gate.image_mask")).map(|m| m.iter().map(|&v| (v != 0.0) as u32).collect()).unwrap_or_else(|| vec![0; rows]);
        tot.sites += 1;
        tot.tokens += rows;
        tot.image_tokens += image.iter().filter(|&&v| v == 1).count();

        // router
        let gw = wt("gate.weight");
        let mut table = wt("gate.bias").to_vec();
        table.extend_from_slice(wt("gate.bias_vl"));
        let shape = MoeShape { rows: rows as u32, d_model: D as u32, moe_ff: FF as u32, n_experts: E as u32, top_k: K as u32 };
        let (xb, gwb, tb) = (g.storage_init("x", x), g.storage_init("gate_w", gw), g.storage_init("bias", &table));
        let row_set = model::routing::upload_experts(g, &image);
        let (logits, gate, probs) = (g.storage((rows * E) as u64), g.storage((rows * E) as u64), g.storage((rows * E) as u64));
        g.submit(
            &[],
            &[
                g.step(d.shared.matmul, &[&xb, &gwb, &logits], &[rows as u32, D as u32, E as u32], (rows * E) as u32),
                router_fwd_biased(g, &d.ids, KIND, &shape, &logits, RouterBias::PerRow { table: &tb, sets: 2, row_set: &row_set }, &gate, Some(&probs)),
            ],
        );
        let (gate_h, probs_h) = (g.read(&gate, rows * E), g.read(&probs, rows * E));
        let (l64, ls) = mm64(x, gw, rows, D, E);
        let (want_s, want_b, want_w, want_i) = (t("gate.scores"), t("gate.biased_scores"), t("gate.weights"), t("gate.indices"));
        let mut s_bound = vec![0f64; rows * E];
        for i in 0..rows * E {
            let l = l64[i];
            let sp = if l > 20.0 { l } else { l.exp().ln_1p() };
            let ds = if l > 20.0 { 1.0 } else { 1.0 / (1.0 + (-l).exp()) } / (2.0 * sp.sqrt());
            s_bound[i] = ds * agreement_bound(D, ls[i]) + 8.0 * U * sp.sqrt();
            ratios[0].see(probs_h[i], want_s[i], s_bound[i], || format!("{phase} layer {layer} row {} expert {}", i / E, i % E));
        }
        for r in 0..rows {
            let want: BTreeSet<usize> = want_i[r * K..(r + 1) * K].iter().map(|&v| v as usize).collect();
            let got: BTreeSet<usize> = (0..E).filter(|&e| gate_h[r * E + e] != 0.0).collect();
            assert_eq!(got, want, "{phase} layer {layer} row {r}: experts (image token: {})", image[r]);
            // the margin of the selection: K-th vs (K+1)-th biased score, in units of their error bounds
            let mut b: Vec<(f32, usize)> = (0..E).map(|e| (want_b[r * E + e], e)).collect();
            b.sort_by(|p, q| q.0.total_cmp(&p.0));
            let margin = f64::from(b[K - 1].0 - b[K].0) / (s_bound[r * E + b[K - 1].1] + s_bound[r * E + b[K].1]);
            tot.min_margin = tot.min_margin.min(margin);
            let z: f64 = want.iter().map(|&e| f64::from(want_s[r * E + e])).sum();
            let zb: f64 = want.iter().map(|&e| s_bound[r * E + e]).sum();
            for (j, &e) in want_i[r * K..(r + 1) * K].iter().enumerate() {
                let e = e as usize;
                let s = f64::from(want_s[r * E + e]);
                let bound = f64::from(SCALE) * (s_bound[r * E + e] / z + s * zb / (z * z));
                ratios[1].see(gate_h[r * E + e], want_w[r * K + j], bound, || format!("{phase} layer {layer} row {r} expert {e}"));
            }
        }

        // routed experts, weight first, one at a time (each one's own output against its tap), summed
        let acc = g.storage((rows * D) as u64);
        let tmp = g.storage((rows * D) as u64);
        let (gu, up, h, hw, eo) = (g.storage((rows * FF) as u64), g.storage((rows * FF) as u64), g.storage((rows * FF) as u64), g.storage((rows * FF) as u64), g.storage((rows * D) as u64));
        let mut out_bound = vec![0f64; rows * D];
        g.submit(&[&acc], &[]);
        for e in 0..E {
            let (w1, w3, w2) = (wt(&format!("experts.{e}.w1.weight")), wt(&format!("experts.{e}.w3.weight")), wt(&format!("experts.{e}.w2.weight")));
            let (w1b, w3b, w2b) = (g.storage_init("w1", w1), g.storage_init("w3", w3), g.storage_init("w2", w2));
            let gw = GluWeights { gate_w: &w1b, up_w: Some(&w3b), down_w: &w2b, gate_off: 0, down_off: 0 };
            let sc = GluScratch { gate_up: &gu, up: Some(&up), h: &h, expert_out: &eo };
            let mut steps = expert_fwd_glu_weight_first(g, &d.ids, d.add_inplace, &d.glu, &SPEC, &shape, &xb, &gate, &gw, &sc, &hw, &tmp, e as u32, false, None);
            steps.push(g.step(d.add_inplace, &[&acc, &tmp], &[(rows * D) as u32], (rows * D) as u32));
            g.submit(&[], &steps);
            let got = g.read(&tmp, rows * D);
            let Some(tokens) = taps.get(&format!("{phase}/layers.{layer}.ffn.experts.{e}.tokens")) else {
                assert!(got.iter().all(|&v| v == 0.0), "{phase} layer {layer} expert {e}: no token routed, the output must be 0");
                continue;
            };
            let (ein, ew, eout) = (t(&format!("experts.{e}.in")), t(&format!("experts.{e}.weight")), t(&format!("experts.{e}.out")));
            let bound = expert_bound(ein, ew, w1, w3, w2, tokens.len());
            for (i, &tok) in tokens.iter().enumerate() {
                let r = tok as usize;
                assert_eq!(&x[r * D..(r + 1) * D], &ein[i * D..(i + 1) * D], "{phase} layer {layer} expert {e}: recorded input row");
                for c in 0..D {
                    ratios[2].see(got[r * D + c], eout[i * D + c], bound[i * D + c], || format!("{phase} layer {layer} expert {e} token {r} dim {c}"));
                    out_bound[r * D + c] += bound[i * D + c] + f64::from(eout[i * D + c]).abs() * (8.0 * U);
                }
            }
        }

        // shared expert, then the layer output
        let (s1, s3, s2) = (wt("shared_experts.w1.weight"), wt("shared_experts.w3.weight"), wt("shared_experts.w2.weight"));
        let (s1b, s3b, s2b) = (g.storage_init("s1", s1), g.storage_init("s3", s3), g.storage_init("s2", s2));
        let (sh_out, mlp_out, unused) = (g.storage((rows * D) as u64), g.storage((rows * D) as u64), g.storage(rows as u64));
        let scratch = SharedExpertScratch { gate_pre: &gu, up: &up, h: &h, mlp_out: &mlp_out, gate_logits: &unused, gate_scalar: &unused, scaled: &tmp };
        let steps = shared_expert_fwd_glu(g, &d.shared, &d.glu, &SPEC, None, rows as u32, D as u32, FF as u32, &xb, &s1b, &s3b, &s2b, None, &scratch, &acc, &sh_out, None);
        g.submit(&[], &steps);
        let (g1, g3, mo, out) = (g.read(&gu, rows * FF), g.read(&up, rows * FF), g.read(&mlp_out, rows * D), g.read(&sh_out, rows * D));
        let ((_, s1s), (_, s3s)) = (mm64(x, s1, rows, D, FF), mm64(x, s3, rows, D, FF));
        for i in 0..rows * FF {
            ratios[3].see(g1[i], t("shared_experts.w1.out")[i], agreement_bound(D, s1s[i]), || format!("{phase} layer {layer} shared w1 [{i}]"));
            ratios[3].see(g3[i], t("shared_experts.w3.out")[i], agreement_bound(D, s3s[i]), || format!("{phase} layer {layer} shared w3 [{i}]"));
        }
        let sb = expert_bound(x, &vec![1.0; rows], s1, s3, s2, rows);
        let ffn_out = t("out");
        for i in 0..rows * D {
            ratios[4].see(mo[i], t("shared_experts.out")[i], sb[i], || format!("{phase} layer {layer} shared out [{i}]"));
            let bound = out_bound[i] + sb[i] + 8.0 * U * f64::from(ffn_out[i].abs() + t("shared_experts.out")[i].abs());
            ratios[5].see(out[i], ffn_out[i], bound, || format!("{phase} layer {layer} ffn out row {} dim {}", i / D, i % D));
        }
    }
}

#[brain_testutil::test]
fn router_experts_and_shared_expert_replay_the_reference_moe() {
    let Some(gd) = golden() else { return };
    let d = dev();
    let mut ratios = [Ratio::new("scores"), Ratio::new("routed weights"), Ratio::new("routed expert outputs"), Ratio::new("shared w1/w3"), Ratio::new("shared expert output"), Ratio::new("layer output")];
    let mut text = Totals { sites: 0, tokens: 0, image_tokens: 0, min_margin: f64::INFINITY };
    replay(&d, &gd.weights, &gd.text, &mut ratios, &mut text);
    let mut vl = Totals { sites: 0, tokens: 0, image_tokens: 0, min_margin: f64::INFINITY };
    replay(&d, &gd.weights, &gd.vl, &mut ratios, &mut vl);
    eprintln!(
        "text: {} MoE calls, {} token rows; image run: {} calls, {} rows ({} image-span rows on bias_vl); smallest selection margin {:.1} / {:.1} bounds",
        text.sites, text.tokens, vl.sites, vl.tokens, vl.image_tokens, text.min_margin, vl.min_margin
    );
    assert!(text.sites >= 9 * 7 && vl.sites >= 9 * 4, "too few MoE calls replayed ({} text, {} image)", text.sites, vl.sites);
    assert!(vl.image_tokens > 0, "the image run must route image-span tokens through bias_vl");
    for r in &ratios {
        r.report();
    }
}

/// The selection bias of an image-span token is `bias_vl`: routing the image run's tokens with the text bias instead
/// changes at least one selection the reference made (so the replay above proves the per-token switch, not a no-op).
#[brain_testutil::test]
fn the_image_bias_changes_routing_in_the_reference_run() {
    let Some(gd) = golden() else { return };
    let d = dev();
    let g = &d.g;
    let mut changed = 0;
    for (phase, layer) in moe_sites(&gd.vl) {
        let Some(mask) = gd.vl.get(&format!("{phase}/layers.{layer}.ffn.gate.image_mask")) else { continue };
        let x = tap(&gd.vl, &format!("{phase}/layers.{layer}.ffn.gate.in"));
        let rows = x.len() / D;
        let wt = |s: &str| gd.weights[&format!("layers.{layer}.ffn.{s}")].as_slice();
        let shape = MoeShape { rows: rows as u32, d_model: D as u32, moe_ff: FF as u32, n_experts: E as u32, top_k: K as u32 };
        let (xb, gwb, bias) = (g.storage_init("x", x), g.storage_init("gw", wt("gate.weight")), g.storage_init("bias", wt("gate.bias")));
        let (logits, gate, probs) = (g.storage((rows * E) as u64), g.storage((rows * E) as u64), g.storage((rows * E) as u64));
        g.submit(&[], &[g.step(d.shared.matmul, &[&xb, &gwb, &logits], &[rows as u32, D as u32, E as u32], (rows * E) as u32), router_fwd_biased(g, &d.ids, KIND, &shape, &logits, RouterBias::Shared(&bias), &gate, Some(&probs))]);
        let gate_h = g.read(&gate, rows * E);
        let idx = tap(&gd.vl, &format!("{phase}/layers.{layer}.ffn.gate.indices"));
        for r in (0..rows).filter(|&r| mask[r] != 0.0) {
            let want: BTreeSet<usize> = idx[r * K..(r + 1) * K].iter().map(|&v| v as usize).collect();
            let got: BTreeSet<usize> = (0..E).filter(|&e| gate_h[r * E + e] != 0.0).collect();
            changed += (got != want) as usize;
        }
    }
    assert!(changed > 0, "no image-span token's routing depends on bias_vl in this golden: the per-token bias is untested");
    eprintln!("{changed} image-span token routings differ under the text bias");
}
