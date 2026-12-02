// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the backward ops of DeepSeek V4's attention family, each gradient-checked and held to its host reference:
//! - `sparse_attn_sink` (`sparse_attn_sink_bwd_steps`: the query half and the inverse-list KV half) for `q`, the shared
//!   K==V rows and the sink logits, with masked slots, a row that indexes nothing, a KV row two slots of one list point
//!   at and a row no list points at; and at the real head width over lists longer than one online-softmax block;
//! - the compressor's gated pool (`gated_pool_bwd_step`) for the pooled rows and their scores;
//! - the grouped low-rank output projection (`grouped_oproj_bwd_steps`) for its input, at one row and several.
//!
//! Finite differences: `gradcheck::elementwise_check` (central, every element) of a fixed random linear functional of
//! the forward's output against the device backward, held to 2 % or 1e-3 absolute as the repository's other op
//! gradchecks; the device backward against the host reference to 1e-5 of the operand scale (summation order and `exp`
//! ulps only).

use std::collections::HashMap;

use data::rng::{random_seed, Lcg};
use gpu_core::{DeviceBuffer, Gpu, Step};
use gradcheck::{elementwise_check, CheckModel};
use model::grouped_oproj::{grouped_oproj_bwd_host, grouped_oproj_bwd_steps, grouped_oproj_steps, OprojScratch, OprojShape};
use model::kv_compress::{gated_pool_bwd_host, gated_pool_bwd_step, gated_pool_step};
use model::sparse_attn_sink::{bwd_scratch_words, inverse_lists, sparse_attn_sink_bwd_host, sparse_attn_sink_bwd_steps, sparse_attn_sink_step, Numerics, SparseBwd, SparseShape};

const KS: [(&str, &str); 9] = [
    model::grouped_oproj::KERNELS[0],
    model::grouped_oproj::KERNELS[1],
    model::grouped_oproj::KERNELS[2],
    model::grouped_oproj::BWD_KERNELS[0],
    model::kv_compress::KERNELS[0],
    model::kv_compress::BWD_KERNELS[0],
    model::sparse_attn_sink::KERNELS[0],
    model::sparse_attn_sink::BWD_KERNELS[0],
    model::sparse_attn_sink::BWD_KERNELS[1],
];

fn k(g: &Gpu, name: &str) -> usize {
    g.kernel_index(name).unwrap_or_else(|| panic!("kernel {name} not registered"))
}

/// `max |got - want| / max |want|`.
fn rel(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().chain(want).all(|v| v.is_finite()), "a non-finite gradient");
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(f32::MIN_POSITIVE);
    got.iter().zip(want).fold(0.0f32, |m, (g, w)| m.max((g - w).abs())) / scale
}

fn words(g: &Gpu, v: &[u32]) -> DeviceBuffer {
    model::routing::upload_experts(g, v)
}

fn i32_buf(g: &Gpu, v: &[i32]) -> DeviceBuffer {
    words(g, &v.iter().map(|&i| i as u32).collect::<Vec<_>>())
}

type Steps = Box<dyn Fn(&Gpu, &HashMap<String, (DeviceBuffer, DeviceBuffer, usize)>, &DeviceBuffer) -> Vec<Step>>;

/// One op under the checker: parameters (value, gradient, length), the output and a fixed random weighting of it (the
/// loss is `sum w * out`), the forward's steps, and the backward's steps from the loss gradient `w` into every
/// parameter's gradient buffer (written).
struct OpCheck {
    g: Gpu,
    params: HashMap<String, (DeviceBuffer, DeviceBuffer, usize)>,
    out: DeviceBuffer,
    w: Vec<f32>,
    dy: DeviceBuffer,
    fwd: Steps,
    bwd: Steps,
    /// A parameter whose gradient the backward writes per row and the check sums (`(name, rows)`).
    summed: Option<(String, usize)>,
}

impl OpCheck {
    fn new(g: Gpu, params: Vec<(&str, Vec<f32>)>, n_out: usize, seed: u64, fwd: Steps, bwd: Steps, summed: Option<(&str, usize)>) -> OpCheck {
        let mut r = Lcg::new(seed);
        let w = r.vec_scaled(n_out, 1.0);
        let rows_of = |n: &str| summed.filter(|s| s.0 == n).map_or(1, |s| s.1);
        let params = params.into_iter().map(|(n, v)| (n.to_string(), (g.storage_init(n, &v), g.storage((v.len() * rows_of(n)) as u64), v.len()))).collect();
        OpCheck { out: g.storage(n_out as u64), dy: g.storage_init("dy", &w), w, params, fwd, bwd, summed: summed.map(|(n, r)| (n.to_string(), r)), g }
    }

    fn grads(&self) -> HashMap<String, Vec<f32>> {
        self.zero_grads();
        self.backward();
        self.params.keys().map(|n| (n.clone(), self.read_grad(n))).collect()
    }
}

impl CheckModel for OpCheck {
    fn param_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.params.keys().cloned().collect();
        v.sort();
        v
    }
    fn read_weight(&self, name: &str) -> Vec<f32> {
        self.g.read(&self.params[name].0, self.params[name].2)
    }
    fn write_weight(&self, name: &str, data: &[f32]) {
        self.g.write_f32(&self.params[name].0, data);
    }
    fn read_grad(&self, name: &str) -> Vec<f32> {
        match &self.summed {
            Some((n, rows)) if n == name => {
                let per = self.params[name].2;
                let all = self.g.read(&self.params[name].1, per * rows);
                (0..per).map(|i| (0..*rows).map(|r| all[r * per + i]).sum()).collect()
            }
            _ => self.g.read(&self.params[name].1, self.params[name].2),
        }
    }
    fn loss(&self) -> f32 {
        self.g.submit(&[], &(self.fwd)(&self.g, &self.params, &self.out));
        let y = self.g.read(&self.out, self.w.len());
        y.iter().zip(&self.w).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() as f32
    }
    fn zero_grads(&self) {
        for (n, (_, gb, len)) in &self.params {
            let rows = self.summed.as_ref().filter(|s| &s.0 == n).map_or(1, |s| s.1);
            self.g.write_f32(gb, &vec![0.0; len * rows]);
        }
    }
    fn backward(&self) {
        self.g.submit(&[], &(self.bwd)(&self.g, &self.params, &self.dy));
    }
}

fn check(m: &OpCheck, eps: f32, min: usize) {
    let mut n = 0;
    for name in m.param_names() {
        let report = elementwise_check(m, &name, eps);
        for c in &report.checks {
            assert!(c.rel_err < 2e-2 || c.abs_err < 1e-3, "{}: analytic {} vs numeric {} (rel {:.4}, abs {:.6})", c.param, c.analytic, c.numeric, c.rel_err, c.abs_err);
        }
        n += report.checks.len();
    }
    assert!(n >= min, "too few gradients compared ({n})");
}

/// The sparse attention under the checker: `q`, `kv`, `sink` as parameters.
fn sparse_check(g: Gpu, s: SparseShape, idx: &[i32], scale: f32, seed: u64) -> OpCheck {
    let mut r = Lcg::new(seed);
    let (rows, heads, hd) = (s.rows as usize, s.heads as usize, s.head_dim as usize);
    let params = vec![("q", r.vec_scaled(rows * heads * hd, 1.0)), ("kv", r.vec_scaled(s.kv_rows as usize * hd, 1.0)), ("sink", r.vec_scaled(heads, 1.0))];
    let (off, ent) = inverse_lists(idx, s);
    let (ib, ob, eb) = (i32_buf(&g, idx), words(&g, &off), words(&g, &ent));
    let (fk, bk) = ((k(&g, "sparse_attn_sink")), (k(&g, "sparse_attn_sink_bwd_q"), k(&g, "sparse_attn_sink_bwd_kv")));
    let (pds, dsink) = (g.storage(bwd_scratch_words(s)), g.storage((rows * heads) as u64));
    let ib2 = ib.clone();
    let fwd: Steps = Box::new(move |g, p, out| vec![sparse_attn_sink_step(g, fk, &p["q"].0, &p["kv"].0, &p["sink"].0, &ib2, out, s, scale, Numerics::Exact).expect("step")]);
    let bwd: Steps = Box::new(move |g, p, dy| {
        let b = SparseBwd { q: &p["q"].0, kv: &p["kv"].0, sink: &p["sink"].0, idx: &ib, dout: dy, inv_off: &ob, inv_ent: &eb, pds: &pds, dq: &p["q"].1, dsink: &dsink, dkv: &p["kv"].1 };
        let mut st = sparse_attn_sink_bwd_steps(g, bk, &b, s, scale, false).expect("steps");
        // the per-row sink gradients into the sink's gradient buffer, row-major (the check sums the rows)
        st.push(g.step(k(g, "copy_cols"), &[&dsink, &p["sink"].1], &[s.rows, s.heads, s.heads, 0, s.heads, 0], s.rows * s.heads));
        st
    });
    OpCheck::new(g, params, rows * heads * hd, seed ^ 0x5A, fwd, bwd, Some(("sink", rows)))
}

#[brain_testutil::test]
fn the_sparse_attention_backward_matches_finite_differences_and_its_host_reference() {
    let g = gpu_core::testgpu::dev(&KS);
    let s = SparseShape { rows: 5, heads: 3, head_dim: 8, topk: 7, kv_rows: 9 };
    // row 0 indexes kv row 2 twice, row 3 nothing, row 4 a slot past kv_rows; kv row 8 is in no list
    #[rustfmt::skip]
    let idx = [
        2, 0, 2, -1, 5, 1, -1,
        0, 1, 2, 3, 4, 5, 6,
        7, 6, -1, -1, 3, 3, 1,
        -1, -1, -1, -1, -1, -1, -1,
        4, 9, 0, 7, -1, 2, 5,
    ];
    let scale = 0.4;
    let seed = random_seed();
    let m = sparse_check(g, s, &idx, scale, seed);
    let p: HashMap<String, Vec<f32>> = m.param_names().into_iter().map(|n| (n.clone(), m.read_weight(&n))).collect();
    let (dq, dkv, dsink) = sparse_attn_sink_bwd_host(&p["q"], &p["kv"], &p["sink"], &idx, s, scale, &m.w);
    let got = m.grads();
    for (name, want) in [("q", &dq), ("kv", &dkv), ("sink", &dsink)] {
        let e = rel(&got[name], want);
        assert!(e < 1e-5, "{name}: device backward vs host reference {e:.2e} (seed {seed})");
    }
    assert!(got["kv"][8 * 8..].iter().all(|&v| v == 0.0), "a KV row no list holds has no gradient");
    assert!(got["q"][3 * 3 * 8..4 * 3 * 8].iter().all(|&v| v == 0.0), "a row that indexes nothing has no query gradient");
    check(&m, 5e-3, 150);
}

/// At the real head width (512) over lists of 150 indices (three online-softmax blocks) into 300 rows, the device
/// backward is the host reference.
#[brain_testutil::test]
fn the_sparse_attention_backward_is_its_host_reference_at_the_real_head_width() {
    let g = gpu_core::testgpu::dev(&KS);
    let seed = random_seed();
    let mut r = Lcg::new(seed);
    let s = SparseShape { rows: 6, heads: 4, head_dim: 512, topk: 150, kv_rows: 300 };
    let idx: Vec<i32> = (0..s.rows * s.topk).map(|i| if i % 11 == 3 { -1 } else { (r.next_u64() % 300) as i32 }).collect();
    let m = sparse_check(g, s, &idx, 512f32.powf(-0.5), seed);
    let p: HashMap<String, Vec<f32>> = m.param_names().into_iter().map(|n| (n.clone(), m.read_weight(&n))).collect();
    let (dq, dkv, dsink) = sparse_attn_sink_bwd_host(&p["q"], &p["kv"], &p["sink"], &idx, s, 512f32.powf(-0.5), &m.w);
    let got = m.grads();
    for (name, want) in [("q", &dq), ("kv", &dkv), ("sink", &dsink)] {
        let e = rel(&got[name], want);
        assert!(e < 1e-5, "{name}: device backward vs host reference {e:.2e} (seed {seed})");
    }
}

#[brain_testutil::test]
fn the_gated_pool_backward_matches_finite_differences_and_its_host_reference() {
    let g = gpu_core::testgpu::dev(&KS);
    let seed = random_seed();
    let mut r = Lcg::new(seed);
    let (groups, ratio, d) = (3u32, 4u32, 5u32);
    let n = (groups * ratio * d) as usize;
    let params = vec![("kv", r.vec_scaled(n, 1.0)), ("score", r.vec_scaled(n, 2.0))];
    let (fk, bk) = (k(&g, "gated_pool"), k(&g, "gated_pool_bwd"));
    let fwd: Steps = Box::new(move |g, p, out| vec![gated_pool_step(g, fk, &p["kv"].0, &p["score"].0, out, groups, ratio, d)]);
    let bwd: Steps = Box::new(move |g, p, dy| vec![gated_pool_bwd_step(g, bk, &p["kv"].0, &p["score"].0, dy, &p["kv"].1, &p["score"].1, groups, ratio, d)]);
    let m = OpCheck::new(g, params, (groups * d) as usize, seed ^ 0x77, fwd, bwd, None);
    let (kv, sc) = (m.read_weight("kv"), m.read_weight("score"));
    let (dkv, dsc) = gated_pool_bwd_host(&kv, &sc, &m.w, groups as usize, ratio as usize, d as usize);
    let got = m.grads();
    assert!(rel(&got["kv"], &dkv) < 1e-5 && rel(&got["score"], &dsc) < 1e-5, "device backward vs host reference (seed {seed})");
    check(&m, 5e-3, 2 * n);
}

#[brain_testutil::test]
fn the_grouped_output_projection_backward_matches_finite_differences_and_its_host_reference() {
    let g = gpu_core::testgpu::dev(&KS);
    let seed = random_seed();
    let s = OprojShape { groups: 3, group_in: 6, rank: 4, out_dim: 5 };
    let width = (s.groups * s.rank) as usize;
    for rows in [1u32, 4] {
        let mut r = Lcg::new(seed ^ u64::from(rows));
        let n_in = rows as usize * (s.groups * s.group_in) as usize;
        let (wa, wb) = (r.vec_scaled((s.groups * s.rank * s.group_in) as usize, 0.5), r.vec_scaled((s.out_dim as usize) * width, 0.5));
        let (wab, wbb) = (g.storage_init("wo_a", &wa), g.storage_init("wo_b", &wb));
        let (oq, rr, rq, dr) = (g.storage(n_in as u64), g.storage((rows as usize * width) as u64), g.storage((rows as usize * width) as u64), g.storage((rows as usize * width) as u64));
        let (wab2, wbb2) = (wab.clone(), wbb.clone());
        let fwd: Steps = Box::new(move |g, p, out| grouped_oproj_steps(g, &p["o"].0, &wab, &wbb, &OprojScratch { oq: &oq, r: &rr, rq: &rq }, out, rows, s, None).expect("forward"));
        let bwd: Steps = Box::new(move |g, p, dy| grouped_oproj_bwd_steps(g, dy, &wab2, &wbb2, &dr, &p["o"].1, rows, s).expect("backward"));
        let m = OpCheck::new(g.share(), vec![("o", r.vec_scaled(n_in, 1.0))], rows as usize * s.out_dim as usize, seed ^ 0x99, fwd, bwd, None);
        let (d_o, _) = grouped_oproj_bwd_host(&m.w, rows as usize, &wa, &wb, s);
        let got = m.grads();
        assert!(rel(&got["o"], &d_o) < 1e-5, "rows {rows}: device backward vs host reference (seed {seed})");
        check(&m, 5e-3, n_in);
    }
}
