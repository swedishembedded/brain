// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements conditional-memory layers for language models for its clients. If your team needs
// expertise in hashed n-gram memories written into a residual stream then you can procure our services by sending an
// email to info@swedishembedded.com.

//! Host central-finite-difference gradcheck of `model::engram`: the gated write (`engram_gate_bwd` against
//! `engram_gate_fwd`, every input including the stream, with one token's gate shut), and the whole memory path from
//! the looked-up rows through the gather, the `wkv` projection and the gate, where the table gradient is the sparse
//! one over the touched rows only (`RowLookup`'s plan through `rows_gather_weighted_bwd`), several tokens sharing a row.

use std::collections::HashMap;

use data::rng::Lcg;
use gpu_core::{DeviceBuffer, Gpu};
use gradcheck::{elementwise_check, CheckModel};
use model::engram::{engram_gate_bwd, engram_gate_fwd, EngramGateShape, EngramIds, Fp8RowTable, RowLookup, ENGRAM_KERNELS};
use model::postable::{DeviceTaps, PosTableKernels};

const T: u32 = 5;
const C: u32 = 3;
const DIM: u32 = 8;
/// Hash columns per token and the row width of the memory table.
const COLS: u32 = 3;
const HD: u32 = 4;

fn pipes() -> Vec<(&'static str, &'static str)> {
    let mut p = vec![
        ("matmul", kernels::MATMUL),
        ("matmul_dx", kernels::MATMUL_DX),
        ("matmul_dw", kernels::MATMUL_DW),
        ("rows_gather_weighted", kernels::ROWS_GATHER_WEIGHTED),
        ("rows_gather_weighted_bwd", kernels::ROWS_GATHER_WEIGHTED_BWD),
    ];
    p.extend_from_slice(ENGRAM_KERNELS);
    p
}

fn idx(g: &Gpu, n: &str) -> usize {
    g.kernel_index(n).unwrap_or_else(|| panic!("kernel {n} not registered"))
}

/// One token (index 2) has its gate shut.
fn mask() -> Vec<f32> {
    (0..T).map(|t| if t == 2 { 0.0 } else { 1.0 }).collect()
}

/// The full memory path. Params: `rows` (the decoded touched rows, `[unique, HD]`), `wkv` (`[(C + 1) DIM, COLS HD]`),
/// `w` (`[C, DIM]`) and, when `stream` is set, `x` (`[T, C, DIM]`); with `gather` off, `kv` itself is the param in
/// place of `rows` and `wkv` (the gate alone).
struct EngramCheck {
    g: Gpu,
    ids: EngramIds,
    shape: EngramGateShape,
    gather: Option<(PosTableKernels, DeviceTaps, usize, usize, usize)>,
    params: HashMap<String, (DeviceBuffer, DeviceBuffer, usize)>,
    mask: DeviceBuffer,
    e: DeviceBuffer,
    d_e: DeviceBuffer,
    kv_out: DeviceBuffer,
    d_kv: DeviceBuffer,
    y: DeviceBuffer,
    stat: DeviceBuffer,
    coef: DeviceBuffer,
    d_x: DeviceBuffer,
    dy: DeviceBuffer,
    wloss: Vec<f32>,
}

impl EngramCheck {
    fn new(seed: u64, gather: bool) -> EngramCheck {
        let g = Gpu::new_cpu(&pipes());
        let mut r = Lcg::new(seed);
        let ids = EngramIds::by_name(&g).expect("registered");
        let shape = EngramGateShape::new(T, C, DIM, 1e-20, 1e-6);
        let mut params = HashMap::new();
        let mut add = |g: &Gpu, name: &str, v: Vec<f32>| {
            let n = v.len();
            params.insert(name.to_string(), (g.storage_init(name, &v), g.storage(n as u64), n));
        };
        add(&g, "x", r.vec_scaled((T * C * DIM) as usize, 1.0));
        add(&g, "w", (0..C * DIM).map(|_| 1.0 + r.signed() * 0.5).collect());
        let kvn = (T * (C + 1) * DIM) as usize;
        let gather = if gather {
            // A table of 7 fp8 rows; 15 lookups that hit 5 of them, several more than once.
            let weight: Vec<u8> = (0..7 * HD).map(|i| [0x30u8, 0x38, 0x3C, 0x40, 0xB0, 0xB8, 0xBC, 0xC0][(i * 5 % 8) as usize]).collect();
            let scale: Vec<u8> = (0..7).map(|i| 125 + (i % 3) as u8).collect();
            let table = Fp8RowTable::new(&weight, &scale, 7, HD as usize, HD as usize).expect("table");
            let ids_: Vec<i64> = (0..T * COLS).map(|i| [3i64, 0, 5, 3, 1, 0, 6, 3, 1, 0, 5, 6, 3, 1, 0][i as usize]).collect();
            let lk = RowLookup::gather(&table, &ids_).expect("lookup");
            assert_eq!(lk.rows.len(), 5);
            let taps = DeviceTaps::upload(&g, &lk.plan, lk.rows.len() as u32).expect("plan");
            add(&g, "rows", lk.values.clone());
            add(&g, "wkv", r.vec_scaled(((C + 1) * DIM * COLS * HD) as usize, 0.4));
            Some((PosTableKernels::by_name(&g).expect("gather kernels"), taps, idx(&g, "matmul"), idx(&g, "matmul_dx"), idx(&g, "matmul_dw")))
        } else {
            add(&g, "kv", r.vec_scaled(kvn, 1.0));
            None
        };
        let wloss = r.vec_scaled((T * C * DIM) as usize, 1.0);
        EngramCheck {
            mask: g.storage_init("mask", &mask()),
            e: g.storage((T * COLS * HD) as u64),
            d_e: g.storage((T * COLS * HD) as u64),
            kv_out: g.storage(kvn as u64),
            d_kv: g.storage(kvn as u64),
            y: g.storage((T * C * DIM) as u64),
            stat: g.storage((T * C * 2) as u64),
            coef: g.storage((T * C * 3) as u64),
            d_x: g.storage((T * C * DIM) as u64),
            dy: g.storage_init("dy", &wloss),
            wloss,
            ids,
            shape,
            gather,
            params,
            g,
        }
    }

    fn p(&self, n: &str) -> &DeviceBuffer {
        &self.params[n].0
    }

    fn kv(&self) -> &DeviceBuffer {
        if self.gather.is_some() {
            &self.kv_out
        } else {
            self.p("kv")
        }
    }
}

impl CheckModel for EngramCheck {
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
        if name == "x" {
            return self.g.read(&self.d_x, self.params[name].2);
        }
        self.g.read(&self.params[name].1, self.params[name].2)
    }

    fn loss(&self) -> f32 {
        let g = &self.g;
        let mut steps = Vec::new();
        if let Some((k, taps, mm, _, _)) = &self.gather {
            steps.push(taps.gather_step(g, k, self.p("rows"), &self.e, HD));
            steps.push(g.step(*mm, &[&self.e, self.p("wkv"), &self.kv_out], &[T, COLS * HD, (C + 1) * DIM], T * (C + 1) * DIM));
        }
        steps.push(engram_gate_fwd(g, &self.ids, &self.shape, self.p("x"), self.kv(), self.p("w"), &self.mask, &self.y, &self.stat));
        g.submit(&[], &steps);
        let y = g.read(&self.y, (T * C * DIM) as usize);
        y.iter().zip(&self.wloss).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32
    }

    fn zero_grads(&self) {
        for (_, gb, n) in self.params.values() {
            self.g.write_f32(gb, &vec![0.0; *n]);
        }
    }

    fn backward(&self) {
        self.loss();
        let g = &self.g;
        let d_kv = if self.gather.is_some() { &self.d_kv } else { &self.params["kv"].1 };
        let mut steps = engram_gate_bwd(g, &self.ids, &self.shape, self.p("x"), self.kv(), self.p("w"), &self.mask, &self.dy, &self.coef, &self.d_x, d_kv, &self.params["w"].1);
        if let Some((k, taps, _, mm_dx, mm_dw)) = &self.gather {
            let (m, kk, n) = (T, COLS * HD, (C + 1) * DIM);
            steps.push(g.step(*mm_dw, &[&self.d_kv, &self.e, &self.params["wkv"].1], &[m, kk, n], n * kk));
            steps.push(g.step(*mm_dx, &[&self.d_kv, self.p("wkv"), &self.d_e], &[m, kk, n, 0], m * kk));
            steps.push(taps.table_grad_step(g, k, &self.d_e, &self.params["rows"].1, HD).expect("table gradient"));
        }
        g.submit(&[], &steps);
    }
}

fn check(m: &EngramCheck) {
    let mut checked = 0;
    for name in m.param_names() {
        let report = elementwise_check(m, &name, 5e-3);
        for c in &report.checks {
            assert!(c.rel_err < 2e-2 || c.abs_err < 1e-3, "{}: analytic {} vs numeric {} (rel {:.4}, abs {:.6})", c.param, c.analytic, c.numeric, c.rel_err, c.abs_err);
        }
        checked += report.checks.len();
    }
    assert!(checked > 100, "too few gradients compared ({checked})");
}

/// Every input of the gated write, a shut gate included.
#[brain_testutil::test]
fn the_gated_write_matches_finite_differences() {
    let m = EngramCheck::new(0xE6A1, false);
    m.loss();
    let stat = m.g.read(&m.stat, (T * C * 2) as usize);
    assert!((0..C as usize).all(|k| stat[(2 * C as usize + k) * 2 + 1] == 0.0), "token 2's gate is shut");
    check(&m);
    // A shut gate passes dy to dx unchanged.
    m.zero_grads();
    m.backward();
    let dx = m.read_grad("x");
    for i in (2 * C * DIM) as usize..(3 * C * DIM) as usize {
        assert_eq!(dx[i], m.wloss[i], "shut token: dx must be dy");
    }
}

/// The memory path from the looked-up rows: the row gradient covers the touched rows only, each summed over every
/// token and column that read it.
#[brain_testutil::test]
fn the_memory_path_from_the_touched_rows_matches_finite_differences() {
    check(&EngramCheck::new(0xE6A2, true));
}
