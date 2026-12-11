// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The gate for the native paged selection read (`kernels_cuda`, `cu/paged_sparse_attn.cu`), which
//! `gpu_core::native_upgrade` substitutes for the reference `paged_sparse_attn.wgsl` on a CUDA device.
//!
//! Swedish Embedded AB implements solutions for sparse attention over paged KV caches for its clients. If your team
//! needs expertise in attention kernels that stay accountable to an oracle, you can procure our services by sending an
//! email to info@swedishembedded.com.
//!
//! The native kernel reassociates the dot products and the value sums, so the claim is accuracy, not bits: against an
//! f64 oracle over the same inputs every output is within a small multiple of f32 epsilon of the terms' magnitude, and
//! the read as a whole is no further from the oracle than twice the WGSL tier's own error. The cases cover what the
//! tiling and the indirection can get wrong: a selection longer than one 32-key tile and ragged, masked positions
//! (at or past `live`), a repeated position, an empty selection, a shuffled block table, every head width up to 256
//! (Qwen4's QSA heads) and a grouped-query layout.

use gpu_core::{Dispatch, Gpu};

/// The reference under its upgraded name and under a name no table knows.
fn device() -> Gpu {
    gpu_core::testgpu::dev(&[("paged_sparse_attn", kernels::PAGED_SPARSE_ATTN), ("paged_sparse_reference", kernels::PAGED_SPARSE_ATTN)])
}

fn is_cuda(gpu: &Gpu) -> bool {
    gpu.kind() == "cuda" && gpu.caps().arch.compute_capability.is_some() && gpu_core::native_kernels_enabled()
}

/// One read: geometry, inputs and selection rows.
struct Case {
    rows: u32,
    n_heads: u32,
    n_kv_heads: u32,
    hd: u32,
    block_size: u32,
    max_bt: u32,
    width: u32,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    tables: Vec<u32>,
    sel: Vec<u32>,
}

impl Case {
    /// `rows` queries over one sequence of `live` cached keys in a shuffled block table; row `r` lists `counts[r % ..]`
    /// positions (some masked at or past `live`, one repeated).
    fn new(rows: u32, (n_heads, n_kv_heads, hd): (u32, u32, u32), live: u32, counts: &[u32], seed: u64) -> Case {
        let mut rng = data::rng::Lcg::new(seed);
        let block_size = 16u32;
        let max_bt = (live + 64).div_ceil(block_size);
        let pool_rows = (max_bt * block_size) as usize;
        let kv_row = (n_kv_heads * hd) as usize;
        let width = 3 + counts.iter().copied().max().unwrap_or(0);
        // Physical block of logical block b: a fixed permutation.
        let tables: Vec<u32> = (0..max_bt).map(|b| (b * 7 + 3) % max_bt).collect();
        let mut sel = Vec::with_capacity((rows * width) as usize);
        for r in 0..rows {
            let count = counts[r as usize % counts.len()];
            sel.extend([count, 0, live]);
            for i in 0..count {
                // Mostly live positions, every ninth past `live`, the second a repeat of the first.
                let pos = if i == 1 { sel[sel.len() - 1] } else if i % 9 == 8 { live + i % 5 } else { rng.next_u32() % live };
                sel.push(pos);
            }
            sel.resize(((r + 1) * width) as usize, 0);
        }
        Case {
            rows,
            n_heads,
            n_kv_heads,
            hd,
            block_size,
            max_bt,
            width,
            q: rng.vec((rows * n_heads * hd) as usize),
            k: rng.vec(pool_rows * kv_row),
            v: rng.vec(pool_rows * kv_row),
            tables,
            sel,
        }
    }

    fn params(&self) -> [u32; 8] {
        [self.rows, self.n_heads, self.n_kv_heads, self.hd, self.n_heads / self.n_kv_heads, self.block_size, self.max_bt, self.width]
    }

    /// The f64 read of every output: its value and the magnitude of its terms.
    fn oracle(&self) -> Vec<(f64, f64)> {
        let (hd, kv_row) = (self.hd as usize, (self.n_kv_heads * self.hd) as usize);
        let mut out = Vec::with_capacity(self.q.len());
        for r in 0..self.rows as usize {
            let row = &self.sel[r * self.width as usize..];
            let (count, live) = (row[0] as usize, row[2]);
            for h in 0..self.n_heads as usize {
                let hkv = h / (self.n_heads / self.n_kv_heads) as usize * hd;
                let q = &self.q[(r * self.n_heads as usize + h) * hd..][..hd];
                let slots: Vec<usize> = row[3..3 + count]
                    .iter()
                    .filter(|&&j| j < live)
                    .map(|&j| (self.tables[(j / self.block_size) as usize] * self.block_size + j % self.block_size) as usize * kv_row + hkv)
                    .collect();
                let scores: Vec<f64> = slots.iter().map(|&s| (0..hd).map(|c| f64::from(q[c]) * f64::from(self.k[s + c])).sum::<f64>() / (hd as f64).sqrt()).collect();
                let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
                let l: f64 = e.iter().sum();
                for c in 0..hd {
                    let terms = slots.iter().zip(&e).map(|(&s, &w)| w * f64::from(self.v[s + c]));
                    let (sum, mag) = terms.fold((0.0, 0.0), |(a, b), x| (a + x, b + x.abs()));
                    out.push(if l > 0.0 { (sum / l, mag / l) } else { (0.0, 0.0) });
                }
            }
        }
        out
    }
}

/// Both tiers' outputs for `case`: (dispatched slot, reference alias).
fn run(gpu: &Gpu, case: &Case) -> (Vec<f32>, Vec<f32>) {
    let as_f32 = |v: &[u32]| v.iter().map(|&w| f32::from_bits(w)).collect::<Vec<_>>();
    let (q, k, v) = (gpu.storage_init("q", &case.q), gpu.storage_init("k", &case.k), gpu.storage_init("v", &case.v));
    let (tables, sel) = (gpu.storage_init("tables", &as_f32(&case.tables)), gpu.storage_init("sel", &as_f32(&case.sel)));
    let n = case.q.len();
    let outs = [gpu.storage(n as u64), gpu.storage(n as u64)];
    let params = case.params();
    let steps: Vec<_> = (0..2).map(|kind| gpu.dispatch(kind, &[&q, &k, &v, &tables, &sel, &outs[kind]], &params, Dispatch::Workgroups(case.rows * case.n_heads))).collect();
    gpu.submit(&[], &steps);
    gpu.poll_wait();
    (gpu.read(&outs[0], n), gpu.read(&outs[1], n))
}

fn check(gpu: &Gpu, case: &Case, what: &str) {
    let (got, wgsl) = run(gpu, case);
    let (mut e_got, mut e_wgsl, mut norm) = (0f64, 0f64, 0f64);
    for (i, &(want, mag)) in case.oracle().iter().enumerate() {
        let bound = 64.0 * f64::from(f32::EPSILON) * (mag + want.abs()) + 1e-30;
        let err = (f64::from(got[i]) - want).abs();
        assert!(err <= bound, "{what}: output {i}: oracle {want}, got {}, wgsl {} (bound {bound:e})", got[i], wgsl[i]);
        e_got += err * err;
        e_wgsl += (f64::from(wgsl[i]) - want).powi(2);
        norm += want * want;
    }
    let (rel_got, rel_wgsl) = ((e_got / norm.max(1e-300)).sqrt(), (e_wgsl / norm.max(1e-300)).sqrt());
    assert!(rel_got <= 2.0 * rel_wgsl + 1e-9, "{what}: rel L2 {rel_got:e} from the oracle against the reference's {rel_wgsl:e}");
}

#[brain_testutil::test]
fn the_native_read_is_offered_exactly_where_it_serves() {
    let gpu = device();
    let params = |hd: u32| [1u32, 16, 2, hd, 8, 16, 4, 40];
    if !is_cuda(&gpu) {
        assert_eq!(gpu.native_kernel_for(0, &params(256)), None, "only a CUDA device takes a native kernel");
        brain_testutil::skip_unavailable("the native sparse read needs a CUDA device");
        return;
    }
    for hd in [1u32, 64, 128, 200, 256] {
        assert_eq!(gpu.native_kernel_for(0, &params(hd)), Some("paged_sparse_attn"), "head_dim {hd}");
    }
    assert_eq!(gpu.native_kernel_for(0, &params(257)), None, "a head wider than 256");
    assert_eq!(gpu.native_kernel_for(0, &[1, 16, 3, 256, 8, 16, 4, 40]), None, "query heads that do not group over the KV heads");
    assert_eq!(gpu.native_kernel_for(1, &params(256)), None, "the reference alias is not upgraded");
}

#[brain_testutil::test]
fn the_native_read_meets_the_oracle() {
    let gpu = device();
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("the native sparse read needs a CUDA device");
        return;
    }
    let seed = data::rng::random_seed();
    for (heads, rows, live, counts) in [
        // Qwen4's QSA: 16 query heads of 256 over 2 KV heads; one decode row, a prefill chunk.
        ((16u32, 2u32, 256u32), 1u32, 33u32, vec![33u32]),
        ((16, 2, 256), 37, 300, vec![0, 1, 31, 32, 33, 97, 300]),
        ((8, 8, 128), 5, 70, vec![70, 5, 64]),
        ((4, 1, 200), 3, 40, vec![40, 17]),
        ((2, 2, 64), 2, 50, vec![50, 9]),
    ] {
        let case = Case::new(rows, heads, live, &counts, seed);
        check(&gpu, &case, &format!("heads {heads:?} rows {rows} live {live} counts {counts:?} seed {seed:#x}"));
    }
}
