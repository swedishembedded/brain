// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Manifold-constrained hyper-connections (`model::mhc`, `mhc_*.wgsl`) against the host reference on random data and
//! against the DeepSeek V4.1 reference goldens: every block of the tiny configuration, at prefill and at each decode
//! step, in both golden modes, replaying the recorded block input and sublayer outputs.
//!
//! Tolerances (relative to `max(1, max |want|)`): the reference ran in fp32 (`activation_dtype float32`), so the only
//! differences are f32 summation order. The mixer is a 256-term dot product times an rsqrt over the same 256 terms
//! (≈ 256 · 2⁻²⁴ ≈ 1.5e-5 worst case, observed ~1e-6): bound 2e-5. The maps go through 39 Sinkhorn normalisations of
//! a 4 x 4 matrix whose entries stay O(1): bound 2e-5 (observed below 1e-6 from the golden logits). Collapse and
//! expand are 4- and 5-term sums: bound 1e-5. The device kernels run the host reference's operation order, so device
//! vs host on random data is held to 1e-6 (fused multiply-add contraction on a GPU is the only allowed difference).

use data::rng::Lcg;
use gpu_core::{DeviceBuffer, Gpu};
use model::mhc::{host, mixer_steps, post_step, pre_step, MhcIds, MhcShape, MixerWeights, PreGains, KERNELS};

use crate::ds41_golden::{goldens, phases, Worst, DIM, HC, HC_EPS, N_LAYERS, NORM_EPS, SINKHORN_ITERS};

fn shape(d: usize) -> MhcShape {
    MhcShape { hc: HC as u32, d: d as u32, sinkhorn_iters: SINKHORN_ITERS, hc_eps: HC_EPS, norm_eps: NORM_EPS }
}

/// One mixer's forward on the device: `(mixes, maps)`.
fn device_mixer(g: &Gpu, ids: &MhcIds, sh: &MhcShape, rows: usize, x: &[f32], w: (&[f32], &[f32], &[f32])) -> (Vec<f32>, Vec<f32>) {
    let mix = sh.mix() as usize;
    let (xb, fb, bb, sb) = (g.storage_init("x", x), g.storage_init("fn", w.0), g.storage_init("base", w.1), g.storage_init("scale", w.2));
    let (mixes, rs, maps) = (g.storage((rows * mix) as u64), g.storage(rows as u64), g.storage((rows * mix) as u64));
    let mw = MixerWeights { fn_: &fb, base: &bb, scale: &sb };
    g.submit(&[], &mixer_steps(g, ids, sh, rows as u32, &xb, &mw, &mixes, &rs, &maps));
    (g.read(&mixes, rows * mix), g.read(&maps, rows * mix))
}

fn device_pre(g: &Gpu, ids: &MhcIds, sh: &MhcShape, rows: usize, x: &[f32], gains: &[f32], stride: u32) -> Vec<f32> {
    let (xb, gb, u) = (g.storage_init("x", x), g.storage_init("gains", gains), g.storage((rows * sh.d as usize) as u64));
    g.submit(&[], &[pre_step(g, ids, sh, rows as u32, &xb, PreGains { buf: &gb, stride, off: 0 }, &u)]);
    g.read(&u, rows * sh.d as usize)
}

fn device_post(g: &Gpu, ids: &MhcIds, sh: &MhcShape, rows: usize, f: &[f32], x: &[f32], maps: &[f32]) -> Vec<f32> {
    let n = rows * sh.width() as usize;
    let (fb, xb, mb, y): (DeviceBuffer, DeviceBuffer, DeviceBuffer, DeviceBuffer) = (g.storage_init("f", f), g.storage_init("x", x), g.storage_init("maps", maps), g.storage(n as u64));
    g.submit(&[], &[post_step(g, ids, sh, rows as u32, &fb, &xb, &mb, &y)]);
    g.read(&y, n)
}

#[brain_testutil::test]
fn kernels_match_the_host_reference() {
    let g = gpu_core::testgpu::dev(&KERNELS);
    let ids = MhcIds::resolve(&g).expect("registered");
    let mut rng = Lcg::random();
    for (hc, d, rows, iters) in [(4usize, 37usize, 5usize, 20u32), (2, 9, 3, 1), (3, 70, 2, 7)] {
        let sh = MhcShape { hc: hc as u32, d: d as u32, sinkhorn_iters: iters, hc_eps: 1e-6, norm_eps: 1e-6 };
        let (width, mix) = (hc * d, sh.mix() as usize);
        let x = rng.vec_scaled(rows * width, 2.0);
        let w = rng.vec_scaled(mix * width, 0.1);
        let base = rng.vec_scaled(mix, 1.0);
        let scale = rng.vec_scaled(3, 1.0);
        let (hm, _) = host::mixes(&sh, &x, &w, rows);
        let hmaps = host::maps(&sh, &hm, &scale, &base, rows);
        let (dm, dmaps) = device_mixer(&g, &ids, &sh, rows, &x, (&w, &base, &scale));
        let ctx = format!("hc {hc} d {d} rows {rows} iters {iters}");
        let mut w8 = Worst::default();
        w8.check("mixes", &ctx, &dm, &hm, 1e-6);
        w8.check("maps", &ctx, &dmaps, &hmaps, 1e-6);
        let f = rng.vec_scaled(rows * d, 1.0);
        w8.check("pre", &ctx, &device_pre(&g, &ids, &sh, rows, &x, &hmaps, mix as u32), &host::pre(&sh, &x, &hmaps, mix, 0, rows), 1e-6);
        w8.check("post", &ctx, &device_post(&g, &ids, &sh, rows, &f, &x, &hmaps), &host::post(&sh, &f, &x, &hmaps, rows), 1e-6);
        // the Sinkhorn output ends on a column normalisation, so its columns sum to 1; after 20 rounds its rows do too
        for r in 0..rows {
            let c = &hmaps[r * mix + 2 * hc..(r + 1) * mix];
            for a in 0..hc {
                let (rs, cs): (f32, f32) = ((0..hc).map(|b| c[a * hc + b]).sum(), (0..hc).map(|b| c[b * hc + a]).sum());
                assert!((cs - 1.0).abs() < 1e-4, "{ctx}: column {a} sums {cs}");
                assert!(iters < 20 || (rs - 1.0).abs() < 1e-3, "{ctx}: row {a} sums {rs}");
            }
        }
    }
}

/// The weights of one block's two mixers: `(fn, base, scale)` for attention and FFN.
fn mixer_weights(gw: &crate::ds41_golden::Taps, l: usize, which: &str) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    (gw.get(&format!("layers.{l}.hc_{which}_fn")).to_vec(), gw.get(&format!("layers.{l}.hc_{which}_base")).to_vec(), gw.get(&format!("layers.{l}.hc_{which}_scale")).to_vec())
}

#[brain_testutil::test]
fn blocks_match_the_deepseek41_goldens() {
    let Some(modes) = goldens() else { return };
    let g = gpu_core::testgpu::dev(&KERNELS);
    let ids = MhcIds::resolve(&g).expect("registered");
    let sh = shape(DIM);
    let mix = sh.mix() as usize;
    let mut worst = Worst::default();
    let mut dworst = Worst::default();
    for gm in &modes {
        let t = gm.taps;
        for (phase, _start, rows) in phases() {
            for l in 0..N_LAYERS {
                let k = |what: &str| format!("{phase}/layers.{l}.{what}");
                let ctx = format!("{} {phase} layer {l}", gm.mode);
                let x = t.get(&k("in.x"));
                let p_in = t.get(&k("in.pre_mix"));
                let mut y_prev = x.to_vec();
                let mut lag: Option<Vec<f32>> = None;
                for (which, f_out, post_tap, pre_tap) in [("attn", "attn.out", "hc_post_attn", "hc_pre_attn"), ("ffn", "ffn.out", "hc_post_ffn", "hc_pre_ffn")] {
                    let w = mixer_weights(gm.weights, l, which);
                    let xs = y_prev.clone();
                    // the mixer, from the stream it reads
                    let (mixes, _) = host::mixes(&sh, &xs, &w.0, rows);
                    worst.check("mixes", &ctx, &mixes, t.get(&k(&format!("hc_{which}.hc_mixes"))), 2e-5);
                    let maps = host::maps(&sh, &mixes, &w.2, &w.1, rows);
                    // the maps isolated from the mixer's rounding: from the reference's own logits
                    let gmaps = host::maps(&sh, t.get(&k(&format!("hc_{which}.hc_mixes"))), &w.2, &w.1, rows);
                    for (part, lo, hi) in [("pre", 0, HC), ("post", HC, 2 * HC), ("comb", 2 * HC, mix)] {
                        let pick = |m: &[f32]| -> Vec<f32> { (0..rows).flat_map(|r| m[r * mix + lo..r * mix + hi].to_vec()).collect() };
                        let want = t.get(&k(&format!("hc_{which}.{part}")));
                        worst.check(&format!("maps.{part}"), &ctx, &pick(&maps), want, 2e-5);
                        worst.check(&format!("maps.{part} (golden logits)"), &ctx, &pick(&gmaps), want, 2e-5);
                    }
                    // the collapse with the lag: attention reads the previous block's gains, the FFN this block's attention ones
                    let (gains, stride) = match &lag {
                        None => (p_in.to_vec(), HC as u32),
                        Some(m) => (m.clone(), mix as u32),
                    };
                    let u = host::pre(&sh, &xs, &gains, stride as usize, 0, rows);
                    worst.check("pre (collapse)", &ctx, &u, t.get(&k(pre_tap)), 1e-5);
                    let y = host::post(&sh, t.get(&k(f_out)), &xs, &maps, rows);
                    worst.check("post (expand)", &ctx, &y, t.get(&k(post_tap)), 1e-5);
                    // the same on the device
                    let (dmixes, dmaps) = device_mixer(&g, &ids, &sh, rows, &xs, (&w.0, &w.1, &w.2));
                    dworst.check("mixes", &ctx, &dmixes, t.get(&k(&format!("hc_{which}.hc_mixes"))), 2e-5);
                    dworst.check("maps", &ctx, &dmaps, &maps, 2e-5);
                    dworst.check("pre (collapse)", &ctx, &device_pre(&g, &ids, &sh, rows, &xs, &gains, stride), t.get(&k(pre_tap)), 1e-5);
                    dworst.check("post (expand)", &ctx, &device_post(&g, &ids, &sh, rows, t.get(&k(f_out)), &xs, &dmaps), t.get(&k(post_tap)), 1e-5);
                    lag = Some(maps);
                    y_prev = t.get(&k(post_tap)).to_vec();
                }
                // the block's outputs: the FFN expand is the next stream, the FFN mixer's pre the carried gains
                worst.check("block out.x", &ctx, &y_prev, t.get(&k("out.x")), 0.0);
                let fpre: Vec<f32> = {
                    let m = lag.as_ref().expect("two sublayers ran");
                    (0..rows).flat_map(|r| m[r * mix..r * mix + HC].to_vec()).collect()
                };
                worst.check("block out.pre_mix", &ctx, &fpre, t.get(&k("out.pre_mix")), 2e-5);
                if l == N_LAYERS - 1 {
                    let z = host::pre(&sh, t.get(&k("out.x")), t.get(&k("out.pre_mix")), HC, 0, rows);
                    worst.check("final collapse", &ctx, &z, t.get(&k("final_hc_pre")), 1e-5);
                }
            }
        }
    }
    worst.print("mhc host");
    dworst.print("mhc device");
}
