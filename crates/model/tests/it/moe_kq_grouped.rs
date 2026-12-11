// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for prefilling sparse mixture-of-experts GGUF releases at the speed of
// their quantized weights for its clients. If your team needs expertise in serving K-quant expert banks without
// re-encoding them, then you can procure our services by sending an email to info@swedishembedded.com.

//! `moe_kq_grouped.wgsl` through `model::moe_kq::KqKernels::grouped`: the slots of a sublayer call ordered by expert
//! (`moe_route_*`), each weight group decoded once for up to eight of them. Every slot's output equals the gather
//! kernel's (`moe_kq_gemv_gather`) BIT FOR BIT, and both match the f64 host oracle at the affine K-quant tolerance.
//! Both code widths, both activation divisors, experts with more slots than one tile, unused experts, and a width that
//! is not a multiple of the 4-row tile.

use gpu_core::{DeviceBuffer, Dispatch, Gpu};
use model::moe_i8::{SlotKernels, GROUPED_MR};
use model::moe_kq::{code_bits, KqBank, KqKernels, Routes, SlotAct};

use crate::moe_linear_gated_kq::{
    assert_matches_oracle, effective_ds_dm, host_group_sums, host_oracle_affine, pack_affine_words, pack_i8_words, pack_wd, pack_wsm, rand_i8_codes, rand_kq_scale, rand_pos_f32, rand_unsigned_codes,
    storage_u32, GPS,
};

const GROUP: usize = 32;

/// The routing table and permutation of `ids` over `experts`, made by the route kernels the sublayer runs.
fn routes(g: &Gpu, k: &SlotKernels, ids: &DeviceBuffer, slots: u32, experts: u32) -> (DeviceBuffer, DeviceBuffer) {
    let (counts, tab, perm) = (g.storage(u64::from(experts)), g.storage(u64::from(2 * (experts + 1))), g.storage(u64::from(slots)));
    g.submit(
        &[],
        &[
            g.dispatch(k.route_count, &[ids, &counts], &[slots, experts], Dispatch::Workgroups(experts)),
            g.dispatch(k.route_scan, &[&counts, &tab], &[experts, GROUPED_MR], Dispatch::Workgroups(1)),
            g.dispatch(k.route_emit, &[ids, &tab, &perm], &[slots, experts], Dispatch::Workgroups(experts)),
        ],
    );
    (tab, perm)
}

fn run(tier: gpu_core::select::Dtype, k: usize, n: usize, ids: &[u32], xdiv: u32, n_blocks: usize) {
    let bits = code_bits(tier).unwrap();
    let mut pipes = KqKernels::pipelines();
    pipes.extend(SlotKernels::pipelines());
    let g = Gpu::new(&pipes);
    if crate::barrier_kernels::unavailable(&g, "moe_kq_grouped") {
        return;
    }
    let (kq, slot) = (KqKernels::resolve(&g).unwrap(), SlotKernels::resolve(&g).unwrap());
    let ng = k / GROUP;
    let slots = ids.len();
    let rows = slots.div_ceil(xdiv as usize);
    let seed = 0x4B47_0000 | u64::from(bits) << 8 | k as u64;

    let codes_x = rand_i8_codes(seed ^ 1, rows * k, -100, 100);
    let sx = rand_pos_f32(seed ^ 2, rows * ng, 0.3, 1.7);
    let codes_w = rand_unsigned_codes(seed ^ 3, n_blocks * n * k, bits);
    let (sc, mn, d_super, dmin_super) = rand_kq_scale(seed ^ 4, n_blocks * n, ng, true);
    let (ds, dm) = effective_ds_dm(&sc, &mn, &d_super, &dmin_super, n_blocks * n, ng);
    let mut want = Vec::with_capacity(slots * n);
    for (s, &e) in ids.iter().enumerate() {
        let r = s / xdiv as usize;
        let (w0, w1) = (e as usize * n, (e as usize + 1) * n);
        want.extend(host_oracle_affine(&codes_x[r * k..(r + 1) * k], &sx[r * ng..(r + 1) * ng], &codes_w[w0 * k..w1 * k], &ds[w0 * ng..w1 * ng], &dm[w0 * ng..w1 * ng], 1, k, n, GROUP));
    }

    let xq_words = pack_i8_words(&codes_x);
    let xq = g.storage(xq_words.len() as u64);
    g.write(&xq, &xq_words);
    let sx_buf = g.storage_init("sx", &sx);
    let xgs = g.storage_init("xgs", &host_group_sums(&codes_x, rows, k, GROUP));
    let ids_buf = storage_u32(&g, ids);
    let bank = KqBank {
        wq: storage_u32(&g, &pack_affine_words(&codes_w, bits)),
        wsm: storage_u32(&g, &pack_wsm(&sc, &mn, n_blocks * n, ng)),
        wd: storage_u32(&g, &pack_wd(&d_super, &dmin_super, n_blocks * n, ng.div_ceil(GPS))),
        n: n as u32,
        k: k as u32,
        blocks: n_blocks as u32,
        bits,
    };
    let (tab, perm) = routes(&g, &slot, &ids_buf, slots as u32, n_blocks as u32);
    let (gathered, grouped) = (g.storage((slots * n) as u64), g.storage((slots * n) as u64));
    let routes = Routes { tab: &tab, perm: &perm, slots: slots as u32, experts: n_blocks as u32 };
    g.submit(
        &[],
        &[
            kq.gather(&g, &bank, slots as u32, &xq, &sx_buf, &xgs, &ids_buf, xdiv, &gathered),
            kq.grouped(&g, &bank, &routes, &SlotAct { xq: &xq, sx: &sx_buf, xdiv }, &grouped),
        ],
    );
    let case = format!("moe_kq_grouped {tier:?} k={k} n={n} xdiv={xdiv} slots={slots}");
    let (gathered, grouped) = (g.read(&gathered, slots * n), g.read(&grouped, slots * n));
    assert_matches_oracle(&case, &grouped, &want);
    let differ = gathered.iter().zip(&grouped).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(differ, 0, "{case}: {differ} of {} outputs differ from the gather kernel's bits", slots * n);
}

/// `slots` routed experts drawn from the first `used` of `n_blocks`: some experts take several tiles, the rest none.
fn ids(seed: u32, slots: usize, used: u32) -> Vec<u32> {
    (0..slots as u32).map(|s| (s.wrapping_mul(2_654_435_761).wrapping_add(seed) >> 7) % used).collect()
}

/// The gate and up projections of a prefill chunk: eight slots a token share its activation row, experts with more
/// than one tile of slots and one expert never routed to.
#[brain_testutil::test]
fn slots_grouped_by_expert_equal_the_gather_bit_for_bit_with_a_shared_row() {
    for tier in [gpu_core::select::Dtype::Q4K, gpu_core::select::Dtype::Q8K] {
        run(tier, 512, 48, &ids(3, 96, 5), 8, 6);
    }
}

/// The down projection: every slot its own row, an odd width past the 4-row tile.
#[brain_testutil::test]
fn slots_grouped_by_expert_equal_the_gather_bit_for_bit_with_their_own_rows() {
    for tier in [gpu_core::select::Dtype::Q4K, gpu_core::select::Dtype::Q8K] {
        run(tier, 256, 37, &ids(11, 41, 4), 1, 5);
    }
}

/// The crossover between the gather and the grouped product at the 35B-A3B's expert shapes (256 Q4_K experts of
/// `[512, 2048]` gate/up and `[2048, 512]` down, top-8): the time of each over a sublayer's three projections for
/// token counts from one decode row to a prefill chunk, routes drawn at random (`--ignored --nocapture`).
#[brain_testutil::test]
#[ignore = "a measurement on a card; run explicitly with --ignored --nocapture"]
fn measure_the_grouped_product_against_the_gather() {
    let mut pipes = KqKernels::pipelines();
    pipes.extend(SlotKernels::pipelines());
    let g = Gpu::new(&pipes);
    if crate::barrier_kernels::unavailable(&g, "moe_kq_grouped") {
        return;
    }
    let (kq, slot) = (KqKernels::resolve(&g).unwrap(), SlotKernels::resolve(&g).unwrap());
    let (experts, top_k, d, ff) = (256u32, 8u32, 2048u32, 512u32);
    let bank = |n: u32, k: u32| {
        let words = |per_row: u32| g.storage(u64::from(experts * n * per_row));
        KqBank { wq: words(k / 8), wsm: words(k / 64), wd: words(k / 256), n, k, blocks: experts, bits: 4 }
    };
    let (gate, up, down) = (bank(ff, d), bank(ff, d), bank(d, ff));
    let mut rng = data::rng::Lcg::random();
    for rows in [1u32, 2, 4, 6, 8, 12, 16, 32, 64, 128, 512] {
        let slots = rows * top_k;
        // Each token's experts distinct, as a top-k router's are.
        let ids: Vec<u32> = (0..rows).flat_map(|_| {
            let mut chosen: Vec<u32> = Vec::new();
            while chosen.len() < top_k as usize {
                let e = rng.next_u32() % experts;
                if !chosen.contains(&e) {
                    chosen.push(e);
                }
            }
            chosen
        }).collect();
        let ids_buf = storage_u32(&g, &ids);
        let (tab, perm) = routes(&g, &slot, &ids_buf, slots, experts);
        let routes = Routes { tab: &tab, perm: &perm, slots, experts };
        let (xq, sx, xgs) = (g.storage(u64::from(rows * d / 4)), g.storage_init("sx", &vec![1.0; (rows * d / 32) as usize]), g.storage(u64::from(rows * d / 32)));
        let (hq, sh, hgs) = (g.storage(u64::from(slots * ff / 4)), g.storage_init("sh", &vec![1.0; (slots * ff / 32) as usize]), g.storage(u64::from(slots * ff / 32)));
        let (a, b, c) = (g.storage(u64::from(slots * ff)), g.storage(u64::from(slots * ff)), g.storage(u64::from(slots * d)));
        let gather = [
            kq.gather(&g, &gate, slots, &xq, &sx, &xgs, &ids_buf, top_k, &a),
            kq.gather(&g, &up, slots, &xq, &sx, &xgs, &ids_buf, top_k, &b),
            kq.gather(&g, &down, slots, &hq, &sh, &hgs, &ids_buf, 1, &c),
        ];
        let grouped = [
            kq.grouped(&g, &gate, &routes, &SlotAct { xq: &xq, sx: &sx, xdiv: top_k }, &a),
            kq.grouped(&g, &up, &routes, &SlotAct { xq: &xq, sx: &sx, xdiv: top_k }, &b),
            kq.grouped(&g, &down, &routes, &SlotAct { xq: &hq, sx: &sh, xdiv: 1 }, &c),
        ];
        let (tg, tr) = (gpu_core::profile::best_of(&g, &gather, 20), gpu_core::profile::best_of(&g, &grouped, 20));
        let distinct = { let mut u = ids.clone(); u.sort_unstable(); u.dedup(); u.len() };
        // The bytes the selected experts hold, each read once: the roof of either form.
        let bytes = distinct as f64 * 3.0 * f64::from(ff * d) * (4.5 / 8.0);
        println!("moe_kq {rows:>4} rows ({distinct:>3} experts): gather {:>8.3} ms ({:>6.1} GB/s), grouped {:>8.3} ms ({:>6.1} GB/s), grouped/gather {:.2}", tg * 1e3, bytes / tg / 1e9, tr * 1e3, bytes / tr / 1e9, tr / tg);
    }
}
