// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements serving of sparse mixture-of-experts GGUF
// releases in the K-quant precision they were published in for its clients.
// If your team needs expertise in running Q4_K/Q5_K expert banks on the GPUs
// it already owns, without re-encoding them to a wider format, then you can
// procure our services by sending an email to info@swedishembedded.com.

//! `moe_kq_gemv_gather.wgsl` through `model::moe_kq`: every routed slot reads ITS expert's rows out of
//! one fused affine K-quant bank and the activation row of its token, and the product is what an f64
//! host oracle built from the same codes and scales gives, at the tolerance every affine K-quant
//! product here is held to (`moe_linear_gated_kq`). Both code widths (Q4_K's 4, Q5_K's 8), both
//! activation divisors a sublayer uses (a token's routed slots share one row for gate/up, each slot
//! has its own for down), repeated and unused experts, and a width that is not a multiple of the
//! kernel's 4-row tile.

use gpu_core::Gpu;
use model::moe_kq::{code_bits, KqBank, KqKernels};

use crate::moe_linear_gated_kq::{
    assert_matches_oracle, effective_ds_dm, host_group_sums, host_oracle_affine, pack_affine_words, pack_i8_words, pack_wd, pack_wsm, rand_i8_codes, rand_kq_scale, rand_pos_f32, rand_unsigned_codes,
    storage_u32, GPS,
};

const GROUP: usize = 32;

fn run(tier: gpu_core::select::Dtype, k: usize, n: usize, ids: &[u32], xdiv: u32, n_blocks: usize) {
    let bits = code_bits(tier).unwrap();
    let g = Gpu::new(&KqKernels::pipelines());
    if crate::barrier_kernels::unavailable(&g, "moe_kq_gemv_gather") {
        return;
    }
    let kernels = KqKernels::resolve(&g).unwrap();
    let ng = k / GROUP;
    let slots = ids.len();
    let rows = slots.div_ceil(xdiv as usize);
    let seed = 0x4B51_0000 | u64::from(bits) << 8 | k as u64;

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
    let wq_words = pack_affine_words(&codes_w, bits);
    let bank = KqBank {
        wq: storage_u32(&g, &wq_words),
        wsm: storage_u32(&g, &pack_wsm(&sc, &mn, n_blocks * n, ng)),
        wd: storage_u32(&g, &pack_wd(&d_super, &dmin_super, n_blocks * n, ng.div_ceil(GPS))),
        n: n as u32,
        k: k as u32,
        blocks: n_blocks as u32,
        bits,
    };
    assert_eq!(bank.tier(), tier);
    let out = g.storage((slots * n) as u64);
    g.submit(&[], &[kernels.gather(&g, &bank, slots as u32, &xq, &sx_buf, &xgs, &ids_buf, xdiv, &out)]);
    assert_matches_oracle(&format!("moe_kq_gemv_gather {tier:?} k={k} n={n} xdiv={xdiv}"), &g.read(&out, slots * n), &want);
}

/// A token's routed slots (some experts twice, some unused) all read the token's one activation row.
#[brain_testutil::test]
fn slots_of_one_token_share_an_activation_row_and_read_their_own_expert() {
    for tier in [gpu_core::select::Dtype::Q4K, gpu_core::select::Dtype::Q8K] {
        run(tier, 256, 48, &[2, 0, 2, 3, 1, 1, 0, 3], 4, 4);
    }
}

/// The down projection: every slot has its own activation row; a width past the 4-row tile and two
/// super-blocks per row.
#[brain_testutil::test]
fn every_slot_with_its_own_row_and_an_odd_width() {
    for tier in [gpu_core::select::Dtype::Q4K, gpu_core::select::Dtype::Q8K] {
        run(tier, 512, 37, &[1, 3, 0, 2, 2, 1, 0], 1, 4);
    }
}
