// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements decode kernels for stored low-precision weights for its clients. If your team needs
// expertise in GPU decode over FP8 and microscaled checkpoints then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: the stored-format decode GEMV (`model::ops::stored_gemv_step`) writes its `[m, count]` product at any word
//! offset of the output, not only at one a device may bind a sub-range at (256 bytes). A product at an offset equals, bit
//! for bit, the same product at offset 0, and the words before the offset are left as they were. A model packs several
//! products into one output this way (DeepSeek V4.1's grouped output projection writes group `g` at `g * m * rank`).

use data::rng::Lcg;
use gpu_core::select::Dtype;
use gpu_core::Gpu;
use model::ops::{stored_gemv_step, training_kernel_list, Ops, Weight};

const SENTINEL: u32 = 0x7fc0_dead;

/// `y[yoff..][m, n]` by the stored GEMV, the whole output read back (`yoff` words of sentinel before it).
fn product_at(g: &Gpu, w: &Weight, x: &gpu_core::DeviceBuffer, m: u32, n: u32, yoff: u64) -> Vec<u32> {
    let len = yoff as usize + (m * n) as usize;
    let y = g.storage(len as u64);
    g.write(&y, &vec![SENTINEL; len]);
    let step = stored_gemv_step(g, w, (0, n), x, 0, m, &y, yoff).expect("the stored GEMV serves a decode-regime product");
    g.submit(&[], &[step]);
    g.poll_wait();
    g.read(&y, len).into_iter().map(f32::to_bits).collect()
}

#[brain_testutil::test]
fn a_stored_gemv_product_lands_at_any_word_offset_of_its_output() {
    let ops = Ops::new(Gpu::new(training_kernel_list())).expect("Ops::new");
    let g = ops.gpu();
    if !g.caps().workgroup_reductions {
        return brain_testutil::skip_unavailable("the stored GEMV reduces through workgroup memory; the CPU JIT does not run it");
    }
    let mut rng = Lcg::new(data::rng::random_seed());
    let (n, k) = (40usize, 256usize);
    let fp8 = Weight::upload(&ops, &rng.vec_scaled(n * k, 0.5), n, k, Dtype::F8E4M3);
    // MXFP4: random codes, every E8M0 scale 127 (a factor of one).
    let codes: Vec<u32> = (0..n * k / 8).map(|_| rng.next_u32()).collect();
    let (wb, sb) = (g.storage((n * k / 8) as u64), g.storage((n * k / 128) as u64));
    g.write(&wb, &codes);
    g.write(&sb, &vec![0x7f7f_7f7f; n * k / 128]);
    let mxfp4 = Weight::from_stored_mxfp4(wb, sb, n as u32, k as u32);
    for (what, w) in [("FP8", &fp8), ("MXFP4", &mxfp4)] {
        for m in [1u32, 3] {
            let x = g.storage_init("x", &rng.vec_scaled(m as usize * k, 1.0));
            let at_zero = product_at(g, w, &x, m, n as u32, 0);
            for yoff in [1u64, 5, 160, 64] {
                let got = product_at(g, w, &x, m, n as u32, yoff);
                assert!(got[..yoff as usize].iter().all(|&v| v == SENTINEL), "{what} m={m} yoff={yoff}: a word before the offset was written");
                assert_eq!(got[yoff as usize..], at_zero[..], "{what} m={m} yoff={yoff}: the product at an offset differs from it at 0");
            }
        }
    }
}
