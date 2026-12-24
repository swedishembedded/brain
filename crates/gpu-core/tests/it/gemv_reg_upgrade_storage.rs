// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for decoders that stream their weights at the memory roof of the card they
// run on, for its clients. If your team needs expertise in GPU kernel selection for model serving then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The gate for the storage-tier rows of the decode GEMV upgrade (`gpu_core::upgrade`): a bf16 or f16 checkpoint's
//! linears register `matmul_gemv#w=bf16` / `matmul_gemv#w=f16` (`model::ops::kernel_list`), the workgroup-accumulator
//! kernel whose shared-memory accumulators the f32 row already replaced with registers. The same `dtype_variant`
//! rewrite of `matmul_gemv_reg` is the drop-in: same `Params`, same bindings, same thread count, the same packed
//! weight decode, and therefore the same BITS (`gemv_reg_upgrade.rs` holds why the f32 pair is bit-identical; the
//! decode is one bitcast per weight in both).
//!
//! The reference is the storage variant's own source under a second name the upgrade table does not know, so one
//! handle runs both forms in one submit.

use backend_api::select::Dtype;
use gpu_core::Gpu;

const K_GEMV: usize = 0;
const K_REF: usize = 1;
const MAX_ROWS: u32 = 32;

/// The handle's kernel set; leaked because a test handle keeps its kernel list for the process's life.
fn kernels(dt: Dtype) -> &'static [(&'static str, &'static str)] {
    let (name, src) = kernels::template::dtype_variant("matmul_gemv", kernels::MATMUL_GEMV, "w", dt).expect("the GEMV's w binding is read by bare index");
    let reference: &'static str = Box::leak(format!("matmul_gemv_ref#w={}", if dt == Dtype::BF16 { "bf16" } else { "f16" }).into_boxed_str());
    Box::leak(vec![(name, src), (reference, src)].into_boxed_slice())
}

fn fill(n: usize, seed: u64) -> Vec<f32> {
    data::rng::Lcg::new(seed).vec_scaled(n, 1.0)
}

/// `w` as the storage tier packs it: two 16-bit halves to a little-endian `u32`, low half first. The kernels only have
/// to read the same words; which f32 each half encodes is irrelevant to a comparison of the two.
fn packed_words(w: &[f32], dt: Dtype) -> Vec<u8> {
    let half = |f: f32| -> u16 {
        match dt {
            Dtype::BF16 => (f.to_bits() >> 16) as u16,
            _ => {
                // A plain f16 encoding of values in [-1, 1]: sign, rebiased exponent, top 10 mantissa bits.
                let b = f.to_bits();
                let sign = ((b >> 16) & 0x8000) as u16;
                let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
                if exp <= 0 {
                    sign
                } else {
                    sign | ((exp as u16) << 10) | ((b >> 13) & 0x3ff) as u16
                }
            }
        }
    };
    let mut out = Vec::with_capacity(w.len().div_ceil(2) * 4);
    for pair in w.chunks(2) {
        let lo = u32::from(half(pair[0]));
        let hi = pair.get(1).map_or(0, |&f| u32::from(half(f)));
        out.extend_from_slice(&(lo | (hi << 16)).to_le_bytes());
    }
    out
}

fn run(gpu: &Gpu, dt: Dtype, m: u32, k: u32, n: u32) -> (Vec<f32>, Vec<f32>) {
    let x = fill((m * k) as usize, u64::from(m) * 7 + 1);
    let words = packed_words(&fill((n * k) as usize, u64::from(n) * 13 + 3), dt);
    let xb = gpu.storage(u64::from(m * k));
    let wb = gpu.storage((words.len() / 4) as u64);
    gpu.write_f32(&xb, &x);
    gpu.write_bytes_at(&wb, 0, &words);
    let a = gpu.storage(u64::from(m * n));
    let b = gpu.storage(u64::from(m * n));
    gpu.submit(
        &[],
        &[
            gpu.dispatch(K_GEMV, &[&xb, &wb, &a], &[m, k, n], gpu_core::Dispatch::Workgroups(n)),
            gpu.dispatch(K_REF, &[&xb, &wb, &b], &[m, k, n], gpu_core::Dispatch::Workgroups(n)),
        ],
    );
    gpu.poll_wait();
    (gpu.read(&a, (m * n) as usize), gpu.read(&b, (m * n) as usize))
}

/// The row is active for both storage tiers, with the whole bucket ladder; the reference alias is not upgraded.
#[brain_testutil::test]
fn the_storage_tier_gemv_gets_the_register_kernel_ladder() {
    for (dt, tag) in [(Dtype::BF16, "bf16"), (Dtype::F16, "f16")] {
        let gpu = gpu_core::testgpu::dev(kernels(dt));
        if !gpu.caps().workgroup_reductions {
            brain_testutil::skip_unavailable("matmul_gemv is not selectable on a backend without workgroup reductions");
            return;
        }
        let want: Vec<String> = [1, 2, 4, 8, 16, 32].iter().map(|b| format!("matmul_gemv_reg#w={tag}#MREG={b}")).collect();
        assert_eq!(gpu.physical_kernel_names(K_GEMV), want, "the {tag} GEMV must run the register kernel's ladder on a device that selects it");
        assert_eq!(gpu.physical_kernel_names(K_REF).len(), 1, "the reference alias keeps the workgroup kernel");
    }
}

/// BYTE-identical at every row count, across square, wide, tall and small shapes.
#[brain_testutil::test]
fn the_storage_tier_register_kernel_is_byte_identical_to_the_workgroup_one() {
    for dt in [Dtype::BF16, Dtype::F16] {
        let gpu = gpu_core::testgpu::dev(kernels(dt));
        if !gpu.caps().workgroup_reductions {
            brain_testutil::skip_unavailable("no workgroup reductions on this device");
            return;
        }
        for (k, n) in [(512u32, 384u32), (384, 512), (518, 129), (64, 71)] {
            for m in 1..=MAX_ROWS {
                let (up, refr) = run(&gpu, dt, m, k, n);
                let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&up), bits(&refr), "{dt:?} matmul_gemv_reg must be BYTE-identical to matmul_gemv at m={m}, k={k}, n={n}");
            }
        }
    }
}

/// A/B speed, the upgraded slot (the register kernel's bucket for `m`) against the workgroup kernel, at a 1.7B-class
/// decoder's linear shapes and every bucket's row count: the "wins at every shape" bar of the upgrade table. A
/// measurement, not a gate: `cargo test --release -p brain-gpu-core --test it gemv_reg_upgrade_storage -- --ignored
/// --nocapture --device gpu0 --backend cuda`. Weights are tens of MB, past the L2, and the card is ramped first.
#[brain_testutil::test]
#[ignore = "a measurement for the upgrade table's speed bar, run by hand"]
fn the_storage_tier_register_kernel_is_faster_at_every_decode_shape() {
    for dt in [Dtype::BF16, Dtype::F16] {
        let gpu = gpu_core::testgpu::dev(kernels(dt));
        if !gpu.caps().workgroup_reductions {
            brain_testutil::skip_unavailable("no workgroup reductions on this device");
            return;
        }
        // (k, n): fused q/k/v, fused gate/up, down.
        for (k, n) in [(2048u32, 4096u32), (2048, 12288), (6144, 2048)] {
            let words = packed_words(&fill((n * k) as usize, 11), dt);
            let wb = gpu.storage((words.len() / 4) as u64);
            gpu.write_bytes_at(&wb, 0, &words);
            let xb = gpu.storage(u64::from(MAX_ROWS * k));
            gpu.write_f32(&xb, &fill((MAX_ROWS * k) as usize, 5));
            let out = gpu.storage(u64::from(MAX_ROWS * n));
            let step = |kind, m: u32| gpu.dispatch(kind, &[&xb, &wb, &out], &[m, k, n], gpu_core::Dispatch::Workgroups(n));
            let ramp = std::time::Instant::now();
            while ramp.elapsed() < std::time::Duration::from_secs(2) {
                gpu.submit(&[], &[step(K_REF, MAX_ROWS)]);
                gpu.poll_wait();
            }
            let bytes = (words.len()) as f64;
            for m in [1u32, 2, 4, 8, 16, 32] {
                let t_ref = gpu_core::profile::best_of(&gpu, &[step(K_REF, m)], 20);
                let t_reg = gpu_core::profile::best_of(&gpu, &[step(K_GEMV, m)], 20);
                println!(
                    "{dt:?} k={k:>5} n={n:>5} m={m:>2}  workgroup {:>7.3} ms ({:>6.1} GB/s)  register {:>7.3} ms ({:>6.1} GB/s)  {:.2}x",
                    t_ref * 1e3,
                    bytes / t_ref / 1e9,
                    t_reg * 1e3,
                    bytes / t_reg / 1e9,
                    t_ref / t_reg
                );
            }
        }
    }
}
