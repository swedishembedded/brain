// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements convolution kernels that reach the fp32
// roofline of whatever card they land on for its clients. If your team needs
// expertise in choosing the fastest convolution kernel for each layer shape
// then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The two forwards a 3x3 / stride-1 / pad-1 conv of at least 64 output
//! channels can take on a CUDA device, the direct convolution and the implicit
//! GEMM, timed head to head at the layer shapes of the vision models, with the
//! one `native_upgrade` would pick beside them.
//!
//! Each launch count is submitted as one queue and drained once, and the two
//! kernels alternate for several rounds with the best round kept, so the
//! ratio between them is not disturbed by another process sharing the card
//! (the absolute rate then is).
//!
//! ```text
//! cargo test --profile fast -p brain-gpu-core --test conv_fwd_candidates_bench -- --ignored --nocapture --device gpu1 --backend cuda
//! ```

use backend_api::BindKind;
use gpu_core::Gpu;

const KERNELS: &[(&str, &str)] = &[("conv2d", kernels::CONV2D)];
const BIND: [BindKind; 4] = [BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];
const ROUNDS: usize = 5;

struct Layer {
    name: &'static str,
    n: u32,
    cin: u32,
    cout: u32,
    h: u32,
    w: u32,
}

/// The 3x3 layers (at least 64 output channels) of the recognizer at its
/// training batch and at batch 1, of the YOLOv8n head and neck at 640, and
/// of an image autoencoder's wide stages, the shapes the direct kernel was
/// written for.
fn layers() -> Vec<Layer> {
    let l = |name, n, cin, cout, h, w| Layer { name, n, cin, cout, h, w };
    vec![
        l("crnn b128 conv2 32>64 24x96", 128, 32, 64, 24, 96),
        l("crnn b128 conv3 64>128 12x48", 128, 64, 128, 12, 48),
        l("crnn b128 conv4 128>128 12x48", 128, 128, 128, 12, 48),
        l("crnn b128 conv5 128>256 6x48", 128, 128, 256, 6, 48),
        l("crnn b128 conv6 256>256 6x48", 128, 256, 256, 6, 48),
        l("crnn b1 conv2 32>64 24x96", 1, 32, 64, 24, 96),
        l("crnn b1 conv4 128>128 12x48", 1, 128, 128, 12, 48),
        l("crnn b1 conv6 256>256 6x48", 1, 256, 256, 6, 48),
        l("yolo b16 head 64>64 80x80", 16, 64, 64, 80, 80),
        l("yolo b16 head 64>64 40x40", 16, 64, 64, 40, 40),
        l("yolo b16 head 64>64 20x20", 16, 64, 64, 20, 20),
        l("yolo b16 cls 64>80 20x20", 16, 64, 80, 20, 20),
        l("yolo b16 neck 128>128 20x20", 16, 128, 128, 20, 20),
        l("yolo b1 head 64>64 80x80", 1, 64, 64, 80, 80),
        l("yolo b1 head 64>64 20x20", 1, 64, 64, 20, 20),
        l("yolo b1 neck 128>128 20x20", 1, 128, 128, 20, 20),
        l("yolo b1 neck 64>64 40x40", 1, 64, 64, 40, 40),
        l("vae b1 128>128 256x256", 1, 128, 128, 256, 256),
        l("vae b1 256>256 128x128", 1, 256, 256, 128, 128),
        l("vae b1 512>512 64x64", 1, 512, 512, 64, 64),
        l("vae b1 512>512 32x32", 1, 512, 512, 32, 32),
    ]
}

/// Milliseconds per launch of `kernel` over `reps` queued launches, best of `ROUNDS`.
fn time_ms(gpu: &Gpu, id: backend_api::NativeId, bufs: &[&gpu_core::DeviceBuffer], p: &[u32], blocks: u32, reps: usize) -> f64 {
    let step = || gpu.step_native(id, bufs, p, blocks).expect("step");
    let queue: Vec<_> = (0..reps).map(|_| step()).collect();
    gpu.submit(&[], &queue);
    gpu.poll_wait();
    let mut best = f64::INFINITY;
    for _ in 0..ROUNDS {
        let queue: Vec<_> = (0..reps).map(|_| step()).collect();
        let t = std::time::Instant::now();
        gpu.submit(&[], &queue);
        gpu.poll_wait();
        best = best.min(t.elapsed().as_secs_f64() * 1e3 / reps as f64);
    }
    best
}

fn forward_candidates() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if gpu.kind() != "cuda" {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    let direct = kernels_cuda::get("conv2d_fwd3x3_f32").expect("registry entry");
    let gemm = kernels_cuda::get("conv2d_fwd_f32").expect("registry entry");
    let (d_id, g_id) = (gpu.native_kernel(direct, &BIND).expect("direct"), gpu.native_kernel(gemm, &BIND).expect("implicit gemm"));
    println!("{:<34} {:>11} {:>11} {:>9}  picked", "layer", "direct ms", "gemm ms", "gemm TF/s");
    for l in layers() {
        let p = [l.n, l.cin, l.h, l.w, l.cout, 3, 1, 1, l.h, l.w];
        let mut r = data::rng::Lcg::new(11);
        let x = gpu.storage_init("x", &r.vec((l.n * l.cin * l.h * l.w) as usize));
        let w = gpu.storage_init("w", &r.vec((l.cout * l.cin * 9) as usize));
        let y = gpu.storage((l.n * l.cout * l.h * l.w) as u64);
        let d_blocks = l.cout.div_ceil(64) * l.n * l.h.div_ceil(16) * l.w.div_ceil(16);
        let bm = [16u32, 32, 64].into_iter().find(|b| l.cout <= *b).unwrap_or(64);
        let g_blocks = l.cout.div_ceil(bm) * (l.n * l.h * l.w).div_ceil(gemm.tile.1);
        let flops = 2.0 * f64::from(l.n) * f64::from(l.cout) * f64::from(l.h * l.w) * f64::from(l.cin) * 9.0;
        let reps = ((2.0e10 / flops) as usize).clamp(8, 400);
        let (mut td, mut tg) = (f64::INFINITY, f64::INFINITY);
        for _ in 0..2 {
            td = td.min(time_ms(&gpu, d_id, &[&x, &w, &y], &p, d_blocks, reps));
            tg = tg.min(time_ms(&gpu, g_id, &[&x, &w, &y], &p, g_blocks, reps));
        }
        let picked = gpu.native_kernel_for(0, &p).unwrap_or("wgsl");
        println!("{:<34} {td:>11.4} {tg:>11.4} {:>9.2}  {picked}", l.name, flops / tg / 1e9);
    }
}

brain_testutil::card_tests!(; ignored: forward_candidates);
