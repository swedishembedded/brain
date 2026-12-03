// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements low-latency convolution inference on GPUs for
// its clients. If your team needs expertise in bringing a detector's batch-1
// forward down to the roofline of the card it runs on then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The fused conv -> BatchNorm-eval -> SiLU forward of every convolution of the
//! batch-1 YOLOv8n detector at 640x640, timed layer by layer on the native
//! kernel that serves it, with the rate each layer reaches and the sum.
//!
//! Each layer is submitted as one queue of launches and drained once, the best
//! of several rounds kept, so another process sharing the card stretches the
//! absolute figures but not their ranking.
//!
//! ```text
//! cargo test --release -p brain-gpu-core --test conv_yolov8n_bench -- --ignored --nocapture --device gpu0 --backend cuda
//! ```

use gpu_core::Gpu;

const KERNELS: &[(&str, &str)] = &[("conv_act", kernels::CONV_ACT)];
const ROUNDS: usize = 5;
const SILU: u32 = 2;

/// `(cin, cout, k, stride, h, w)` of the detector's convolutions in forward order, the output
/// maps following from the input, kernel and `pad = k / 2`.
const LAYERS: &[(u32, u32, u32, u32, u32, u32)] = &[
    (3, 16, 3, 2, 640, 640),
    (16, 32, 3, 2, 320, 320),
    (32, 32, 1, 1, 160, 160),
    (16, 16, 3, 1, 160, 160),
    (16, 16, 3, 1, 160, 160),
    (48, 32, 1, 1, 160, 160),
    (32, 64, 3, 2, 160, 160),
    (64, 64, 1, 1, 80, 80),
    (32, 32, 3, 1, 80, 80),
    (32, 32, 3, 1, 80, 80),
    (32, 32, 3, 1, 80, 80),
    (32, 32, 3, 1, 80, 80),
    (128, 64, 1, 1, 80, 80),
    (64, 128, 3, 2, 80, 80),
    (128, 128, 1, 1, 40, 40),
    (64, 64, 3, 1, 40, 40),
    (64, 64, 3, 1, 40, 40),
    (64, 64, 3, 1, 40, 40),
    (64, 64, 3, 1, 40, 40),
    (256, 128, 1, 1, 40, 40),
    (128, 256, 3, 2, 40, 40),
    (256, 256, 1, 1, 20, 20),
    (128, 128, 3, 1, 20, 20),
    (128, 128, 3, 1, 20, 20),
    (384, 256, 1, 1, 20, 20),
    (256, 128, 1, 1, 20, 20),
    (512, 256, 1, 1, 20, 20),
    (384, 128, 1, 1, 40, 40),
    (64, 64, 3, 1, 40, 40),
    (64, 64, 3, 1, 40, 40),
    (192, 128, 1, 1, 40, 40),
    (192, 64, 1, 1, 80, 80),
    (32, 32, 3, 1, 80, 80),
    (32, 32, 3, 1, 80, 80),
    (96, 64, 1, 1, 80, 80),
    (64, 64, 3, 2, 80, 80),
    (192, 128, 1, 1, 40, 40),
    (64, 64, 3, 1, 40, 40),
    (64, 64, 3, 1, 40, 40),
    (192, 128, 1, 1, 40, 40),
    (128, 128, 3, 2, 40, 40),
    (384, 256, 1, 1, 20, 20),
    (128, 128, 3, 1, 20, 20),
    (128, 128, 3, 1, 20, 20),
    (384, 256, 1, 1, 20, 20),
    (64, 80, 3, 1, 80, 80),
    (80, 80, 3, 1, 80, 80),
    (64, 64, 3, 1, 80, 80),
    (64, 64, 3, 1, 80, 80),
    (128, 80, 3, 1, 40, 40),
    (80, 80, 3, 1, 40, 40),
    (128, 64, 3, 1, 40, 40),
    (64, 64, 3, 1, 40, 40),
    (256, 80, 3, 1, 20, 20),
    (80, 80, 3, 1, 20, 20),
    (256, 64, 3, 1, 20, 20),
    (64, 64, 3, 1, 20, 20),
];

/// Milliseconds per launch over `reps` queued launches, best of [`ROUNDS`].
fn time_ms(gpu: &Gpu, launch: &dyn Fn() -> Vec<gpu_core::Step>, reps: usize) -> f64 {
    let queue: Vec<_> = (0..reps).flat_map(|_| launch()).collect();
    gpu.submit(&[], &queue);
    gpu.poll_wait();
    let mut best = f64::INFINITY;
    for _ in 0..ROUNDS {
        let queue: Vec<_> = (0..reps).flat_map(|_| launch()).collect();
        let t = std::time::Instant::now();
        gpu.submit(&[], &queue);
        gpu.poll_wait();
        best = best.min(t.elapsed().as_secs_f64() * 1e3 / reps as f64);
    }
    best
}

fn layer_by_layer() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if gpu.kind() != "cuda" {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    let kind = gpu.kernel_index("conv_act").expect("conv_act is registered");
    println!("{:<30} {:>9} {:>8} {:>7} {:>9} {:>9} {:>9}  kernel", "layer cin>cout k/s h x w", "ms", "TFLOP/s", "% peak", "1 launch", "i8 ms", "i8 +quant");
    let (mut total_ms, mut total_flops, mut total_i8, mut total_i8_conv) = (0.0, 0.0, 0.0, 0.0);
    for &(cin, cout, k, stride, h, w) in LAYERS {
        let (pad, ho, wo) = (k / 2, (h + 2 * (k / 2) - k) / stride + 1, (w + 2 * (k / 2) - k) / stride + 1);
        let p = [1, cin, h, w, cout, k, stride, pad, ho, wo, SILU];
        let mut r = data::rng::Lcg::new(11);
        let x = gpu.storage_init("x", &r.vec((cin * h * w) as usize));
        let wt = gpu.storage_init("w", &r.vec((cout * cin * k * k) as usize));
        let sb = gpu.storage_init("sb", &r.vec(2 * cout as usize));
        let y = gpu.storage(u64::from(cout * ho * wo));
        let flops = 2.0 * f64::from(cout) * f64::from(ho * wo) * f64::from(cin * k * k);
        let reps = ((1.0e10 / flops) as usize).clamp(8, 400);
        let single = || {
            let threads = cout.div_ceil(8) * (ho * wo).div_ceil(4);
            vec![gpu.step(kind, &[&x, &wt, &sb, &y], &p, threads)]
        };
        let split = gpu.conv2d_act_split(kind, &p);
        let scratch = split.map(|s| gpu.storage(gpu.conv2d_act_scratch_words(&p, s)));
        let dispatched = || match (split, &scratch) {
            (Some(runs), Some(part)) => gpu.conv2d_act_split_steps(&x, &wt, &sb, &y, part, &p, runs).expect("split steps"),
            _ => single(),
        };
        let one_launch = time_ms(&gpu, &single, reps);
        let ms = if split.is_some() { time_ms(&gpu, &dispatched, reps) } else { one_launch };
        let kernel = match split {
            Some(runs) => format!("split x{runs}"),
            None => gpu.native_kernel_for(kind, &p).unwrap_or("wgsl").to_string(),
        };
        let tf = flops / ms / 1e9;
        // The int8 forward of the same layer: quantiser + conv (+ reduction), and the conv alone.
        let (i8_ms, i8_conv_ms) = if gpu.conv2d_i8_serves(&p) {
            let xq = gpu.storage(gpu.conv2d_i8_input_words(&p));
            let wq = gpu.storage_init("wq", &r.vec((cout * k * k * cin / 4) as usize));
            let splits = gpu.conv2d_i8_split(&p);
            let part = splits.map(|s| gpu.storage(gpu.conv2d_i8_scratch_words(&p, s)));
            let steps = || gpu.conv2d_i8_steps(&x, &xq, &wq, &sb, &y, part.as_ref(), &p, 20.0, splits).expect("served");
            let conv_only = || steps().split_off(1);
            (time_ms(&gpu, &steps, reps), time_ms(&gpu, &conv_only, reps))
        } else {
            (f64::NAN, f64::NAN)
        };
        println!("{:<30} {ms:>9.4} {tf:>8.2} {:>6.1}% {one_launch:>9.4} {i8_conv_ms:>9.4} {i8_ms:>9.4}  {kernel}", format!("{cin}>{cout} {k}/{stride} {h}x{w}"), 100.0 * tf / 11.07);
        total_ms += ms;
        total_flops += flops;
        // A layer the int8 kernel does not serve (the stem) stays on the fp32 conv in the int8 total.
        total_i8 += if i8_ms.is_nan() { ms } else { i8_ms };
        total_i8_conv += if i8_conv_ms.is_nan() { ms } else { i8_conv_ms };
    }
    println!("{:<30} {total_ms:>9.3} {:>8.2} {:>6.1}%  int8 total {total_i8_conv:.3} ms ({total_i8:.3} ms with the quantiser)", "all convolutions", total_flops / total_ms / 1e9, 100.0 * total_flops / total_ms / 1e9 / 11.07);
}

brain_testutil::card_tests!(; ignored: layer_by_layer);
