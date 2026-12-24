// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The offloaded (host/CPU) AdamW must match the on-GPU AdamW element-wise, so
//! offloading optimiser state to RAM changes only *where* the moments live, not
//! the training trajectory.

use std::collections::HashMap;

use gpu_core::Gpu;
use optim::{OffloadAdam, Optim};
use paramstore::{ParamStore, Role};

const ADAMW: usize = 0;
const GRADNORM_SQ: usize = 1;
const GRAD_SCALE: usize = 2;
const CLIP_COEF: usize = 3;
const GRAD_SCALE_BUF: usize = 4;

fn kernels() -> Vec<(&'static str, &'static str)> {
    vec![
        ("adamw", kernels::ADAMW),
        ("gradnorm_sq", kernels::GRADNORM_SQ),
        ("grad_scale", kernels::GRAD_SCALE),
        ("clip_coef", kernels::CLIP_COEF),
        ("grad_scale_buf", kernels::GRAD_SCALE_BUF),
    ]
}

fn run(clip: Option<f32>) {
    let n = 4096usize;
    let w0: Vec<f32> = (0..n).map(|i| ((i * 7 % 101) as f32 / 101.0) - 0.5).collect();
    let init: HashMap<String, Vec<f32>> = [("w".to_string(), w0.clone())].into_iter().collect();

    // GPU-optimised reference.
    let gpu = Gpu::new_cpu(&kernels()); // CPU backend runs the same adamw kernel via JIT
    let ps_g = ParamStore::new(&gpu, vec![("w".to_string(), n)], &init);
    let opt = Optim::new(ADAMW, GRADNORM_SQ, GRAD_SCALE, CLIP_COEF, GRAD_SCALE_BUF);

    // Offloaded (host) optimiser on an identical store.
    let ps_o =
        ParamStore::new_with_roles(&gpu, vec![("w".to_string(), n, Role::Offload)], &init);
    let mut off = OffloadAdam::new(&gpu, &ps_o);

    for t in 1..=6u32 {
        // Same synthetic grad into both stores' grad buffers.
        let g: Vec<f32> = (0..n).map(|i| (((i as u32 + t) % 13) as f32 / 13.0 - 0.5) * 0.1).collect();
        gpu.write(ps_g.g("w"), bytemuck::cast_slice(&g));
        gpu.write(ps_o.g("w"), bytemuck::cast_slice(&g));

        let (lr, wd, scale) = (1e-3, 0.01, 2.0);
        let adam = optim::Adam { beta1: 0.8, beta2: 0.95, eps: 1e-6 };
        opt.step(&gpu, &ps_g, t, lr, wd, adam, clip, scale);
        off.step(&gpu, &ps_o, t, lr, wd, adam, clip, scale);
    }

    let wg = gpu.read(ps_g.w("w"), n);
    let wo = gpu.read(ps_o.w("w"), n);
    let maxd = wg.iter().zip(&wo).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    let scale = wg.iter().fold(1e-6f32, |m, &v| m.max(v.abs()));
    let rel = maxd / scale;
    eprintln!("clip={clip:?}: offload vs gpu adamw  max-abs {maxd:.2e}  rel {rel:.2e}");
    assert!(rel < 1e-4, "offload adamw diverges from gpu adamw (rel {rel:.2e})");
}

#[test]
fn offload_adamw_matches_gpu_noclip() {
    run(None);
}

#[test]
fn offload_adamw_matches_gpu_clip() {
    run(Some(1.0));
}

/// `torch.optim.AdamW` after `clip_grad_norm_`, on a gradient averaged by
/// `scale` (a `1/K` accumulation factor): the clip sees the averaged
/// gradient, as it does in torch when the loss is divided by K.
fn torch_reference(w: &mut [f32], grads: &[Vec<f32>], lr: f32, wd: f32, adam: optim::Adam, clip: f32, scale: f32) {
    let (mut m, mut v) = (vec![0f32; w.len()], vec![0f32; w.len()]);
    for (t, g) in grads.iter().enumerate() {
        let t = t as i32 + 1;
        let avg: Vec<f32> = g.iter().map(|x| x * scale).collect();
        let norm = avg.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt() as f32;
        let coef = (clip / (norm + 1e-6)).min(1.0);
        for i in 0..w.len() {
            let gi = avg[i] * coef;
            m[i] = adam.beta1 * m[i] + (1.0 - adam.beta1) * gi;
            v[i] = adam.beta2 * v[i] + (1.0 - adam.beta2) * gi * gi;
            let (mh, vh) = (m[i] / (1.0 - adam.beta1.powi(t)), v[i] / (1.0 - adam.beta2.powi(t)));
            w[i] -= lr * wd * w[i];
            w[i] -= lr * mh / (vh.sqrt() + adam.eps);
        }
    }
}

/// `extra_scale` and the clip mean the same on the device and the host
/// optimiser, and what they mean is torch's: the gradient is averaged by
/// `extra_scale` and the clip bounds the averaged gradient's norm. A large ε
/// makes the gradient's scale visible through Adam's normalisation.
#[test]
fn scale_and_clip_follow_torch_on_device_and_host() {
    let n = 1024usize;
    let w0: Vec<f32> = (0..n).map(|i| ((i * 7 % 101) as f32 / 101.0) - 0.5).collect();
    let init: HashMap<String, Vec<f32>> = [("w".to_string(), w0.clone())].into_iter().collect();
    let gpu = Gpu::new_cpu(&kernels());
    let ps_g = ParamStore::new(&gpu, vec![("w".to_string(), n)], &init);
    let opt = Optim::new(ADAMW, GRADNORM_SQ, GRAD_SCALE, CLIP_COEF, GRAD_SCALE_BUF);
    let ps_o = ParamStore::new_with_roles(&gpu, vec![("w".to_string(), n, Role::Offload)], &init);
    let mut off = OffloadAdam::new(&gpu, &ps_o);

    let (lr, wd, clip, scale) = (1e-2f32, 0.01f32, 0.5f32, 0.25f32);
    let adam = optim::Adam { beta1: 0.9, beta2: 0.99, eps: 1e-1 };
    let grads: Vec<Vec<f32>> = (1..=3u32).map(|t| (0..n).map(|i| (((i as u32 * 3 + t) % 17) as f32 / 17.0 - 0.5) * 0.4).collect()).collect();
    for (t, g) in grads.iter().enumerate() {
        gpu.write(ps_g.g("w"), bytemuck::cast_slice(g));
        gpu.write(ps_o.g("w"), bytemuck::cast_slice(g));
        opt.step(&gpu, &ps_g, t as u32 + 1, lr, wd, adam, Some(clip), scale);
        off.step(&gpu, &ps_o, t as u32 + 1, lr, wd, adam, Some(clip), scale);
    }
    let mut want = w0;
    torch_reference(&mut want, &grads, lr, wd, adam, clip, scale);
    for (what, got) in [("device", gpu.read(ps_g.w("w"), n)), ("host", gpu.read(ps_o.w("w"), n))] {
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-5, "{what} AdamW is off torch's scaled, clipped step by {worst}");
    }
}

/// The offloaded state can live on disk and in 8-bit blocks: the on-disk fp32
/// optimiser is bit-identical to the in-memory one, and an int8-state policy
/// shrinks the host state to about a quarter of the fp32 `m`+`v` while the
/// weights stay close.
#[test]
fn offload_state_streams_from_disk_and_shrinks_with_int8_state() {
    use paramstore::precision::{ParamPrecision, StateFormat};
    let n = 4096usize;
    let w0: Vec<f32> = (0..n).map(|i| ((i * 7 % 101) as f32 / 101.0) - 0.5).collect();
    let init: HashMap<String, Vec<f32>> = [("w".to_string(), w0)].into_iter().collect();
    let gpu = Gpu::new_cpu(&kernels());
    let roles = vec![("w".to_string(), n, Role::Offload)];
    let adam = optim::Adam::default();

    let dir = std::env::temp_dir().join(format!("brain-offload-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut stores = Vec::new();
    for _ in 0..3 {
        stores.push(ParamStore::new_with_roles(&gpu, roles.clone(), &init));
    }
    stores[2].set_precision("w", ParamPrecision { state: StateFormat::Int8Block { block: 64 }, stochastic_rounding: true, ..ParamPrecision::FP32 });
    let mut mem = OffloadAdam::new(&gpu, &stores[0]);
    let mut disk = OffloadAdam::on_disk(&gpu, &stores[1], &dir.join("state")).unwrap();
    let mut q8 = OffloadAdam::new(&gpu, &stores[2]);

    for t in 1..=5u32 {
        let g: Vec<f32> = (0..n).map(|i| (((i as u32 + t) % 13) as f32 / 13.0 - 0.5) * 0.1).collect();
        for ps in &stores {
            gpu.write(ps.g("w"), bytemuck::cast_slice(&g));
        }
        mem.step(&gpu, &stores[0], t, 1e-3, 0.01, adam, Some(1.0), 1.0);
        disk.step(&gpu, &stores[1], t, 1e-3, 0.01, adam, Some(1.0), 1.0);
        q8.step(&gpu, &stores[2], t, 1e-3, 0.01, adam, Some(1.0), 1.0);
    }
    let (wm, wd_, wq) = (gpu.read(stores[0].w("w"), n), gpu.read(stores[1].w("w"), n), gpu.read(stores[2].w("w"), n));
    assert_eq!(wm, wd_, "on-disk state must give the same weights as in-memory state");
    let scale = wm.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let diff = wm.iter().zip(&wq).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
    assert!(diff < 1e-2, "int8-state weights drift {diff}");
    let (fp32_state, _) = mem.host_bytes();
    let (int8_state, _) = q8.host_bytes();
    eprintln!("host state: fp32 {fp32_state} B, int8 {int8_state} B");
    assert_eq!(fp32_state, 8 * n as u64);
    assert!(int8_state * 3 < fp32_state, "int8 state {int8_state} vs fp32 {fp32_state}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Moments written into the host optimizer of an offloaded store read back exactly and start its next update as the
/// same moments written into the device optimizer start that one's: a run continuing a parent's optimizer state takes
/// it wherever the moments live. A name that is not offloaded, or moments of another size, is refused.
#[test]
fn offloaded_moments_are_written_and_read_where_they_live() {
    let n = 4096usize;
    let w0: Vec<f32> = (0..n).map(|i| ((i * 7 % 101) as f32 / 101.0) - 0.5).collect();
    let init: HashMap<String, Vec<f32>> = [("w".to_string(), w0)].into_iter().collect();
    let gpu = Gpu::new_cpu(&kernels());
    let ps_g = ParamStore::new(&gpu, vec![("w".to_string(), n)], &init);
    let ps_o = ParamStore::new_with_roles(&gpu, vec![("w".to_string(), n, Role::Offload)], &init);
    let (opt_g, opt_o) = (Optim::new(ADAMW, GRADNORM_SQ, GRAD_SCALE, CLIP_COEF, GRAD_SCALE_BUF), Optim::new(ADAMW, GRADNORM_SQ, GRAD_SCALE, CLIP_COEF, GRAD_SCALE_BUF));
    let m: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 1e-3).collect();
    let v: Vec<f32> = (0..n).map(|i| ((i % 5) as f32 + 1.0) * 1e-6).collect();
    optim::write_moments(&gpu, &ps_g, "w", &m, &v).unwrap();
    opt_o.host_write_moments(&gpu, &ps_o, "w", &m, &v).unwrap();
    assert_eq!(opt_o.host_read_moments(&gpu, &ps_o, "w"), Some((m.clone(), v.clone())), "f32 host state reads back exactly");
    assert_eq!(opt_g.host_read_moments(&gpu, &ps_g, "w"), None, "a device-held parameter has no host moments");
    assert!(opt_o.host_write_moments(&gpu, &ps_o, "w", &m[1..], &v).is_err());
    assert!(opt_o.host_write_moments(&gpu, &ps_o, "x", &m, &v).is_err());

    let g: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 / 13.0 - 0.5) * 0.1).collect();
    gpu.write(ps_g.g("w"), bytemuck::cast_slice(&g));
    gpu.write(ps_o.g("w"), bytemuck::cast_slice(&g));
    let adam = optim::Adam { beta1: 0.8, beta2: 0.95, eps: 1e-6 };
    opt_g.step(&gpu, &ps_g, 1, 1e-3, 0.0, adam, None, 1.0);
    opt_o.step(&gpu, &ps_o, 1, 1e-3, 0.0, adam, None, 1.0);
    let (wg, wo) = (gpu.read(ps_g.w("w"), n), gpu.read(ps_o.w("w"), n));
    let maxd = wg.iter().zip(&wo).fold(0f32, |acc, (a, b)| acc.max((a - b).abs()));
    assert!(maxd < 1e-6, "the host update starts from the written moments as the device one does: {maxd:e}");
    // Zero moments would have moved the weights elsewhere: the written ones were used.
    let cold = ParamStore::new_with_roles(&gpu, vec![("w".to_string(), n, Role::Offload)], &init);
    let opt_c = Optim::new(ADAMW, GRADNORM_SQ, GRAD_SCALE, CLIP_COEF, GRAD_SCALE_BUF);
    gpu.write(cold.g("w"), bytemuck::cast_slice(&g));
    opt_c.step(&gpu, &cold, 1, 1e-3, 0.0, adam, None, 1.0);
    assert_ne!(gpu.read(cold.w("w"), n), wo);
}
