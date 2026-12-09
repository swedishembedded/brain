// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! T2 gate: rasterizer backward.
//!   1. gradcheck of render_bwd against a committed torch-autograd golden
//!      (tools/goldens/splat_dump_gradcheck.py; float64 oracle of the identical
//!      scene/loss). Finite differences are NOT used: the 1/255 truncation
//!      boundaries make them biased for scale/mean grads (the classic 3DGS
//!      finite-diff pitfall — verified: autograd matches our analytic grads
//!      where central differences are off by a factor of two);
//!   2. fit convergence: a perturbed scene optimized against renders of the
//!      ground truth must reduce MSE substantially.

use gpu_core::{DeviceBuffer, Gpu};
use splat::opt::{fit, FitCfg, TargetView};
use splat::renderer::{BwdScratch, GpuSplats, Renderer, SplatGrads};
use splat::types::{Camera, RenderOpts, Splats};
use splat::Kernels;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as f32 / (1u64 << 31) as f32
    }
}

fn scene(n: usize, seed: u64) -> Splats {
    let mut r = Lcg(seed);
    let mut s = Splats::default();
    for _ in 0..n {
        s.means.extend_from_slice(&[
            (r.next() - 0.5) * 2.0,
            (r.next() - 0.5) * 2.0,
            3.0 + r.next() * 2.0,
        ]);
        s.quats.extend_from_slice(&[
            0.5 + r.next(),
            r.next() - 0.5,
            r.next() - 0.5,
            r.next() - 0.5,
        ]);
        s.scales.extend_from_slice(&[
            0.1 + r.next() * 0.15,
            0.1 + r.next() * 0.15,
            0.1 + r.next() * 0.15,
        ]);
        s.opacities.push(0.35 + 0.5 * r.next());
        s.colors.extend_from_slice(&[r.next(), r.next(), r.next()]);
    }
    s
}

fn cam() -> Camera {
    Camera::look_at([0.0, 0.0, 0.0], [0.0, 0.0, 4.0], [0.0, -1.0, 0.0], 60.0, 32, 32)
}

/// L = Σ_px Σ_c img_rgb · wimg (fixed random weights) — linear in the image,
/// so dL/dimg = wimg exactly.
fn loss(img: &[f32], wimg: &[f32]) -> f64 {
    let mut l = 0.0f64;
    for i in 0..img.len() / 4 {
        for c in 0..3 {
            l += (img[i * 4 + c] * wimg[i * 4 + c]) as f64;
        }
    }
    l
}

#[brain_testutil::test]
fn gradcheck_vs_autograd() {
    let g = Gpu::new_cpu(splat::PIPELINES);
    let ks = Kernels::at(0);
    let base = scene(6, 0x5eed);
    let c = cam();
    // The golden was produced by an autograd reference running Inria 3DGS:
    // plain dilation, no opacity compensation. Pin those, so this test keeps
    // checking the thing it has a reference for.
    let o = RenderOpts { antialiased: false, eps2d: 0.3, ..Default::default() };
    let px = (c.width * c.height) as usize;
    let mut r = Lcg(0xabcd);
    let wimg: Vec<f32> = (0..px * 4).map(|i| if i % 4 == 3 { 0.0 } else { r.next() - 0.5 }).collect();

    let render_loss = |s: &Splats| -> f64 {
        let mut ren = Renderer::new(&g, ks, s.len(), c.width, c.height, 0);
        let gs = GpuSplats::upload(&g, s);
        ren.render(&g, &gs, &c, &o);
        loss(&ren.read_rgba(&g, c.width, c.height), &wimg)
    };

    // analytic grads
    let mut ren = Renderer::new(&g, ks, base.len(), c.width, c.height, 0);
    let gs = GpuSplats::upload(&g, &base);
    ren.render(&g, &gs, &c, &o);
    let grads = SplatGrads::new(&g, base.len());
    g.submit(&[&grads.d_gauss, &grads.d_opac, &grads.d_colors], &[]);
    let dimg: DeviceBuffer = g.storage_init("dimg", &wimg);
    let mut bscr = BwdScratch::new(&g, base.len(), px, 0);
    let nrecs = ren.render_bwd(&g, &gs, &c, &o, &dimg, None, &mut bscr, &grads).expect("fits");
    assert!(nrecs > 0);
    let d_gauss = g.read(&grads.d_gauss, 10 * base.len());
    let d_opac = g.read(&grads.d_opac, base.len());
    let d_colors = g.read(&grads.d_colors, 3 * base.len());

    let _ = render_loss; // (kept for local debugging)
    let golden: serde_json::Value =
        serde_json::from_str(include_str!("../golden/gradcheck.json")).unwrap();
    let get = |k: &str| -> Vec<f32> {
        golden[k].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()
    };
    let (gm, gsc, gq, go, gc) =
        (get("d_means"), get("d_scales"), get("d_quats"), get("d_opac"), get("d_colors"));
    let mut checked = 0;
    let mut check = |name: &str, analytic: f32, expect: f32| {
        let denom = analytic.abs().max(expect.abs()).max(1e-3);
        let rel = (analytic - expect).abs() / denom;
        assert!(rel < 5e-3, "{name}: analytic {analytic:.6} vs autograd {expect:.6} (rel {rel:.4})");
        if expect.abs() > 1e-4 {
            checked += 1;
        }
    };
    for gi in 0..6 {
        for k in 0..3 {
            check(&format!("mean[{gi}][{k}]"), d_gauss[gi * 10 + k], gm[gi * 3 + k]);
            check(&format!("scale[{gi}][{k}]"), d_gauss[gi * 10 + 3 + k], gsc[gi * 3 + k]);
            check(&format!("color[{gi}][{k}]"), d_colors[gi * 3 + k], gc[gi * 3 + k]);
        }
        for k in 0..4 {
            check(&format!("quat[{gi}][{k}]"), d_gauss[gi * 10 + 6 + k], gq[gi * 4 + k]);
        }
        check(&format!("opacity[{gi}]"), d_opac[gi], go[gi]);
    }
    assert!(checked > 40, "too few non-trivial gradients exercised ({checked})");
}

#[brain_testutil::test]
fn fit_recovers_perturbed_scene() {
    let g = Gpu::new_cpu(splat::PIPELINES);
    let ks = Kernels::at(0);
    let truth = scene(12, 0x60a1);
    // three target views around the scene
    let cams = [
        Camera::look_at([0.0, 0.0, 0.0], [0.0, 0.0, 4.0], [0.0, -1.0, 0.0], 60.0, 48, 48),
        Camera::look_at([1.5, -0.5, 0.5], [0.0, 0.0, 4.0], [0.0, -1.0, 0.0], 60.0, 48, 48),
        Camera::look_at([-1.5, 0.5, 0.5], [0.0, 0.0, 4.0], [0.0, -1.0, 0.0], 60.0, 48, 48),
    ];
    // the fit's own forward model: ray evaluation, the default dilation
    let o = RenderOpts { ray: true, ..Default::default() };
    let mut ren = Renderer::new(&g, ks, truth.len(), 48, 48, 0);
    let gst = GpuSplats::upload(&g, &truth);
    let targets: Vec<TargetView> = cams
        .iter()
        .map(|c| {
            ren.render(&g, &gst, c, &o);
            let img = ren.read_rgba(&g, c.width, c.height);
            let rgb: Vec<f32> = img.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
            TargetView::new(*c, rgb)
        })
        .collect();

    // perturb colors + opacities + positions
    let mut init = truth.clone();
    let mut r = Lcg(0xd00d);
    for v in init.colors.iter_mut() {
        *v = (*v + (r.next() - 0.5) * 0.4).clamp(0.0, 1.0);
    }
    for v in init.means.iter_mut() {
        *v += (r.next() - 0.5) * 0.1;
    }
    let mse0 = {
        let gs = GpuSplats::upload(&g, &init);
        let mut acc = 0.0f64;
        for t in &targets {
            ren.render(&g, &gs, &t.cam, &o);
            let img = ren.read_rgba(&g, t.cam.width, t.cam.height);
            let px = (t.cam.width * t.cam.height) as usize;
            let mut l = 0.0f64;
            for i in 0..px {
                for c in 0..3 {
                    let d = img[i * 4 + c] - t.rgb[i * 3 + c];
                    l += (d * d) as f64;
                }
            }
            acc += l / (px as f64 * 3.0);
        }
        acc / targets.len() as f64
    };

    let cfg = FitCfg { iters: 120, lr_position: 5e-3, log_every: 0, ..Default::default() };
    let (_fitted, mse_end) = fit(&g, ks, &init, &targets, &cfg, &mut |_it, _mse| true);
    assert!(
        (mse_end as f64) < mse0 * 0.35,
        "fit did not converge: start {mse0:.6} end {mse_end:.6}"
    );
}

/// A step size too large for the scene must not leave the fit worse than it
/// started.
///
/// The learning rate is normalised against the scene's own extent, so one
/// value is meant to work at any scale - but "meant to" is not a guarantee,
/// and a rate that converges on one capture can diverge on the next. Measured
/// on a real 16-photograph reconstruction, 2e-3 took the loss UP from 0.0294
/// to 0.0372 over twenty iterations while 2e-4 took it down to 0.0124, and
/// nothing anywhere noticed: the fit ran to completion, printed a rising
/// number every twenty iterations, and wrote out a scene worse than the one it
/// was given.
///
/// An optimizer that cannot tell it is diverging is not finished. This pins
/// the weakest useful guarantee - never return something worse than the input
/// - which is what makes a hot rate a slow fit rather than a destroyed scene.
#[brain_testutil::test]
fn a_fit_that_starts_diverging_recovers_instead_of_running_on() {
    let g = Gpu::new_cpu(splat::PIPELINES);
    let ks = Kernels::at(0);
    let truth = scene(24, 0x1234);
    let cams: Vec<Camera> = (0..4)
        .map(|i| {
            let a = i as f32 * 0.5 - 0.75;
            Camera::look_at([0.0, 0.0, 4.0], [3.0 * a.sin(), 0.4, 4.0 - 3.0 * a.cos()],
                            [0.0, -1.0, 0.0], 60.0, 48, 48)
        })
        .collect();
    // the fit's own forward model: ray evaluation, the default dilation
    let o = RenderOpts { ray: true, ..Default::default() };
    let mut ren = Renderer::new(&g, ks, truth.len(), 48, 48, 0);
    let gst = GpuSplats::upload(&g, &truth);
    let targets: Vec<TargetView> = cams
        .iter()
        .map(|c| {
            ren.render(&g, &gst, c, &o);
            let img = ren.read_rgba(&g, c.width, c.height);
            TargetView::new(*c, img.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect())
        })
        .collect();

    let mut init = truth.clone();
    let mut r = Lcg(0xfeed);
    for v in init.means.iter_mut() {
        *v += (r.next() - 0.5) * 0.12;
    }
    for v in init.colors.iter_mut() {
        *v = (*v + (r.next() - 0.5) * 0.3).clamp(0.0, 1.0);
    }

    // A rate two orders of magnitude past what this scene tolerates.
    let cfg = FitCfg { iters: 60, lr_position: 3.0, log_every: 0, densify_every: 0, ..Default::default() };
    let mut first = f32::NAN;
    let (_fitted, mse_end) =
        fit(&g, ks, &init, &targets, &cfg, &mut |it, mse| {
            if it == 0 {
                first = mse;
            }
            true
        });
    assert!(first.is_finite(), "the fit never reported an iteration");
    assert!(
        mse_end.is_finite() && mse_end <= first,
        "a hot learning rate ran to completion and made the scene worse: {first:.6} -> {mse_end:.6}"
    );
}

/// A scene's gradient-record count is a property of the scene and the camera -
/// how many (tile, gaussian) instances the frame has - and no caller knows it
/// before the forward pass has run. So the scratch cannot be
/// sized correctly up front, and sizing it by a per-pixel guess means a dense
/// enough scene aborts the whole fit. It must grow to whatever the pass needs,
/// and the gradients it then produces must be the same ones an amply-sized
/// scratch would have produced.
#[brain_testutil::test]
fn a_scratch_too_small_for_the_scene_grows_instead_of_aborting() {
    let g = Gpu::new_cpu(splat::PIPELINES);
    let ks = Kernels::at(0);
    let s = scene(24, 0x9a11);
    let c = cam();
    let o = RenderOpts::default();
    let px = (c.width * c.height) as usize;

    let mut r = Lcg(0x1234);
    let wimg: Vec<f32> = (0..px * 4).map(|i| if i % 4 == 3 { 0.0 } else { r.next() - 0.5 }).collect();

    let grads_for = |rec_cap: usize| -> (usize, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut ren = Renderer::new(&g, ks, s.len(), c.width, c.height, 0);
        let gs = GpuSplats::upload(&g, &s);
        ren.render(&g, &gs, &c, &o);
        let grads = SplatGrads::new(&g, s.len());
        g.submit(&[&grads.d_gauss, &grads.d_opac, &grads.d_colors], &[]);
        let dimg: DeviceBuffer = g.storage_init("dimg", &wimg);
        let mut bscr = BwdScratch::new(&g, s.len(), px, rec_cap);
        let n = ren.render_bwd(&g, &gs, &c, &o, &dimg, None, &mut bscr, &grads).expect("fits");
        (
            n,
            g.read(&grads.d_gauss, 10 * s.len()),
            g.read(&grads.d_opac, s.len()),
            g.read(&grads.d_colors, 3 * s.len()),
        )
    };

    // Sixteen records is far below the instances 24 overlapping gaussians make.
    let (n_small, gauss_small, opac_small, col_small) = grads_for(16);
    let (n_ample, gauss_ample, opac_ample, col_ample) = grads_for(64 * px);
    assert!(n_ample > 16, "test is vacuous: the scene fits in the undersized scratch ({n_ample} records)");
    assert_eq!(n_small, n_ample, "record count changed with the scratch size");
    assert_eq!(gauss_small, gauss_ample, "gaussian grads differ after a grow");
    assert_eq!(opac_small, opac_ample, "opacity grads differ after a grow");
    assert_eq!(col_small, col_ample, "color grads differ after a grow");
}


/// Growing the record scratch to whatever the scene needs runs into a second
/// wall: one storage binding cannot exceed the device's
/// `max_storage_buffer_binding_size`, and a dense enough scene needs more
/// record bytes than that. Records are per (tile, gaussian) instance, so this
/// takes tens of millions of instances in one frame - and the scratch must
/// refuse it by NAME: what ran out, what the device
/// allows, and which knob shrinks the scene, rather than growing past the limit
/// and letting the backend reject the bind group with a validation error that
/// mentions neither gaussians nor records.
#[brain_testutil::test]
fn a_scene_too_dense_for_one_binding_says_so_in_its_own_terms() {
    // what wgpu actually reports on this class of card: i32::MAX rounded down
    let limit = 2_147_483_644u64;
    let fits = splat::renderer::max_records_for_binding(limit, splat::renderer::RECORD_WORDS);
    assert_eq!(fits, limit as usize / (splat::renderer::RECORD_WORDS * 4));

    let err = splat::renderer::record_capacity(fits + 1, limit, splat::renderer::RECORD_WORDS)
        .expect_err("a count past the binding limit must not be silently allocated");
    for want in ["gradient record", "instances", "--prune", "2047 MiB"] {
        assert!(err.contains(want), "message {err:?} does not mention {want:?}");
    }
    // One below the limit is allocatable, and headroom never pushes it over.
    let cap = splat::renderer::record_capacity(fits - 1, limit, splat::renderer::RECORD_WORDS).expect("fits");
    assert!(cap <= fits, "headroom grew the capacity past the binding limit ({cap} > {fits})");
    assert!(cap >= fits - 1, "capacity {cap} is below what the pass needs");
}



/// A frame whose slot grid exceeds one band is differentiated band by band of
/// tiles, and gives the same gradients as one that fits in a single band.
///
/// The per-(instance, pixel) slot grid is bound as one storage buffer and is
/// bounded per band, so a real frame is always several bands. The loss is a
/// sum over pixels and each band owns whole tiles, so the bands only
/// partition the work.
///
/// It has to band the tiles and nothing else. Cropping the camera instead
/// would not work: `splat_project.wgsl` clamps each gaussian's covariance
/// against the frustum before projecting it (the standard EWA
/// `lim_y_pos = (height - cy)/fy + 0.3*tan_fovy`), so a shorter camera is a
/// different projection and a different function to differentiate.
#[brain_testutil::test]
fn a_frame_past_the_record_ceiling_is_differentiated_in_bands_cpu() {
    band_equivalence(&Gpu::new_cpu(splat::PIPELINES), 20);
}

/// A single tile holding more instances than one band is split across bands
/// too: every pixel of it still walks the whole list, and each band writes
/// only its own run of instances. The distant ground near a horizon puts
/// tens of thousands of instances into one tile, which used to fail the pass.
#[brain_testutil::test]
fn a_tile_past_one_band_is_split_across_bands_cpu() {
    band_equivalence(&Gpu::new_cpu(splat::PIPELINES), 3);
}

/// The band origins ride in a uniform block the two backends lay out
/// independently, so the same check has to run on the device.
#[brain_testutil::test]
fn a_frame_past_the_record_ceiling_is_differentiated_in_bands_gpu() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    let g = gpu_core::testgpu::dev(splat::PIPELINES);
    band_equivalence(&g, 20);
    band_equivalence(&g, 3);
}

/// Gradients with the slot grid squeezed to `band` instances equal the
/// unbanded ones.
fn band_equivalence(g: &Gpu, band: u64) {
    let ks = Kernels::at(0);
    let s = scene(16, 0x8a5d);
    let c = Camera::look_at([0.0, 0.0, 0.0], [0.0, 0.0, 4.0], [0.0, -1.0, 0.0], 60.0, 32, 32);
    let o = RenderOpts::default();
    let px = (c.width * c.height) as usize;
    let mut r = Lcg(0x77);
    let wimg: Vec<f32> = (0..px * 4).map(|i| if i % 4 == 3 { 0.0 } else { r.next() - 0.5 }).collect();

    // `limit` in bytes; zero means the device's own, which this scene is far
    // below. A band of 20 instances is about one tile of this scene, so every
    // tile is its own band; one of 3 splits every tile.
    let run = |limit: u64| -> (Vec<f32>, usize) {
        let mut ren = Renderer::new(g, ks, s.len(), c.width, c.height, 0);
        let gs = GpuSplats::upload(g, &s);
        let grads = SplatGrads::new(g, s.len());
        g.submit(&[&grads.d_gauss, &grads.d_opac, &grads.d_colors], &[]);
        let mut bscr = BwdScratch::new(g, s.len(), px, 0);
        if limit > 0 {
            bscr = bscr.with_binding_limit(limit);
        }
        let dimg: DeviceBuffer = g.storage_init("dimg", &wimg);
        ren.render(g, &gs, &c, &o);
        let n = ren.render_bwd(g, &gs, &c, &o, &dimg, None, &mut bscr, &grads).expect("bands must fit");
        (g.read(&grads.d_gauss, 10 * s.len()), n)
    };

    let (whole, n_whole) = run(0);
    let squeezed = band * splat::renderer::slot_bytes_per_instance(splat::renderer::RECORD_WORDS);
    let (banded, n_banded) = run(squeezed);
    assert!(
        n_whole as u64 > band,
        "test is vacuous: the frame has {n_whole} instances and never exceeds one forced band"
    );
    assert_eq!(n_banded, n_whole, "banding changed how many records the frame produces");
    let scale = whole.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    let worst = whole.iter().zip(&banded).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) / scale;
    assert!(
        worst < 1e-5,
        "banding the backward by tile changed the gradient by {worst:.3e} relative; it is a \
         sum over pixels and must not depend on how the tiles are grouped"
    );
}

/// The 2D Mip filter's opacity compensation has to be differentiated too.
///
/// Dilating the screen-space covariance without touching opacity makes a
/// splat both blurrier and brighter, which is why Mip-Splatting scales opacity
/// by `sqrt(|S| / |S + eps I|)` to put the energy back. That factor depends on
/// the covariance, so it is part of the forward model and the backward has to
/// carry it - and it did not: the kernel said so in a comment and the advice
/// was to fit with compensation off. Fitting under a forward the backward does
/// not model optimises the wrong thing.
///
/// Finite differences, so this needs no external reference.
#[brain_testutil::test]
fn the_mip_filters_opacity_compensation_is_differentiated() {
    let g = Gpu::new_cpu(splat::PIPELINES);
    let ks = Kernels::at(0);
    let base = scene(5, 0x51ce);
    let c = cam();
    let o = RenderOpts { antialiased: true, eps2d: 0.1, ..Default::default() };
    let px = (c.width * c.height) as usize;
    let mut r = Lcg(0x77aa);
    let wimg: Vec<f32> = (0..px * 4).map(|i| if i % 4 == 3 { 0.0 } else { r.next() - 0.5 }).collect();

    let render_loss = |s: &Splats| -> f64 {
        let mut ren = Renderer::new(&g, ks, s.len(), c.width, c.height, 0);
        let gs = GpuSplats::upload(&g, s);
        ren.render(&g, &gs, &c, &o);
        loss(&ren.read_rgba(&g, c.width, c.height), &wimg)
    };

    let mut ren = Renderer::new(&g, ks, base.len(), c.width, c.height, 0);
    let gs = GpuSplats::upload(&g, &base);
    ren.render(&g, &gs, &c, &o);
    let grads = SplatGrads::new(&g, base.len());
    g.submit(&[&grads.d_gauss, &grads.d_opac, &grads.d_colors], &[]);
    let dimg: DeviceBuffer = g.storage_init("dimg", &wimg);
    let mut bscr = BwdScratch::new(&g, base.len(), px, 0);
    ren.render_bwd(&g, &gs, &c, &o, &dimg, None, &mut bscr, &grads).expect("fits");
    let d_gauss = g.read(&grads.d_gauss, 10 * base.len());
    let d_opac = g.read(&grads.d_opac, base.len());

    // Scales and opacity are the two the compensation touches: opacity
    // directly, scales through the covariance the compensation is built from.
    // A splat's truncation radius is `ceil`ed to whole pixels, so a step large
    // enough to move it changes which tiles the splat touches and the loss
    // jumps. That is a real discontinuity in the forward, not a gradient
    // error, but it wrecks a finite difference: at h=1e-3 one gaussian here
    // reads -0.041 against a true -0.559, and at h=2e-4 it reads -0.55939.
    const H: f32 = 2e-4;
    let mut worst = (0.0f64, String::new());
    let mut rows: Vec<(f64, String)> = Vec::new();
    let mut checked = 0;
    for gi in 0..base.len() {
        for k in 0..3 {
            let mut up = base.clone();
            let mut dn = base.clone();
            up.scales[gi * 3 + k] += H;
            dn.scales[gi * 3 + k] -= H;
            let fd = (render_loss(&up) - render_loss(&dn)) / (2.0 * H) as f64;
            let an = d_gauss[gi * 10 + 3 + k] as f64;
            let rel = (an - fd).abs() / an.abs().max(fd.abs()).max(1e-2);
            if fd.abs() > 1e-2 {
                checked += 1;
                rows.push((rel, format!("scale[{gi}][{k}]: analytic {an:.5} vs finite-difference {fd:.5}")));
                if rel > worst.0 {
                    worst = (rel, format!("scale[{gi}][{k}]: analytic {an:.5} vs finite-difference {fd:.5}"));
                }
            }
        }
        let mut up = base.clone();
        let mut dn = base.clone();
        up.opacities[gi] += H;
        dn.opacities[gi] -= H;
        let fd = (render_loss(&up) - render_loss(&dn)) / (2.0 * H) as f64;
        let an = d_opac[gi] as f64;
        let rel = (an - fd).abs() / an.abs().max(fd.abs()).max(1e-2);
        if fd.abs() > 1e-2 {
            checked += 1;
            rows.push((rel, format!("opacity[{gi}]: analytic {an:.5} vs finite-difference {fd:.5}")));
            if rel > worst.0 {
                worst = (rel, format!("opacity[{gi}]: analytic {an:.5} vs finite-difference {fd:.5}"));
            }
        }
    }
    assert!(checked > 8, "too few non-trivial gradients exercised ({checked})");
    if worst.0 >= 0.05 {
        rows.sort_by(|a: &(f64, String), b| b.0.partial_cmp(&a.0).unwrap());
        for (r, m) in rows.iter().take(12) {
            println!("  {:6.1}%  {m}", 100.0 * r);
        }
    }
    assert!(worst.0 < 0.05, "worst disagreement {:.1}%: {}", 100.0 * worst.0, worst.1);
}

/// The backward's starting record buffer must fit one storage binding. When
/// it was sized per pixel, 1024x768 at 64 records per pixel was 2.2 GB - past
/// the 2 GiB binding a P40 (and WebGPU's floor) allows - and the growth
/// path's clamp never got a chance to apply. Sized per gaussian now, a large
/// enough scene would do the same without the clamp.
#[brain_testutil::test]
fn the_starting_record_buffer_fits_one_binding() {
    let limit = 2047u64 << 20;
    let cap = splat::renderer::initial_record_capacity(8 << 20, 0, limit);
    assert!(cap <= splat::renderer::max_records_for_binding(limit, splat::renderer::RAY_RECORD_WORDS), "{cap} records do not fit one binding");
    // and a small scene still gets its full default
    assert_eq!(splat::renderer::initial_record_capacity(1000, 0, limit), 1 << 16);
}
