// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of 3D reconstruction pipelines for its clients.
// If your team needs expertise in changing how a fit is built without moving what it reconstructs then you can
// procure our services by sending an email to info@swedishembedded.com.

//! What a short fit produces, pinned (`brain_testutil::pinned`): the loss of every iteration and everything the fit
//! optimizes - the gaussians, the cameras' poses and lenses, the photometric camera model and the environment. Each
//! of those has its own Adam step, so a change to any of them has to show what it moved.

use brain_testutil::pinned::{assert_device_pinned, PerBackend, Pins};
use splat::isp::IspCfg;
use splat::opt::{fit_full, CameraRefine, FitCfg, TargetView};
use splat::renderer::{rgba_to_rgb, GpuSplats, Renderer};
use splat::types::{Camera, RenderOpts, Splats};
use splat::Kernels;

/// A ball of `n` gaussians around (0, 0, 4), each elongated and turned its own way so its rotation has a gradient;
/// `shift` moves its colours and radius so a fit has work to do.
fn ball(n: usize, shift: f32) -> Splats {
    let mut s = Splats::default();
    for k in 0..n {
        let z = 1.0 - 2.0 * (k as f32 + 0.5) / n as f32;
        let r = (1.0 - z * z).sqrt();
        let phi = k as f32 * 2.399_963;
        let radius = 0.6 - 0.1 * shift;
        s.means.extend_from_slice(&[radius * r * phi.cos(), radius * r * phi.sin(), 4.0 + radius * z]);
        let half = 0.5 * phi;
        s.quats.extend_from_slice(&[half.cos(), 0.3 * half.sin(), 0.5 * half.sin(), 0.8 * half.sin()]);
        s.scales.extend_from_slice(&[0.16, 0.1, 0.05]);
        s.opacities.push(0.9);
        s.colors.extend_from_slice(&[0.5 + 0.4 * phi.sin() - 0.2 * shift, 0.4 + 0.1 * shift, 0.3 + 0.3 * z]);
    }
    s
}

#[brain_testutil::test]
fn a_short_fit_of_scene_cameras_camera_model_and_environment_stays_pinned() {
    let g = gpu_core::testgpu::dev(splat::PIPELINES);
    let ks = Kernels::at(0);
    let (w, h) = (32u32, 24u32);
    let truth = ball(80, 0.0);
    let o = RenderOpts { ray: true, ..Default::default() };
    let ring = |a: f32| Camera::look_at([2.5 * a.sin(), -0.3, 4.0 - 2.5 * a.cos()], [0.0, 0.0, 4.0], [0.0, -1.0, 0.0], 70.0, w, h);
    let shoot = |cam: &Camera| -> Vec<f32> {
        let mut r = Renderer::new(&g, ks, truth.len(), w, h, 0);
        r.render(&g, &GpuSplats::upload(&g, &truth), cam, &o);
        rgba_to_rgb(&r.read_rgba(&g, w, h)).iter().map(|v| 0.1 + 0.8 * v).collect()
    };
    let targets: Vec<TargetView> = (0..4).map(|i| ring(-0.3 + 0.2 * i as f32)).map(|c| TargetView::new(c, shoot(&c))).collect();
    // seed: frozen - the pins below were measured at this seed
    let cfg = FitCfg {
        iters: 12,
        lr_position: 5e-3,
        log_every: 0,
        max_growth: 0.0,
        seed: 3,
        environment: Some(1),
        isp: Some(IspCfg { vignetting_after: 0.0, ccm_after: 0.0, response_after: 0.0, ..IspCfg::default() }),
        camera: CameraRefine { pose_after: 0.0, pose_lr: 1e-3, intrinsics_after: 0.0, focal_lr: 1e-3, distortion_lr: 1e-3, ..Default::default() },
        ..Default::default()
    };
    let mut losses = Vec::new();
    let fit = fit_full(&g, ks, &ball(80, 1.0), &targets, &cfg, &mut |_, loss| {
        losses.push(loss);
        true
    });
    let s = &fit.scene;
    let cams: Vec<f32> = fit.cams.iter().flat_map(|c| c.c2w.iter().copied().chain(c.intrinsics().params().into_iter().map(|p| p as f32))).collect();
    let got = [
        ("losses".to_string(), losses),
        ("means".to_string(), s.means.clone()),
        ("scales".to_string(), s.scales.clone()),
        ("quats".to_string(), s.quats.clone()),
        ("opacities".to_string(), s.opacities.clone()),
        ("colors".to_string(), s.colors.clone()),
        ("cameras".to_string(), cams),
        ("camera model".to_string(), fit.isp.expect("the fit was asked for a camera model").params().to_vec()),
        ("environment".to_string(), fit.env.expect("the fit was asked for an environment").coeffs),
    ];
    assert_device_pinned("splat fit", &got, FIT, 1e-5);
}

const FIT: &PerBackend = &[
("cpu", Pins {
    bits: 0x698980139bc3c703,
    tensors: &[
        ("losses", 7.412221921463886e-3, 2.478957932908088e-3),
        ("means", 3.596648087151876e1, 1.9574824036564678e1),
        ("scales", 1.7963160880398836e0, 8.366321064531803e-1),
        ("quats", 8.914395236992142e0, -3.8539398005232215e0),
        ("opacities", 8.085323153478244e0, 5.658714771270752e-1),
        ("colors", 6.695793064735492e0, -2.2802505921572447e-1),
        ("cameras", 6.345893505802373e1, 8.546514712582575e1),
        ("camera model", 5.578235165901285e-1, 5.669301180168986e-1),
        ("environment", 8.211212772598957e-1, 6.475214753882028e-1),
    ],
}),
("software", Pins {
    bits: 0x876a435b097eb75b,
    tensors: &[
        ("losses", 7.41221670141163e-3, 2.4789617164060473e-3),
        ("means", 3.596648016244697e1, 1.9574835065286607e1),
        ("scales", 1.7963162825558538e0, 8.366325534880161e-1),
        ("quats", 8.914395207242833e0, -3.8539405565243214e0),
        ("opacities", 8.085322937131897e0, 5.658759474754333e-1),
        ("colors", 6.695793324854187e0, -2.2802416514605284e-1),
        ("cameras", 6.345893505655103e1, 8.546514683804708e1),
        ("camera model", 5.578234902190623e-1, 5.669302018359303e-1),
        ("environment", 8.211212789379614e-1, 6.47521434671944e-1),
    ],
}),
];
