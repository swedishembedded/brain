// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Re-framing a scene must move it without changing it.
//!
//! A feed-forward reconstruction lands in its FIRST camera's frame, so "up" in
//! the file is whichever way the camera was held and every viewer opens the
//! scene tipped - 63 degrees on a real capture. Straightening it is only safe
//! if the transform is genuinely rigid, and "rigid" here has a sharper meaning
//! than "orthonormal matrix": a gaussian carries an orientation and a shape,
//! so rotating one has to compose with its quaternion and leave its scales
//! alone. Getting that wrong shears every splat in a way no still frame from
//! the training views would reveal.
//!
//! So the test is not that the numbers transformed - it is that a camera moved
//! by the same transform sees an identical picture.
//!
//! Swedish Embedded AB implements 3D reconstruction pipelines whose output
//! lands in a frame the next tool can use. If your team needs that, you can
//! procure our services by sending an email to info@swedishembedded.com.

use gpu_core::Gpu;
use splat::orient::{apply, frame_from_cameras, level, transform_c2w, upright, upright_along};
use splat::quality::psnr;
use splat::renderer::{GpuSplats, Renderer};
use splat::types::{Camera, RenderOpts, Splats};
use splat::Kernels;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as f32 / (1u64 << 31) as f32
    }
}

/// Deliberately anisotropic and deliberately rotated: an isotropic blob would
/// hide a quaternion that was not composed at all.
fn scene(n: usize) -> Splats {
    let mut r = Lcg(0x5107);
    let mut s = Splats::default();
    for _ in 0..n {
        s.means.extend_from_slice(&[(r.next() - 0.5) * 2.0, (r.next() - 0.5) * 2.0, 3.0 + r.next()]);
        let q = [r.next() - 0.5, r.next() - 0.5, r.next() - 0.5, r.next() - 0.5];
        let l = (q.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-6);
        s.quats.extend_from_slice(&[q[0] / l, q[1] / l, q[2] / l, q[3] / l]);
        s.scales.extend_from_slice(&[0.02 + 0.10 * r.next(), 0.02, 0.02 + 0.05 * r.next()]);
        s.opacities.push(0.6 + 0.35 * r.next());
        s.colors.extend_from_slice(&[r.next(), r.next(), r.next()]);
    }
    s
}

/// A handheld sweep, not a lucky full ring: barely half an arc, and the
/// subject sits well off the plane the cameras travel in. Both are true of
/// real captures and both break plane fits that are not careful about which
/// point they fit around.
fn orbit(n: usize) -> Vec<[f64; 16]> {
    let target = [0.0, -0.05, 3.0];
    (0..n)
        .map(|i| {
            let a = 0.2 + std::f64::consts::PI * i as f64 / (n - 1) as f64;
            let e = [1.6 * a.cos(), -0.9, 3.0 + 1.6 * a.sin()];
            let f = {
                let d = [target[0] - e[0], target[1] - e[1], target[2] - e[2]];
                let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                [d[0] / l, d[1] / l, d[2] / l]
            };
            let up = [0.0, -1.0, 0.0];
            let rr = {
                let c = [f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]];
                let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
                [c[0] / l, c[1] / l, c[2] / l]
            };
            let d2 = [f[1] * rr[2] - f[2] * rr[1], f[2] * rr[0] - f[0] * rr[2], f[0] * rr[1] - f[1] * rr[0]];
            [rr[0], d2[0], f[0], e[0], rr[1], d2[1], f[1], e[1], rr[2], d2[2], f[2], e[2], 0.0, 0.0, 0.0, 1.0]
        })
        .collect()
}

fn cam_from(m: &[f64; 16], w: u32, h: u32) -> Camera {
    let mut c2w = [0.0f32; 16];
    for (i, v) in m.iter().enumerate() {
        c2w[i] = *v as f32;
    }
    Camera::pinhole(c2w, 180.0, 180.0, w as f32 / 2.0, h as f32 / 2.0, w, h)
}

#[brain_testutil::test]
fn re_framing_is_rigid_and_the_picture_does_not_move() {
    let g = Gpu::new_cpu(splat::PIPELINES);
    let ks = Kernels::at(0);
    let (w, h) = (96u32, 96u32);
    let s = scene(400);
    let cams = orbit(9);
    let (rot, centre) = frame_from_cameras(&cams, -1.0);
    let moved = apply(&s, &rot, &centre);

    assert_eq!(moved.len(), s.len());
    assert_eq!(moved.scales, s.scales, "re-framing must not touch a gaussian's shape");
    assert_eq!(moved.opacities, s.opacities, "re-framing must not touch opacity");
    assert_eq!(moved.colors, s.colors, "re-framing must not touch colour");
    let worst = (0..moved.len())
        .map(|i| (moved.quats[i * 4..i * 4 + 4].iter().map(|v| v * v).sum::<f32>().sqrt() - 1.0).abs())
        .fold(0.0f32, f32::max);
    assert!(worst < 1e-5, "re-framed quaternions are off unit length by {worst:.2e}");

    let o = RenderOpts::default();
    let mut ren = Renderer::new(&g, ks, s.len(), w, h, s.len() * 16);
    let before = {
        let gs = GpuSplats::upload(&g, &s);
        ren.render(&g, &gs, &cam_from(&cams[3], w, h), &o);
        ren.read_rgba(&g, w, h)
    };
    let after = {
        let gs = GpuSplats::upload(&g, &moved);
        ren.render(&g, &gs, &cam_from(&transform_c2w(&cams[3], &rot, &centre), w, h), &o);
        ren.read_rgba(&g, w, h)
    };
    let db = psnr(&before, &after);
    assert!(
        db > 40.0,
        "the same view of a re-framed scene differs by {db:.1} dB - the transform is not rigid"
    );
}

/// And it has to actually straighten the scene, or it is an expensive no-op.
#[brain_testutil::test]
fn the_scene_comes_out_with_its_orbit_axis_vertical() {
    let cams = orbit(9);
    let (rot, centre) = frame_from_cameras(&cams, -1.0);
    let eyes: Vec<[f64; 3]> = cams
        .iter()
        .map(|m| {
            let t = transform_c2w(m, &rot, &centre);
            [t[3], t[7], t[11]]
        })
        .collect();
    // every camera should now sit at nearly the same height
    let ys: Vec<f64> = eyes.iter().map(|e| e[1]).collect();
    let spread = ys.iter().cloned().fold(f64::MIN, f64::max) - ys.iter().cloned().fold(f64::MAX, f64::min);
    let radius = eyes.iter().map(|e| (e[0] * e[0] + e[2] * e[2]).sqrt()).sum::<f64>() / eyes.len() as f64;
    assert!(
        spread < 0.1 * radius,
        "after re-framing the cameras still vary {spread:.3} in height against a {radius:.3} orbit radius"
    );
    // and the subject should sit at the middle. Note that a partial arc's
    // centroid is nowhere near its centre, so what says the origin is right is
    // that every camera ends up the same distance out from it.
    let rs: Vec<f64> = eyes.iter().map(|e| e[0].hypot(e[2])).collect();
    let off = rs.iter().cloned().fold(f64::MIN, f64::max) - rs.iter().cloned().fold(f64::MAX, f64::min);
    assert!(off < 0.1 * radius, "the origin is not the subject: camera distances vary by {off:.3}");
}

/// The whole re-framing in one call, which is how every caller wants it.
///
/// The two halves have to move TOGETHER or the result is worse than not
/// straightening at all: a scene rotated into a new frame and handed back with
/// the cameras it had before is a scene nobody can render. Composing them by
/// hand at each call site is how that gets forgotten, so the composition is
/// the library's job and this is the gate on it.
#[brain_testutil::test]
fn upright_moves_the_cameras_with_the_scene() {
    let g = Gpu::new_cpu(splat::PIPELINES);
    let ks = Kernels::at(0);
    let (w, h) = (96u32, 96u32);
    let s = scene(400);
    let mats = orbit(9);
    let cams: Vec<Camera> = mats.iter().map(|m| cam_from(m, w, h)).collect();

    let (moved, moved_cams) = upright(&s, &cams);
    assert_eq!(moved_cams.len(), cams.len(), "a camera went missing");

    // Same picture through the returned pair as through the originals.
    let o = RenderOpts::default();
    let mut ren = Renderer::new(&g, ks, s.len(), w, h, s.len() * 16);
    let before = {
        let gs = GpuSplats::upload(&g, &s);
        ren.render(&g, &gs, &cams[3], &o);
        ren.read_rgba(&g, w, h)
    };
    let after = {
        let gs = GpuSplats::upload(&g, &moved);
        ren.render(&g, &gs, &moved_cams[3], &o);
        ren.read_rgba(&g, w, h)
    };
    let db = psnr(&before, &after);
    assert!(db > 40.0, "upright() changed the picture by {db:.1} dB");

    // And it straightened it: the orbit is level in the frame it hands back.
    let ys: Vec<f64> = moved_cams.iter().map(|c| c.c2w[7] as f64).collect();
    let radius = moved_cams
        .iter()
        .map(|c| (c.c2w[3] as f64).hypot(c.c2w[11] as f64))
        .sum::<f64>()
        / moved_cams.len() as f64;
    let spread = ys.iter().cloned().fold(f64::MIN, f64::max) - ys.iter().cloned().fold(f64::MAX, f64::min);
    assert!(spread < 0.1 * radius, "upright() left {spread:.3} of height spread on a {radius:.3} orbit");
}

/// A ground plane of surface-aligned discs, tilted by `deg` about +X.
///
/// Discs, not balls: the whole signal this reads is a gaussian's SHORTEST
/// axis, which only means "surface normal" when the gaussian is flat.
fn tilted_ground(n: usize, deg: f64) -> Splats {
    let (s_, c_) = (deg.to_radians().sin(), deg.to_radians().cos());
    let mut r = Lcg(0x91d);
    let mut out = Splats::default();
    for _ in 0..n {
        let (x, z) = ((r.next() - 0.5) as f64 * 4.0, (r.next() - 0.5) as f64 * 4.0);
        // plane through the origin with normal (0, -c, s) after tilting about X
        let y = z * s_ / c_.max(1e-6) * c_;
        out.means.extend_from_slice(&[x as f32, (y * 0.0 + z * s_) as f32, (z * c_) as f32]);
        // the disc's local z on that normal: normal is (0, -cos, sin)
        // quaternion taking +z onto it
        let n3 = [0.0f64, -c_, s_];
        let (ax, ay) = (-n3[1], n3[0]);
        let sn = (ax * ax + ay * ay).sqrt();
        let ang = n3[2].clamp(-1.0, 1.0).acos();
        let (sh, ch) = ((ang * 0.5).sin(), (ang * 0.5).cos());
        let q = if sn < 1e-9 { [1.0, 0.0, 0.0, 0.0] } else { [ch, ax / sn * sh, ay / sn * sh, 0.0] };
        out.quats.extend_from_slice(&[q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32]);
        out.scales.extend_from_slice(&[0.05, 0.05, 0.006]);
        out.opacities.push(0.9);
        out.colors.extend_from_slice(&[0.5, 0.5, 0.5]);
    }
    out
}

/// Levelling reads the scene, not the path the photographer walked.
///
/// `frame_from_cameras` infers up from the camera ORBIT, which is only as
/// good as the orbit: a handheld arc that rises, or covers a third of a
/// circle, leaves the scene visibly tipped however rigid the transform was.
/// The surface the capture is OF is a much better witness - a reconstruction
/// aligns its gaussians to measured normals, so the dominant surface's normal
/// IS the up the viewer expects - and reading it costs no forward pass.
#[brain_testutil::test]
fn levelling_straightens_a_scene_its_cameras_could_not() {
    for deg in [7.0f64, 18.0, 31.0] {
        let s = tilted_ground(6000, deg);
        // deliberately useless cameras: a short, rising arc
        let cams: Vec<Camera> = (0..4)
            .map(|i| {
                let a = i as f64 * 0.12;
                let m = [
                    1.0, 0.0, 0.0, 3.0 * a.sin(),
                    0.0, 1.0, 0.0, -1.0 - 0.4 * i as f64,
                    0.0, 0.0, 1.0, 3.0 * a.cos(),
                    0.0, 0.0, 0.0, 1.0,
                ];
                cam_from(&m, 64, 64)
            })
            .collect();

        let (levelled, _) = level(&s, &cams);
        assert_eq!(levelled.len(), s.len());
        // the dominant plane's normal must now be world up (-Y)
        let n = splat::orient::dominant_normal(&levelled, [0.0, -1.0, 0.0]).expect("a plane");
        let off = (n[1].abs()).clamp(0.0, 1.0).acos().to_degrees();
        assert!(off < 1.5, "a {deg} degree tilt was left {off:.2} degrees off level");
        assert_eq!(levelled.scales, s.scales, "levelling must not reshape a gaussian");
    }
}

/// A closed surface whose normals point everywhere, so nothing is dominant.
fn ball_of_discs(n: usize) -> Splats {
    let mut r = Lcg(0x2b1);
    let mut out = Splats::default();
    for _ in 0..n {
        let th = (1.0 - 2.0 * r.next() as f64).clamp(-1.0, 1.0).acos();
        let ph = r.next() as f64 * std::f64::consts::TAU;
        let nv = [th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin()];
        out.means.extend_from_slice(&[nv[0] as f32, nv[1] as f32, nv[2] as f32]);
        let (ax, ay) = (-nv[1], nv[0]);
        let sn = (ax * ax + ay * ay).sqrt();
        let ang = nv[2].clamp(-1.0, 1.0).acos();
        let (sh, ch) = ((ang * 0.5).sin(), (ang * 0.5).cos());
        let q = if sn < 1e-9 { [1.0, 0.0, 0.0, 0.0] } else { [ch, ax / sn * sh, ay / sn * sh, 0.0] };
        out.quats.extend_from_slice(&[q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32]);
        out.scales.extend_from_slice(&[0.05, 0.05, 0.006]);
        out.opacities.push(0.9);
        out.colors.extend_from_slice(&[0.5, 0.5, 0.5]);
    }
    out
}

/// A scene with no dominant surface has to say so.
///
/// Levelling is a heuristic with a precondition - that the capture CONTAINS a
/// large flat thing - and an object photographed on its own does not meet it.
/// The orientation tensor of a closed surface is nearly isotropic, and power
/// iteration on an isotropic matrix still returns a confident-looking unit
/// vector: it converges on whichever way the noise leans. Refusing is the only
/// honest answer, and a silent wrong one is worse than a tilted scene because
/// nothing downstream can tell it happened.
#[brain_testutil::test]
fn a_scene_with_no_dominant_surface_is_refused() {
    let ball = ball_of_discs(8000);
    assert!(
        splat::orient::dominant_normal(&ball, [0.0, -1.0, 0.0]).is_none(),
        "levelling claimed to find a ground plane in a sphere"
    );
    // and `level` must then leave the scene as `upright` had it, not rotate
    // it by whatever the noise said
    let cams: Vec<Camera> = (0..6)
        .map(|i| {
            let a = i as f64 / 6.0 * std::f64::consts::TAU;
            let m = [
                1.0, 0.0, 0.0, 3.0 * a.sin(),
                0.0, 1.0, 0.0, -1.2,
                0.0, 0.0, 1.0, 3.0 * a.cos(),
                0.0, 0.0, 0.0, 1.0,
            ];
            cam_from(&m, 64, 64)
        })
        .collect();
    let (lv, _) = level(&ball, &cams);
    let (up, _) = upright(&ball, &cams);
    assert_eq!(lv.means, up.means, "a refused level must change nothing");

    // the floor it is standing on, however, is still found
    let mut floor = tilted_ground(9000, 12.0);
    let n0 = floor.len();
    for i in 0..ball.len() {
        floor.means.extend_from_slice(&ball.means[i * 3..i * 3 + 3]);
        floor.quats.extend_from_slice(&ball.quats[i * 4..i * 4 + 4]);
        floor.scales.extend_from_slice(&ball.scales[i * 3..i * 3 + 3]);
        floor.opacities.push(ball.opacities[i]);
        floor.colors.extend_from_slice(&ball.colors[i * 3..i * 3 + 3]);
    }
    assert!(floor.len() > n0);
    let n = splat::orient::dominant_normal(&floor, [0.0, -1.0, 0.0])
        .expect("a floor with an object on it is still a floor");
    let off = (n[1].abs()).clamp(0.0, 1.0).acos().to_degrees();
    assert!((off - 12.0).abs() < 2.0, "the floor's 12 degree tilt read as {off:.2}");
}

/// When the reconstruction KNOWS which way is up - gravity from how the
/// photographs were held, or +Z of a georeferenced one - that is used as
/// given, not re-inferred from the path the photographer walked: cameras
/// strung along a straight street, which no orbit fit can read, come out
/// with the known up on world up (-Y), rigidly, each camera tipped exactly
/// as far from vertical as it was.
#[brain_testutil::test]
fn a_known_up_lands_on_world_up_whatever_the_path() {
    // a rotated world whose up is `up`; the cameras walk along a line in it
    let (ax, ang) = ([0.36f64, 0.48, 0.8], 1.1f64);
    let (c, sn) = (ang.cos(), ang.sin());
    let k = ax;
    let rot = [
        c + k[0] * k[0] * (1.0 - c), k[0] * k[1] * (1.0 - c) - k[2] * sn, k[0] * k[2] * (1.0 - c) + k[1] * sn,
        k[1] * k[0] * (1.0 - c) + k[2] * sn, c + k[1] * k[1] * (1.0 - c), k[1] * k[2] * (1.0 - c) - k[0] * sn,
        k[2] * k[0] * (1.0 - c) - k[1] * sn, k[2] * k[1] * (1.0 - c) + k[0] * sn, c + k[2] * k[2] * (1.0 - c),
    ];
    let mv = |m: &[f64; 9], v: [f64; 3]| [0, 1, 2].map(|i| m[i * 3] * v[0] + m[i * 3 + 1] * v[1] + m[i * 3 + 2] * v[2]);
    let up = mv(&rot, [0.0, -1.0, 0.0]);
    let mats: Vec<[f64; 16]> = (0..6)
        .map(|i| {
            // level cameras looking along +Z, yawed a little, walking along +X
            let yaw = 0.3 * (i as f64 - 2.5);
            let (cy, sy) = (yaw.cos(), yaw.sin());
            let local = [cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy];
            let r = {
                let mut o = [0.0f64; 9];
                for a in 0..3 {
                    for b in 0..3 {
                        o[a * 3 + b] = (0..3).map(|j| rot[a * 3 + j] * local[j * 3 + b]).sum();
                    }
                }
                o
            };
            let eye = mv(&rot, [1.5 * i as f64, 0.0, 0.0]);
            [r[0], r[1], r[2], eye[0], r[3], r[4], r[5], eye[1], r[6], r[7], r[8], eye[2], 0.0, 0.0, 0.0, 1.0]
        })
        .collect();
    let cams: Vec<Camera> = mats.iter().map(|m| cam_from(m, 64, 64)).collect();
    let s = scene(50);
    let (moved, moved_cams) = upright_along(&s, &cams, up);
    assert_eq!(moved.scales, s.scales, "re-framing must not reshape a gaussian");
    for (a, b) in cams.iter().zip(&moved_cams) {
        // each camera's own down axis (c2w column 1) against world down, as a
        // cosine: an angle near zero is lost to f32 rounding under acos
        let before = a.c2w[1] as f64 * -up[0] + a.c2w[5] as f64 * -up[1] + a.c2w[9] as f64 * -up[2];
        let after = b.c2w[5] as f64;
        assert!((before - after).abs() < 1e-5, "a camera's tilt from vertical changed: cosine {before:.6} became {after:.6}");
    }
    // level cameras stay level, at one height, in the frame handed back
    let ys: Vec<f64> = moved_cams.iter().map(|c| c.c2w[7] as f64).collect();
    let spread = ys.iter().cloned().fold(f64::MIN, f64::max) - ys.iter().cloned().fold(f64::MAX, f64::min);
    assert!(spread < 1e-4, "cameras walking on level ground came out {spread:.5} apart in height");
}
