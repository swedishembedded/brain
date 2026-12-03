// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! YOLOv8 single-image / batch inference (P6): letterbox -> eval-mode forward ->
//! DFL decode -> boxes -> per-class scores -> NMS -> un-letterbox, on whichever backend the model was built on.
//!
//! ## The `detect` API (input form)
//! [`Yolo::detect`] takes ONE image as **interleaved-RGB HWC** floats
//! (`src[h0*w0*3]`, channel-last, already normalised the way the model was
//! trained — typically `pixel/255`) plus its original `(w0, h0)`. It returns the
//! surviving detections as `Vec<[f32;6]>` = `[x1,y1,x2,y2,conf,class]` in
//! **original-image pixel coords**. HWC-RGB is chosen because that is the natural
//! decoded-image layout; the decoded image is uploaded once and
//! [`Yolo::set_image_letterboxed`] does the CHW transpose, resize and pad on the
//! device into the model's `[3,size,size]` input (bitwise equal to the host
//! [`crate::boxmath::letterbox_rgb`], which stays for host-memory callers). [`Yolo::detect_batch`] runs
//! several such images (each letterboxed independently) through one forward.
//!
//! The runtime's later `DetectModel` adapter calls exactly this `detect`.
//!
//! ## Pipeline (per image)
//! 1. [`Yolo::set_image_letterboxed`]: aspect-preserving resize + centre-pad to the
//!    square model input, on the device; record the [`crate::boxmath::Letterbox`] transform.
//! 2. forward in **eval-mode BN** (we flip [`Yolo::set_eval(true)`] so BN uses
//!    running stats, not the current batch's stats).
//! 3. `dfl_decode` over the raw box logits -> per-side `ltrb` distances, then
//!    [`crate::boxmath::dist_to_xyxy`] (anchor point + stride) -> boxes in INPUT coords.
//! 4. `sigmoid` the cls logits -> per-class scores; per anchor take the argmax
//!    class + its score; drop anchors whose best score `< conf_thresh`.
//! 5. class-aware NMS ([`crate::nms::nms`]).
//! 6. [`crate::boxmath::Letterbox::invert_box`] -> original-image coords.

use imaging::device::Pixels;
use crate::boxmath::{dist_to_xyxy, Letterbox};
use crate::net::DFL_DECODE;
use crate::nms::{nms, Detection};
use crate::Yolo;

/// `sigmoid`, numerically stable.
#[inline]
fn sigmoid(z: f32) -> f32 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// Run `dfl_decode` over flat box logits `[na, 4*reg_max]` -> per-side distances
/// flat `[na, 4]` (feature units). `na = N*A`. Mirrors the loss-module decode
/// layout: each (image,anchor) row is `4*reg_max` contiguous values =
/// side-major then bin, i.e. `[4][reg_max]`, exactly the kernel's `[A,4,reg_max]`.
pub fn dfl_decode_dist(gpu: &gpu_core::Gpu, box_logits: &[f32], na: usize, reg_max: usize) -> Vec<f32> {
    let lb = gpu.storage_init("dfl_logits_infer", box_logits);
    dfl_decode_dist_on(gpu, &lb, na, reg_max)
}

/// [`dfl_decode_dist`] over box logits that are already on the device - no
/// upload.
pub fn dfl_decode_dist_on(gpu: &gpu_core::Gpu, box_logits: &gpu_core::DeviceBuffer, na: usize, reg_max: usize) -> Vec<f32> {
    let db = gpu.storage((na * 4) as u64);
    let s = gpu.step(DFL_DECODE, &[box_logits, &db], &[na as u32, reg_max as u32], (na * 4) as u32);
    gpu.submit(&[], &[s]);
    gpu.read(&db, na * 4)
}

/// Pure-Rust (GPU-free) DFL decode, byte-for-byte equivalent to the `dfl_decode`
/// WGSL kernel / [`dfl_decode_dist`]: per side, a numerically-stable softmax over
/// `reg_max` logits then the expectation `E = Σ_i i·p_i`. Layout `[na, 4*reg_max]`
/// (side-major then bin) -> `[na, 4]`. The NPU path uses this so it never needs a
/// `Gpu`; a yolo test asserts parity with the kernel.
pub fn dfl_decode_cpu(box_logits: &[f32], na: usize, reg_max: usize) -> Vec<f32> {
    let mut dist = vec![0.0f32; na * 4];
    for (idx, out) in dist.iter_mut().enumerate() {
        let base = idx * reg_max;
        let mut mx = f32::NEG_INFINITY;
        for i in 0..reg_max {
            mx = mx.max(box_logits[base + i]);
        }
        let mut sum = 0.0f32;
        for i in 0..reg_max {
            sum += (box_logits[base + i] - mx).exp();
        }
        let mut e = 0.0f32;
        for i in 0..reg_max {
            e += i as f32 * (box_logits[base + i] - mx).exp() / sum;
        }
        *out = e;
    }
    dist
}

/// Decode + per-class score + class-aware NMS + un-letterbox over already-
/// flattened logits and DFL distances. The pure-Rust tail of detection inference,
/// shared by [`Yolo::detect_batch`] (engine) and the NPU runtime — both feed it
/// `cls [N,A,nc]`, `dist [N*A,4]`, the anchor geometry and per-image letterboxes,
/// guaranteeing identical post-processing. Returns one `Vec<Detection>` per image
/// in original-image pixel coords.
#[allow(clippy::too_many_arguments)]
pub fn decode_detections(
    cls: &[f32],
    dist: &[f32],
    anchors: &[crate::assign::Anchor],
    n: usize,
    a: usize,
    nc: usize,
    lbs: &[Letterbox],
    sizes: &[(u32, u32)],
    conf_thresh: f32,
    iou_thresh: f32,
    max_det: usize,
) -> Vec<Vec<Detection>> {
    let mut out: Vec<Vec<Detection>> = Vec::with_capacity(n);
    for img in 0..n {
        let mut dets: Vec<Detection> = Vec::new();
        for (i, &an) in anchors.iter().enumerate().take(a) {
            // Best class for this anchor (sigmoid is monotonic, so argmax over
            // logits == argmax over scores; sigmoid only the winner).
            let cbase = (img * a + i) * nc;
            let mut best_c = 0usize;
            let mut best_l = cls[cbase];
            for c in 1..nc {
                let l = cls[cbase + c];
                if l > best_l {
                    best_l = l;
                    best_c = c;
                }
            }
            let best_s = sigmoid(best_l);
            // A NaN score compares false with everything, so test it
            // explicitly, as the YOLOv5 decode does.
            if best_s.is_nan() || best_s < conf_thresh {
                continue;
            }
            let dbase = (img * a + i) * 4;
            let d = [dist[dbase], dist[dbase + 1], dist[dbase + 2], dist[dbase + 3]];
            let bx = dist_to_xyxy(d, an.ax, an.ay, an.stride); // input coords
            dets.push([bx[0], bx[1], bx[2], bx[3], best_s, best_c as f32]);
        }
        let kept = nms(&dets, iou_thresh, max_det);
        let (w0, h0) = sizes[img];
        let lb = lbs[img];
        let mapped: Vec<Detection> = kept
            .into_iter()
            .map(|d| {
                let b = lb.invert_box([d[0], d[1], d[2], d[3]], w0, h0);
                [b[0], b[1], b[2], b[3], d[4], d[5]]
            })
            .collect();
        out.push(mapped);
    }
    out
}

impl Yolo {
    /// Detect objects in ONE interleaved-RGB HWC image (`src[h0*w0*3]`) of size
    /// `w0 x h0`. Returns `[x1,y1,x2,y2,conf,class]` in original-image coords.
    /// See the module docs for the input/output contract.
    pub fn detect(
        &self,
        src: &[f32],
        w0: u32,
        h0: u32,
        conf_thresh: f32,
        iou_thresh: f32,
    ) -> Vec<Detection> {
        self.detect_pixels(Pixels::F32(src), w0, h0, conf_thresh, iou_thresh)
    }

    /// Batch inference: each `(src, w0, h0)` is letterboxed independently, run
    /// through one forward, decoded and NMS'd. Returns one `Vec<Detection>` per
    /// input image (original-image coords). The batch size MUST equal the model's
    /// configured batch `b`.
    /// [`Self::detect`] of either pixel form: a decoded photograph's 8-bit RGB (`rgb[h0*w0*3]`) is uploaded as its
    /// bytes, a quarter of the f32 copy and no host conversion, with the same detections.
    pub fn detect_pixels(&self, src: Pixels<'_>, w0: u32, h0: u32, conf_thresh: f32, iou_thresh: f32) -> Vec<Detection> {
        self.detect_pixels_batch(&[(src, w0, h0)], conf_thresh, iou_thresh).pop().unwrap_or_default()
    }

    pub fn detect_batch(
        &self,
        images: &[(&[f32], u32, u32)],
        conf_thresh: f32,
        iou_thresh: f32,
    ) -> Vec<Vec<Detection>> {
        let pixels: Vec<(Pixels<'_>, u32, u32)> = images.iter().map(|&(src, w0, h0)| (Pixels::F32(src), w0, h0)).collect();
        self.detect_pixels_batch(&pixels, conf_thresh, iou_thresh)
    }

    /// [`Self::detect_batch`] of either pixel form (see [`Self::detect_pixels`]).
    pub fn detect_pixels_batch(
        &self,
        images: &[(Pixels<'_>, u32, u32)],
        conf_thresh: f32,
        iou_thresh: f32,
    ) -> Vec<Vec<Detection>> {
        let n = images.len();
        assert_eq!(n, self.batch() as usize, "detect_batch expects exactly model batch images");
        let prof = gpu_core::profile::enabled();
        let t_start = std::time::Instant::now();

        // 1. letterbox each image on the device straight into its slot of the model's
        // [N,3,H,W] input: the decoded image is uploaded once, never resized on the host.
        let lbs: Vec<Letterbox> =
            images.iter().enumerate().map(|(i, &(src, w0, h0))| self.set_pixels_letterboxed(i as u32, src, w0, h0)).collect();

        let t_pre = std::time::Instant::now();

        // 2. eval-mode BN forward.
        let was_eval = self.is_eval();
        self.set_eval(true);
        self.forward_net_pub();
        if !was_eval {
            self.set_eval(false);
        }
        // With lazy GPU submission `forward_net_pub` only RECORDS the dispatches;
        // the GPU executes them at the first readback (in postprocess). Under
        // profiling, force completion here so the `forward` stage reflects real
        // GPU compute time and `postprocess` reflects host work, not the forward.
        if prof {
            self.gpu.poll_wait();
        }
        let t_fwd = std::time::Instant::now();

        // 3-6. decode + score + NMS + un-letterbox, via the shared tail.
        // The box logits are decoded where they were flattened: only the class logits and the four decoded
        // distances per anchor cross to the host, not the 4*reg_max logits per anchor.
        let (cls, dist) = self.class_logits_and_distances();
        let a = self.num_anchors() as usize;
        let nc = self.cfg.nc as usize;
        let anchors = self.anchor_geometry();

        let sizes: Vec<(u32, u32)> = images.iter().map(|&(_, w0, h0)| (w0, h0)).collect();
        let out = decode_detections(
            &cls, &dist, &anchors, n, a, nc, &lbs, &sizes, conf_thresh, iou_thresh, self.max_det(),
        );
        if prof {
            let t_end = std::time::Instant::now();
            eprintln!(
                "[detect] preprocess {:.1} ms | forward {:.1} ms | postprocess {:.1} ms | total {:.1} ms",
                (t_pre - t_start).as_secs_f64() * 1e3,
                (t_fwd - t_pre).as_secs_f64() * 1e3,
                (t_end - t_fwd).as_secs_f64() * 1e3,
                (t_end - t_start).as_secs_f64() * 1e3,
            );
        }
        out
    }

    /// Max detections kept per image after NMS (Ultralytics default 300).
    fn max_det(&self) -> usize {
        300
    }
}
