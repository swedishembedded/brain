// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for preparing annotated images for
// detector and text-recognizer training for its clients. If your team needs
// expertise in augmentation pipelines that keep labels correct then you can
// procure our services by sending an email to info@swedishembedded.com.

//! A decoded sample turned into what a model trains on: a letterboxed scene
//! with its boxes (detection) or a rectified text line with its transcription
//! (recognition), with seeded augmentation that moves annotations through the
//! same map as the pixels.

use image::RgbImage;

use super::geometry::{enclosing_box, warp_chw, Homography};
use super::manifest::{Object, Sample};
use crate::rng::Rng;

/// The most pixels an image may decode to (a 64-megapixel bound on hostile
/// or corrupt input).
pub const MAX_PIXELS: u64 = 64 << 20;
/// YOLO's letterbox fill.
pub const LETTERBOX_FILL: f32 = 114.0 / 255.0;

/// Decode `bytes`, refusing an image larger than [`MAX_PIXELS`] before its
/// pixels are allocated and one whose size disagrees with the record.
pub fn decode(bytes: &[u8], sample: &Sample) -> Result<RgbImage, String> {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().map_err(|e| format!("{}: {e}", sample.id))?;
    let (w, h) = reader.into_dimensions().map_err(|e| format!("{}: {e}", sample.id))?;
    if u64::from(w) * u64::from(h) > MAX_PIXELS {
        return Err(format!("{}: {w}x{h} exceeds {MAX_PIXELS} pixels", sample.id));
    }
    if (w, h) != (sample.width, sample.height) {
        return Err(format!("{}: image is {w}x{h}; the record says {}x{}", sample.id, sample.width, sample.height));
    }
    let img = image::load_from_memory(bytes).map_err(|e| format!("{}: {e}", sample.id))?;
    Ok(img.to_rgb8())
}

/// Colour, noise and blur perturbations, applied to a CHW `[0, 1]` buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct Photometric {
    /// Additive brightness, uniform in `[-b, b]`.
    pub brightness: f32,
    /// Contrast factor, uniform in `[1-c, 1+c]` around the mean.
    pub contrast: f32,
    /// Saturation factor, uniform in `[1-s, 1+s]` around the grey value.
    pub saturation: f32,
    /// Gaussian noise standard deviation, uniform in `[0, n]`.
    pub noise: f32,
    /// Probability of a box blur of radius 1 or 2.
    pub blur: f32,
    /// Probability of converting to grey.
    pub grayscale: f32,
    /// Probability of inverting (light text on dark plates).
    pub invert: f32,
}

impl Photometric {
    pub const NONE: Photometric = Photometric { brightness: 0.0, contrast: 0.0, saturation: 0.0, noise: 0.0, blur: 0.0, grayscale: 0.0, invert: 0.0 };
    pub const DEFAULT: Photometric = Photometric { brightness: 0.15, contrast: 0.35, saturation: 0.5, noise: 0.04, blur: 0.25, grayscale: 0.1, invert: 0.0 };
    /// For text lines: a box blur of radius 2 at line height 48 erases the
    /// stroke gaps that tell 3 from 8, so blur and noise are rarer and lighter.
    pub const LINE: Photometric = Photometric { brightness: 0.1, contrast: 0.25, saturation: 0.3, noise: 0.02, blur: 0.08, grayscale: 0.1, invert: 0.0 };

    pub fn apply(&self, chw: &mut [f32], w: u32, h: u32, rng: &mut Rng) {
        let plane = (w * h) as usize;
        let uni = |rng: &mut Rng, a: f32| (rng.next_f32() * 2.0 - 1.0) * a;
        let gain = 1.0 + uni(rng, self.contrast);
        let bias = uni(rng, self.brightness);
        let sat = 1.0 + uni(rng, self.saturation);
        let grey = rng.next_f32() < self.grayscale;
        let invert = rng.next_f32() < self.invert;
        let mean = chw.iter().sum::<f32>() / chw.len().max(1) as f32;
        let s = if grey { 0.0 } else { sat };
        let (reds, rest) = chw.split_at_mut(plane);
        let (greens, blues) = rest.split_at_mut(plane);
        for ((r, g), b) in reds.iter_mut().zip(greens.iter_mut()).zip(blues.iter_mut()) {
            let y = 0.299 * *r + 0.587 * *g + 0.114 * *b;
            for v in [&mut *r, &mut *g, &mut *b] {
                let mut out = y + (*v - y) * s;
                out = (out - mean) * gain + mean + bias;
                *v = if invert { 1.0 - out } else { out };
            }
        }
        if rng.next_f32() < self.blur {
            let radius = 1 + (rng.next_u64() % 2) as i64;
            box_blur(chw, w, h, radius);
        }
        let sigma = rng.next_f32() * self.noise;
        add_noise_and_clamp(chw, sigma, rng);
    }
}

/// `chw + sigma * z` clamped to `[0, 1]`, in one pass, with `z` zero-mean and
/// unit-variance: the sum of the eight bytes of one generator draw (an
/// Irwin-Hall variable of eight uniforms, bounded at 4.9 sigma and within a
/// few percent of a normal's density), centred and scaled. The augmentation
/// touches every element of a 640 x 640 canvas, and a Box-Muller per element
/// (a logarithm, a square root and a cosine) used to be most of an item's
/// preparation; this is one draw and a few integer adds.
fn add_noise_and_clamp(chw: &mut [f32], sigma: f32, rng: &mut Rng) {
    /// The sum of eight uniform bytes has mean 8 * 127.5 and variance 8 * (256^2 - 1) / 12.
    const MEAN: f32 = 1020.0;
    const INV_STD: f32 = 1.0 / 209.02;
    const LANES16: u64 = 0x00FF_00FF_00FF_00FF;
    const LANES32: u64 = 0x0000_FFFF_0000_FFFF;
    if sigma <= 0.0 {
        for v in chw.iter_mut() {
            *v = v.clamp(0.0, 1.0);
        }
        return;
    }
    let scale = sigma * INV_STD;
    for v in chw.iter_mut() {
        let bits = rng.next_u64();
        let pairs = (bits & LANES16) + ((bits >> 8) & LANES16);
        let quads = (pairs & LANES32) + ((pairs >> 16) & LANES32);
        let sum = (quads & 0xFFFF_FFFF) + (quads >> 32);
        *v = (*v + (sum as f32 - MEAN) * scale).clamp(0.0, 1.0);
    }
}

/// A separable box blur of radius `r` on every plane, replicating the border
/// (a tap outside the plane reads its edge pixel). Both passes are
/// contiguous: the horizontal one slides a running sum along a padded row, the
/// vertical one adds whole rows.
fn box_blur(chw: &mut [f32], w: u32, h: u32, r: i64) {
    let (w, h, r) = (w as usize, h as usize, r as usize);
    let plane = w * h;
    let norm = 1.0 / (2 * r + 1) as f32;
    let mut padded = vec![0.0f32; w + 2 * r];
    let mut tmp = vec![0.0f32; plane];
    for p in chw.chunks_mut(plane) {
        for (row, out) in p.chunks(w).zip(tmp.chunks_mut(w)) {
            padded[..r].fill(row[0]);
            padded[r..r + w].copy_from_slice(row);
            padded[r + w..].fill(row[w - 1]);
            let mut acc: f32 = padded[..2 * r + 1].iter().sum();
            out[0] = acc * norm;
            for x in 1..w {
                acc += padded[x + 2 * r] - padded[x - 1];
                out[x] = acc * norm;
            }
        }
        for y in 0..h {
            let out = &mut p[y * w..(y + 1) * w];
            out.fill(0.0);
            for d in 0..=2 * r {
                let yy = (y + d).saturating_sub(r).min(h - 1);
                for (o, &v) in out.iter_mut().zip(&tmp[yy * w..(yy + 1) * w]) {
                    *o += v;
                }
            }
            for o in out.iter_mut() {
                *o *= norm;
            }
        }
    }
}

/// Geometric augmentation of a detection scene, around the letterbox fit.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneAugment {
    /// Scale relative to the letterbox fit, uniform in `[lo, hi]`.
    pub scale: (f32, f32),
    /// Translation, uniform in `[-t, t]` of the canvas side.
    pub translate: f32,
    /// Rotation, uniform in `[-r, r]` degrees.
    pub rotate_deg: f32,
    /// Corner displacement for a perspective tilt, uniform in `[-p, p]` of the canvas side.
    pub perspective: f32,
    pub photometric: Photometric,
}

impl SceneAugment {
    pub const DEFAULT: SceneAugment = SceneAugment { scale: (0.6, 1.4), translate: 0.15, rotate_deg: 8.0, perspective: 0.03, photometric: Photometric::DEFAULT };
}

/// A detection training item.
#[derive(Clone, Debug)]
pub struct Scene {
    /// `3 x size x size`, `[0, 1]`.
    pub chw: Vec<f32>,
    /// `[class, cx, cy, w, h]`, normalised to the canvas.
    pub boxes: Vec<[f32; 5]>,
    /// The map from canvas coordinates back to the source image's.
    pub canvas_to_src: Homography,
}

/// The fraction of an object's projected box that must stay on the canvas for
/// it to remain a target; a sliver at the border is dropped, not trained on.
const MIN_VISIBLE: f64 = 0.6;
/// The smallest side, in canvas pixels, a target may have.
const MIN_SIDE: f64 = 2.0;

/// `img` letterboxed onto a `size x size` canvas, augmented when `aug` is
/// given, with every object's corners carried through the same map.
pub fn scene(img: &RgbImage, objects: &[Object], size: u32, aug: Option<(&SceneAugment, &mut Rng)>) -> Result<Scene, String> {
    let (w, h, s) = (img.width() as f64, img.height() as f64, size as f64);
    let fit = s / w.max(h);
    let mut src_to_canvas = Homography::scale_translate(fit, fit, (s - w * fit) / 2.0, (s - h * fit) / 2.0);
    let mut photometric = None;
    if let Some((a, rng)) = aug {
        let k = a.scale.0 as f64 + rng.next_f64() * (a.scale.1 - a.scale.0) as f64;
        let th = (rng.next_f64() * 2.0 - 1.0) * a.rotate_deg as f64 * std::f64::consts::PI / 180.0;
        let (tx, ty) = ((rng.next_f64() * 2.0 - 1.0) * a.translate as f64 * s, (rng.next_f64() * 2.0 - 1.0) * a.translate as f64 * s);
        let (c, sn) = (th.cos() * k, th.sin() * k);
        // Rotate and scale about the canvas centre, then translate.
        let m = Homography([c, -sn, s / 2.0 - c * s / 2.0 + sn * s / 2.0 + tx, sn, c, s / 2.0 - sn * s / 2.0 - c * s / 2.0 + ty, 0.0, 0.0, 1.0]);
        src_to_canvas = m.after(&src_to_canvas);
        if a.perspective > 0.0 {
            let base = [[0.0, 0.0], [s, 0.0], [s, s], [0.0, s]];
            let mut moved = base;
            for p in &mut moved {
                p[0] += (rng.next_f64() * 2.0 - 1.0) * a.perspective as f64 * s;
                p[1] += (rng.next_f64() * 2.0 - 1.0) * a.perspective as f64 * s;
            }
            let tilt = Homography::from_points(&base, &moved).ok_or("degenerate perspective jitter")?;
            src_to_canvas = tilt.after(&src_to_canvas);
        }
        photometric = Some((&a.photometric, rng));
    }
    let canvas_to_src = src_to_canvas.inverse().ok_or("singular scene transform")?;
    let mut chw = warp_chw(img, &canvas_to_src, size, size, [LETTERBOX_FILL; 3]);
    if let Some((p, rng)) = photometric {
        p.apply(&mut chw, size, size, rng);
    }
    let mut boxes = Vec::new();
    for o in objects {
        let corners: Vec<(f64, f64)> = o.corners().iter().map(|&[x, y]| src_to_canvas.apply(x as f64, y as f64)).collect();
        let [x, y, bw, bh] = enclosing_box(&corners);
        let (x0, y0, x1, y1) = (x.max(0.0), y.max(0.0), (x + bw).min(s), (y + bh).min(s));
        let (cw, ch) = (x1 - x0, y1 - y0);
        if cw < MIN_SIDE || ch < MIN_SIDE || cw * ch < MIN_VISIBLE * bw * bh {
            continue;
        }
        boxes.push([o.class as f32, ((x0 + x1) / 2.0 / s) as f32, ((y0 + y1) / 2.0 / s) as f32, (cw / s) as f32, (ch / s) as f32]);
    }
    Ok(Scene { chw, boxes, canvas_to_src })
}

/// A line framed the way a detector reports it: the axis-aligned box around
/// its corners, each side off by the detector's own localisation error. A
/// recognizer that reads detections is handed such boxes and never the
/// annotated corners, so it has to have trained on them.
#[derive(Clone, Debug, PartialEq)]
pub struct BoxFraming {
    /// The share of lines framed this way; the rest keep their annotated corners.
    pub share: f32,
    /// Each side of the box moves outward by its own draw, uniform in
    /// `[lo, hi]` box heights (negative moves it inward).
    pub slack: (f32, f32),
}

impl BoxFraming {
    pub const NEVER: BoxFraming = BoxFraming { share: 0.0, slack: (0.0, 0.0) };

    /// The corners of the box around `corners`, each side moved by its slack.
    fn frame(&self, corners: &[[f64; 2]; 4], rng: &mut Rng) -> [[f64; 2]; 4] {
        let [x, y, w, h] = enclosing_box(&corners.map(|p| (p[0], p[1])));
        let mut side = || (self.slack.0 as f64 + rng.next_f64() * (self.slack.1 - self.slack.0) as f64) * h;
        let (left, top, right, bottom) = (x - side(), y - side(), x + w + side(), y + h + side());
        [[left, top], [right, top], [right, bottom], [left, bottom]]
    }
}

/// Geometric augmentation of a text-line crop.
#[derive(Clone, Debug, PartialEq)]
pub struct LineAugment {
    /// Each corner moves by a Gaussian of this many line heights.
    pub corner_jitter: f32,
    /// Extra margin, uniform in `[lo, hi]` line heights, around the corners.
    pub margin: (f32, f32),
    /// The lines framed as a detector would report them.
    pub detected: BoxFraming,
    pub photometric: Photometric,
}

impl LineAugment {
    /// Measured: the scene-strength photometric set with corner jitter 0.04
    /// and margins down to 0 cut a CRNN's real-crop exact match from 0.87 (no
    /// augmentation, 2000 steps) to 0.47 (6000 steps), its errors on the first
    /// and last characters. Lines take milder perturbations, and never a
    /// margin that lets jitter cut an edge character.
    ///
    /// Measured: a recognizer trained on annotated corners alone read 145 of
    /// 195 rendered plates from their corners and 34 from the boxes around
    /// them, and 72 of 114 photographed ones from their annotated boxes but
    /// 11 once those grew a fifth of a line height above and below. A
    /// YOLOv8n's boxes sat up to a quarter of a line height outside the
    /// annotated ones on each side (10th to 90th percentile -0.01 to 0.25 on
    /// photographs). Half the lines are therefore framed as detected, with
    /// that slack: at the same data, seed and 1500 steps an lcnet then read
    /// 106 of the 195 from their boxes instead of 3, and 78% instead of 14%
    /// of held-out photographed lines, whose framing rendered lines never
    /// match exactly.
    pub const DEFAULT: LineAugment =
        LineAugment { corner_jitter: 0.015, margin: (0.04, 0.14), detected: BoxFraming { share: 0.5, slack: (-0.05, 0.25) }, photometric: Photometric::LINE };
}

/// The fixed margin a line is cut with when it is not augmented: the middle
/// of [`LineAugment::DEFAULT`]'s range, so evaluation sees what training saw on
/// average.
pub const LINE_MARGIN: f32 = 0.09;

/// The quadrilateral `corners` (clockwise from top-left), grown by `margin`
/// line heights on every side, rectified into a `w x h` CHW `[0, 1]` crop.
pub fn line(img: &RgbImage, corners: &[[f32; 2]; 4], w: u32, h: u32, mut aug: Option<(&LineAugment, &mut Rng)>) -> Result<Vec<f32>, String> {
    let mut c = corners.map(|p| [p[0] as f64, p[1] as f64]);
    if let Some((a, rng)) = aug.as_mut() {
        if rng.next_f32() < a.detected.share {
            c = a.detected.frame(&c, rng);
        }
    }
    let height = ((dist(c[0], c[3]) + dist(c[1], c[2])) / 2.0).max(1.0);
    let margin = match &aug {
        Some((a, _)) => a.margin.0 as f64,
        None => LINE_MARGIN as f64,
    };
    let mut rng_margin = margin;
    let mut src = [[0.0f64; 2]; 4];
    let centre = [(c[0][0] + c[1][0] + c[2][0] + c[3][0]) / 4.0, (c[0][1] + c[1][1] + c[2][1] + c[3][1]) / 4.0];
    let mut photometric = None;
    if let Some((a, rng)) = aug {
        rng_margin = a.margin.0 as f64 + rng.next_f64() * (a.margin.1 - a.margin.0) as f64;
        for (i, p) in c.iter().enumerate() {
            src[i] = [p[0] + rng.next_gaussian() * a.corner_jitter as f64 * height, p[1] + rng.next_gaussian() * a.corner_jitter as f64 * height];
        }
        photometric = Some((&a.photometric, rng));
    } else {
        for (i, p) in c.iter().enumerate() {
            src[i] = *p;
        }
    }
    // Grow each corner away from the centre by the margin, along both axes of the quad.
    let ux = unit([c[1][0] - c[0][0] + c[2][0] - c[3][0], c[1][1] - c[0][1] + c[2][1] - c[3][1]]);
    let uy = unit([c[3][0] - c[0][0] + c[2][0] - c[1][0], c[3][1] - c[0][1] + c[2][1] - c[1][1]]);
    let m = rng_margin * height;
    for p in &mut src {
        let sx = ((p[0] - centre[0]) * ux[0] + (p[1] - centre[1]) * ux[1]).signum();
        let sy = ((p[0] - centre[0]) * uy[0] + (p[1] - centre[1]) * uy[1]).signum();
        p[0] += m * (sx * ux[0] + sy * uy[0]);
        p[1] += m * (sx * ux[1] + sy * uy[1]);
    }
    let dst = [[0.0, 0.0], [w as f64, 0.0], [w as f64, h as f64], [0.0, h as f64]];
    let map = Homography::from_points(&dst, &src).ok_or("degenerate text-line corners")?;
    let mut chw = warp_chw(img, &map, w, h, [0.5; 3]);
    if let Some((p, rng)) = photometric {
        p.apply(&mut chw, w, h, rng);
    }
    Ok(chw)
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

fn unit(v: [f64; 2]) -> [f64; 2] {
    let n = (v[0] * v[0] + v[1] * v[1]).sqrt().max(1e-9);
    [v[0] / n, v[1] / n]
}

/// The characters a recognizer emits. Class 0 is the CTC blank; character
/// `chars[i]` is class `i + 1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Charset {
    chars: Vec<char>,
}

impl Charset {
    /// A charset of the distinct characters of `alphabet`, in order.
    pub fn new(alphabet: &str) -> Result<Charset, String> {
        let mut chars: Vec<char> = Vec::new();
        for c in alphabet.chars() {
            if c.is_control() {
                return Err(format!("charset: control character {c:?}"));
            }
            if chars.contains(&c) {
                return Err(format!("charset: {c:?} appears twice"));
            }
            chars.push(c);
        }
        if chars.is_empty() {
            return Err("charset: empty".into());
        }
        Ok(Charset { chars })
    }

    /// Classes including the blank.
    pub fn classes(&self) -> u32 {
        self.chars.len() as u32 + 1
    }

    pub fn alphabet(&self) -> String {
        self.chars.iter().collect()
    }

    /// `text` as class ids; an unknown character is an error naming it.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        text.chars()
            .map(|c| self.chars.iter().position(|&k| k == c).map(|i| i as u32 + 1).ok_or_else(|| format!("{text:?}: {c:?} is not in the charset {:?}", self.alphabet())))
            .collect()
    }

    /// Class ids (no blanks) as text.
    pub fn decode(&self, ids: &[u32]) -> String {
        ids.iter().filter_map(|&i| self.chars.get((i as usize).wrapping_sub(1))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checker(w: u32, h: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| if (x / 4 + y / 4) % 2 == 0 { image::Rgb([255, 255, 255]) } else { image::Rgb([0, 0, 0]) })
    }

    fn object(bbox: [f32; 4]) -> Object {
        Object { class: 0, bbox, quad: None, text: None }
    }

    #[test]
    fn an_unaugmented_scene_is_a_letterbox_whose_boxes_round_trip() {
        let img = checker(200, 100);
        let sc = scene(&img, &[object([50.0, 20.0, 40.0, 10.0])], 100, None).unwrap();
        // Fit 0.5, the 100x50 image centred vertically: box -> (25, 35, 20, 5).
        let [_, cx, cy, w, h] = sc.boxes[0];
        assert!((cx - 0.35).abs() < 1e-6 && (cy - 0.375).abs() < 1e-6 && (w - 0.2).abs() < 1e-6 && (h - 0.05).abs() < 1e-6);
        // Rows outside the letterboxed band are the fill.
        assert_eq!(sc.chw[0], LETTERBOX_FILL);
        let (x, y) = sc.canvas_to_src.apply(25.0, 35.0);
        assert!((x - 50.0).abs() < 1e-9 && (y - 20.0).abs() < 1e-9);
    }

    #[test]
    fn an_augmented_scene_keeps_the_box_on_the_object_it_moved() {
        // A white plate on a black image: after any augmentation the target box
        // must still cover mostly white pixels.
        let mut img = RgbImage::new(300, 200);
        for y in 80..110 {
            for x in 100..190 {
                img.put_pixel(x, y, image::Rgb([255, 255, 255]));
            }
        }
        let aug = SceneAugment { photometric: Photometric::NONE, ..SceneAugment::DEFAULT };
        for seed in 0..20 {
            let mut rng = Rng::new(seed);
            let sc = scene(&img, &[object([100.0, 80.0, 90.0, 30.0])], 128, Some((&aug, &mut rng))).unwrap();
            let Some(&[_, cx, cy, w, h]) = sc.boxes.first() else { continue };
            let (x0, y0, x1, y1) = (((cx - w / 2.0) * 128.0) as usize, ((cy - h / 2.0) * 128.0) as usize, ((cx + w / 2.0) * 128.0) as usize, ((cy + h / 2.0) * 128.0) as usize);
            let mut white = 0;
            let mut total = 0;
            for y in y0..y1.min(128) {
                for x in x0..x1.min(128) {
                    total += 1;
                    white += (sc.chw[y * 128 + x] > 0.5) as usize;
                }
            }
            assert!(white as f64 > 0.6 * total as f64, "seed {seed}: {white}/{total} white");
        }
    }

    #[test]
    fn a_line_crop_rectifies_a_tilted_quad() {
        // A white parallelogram on black, rectified: the crop is white inside the margin.
        let mut img = RgbImage::new(120, 80);
        let quad = [[20.0f32, 30.0], [100.0, 20.0], [100.0, 50.0], [20.0, 60.0]];
        for y in 0..80u32 {
            for x in 0..120u32 {
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                let top = 30.0 - (fx - 20.0) * 10.0 / 80.0;
                if fx > 20.0 && fx < 100.0 && fy > top && fy < top + 30.0 {
                    img.put_pixel(x, y, image::Rgb([255, 255, 255]));
                }
            }
        }
        let crop = line(&img, &quad, 64, 16, None).unwrap();
        let plane = 64 * 16;
        let centre_band: f32 = (4..12).flat_map(|y| (8..56).map(move |x| y * 64 + x)).map(|i| crop[i]).sum::<f32>() / (8.0 * 48.0);
        assert!(centre_band > 0.95, "{centre_band}");
        assert_eq!(crop.len(), 3 * plane);
    }

    /// A recognizer behind a detector is handed the detector's box, never the
    /// annotated corners: a training line framed as detected is cut from the
    /// axis-aligned box around its corners, each side with its own slack.
    #[test]
    fn a_line_framed_as_detected_is_cut_from_the_box_around_its_corners() {
        // A white parallelogram on black whose right edge sits 20 px above its left.
        let quad = [[20.0f32, 40.0], [100.0, 20.0], [100.0, 50.0], [20.0, 70.0]];
        let img = RgbImage::from_fn(120, 90, |x, y| {
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let top = 40.0 - (fx - 20.0) * 20.0 / 80.0;
            image::Rgb(if fx > 20.0 && fx < 100.0 && fy > top && fy < top + 30.0 { [255, 255, 255] } else { [0, 0, 0] })
        });
        let still = LineAugment { corner_jitter: 0.0, margin: (0.0, 0.0), detected: BoxFraming::NEVER, photometric: Photometric::NONE };
        let (w, h) = (64u32, 16u32);
        let at = |crop: &[f32], x: u32, y: u32| crop[(y * w + x) as usize];
        let annotated = line(&img, &quad, w, h, Some((&still, &mut Rng::new(1)))).unwrap();
        assert!(annotated.iter().all(|&v| v > 0.9), "the annotated corners rectify the tilt away");
        // The box around the corners is 80 x 50: the tilt stays, so the top-left
        // and bottom-right corners of the crop are background.
        let boxed = LineAugment { detected: BoxFraming { share: 1.0, slack: (0.0, 0.0) }, ..still.clone() };
        let detected = line(&img, &quad, w, h, Some((&boxed, &mut Rng::new(1)))).unwrap();
        assert!(at(&detected, 2, 1) < 0.1 && at(&detected, w - 3, h - 2) < 0.1, "the detector's box keeps the tilt");
        assert!(at(&detected, w - 3, 1) > 0.9 && at(&detected, 2, h - 2) > 0.9);
        // Slack of one box height on every side: the 80 x 50 box becomes 180 x 150,
        // the parallelogram a band in the middle third of the crop's rows.
        let loose = LineAugment { detected: BoxFraming { share: 1.0, slack: (1.0, 1.0) }, ..still };
        let slack = line(&img, &quad, w, h, Some((&loose, &mut Rng::new(1)))).unwrap();
        assert!((0..w).all(|x| at(&slack, x, 1) < 0.6 && at(&slack, x, h - 2) < 0.6), "slack rows are not the line");
        assert!(at(&slack, w / 2, h / 2) > 0.9);
    }

    #[test]
    fn noise_is_zero_mean_with_the_requested_deviation_and_stays_in_range() {
        let mut chw = vec![0.5f32; 300_000];
        add_noise_and_clamp(&mut chw, 0.04, &mut Rng::new(3));
        let n = chw.len() as f64;
        let mean = chw.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let var = chw.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n;
        assert!((mean - 0.5).abs() < 1e-3, "mean {mean}");
        assert!((var.sqrt() - 0.04).abs() < 1e-3, "std {}", var.sqrt());
        assert!(chw.iter().all(|v| (0.0..=1.0).contains(v)));
        let mut edge = vec![0.999f32, 0.001];
        add_noise_and_clamp(&mut edge, 0.5, &mut Rng::new(1));
        assert!(edge.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn a_box_blur_replicates_the_border_and_keeps_a_flat_plane_flat() {
        let (w, h) = (7u32, 5u32);
        let mut flat = vec![0.25f32; (3 * w * h) as usize];
        box_blur(&mut flat, w, h, 2);
        assert!(flat.iter().all(|v| (v - 0.25).abs() < 1e-6));
        // One bright column on the left edge: with the border replicated, the
        // first pixel's window of radius 1 holds three copies of it.
        let mut col = vec![0.0f32; (w * h) as usize];
        for y in 0..h as usize {
            col[y * w as usize] = 3.0;
        }
        box_blur(&mut col, w, h, 1);
        assert!((col[2 * w as usize] - 3.0 * 2.0 / 3.0).abs() < 1e-5, "{}", col[2 * w as usize]);
        assert!((col[2 * w as usize + 1] - 1.0).abs() < 1e-5);
        assert!(col[2 * w as usize + 2].abs() < 1e-6);
    }

    #[test]
    fn charset_round_trips_and_names_an_unknown_character() {
        let cs = Charset::new("0123456789ABC").unwrap();
        assert_eq!(cs.classes(), 14);
        assert_eq!(cs.encode("A10").unwrap(), vec![11, 2, 1]);
        assert_eq!(cs.decode(&[11, 2, 1]), "A10");
        assert!(cs.encode("AZ").unwrap_err().contains("'Z'"));
        assert!(Charset::new("AA").is_err());
    }

    #[test]
    fn decode_refuses_a_size_the_record_does_not_declare() {
        let mut bytes = Vec::new();
        checker(8, 6).write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png).unwrap();
        let mut s = Sample { id: "a".into(), image: "a.png".into(), width: 8, height: 6, split: super::super::manifest::Split::Train, group: None, objects: vec![], meta: Default::default() };
        assert_eq!(decode(&bytes, &s).unwrap().dimensions(), (8, 6));
        s.width = 9;
        assert!(decode(&bytes, &s).unwrap_err().contains("record says 9x6"));
    }
}
