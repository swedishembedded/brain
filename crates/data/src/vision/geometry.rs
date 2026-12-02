// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for image preprocessing that keeps
// annotations exactly aligned with the pixels they describe for its clients.
// If your team needs expertise in geometric image transforms for training data
// then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Projective maps between image planes, and resampling through them.
//!
//! Every geometric transform of a training image is a [`Homography`] from
//! OUTPUT pixel centres to SOURCE pixel coordinates (the inverse map, which is
//! what resampling needs); annotations move with [`Homography::inverse`], so a
//! box and the pixels it encloses can never disagree. Coordinates follow the
//! pixel-centre convention: pixel `(i, j)` covers `[i, i+1) x [j, j+1)` and its
//! centre is `(i + 0.5, j + 0.5)`.

use image::RgbImage;

/// A 3x3 projective map, row-major, `h[8]` normalised to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Homography(pub [f64; 9]);

impl Homography {
    pub const IDENTITY: Homography = Homography([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    /// `x' = sx * x + tx`, `y' = sy * y + ty`.
    pub fn scale_translate(sx: f64, sy: f64, tx: f64, ty: f64) -> Homography {
        Homography([sx, 0.0, tx, 0.0, sy, ty, 0.0, 0.0, 1.0])
    }

    /// The map taking each `from[i]` to `to[i]`; `None` when three of the
    /// points are collinear.
    pub fn from_points(from: &[[f64; 2]; 4], to: &[[f64; 2]; 4]) -> Option<Homography> {
        // Eight equations in h0..h7 (h8 = 1):
        //   u = (h0 x + h1 y + h2) / (h6 x + h7 y + 1)
        //   v = (h3 x + h4 y + h5) / (h6 x + h7 y + 1)
        let mut a = [[0.0f64; 9]; 8];
        for i in 0..4 {
            let ([x, y], [u, v]) = (from[i], to[i]);
            a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
            a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
        }
        // Gauss-Jordan with partial pivoting on the 8x8 system.
        for col in 0..8 {
            let pivot = (col..8).max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs()))?;
            if a[pivot][col].abs() < 1e-12 {
                return None;
            }
            a.swap(col, pivot);
            let d = a[col][col];
            for v in &mut a[col][col..] {
                *v /= d;
            }
            for row in 0..8 {
                if row != col {
                    let f = a[row][col];
                    if f != 0.0 {
                        for k in col..9 {
                            a[row][k] -= f * a[col][k];
                        }
                    }
                }
            }
        }
        let h: Vec<f64> = (0..8).map(|i| a[i][8]).chain([1.0]).collect();
        Some(Homography(h.try_into().ok()?))
    }

    /// `self` after `first`: the map `p -> self(first(p))`.
    pub fn after(&self, first: &Homography) -> Homography {
        let (a, b) = (&self.0, &first.0);
        let mut m = [0.0; 9];
        for r in 0..3 {
            for c in 0..3 {
                m[r * 3 + c] = (0..3).map(|k| a[r * 3 + k] * b[k * 3 + c]).sum();
            }
        }
        Homography(m).normalised()
    }

    fn normalised(self) -> Homography {
        let s = self.0[8];
        if s.abs() < 1e-300 {
            return self;
        }
        Homography(self.0.map(|v| v / s))
    }

    /// The inverse map; `None` when the map is singular.
    pub fn inverse(&self) -> Option<Homography> {
        let m = &self.0;
        let c = [
            m[4] * m[8] - m[5] * m[7],
            m[2] * m[7] - m[1] * m[8],
            m[1] * m[5] - m[2] * m[4],
            m[5] * m[6] - m[3] * m[8],
            m[0] * m[8] - m[2] * m[6],
            m[2] * m[3] - m[0] * m[5],
            m[3] * m[7] - m[4] * m[6],
            m[1] * m[6] - m[0] * m[7],
            m[0] * m[4] - m[1] * m[3],
        ];
        let det = m[0] * c[0] + m[1] * c[3] + m[2] * c[6];
        if det.abs() < 1e-15 {
            return None;
        }
        Some(Homography(c.map(|v| v / det)).normalised())
    }

    /// The image of `(x, y)`.
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let m = &self.0;
        let w = m[6] * x + m[7] * y + m[8];
        ((m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w)
    }
}

/// Resample `src` into a `w x h` planar CHW `[0, 1]` buffer through `out_to_src`
/// (the map from output coordinates to source coordinates), bilinearly; an
/// output pixel whose centre falls outside the source takes `fill`.
pub fn warp_chw(src: &RgbImage, out_to_src: &Homography, w: u32, h: u32, fill: [f32; 3]) -> Vec<f32> {
    let (sw, sh) = (src.width() as i64, src.height() as i64);
    let plane = (w * h) as usize;
    let mut out = vec![0.0f32; 3 * plane];
    let raw = src.as_raw();
    let m = &out_to_src.0;
    // One source pixel's three bytes as floats (still in 0..=255; the blend is
    // linear, so the 1/255 is applied once per output value).
    let rgb = |x: i64, y: i64| {
        let i = ((y * sw + x) * 3) as usize;
        [f32::from(raw[i]), f32::from(raw[i + 1]), f32::from(raw[i + 2])]
    };
    let (reds, rest) = out.split_at_mut(plane);
    let (greens, blues) = rest.split_at_mut(plane);
    for j in 0..h as usize {
        let y = j as f64 + 0.5;
        // The row's terms of the homography, hoisted: only `i` varies below.
        let (rx, ry, rw) = (m[1] * y + m[2], m[4] * y + m[5], m[7] * y + m[8]);
        for i in 0..w as usize {
            let x = i as f64 + 0.5;
            let inv_w = 1.0 / (m[6] * x + rw);
            // Source pixel centres sit at k + 0.5; sample between them.
            let (fx, fy) = ((m[0] * x + rx) * inv_w - 0.5, (m[3] * x + ry) * inv_w - 0.5);
            let o = j * w as usize + i;
            if !(fx > -1.0 && fy > -1.0 && fx < sw as f64 && fy < sh as f64) {
                reds[o] = fill[0];
                greens[o] = fill[1];
                blues[o] = fill[2];
                continue;
            }
            let (x0, y0) = (fx.floor() as i64, fy.floor() as i64);
            let (ax, ay) = ((fx - x0 as f64) as f32, (fy - y0 as f64) as f32);
            let (p00, p10, p01, p11) = if x0 >= 0 && y0 >= 0 && x0 + 1 < sw && y0 + 1 < sh {
                // Interior: the two taps of a row are adjacent pixels.
                let i = ((y0 * sw + x0) * 3) as usize;
                let (top, bot) = (&raw[i..i + 6], &raw[i + 3 * sw as usize..i + 3 * sw as usize + 6]);
                let f = |s: &[u8]| [f32::from(s[0]), f32::from(s[1]), f32::from(s[2])];
                (f(&top[..3]), f(&top[3..]), f(&bot[..3]), f(&bot[3..]))
            } else {
                // The border replicates its edge pixel.
                let (xa, xb, ya, yb) = (x0.clamp(0, sw - 1), (x0 + 1).clamp(0, sw - 1), y0.clamp(0, sh - 1), (y0 + 1).clamp(0, sh - 1));
                (rgb(xa, ya), rgb(xb, ya), rgb(xa, yb), rgb(xb, yb))
            };
            let mut px = [0.0f32; 3];
            for c in 0..3 {
                let top = p00[c] * (1.0 - ax) + p10[c] * ax;
                let bot = p01[c] * (1.0 - ax) + p11[c] * ax;
                px[c] = (top * (1.0 - ay) + bot * ay) / 255.0;
            }
            reds[o] = px[0];
            greens[o] = px[1];
            blues[o] = px[2];
        }
    }
    out
}

/// The axis-aligned box `[x, y, w, h]` enclosing `corners`.
pub fn enclosing_box(corners: &[(f64, f64)]) -> [f64; 4] {
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for &(x, y) in corners {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    [x0, y0, x1 - x0, y1 - y0]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: (f64, f64), b: (f64, f64)) -> bool {
        (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9
    }

    #[test]
    fn from_points_maps_each_corner_and_inverts() {
        let from = [[0.0, 0.0], [100.0, 0.0], [100.0, 30.0], [0.0, 30.0]];
        let to = [[12.0, 7.0], [140.0, 20.0], [133.0, 61.0], [9.0, 44.0]];
        let h = Homography::from_points(&from, &to).unwrap();
        for i in 0..4 {
            assert!(close(h.apply(from[i][0], from[i][1]), (to[i][0], to[i][1])));
        }
        let inv = h.inverse().unwrap();
        let p = h.apply(37.0, 11.0);
        assert!(close(inv.apply(p.0, p.1), (37.0, 11.0)));
        assert!(close(inv.after(&h).apply(5.0, 9.0), (5.0, 9.0)));
    }

    #[test]
    fn collinear_points_have_no_homography() {
        let from = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0]];
        assert!(Homography::from_points(&from, &from).is_none());
    }

    #[test]
    fn an_identity_warp_reproduces_the_image_and_outside_takes_the_fill() {
        let mut img = RgbImage::new(4, 3);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = image::Rgb([(x * 60) as u8, (y * 100) as u8, 7]);
        }
        let out = warp_chw(&img, &Homography::IDENTITY, 4, 3, [0.5; 3]);
        assert_eq!(out[2], 120.0 / 255.0); // R at (2, 0)
        assert_eq!(out[12 + 4 + 1], 100.0 / 255.0); // G at (1, 1)
        let shifted = warp_chw(&img, &Homography::scale_translate(1.0, 1.0, 10.0, 0.0), 4, 3, [0.5; 3]);
        assert!(shifted.iter().all(|&v| v == 0.5));
    }
}
