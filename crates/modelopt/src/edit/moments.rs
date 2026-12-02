// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! The second moment `E[k k^T]` of a linear's inputs over the text an edit
//! must leave alone, accumulated batch by batch: no batch's rows are kept, and
//! a finished moment is saved beside its identity (the model, the site, the
//! text and how many rows it saw) so a later edit of the same base reuses it.

use std::collections::BTreeMap;
use std::path::Path;

/// A running `sum k k^T` over `rows` inputs of one linear, the lower triangle
/// filled (the upper is mirrored when read).
#[derive(Clone, Debug, PartialEq)]
pub struct Moment {
    pub width: usize,
    pub rows: u64,
    sum: Vec<f64>,
}

impl Moment {
    pub fn new(width: usize) -> Moment {
        Moment { width, rows: 0, sum: vec![0.0; width * width] }
    }

    /// Add `inputs` (`[rows, width]`, row-major).
    ///
    /// The batch's Gram `X^T X` is one blocked GEMM in f32 (the CPU backend's
    /// `matmul_abt` on the transposed batch, measured 3.6x faster on a
    /// 1024 x 9728 batch than a tiled f64 triangle, which streamed the batch
    /// once per tile), and its lower triangle is added into the running f64
    /// sum: a batch's f32 sum over its rows is exact to about `1e-6` relative,
    /// and the sum across batches does not round further.
    pub fn add(&mut self, inputs: &[f32]) {
        let w = self.width;
        assert_eq!(inputs.len() % w.max(1), 0, "the inputs are not whole rows of {w}");
        let rows = inputs.len() / w;
        if rows == 0 {
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut xt = vec![0.0f32; w * rows];
            backend_cpu::par::items_mut(&mut xt, rows, rows, |i, col| {
                for (r, v) in col.iter_mut().enumerate() {
                    *v = inputs[r * w + i];
                }
            });
            let mut gram = vec![0.0f32; w * w];
            backend_cpu::fast_ops::matmul_abt(&xt, &xt, &mut gram, w, rows, w);
            backend_cpu::par::items_mut(&mut self.sum, w, w, |i, row| {
                for (acc, &g) in row[..=i].iter_mut().zip(&gram[i * w..i * w + i + 1]) {
                    *acc += f64::from(g);
                }
            });
        }
        #[cfg(target_arch = "wasm32")]
        for r in 0..rows {
            let x = &inputs[r * w..(r + 1) * w];
            for i in 0..w {
                for j in 0..=i {
                    self.sum[i * w + j] += f64::from(x[i]) * f64::from(x[j]);
                }
            }
        }
        self.rows += rows as u64;
    }

    /// The mean `E[k k^T]`, both triangles filled.
    pub fn mean(&self) -> Result<Vec<f64>, String> {
        if self.rows == 0 {
            return Err("a second moment of no inputs".into());
        }
        Ok(self.scaled(1.0 / self.rows as f64))
    }

    /// The sum `K^T K` over every row added, both triangles filled.
    pub fn total(&self) -> Vec<f64> {
        self.scaled(1.0)
    }

    fn scaled(&self, by: f64) -> Vec<f64> {
        let w = self.width;
        let mut out = vec![0.0; w * w];
        for i in 0..w {
            for j in 0..=i {
                let v = self.sum[i * w + j] * by;
                out[i * w + j] = v;
                out[j * w + i] = v;
            }
        }
        out
    }
}

/// What a set of moments was measured on, which must match for a saved set to
/// be reused.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MomentSource {
    /// The digest of the weights the inputs were computed with.
    pub weights: String,
    /// The digest of the token rows they were computed on.
    pub text: String,
}

/// The moments of several sites, and their source.
#[derive(Clone, Debug, PartialEq)]
pub struct Moments {
    pub source: MomentSource,
    pub sites: BTreeMap<String, Moment>,
}

const CONFIG_SOURCE: &str = "source";
const CONFIG_ROWS: &str = "rows";

impl Moments {
    /// Save as one safetensors file: each site's mean as an f64-exact pair of
    /// f32 tensors would lose precision, so the sums are stored as f32 halves
    /// (`hi`, the f32 rounding, and `lo`, the remainder), exact to about 48 bits.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut tensors = Vec::new();
        let mut rows = serde_json::Map::new();
        for (site, m) in &self.sites {
            let hi: Vec<f32> = m.sum.iter().map(|&v| v as f32).collect();
            let lo: Vec<f32> = m.sum.iter().zip(&hi).map(|(&v, &h)| (v - f64::from(h)) as f32).collect();
            let shape = vec![m.width as u64, m.width as u64];
            tensors.push((format!("{site}.sum_hi"), shape.clone(), hi));
            tensors.push((format!("{site}.sum_lo"), shape, lo));
            rows.insert(site.clone(), serde_json::json!(m.rows));
        }
        let config = serde_json::json!({ CONFIG_SOURCE: self.source, CONFIG_ROWS: rows });
        let path = path.to_str().ok_or("the moments path is not UTF-8")?;
        checkpoint::st::save_safetensors(path, &tensors, &config, None).map_err(|e| format!("saving the second moments to {path}: {e}"))
    }

    /// Read what [`Self::save`] wrote.
    pub fn load(path: &Path) -> Result<Moments, String> {
        let p = path.to_str().ok_or("the moments path is not UTF-8")?;
        let mut st = checkpoint::st::load_safetensors(p).map_err(|e| format!("reading the second moments {p}: {e}"))?;
        let config = st.config();
        let source: MomentSource = serde_json::from_value(config[CONFIG_SOURCE].clone()).map_err(|e| format!("{p}: its source record: {e}"))?;
        let rows = config[CONFIG_ROWS].as_object().ok_or_else(|| format!("{p}: no row counts"))?;
        let mut sites = BTreeMap::new();
        for (site, n) in rows {
            let hi = st.tensors.remove(&format!("{site}.sum_hi")).ok_or_else(|| format!("{p}: {site} has no sum"))?;
            let lo = st.tensors.remove(&format!("{site}.sum_lo")).ok_or_else(|| format!("{p}: {site} has no sum remainder"))?;
            let width = (hi.len() as f64).sqrt() as usize;
            if width * width != hi.len() || lo.len() != hi.len() {
                return Err(format!("{p}: {site}'s sum is not square"));
            }
            let sum = hi.iter().zip(&lo).map(|(&h, &l)| f64::from(h) + f64::from(l)).collect();
            sites.insert(site.clone(), Moment { width, rows: n.as_u64().ok_or_else(|| format!("{p}: {site}'s row count"))?, sum });
        }
        Ok(Moments { source, sites })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_add_up_to_one_pass_and_survive_a_round_trip() {
        // Wider than a GEMM block and not a multiple of one.
        let w = 150;
        let x = model::hostmath::randn(9 * w, 1);
        // The GEMM-built sum against a direct one.
        let mut built = Moment::new(w);
        built.add(&x);
        let direct = built.mean().unwrap();
        for i in 0..w {
            for j in 0..w {
                let want: f64 = (0..9).map(|r| f64::from(x[r * w + i]) * f64::from(x[r * w + j])).sum::<f64>() / 9.0;
                // Each batch's Gram is summed in f32 before it joins the f64 total.
                assert!((direct[i * w + j] - want).abs() < 1e-5 * (1.0 + want.abs()), "({i}, {j})");
            }
        }
        let mut once = Moment::new(w);
        once.add(&x);
        let mut parts = Moment::new(w);
        parts.add(&x[..4 * w]);
        parts.add(&x[4 * w..]);
        let (a, b) = (once.mean().unwrap(), parts.mean().unwrap());
        for (p, q) in a.iter().zip(&b) {
            assert!((p - q).abs() < 1e-5 * (1.0 + q.abs()));
        }
        // The mean is symmetric and its diagonal is the mean square.
        for i in 0..w {
            let ms: f64 = (0..9).map(|r| f64::from(x[r * w + i]).powi(2)).sum::<f64>() / 9.0;
            assert!((a[i * w + i] - ms).abs() < 1e-5 * (1.0 + ms));
            for j in 0..w {
                assert_eq!(a[i * w + j], a[j * w + i]);
            }
        }
        let dir = std::env::temp_dir().join(format!("brain-moments-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.safetensors");
        let set = Moments { source: MomentSource { weights: "w".into(), text: "t".into() }, sites: [("blocks.0.mlp.down.weight".to_string(), once)].into() };
        set.save(&path).unwrap();
        let back = Moments::load(&path).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(back.source, set.source);
        let (m, n) = (back.sites["blocks.0.mlp.down.weight"].mean().unwrap(), a);
        for (p, q) in m.iter().zip(&n) {
            assert!((p - q).abs() < 1e-9 * q.abs().max(1.0), "{p} vs {q}");
        }
    }
}
