// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements post-training int8 quantization of
// convolutional detectors for its clients. If your team needs expertise in
// getting a vision model's activations and weights onto int8 without losing
// accuracy then you can procure our services by sending an email to
// info@swedishembedded.com.

//! INT8 quantization parameters and the calibration observer that derives them.
//! Shared by the NPU exporter and the native int8 conv forward (`Conv`), so both read one set of scales.
//!
//! Activations are quantized **per-tensor, symmetric** (zero-point 0); the scale
//! for each quantized conv is keyed by the conv's prefix (which is both the
//! [`ActTap`] name and the exported ONNX node prefix). Weights are
//! quantized per-output-channel directly from the folded weights in
//! [`crate::fold::quantize_weight_per_channel`] (data-independent), so they are
//! NOT stored here.

use std::cell::RefCell;
use std::collections::HashMap;

/// An activation tap: observe (and optionally rewrite, in place) each conv's
/// input activation during a forward pass. Used by the NPU INT8 quantizer
/// (`brain-npu`) to (a) collect per-conv activation ranges for calibration
/// (read-only) and (b) simulate the INT8 quant→dequant effect in fp32 for the
/// hardware-free accuracy-parity gate (in-place rewrite). `name` is the conv's
/// unique prefix, which MUST match the exported ONNX node name - the calibrator
/// keys its scale map on it, so a prefix-format change silently maps ranges to
/// the wrong tensors.
///
/// The tap is only consulted on the eval-mode (inference) forward path, and only
/// when one is installed via [`crate::Ctx::with_tap`] - every normal inference runs with
/// no tap and pays zero cost.
pub trait ActTap {
    fn tap(&self, name: &str, x: &mut [f32]);
}

/// Calibrated INT8 quantization parameters: one activation scale per quantized
/// conv (symmetric, zero-point 0).
#[derive(Clone, Debug, Default)]
pub struct Quant {
    pub act_scales: HashMap<String, f32>,
}

impl Quant {
    pub fn new() -> Quant {
        Quant { act_scales: HashMap::new() }
    }

    /// The activation scale for conv `prefix`, if calibrated.
    pub fn act_scale(&self, prefix: &str) -> Option<f32> {
        self.act_scales.get(prefix).copied()
    }

    /// Number of calibrated conv activations.
    pub fn len(&self) -> usize {
        self.act_scales.len()
    }
    pub fn is_empty(&self) -> bool {
        self.act_scales.is_empty()
    }

    /// Serialize to a stable, inspectable JSON object `{ "act_scales": {…} }`.
    pub fn to_json(&self) -> serde_json::Value {
        let mut keys: Vec<&String> = self.act_scales.keys().collect();
        keys.sort();
        let map: serde_json::Map<String, serde_json::Value> = keys
            .into_iter()
            .map(|k| (k.clone(), serde_json::json!(self.act_scales[k])))
            .collect();
        serde_json::json!({ "act_scales": map })
    }

    /// Parse from the JSON produced by [`Quant::to_json`].
    pub fn from_json(v: &serde_json::Value) -> Quant {
        let mut act_scales = HashMap::new();
        if let Some(obj) = v.get("act_scales").and_then(|m| m.as_object()) {
            for (k, val) in obj {
                if let Some(f) = val.as_f64() {
                    act_scales.insert(k.clone(), f as f32);
                }
            }
        }
        Quant { act_scales }
    }
}

/// Symmetric INT8 scale for a per-tensor activation range `[min,max]`:
/// `scale = max(|min|,|max|) / 127`, zero-point 0.
pub fn symmetric_act_scale(min: f32, max: f32) -> f32 {
    (min.abs().max(max.abs()) / 127.0).max(1e-12)
}

/// Collects per-conv activation ranges across a calibration set: the `(min, max)` of every tensor seen
/// ([`RangeCollector::default`]), or - with [`RangeCollector::clipped`] - the mean over the set of each tensor's
/// percentile magnitude, which a few outliers (a post-SiLU map can hold values a hundred times its bulk) do not move.
#[derive(Default)]
pub struct RangeCollector {
    /// The magnitude percentile in `(0, 1)` each tensor contributes instead of its extremes; `None` takes the extremes.
    percentile: Option<f32>,
    ranges: RefCell<HashMap<String, (f32, f32)>>,
    /// Per conv: the sum of the tensors' percentile magnitudes and their count.
    clipped: RefCell<HashMap<String, (f64, u32)>>,
}

impl ActTap for RangeCollector {
    fn tap(&self, name: &str, x: &mut [f32]) {
        if let Some(p) = self.percentile {
            let mut mags: Vec<f32> = x.iter().map(|v| v.abs()).collect();
            let rank = (((mags.len() - 1) as f64) * f64::from(p)).round() as usize;
            let (_, at, _) = mags.select_nth_unstable_by(rank, f32::total_cmp);
            let mut c = self.clipped.borrow_mut();
            let e = c.entry(name.to_string()).or_insert((0.0, 0));
            e.0 += f64::from(*at);
            e.1 += 1;
            return;
        }
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &v in x.iter() {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        let mut r = self.ranges.borrow_mut();
        let e = r.entry(name.to_string()).or_insert((f32::INFINITY, f32::NEG_INFINITY));
        e.0 = e.0.min(mn);
        e.1 = e.1.max(mx);
    }
}

impl RangeCollector {
    /// A collector that takes each tensor's `percentile` magnitude (`0.9999` is the value 99.99 percent of the elements
    /// stay within) and averages it over the set, instead of the extremes.
    pub fn clipped(percentile: f32) -> RangeCollector {
        assert!(percentile > 0.0 && percentile < 1.0, "a magnitude percentile lies strictly between 0 and 1");
        RangeCollector { percentile: Some(percentile), ..RangeCollector::default() }
    }

    /// Convert the accumulated ranges into symmetric per-tensor activation scales.
    pub fn into_quant(self) -> Quant {
        let mut q = Quant::new();
        for (k, (mn, mx)) in self.ranges.into_inner() {
            q.act_scales.insert(k, symmetric_act_scale(mn, mx));
        }
        for (k, (sum, n)) in self.clipped.into_inner() {
            q.act_scales.insert(k, symmetric_act_scale(0.0, (sum / f64::from(n)) as f32));
        }
        q
    }
}
