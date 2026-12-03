// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! INT8 calibration: run brain's own fp32 YOLO over representative images and
//! collect each quantized conv's input-activation range, then derive symmetric
//! per-tensor scales. Reuses the `yolov8::net::ActTap` seam.
//!
//! The scales serve both the NPU exporter and the native int8 forward ([`Yolo::enable_int8`]), so the calibration
//! lives with the detector rather than with either consumer.

use vision::quant::{Quant, RangeCollector};

use crate::Yolo;

/// Calibrate `model` (eval-mode) over the given letterboxed CHW inputs (each
/// `[3,input,input]` matching the model's input size), returning the INT8
/// activation scales.
pub fn calibrate(model: &Yolo, inputs: &[Vec<f32>]) -> Quant {
    calibrate_with(model, inputs, RangeCollector::default())
}

/// The magnitude percentile the int8 forward's scales are calibrated to ([`calibrate_int8`]): each tensor
/// contributes the value 99.9999 % of its elements stay within, and the contributions are averaged over the images.
/// Against the extremes over the whole set (what the NPU exporter uses) this keeps a few outlier activations from
/// widening every other value's quantisation step: on 400 plate photos held out of calibration the int8 detections
/// overlapped the fp32 ones at a mean IoU of 0.980 against 0.956.
pub const INT8_CALIBRATION_PERCENTILE: f32 = 0.999999;

/// The scales the native int8 forward ([`Yolo::enable_int8`]) runs on, calibrated over `inputs` (letterboxed CHW
/// images the detector is not judged on) to [`INT8_CALIBRATION_PERCENTILE`].
pub fn calibrate_int8(model: &Yolo, inputs: &[Vec<f32>]) -> Quant {
    calibrate_with(model, inputs, RangeCollector::clipped(INT8_CALIBRATION_PERCENTILE))
}

/// [`calibrate`] with the given collector: [`RangeCollector::clipped`] to ignore outliers.
pub fn calibrate_with(model: &Yolo, inputs: &[Vec<f32>], collector: RangeCollector) -> Quant {
    assert!(!inputs.is_empty(), "calibration needs at least one image");
    model.set_eval(true);
    for chw in inputs {
        model.set_image(chw);
        model.forward_net_tapped(&collector);
    }
    collector.into_quant()
}

/// Load the model from a checkpoint and calibrate over `inputs`.
/// Panics on an unreadable checkpoint or no inputs; [`try_calibrate_from_weights`]
/// reports them.
pub fn calibrate_from_weights(weights_path: &str, inputs: &[Vec<f32>]) -> Quant {
    try_calibrate_from_weights(weights_path, inputs).unwrap_or_else(|e| panic!("{e}"))
}

/// [`calibrate_from_weights`] reporting an unreadable checkpoint or an empty
/// calibration set as an error.
pub fn try_calibrate_from_weights(weights_path: &str, inputs: &[Vec<f32>]) -> Result<Quant, String> {
    if inputs.is_empty() {
        return Err("calibration needs at least one image".into());
    }
    let model = Yolo::try_load_at(weights_path, 1, 0)?;
    Ok(calibrate(&model, inputs))
}

/// Load up to `max_n` calibration images from `dir`, each letterboxed to
/// `input×input` CHW (the model input layout). `dir` may be a brain detection
/// dataset (has `meta.json`) or a directory of images (PPM, PNG, JPEG), read in
/// name order; files that are not images are skipped.
pub fn load_calib_images(dir: &str, input: u32, max_n: usize) -> std::io::Result<Vec<Vec<f32>>> {
    let p = std::path::Path::new(dir);
    let mut out = Vec::new();
    if p.join("meta.json").exists() {
        // brain detection dataset: CHW [0,1] images.
        let ds = data::gen_detect::load_dataset(p)?;
        let stride = ds.image_stride();
        for i in 0..ds.n.min(max_n) {
            let chw = &ds.images[i * stride..(i + 1) * stride];
            let hwc = imaging::pixels::chw_to_hwc(chw, 3, ds.h as usize, ds.w as usize);
            let (lbchw, _) = crate::boxmath::letterbox_rgb(&hwc, ds.w, ds.h, input, 114.0 / 255.0);
            out.push(lbchw);
        }
    } else {
        let mut files: Vec<_> = std::fs::read_dir(p)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file()).collect();
        files.sort();
        for f in files {
            if out.len() >= max_n {
                break;
            }
            let Ok(img) = imaging::load(&f) else { continue };
            let (lbchw, _) = crate::boxmath::letterbox_rgb(&img.to_hwc_unit(), img.w, img.h, input, 114.0 / 255.0);
            out.push(lbchw);
        }
    }
    Ok(out)
}

/// Up to `max_n` images of `dataset` (an even spread over its samples, every split), each letterboxed to the
/// model's `input x input` CHW as [`load_calib_images`] does: the calibration set of a detector served by digest.
pub fn calibration_inputs(dataset: &data::vision::Dataset, input: u32, max_n: usize) -> Result<Vec<Vec<f32>>, String> {
    let n = dataset.samples.len();
    if n == 0 || max_n == 0 {
        return Err("calibration needs at least one image".into());
    }
    let stride = n.div_ceil(max_n).max(1);
    (0..n)
        .step_by(stride)
        .map(|i| {
            let img = dataset.decode(i)?;
            let hwc: Vec<f32> = img.as_raw().iter().map(|&v| f32::from(v) / 255.0).collect();
            Ok(crate::boxmath::letterbox_rgb(&hwc, img.width(), img.height(), input, 114.0 / 255.0).0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: u32, h: u32) -> imaging::Rgb8 {
        imaging::Rgb8 { w, h, px: vec![120; (w * h * 3) as usize] }
    }

    /// A folder of mixed image formats is read in name order, a file that is no
    /// image is skipped, and every image comes out letterboxed to the model's
    /// input side.
    #[test]
    fn a_folder_of_images_is_letterboxed_to_the_model_input() {
        let dir = std::env::temp_dir().join(format!("npu-calib-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        imaging::save_png(dir.join("a.png"), &image(40, 20)).unwrap();
        imaging::save_ppm(dir.join("b.ppm"), &image(16, 16)).unwrap();
        std::fs::write(dir.join("c.txt"), b"not an image").unwrap();
        let all = load_calib_images(dir.to_str().unwrap(), 32, 10).unwrap();
        assert_eq!(all.len(), 2);
        assert!(all.iter().all(|c| c.len() == 3 * 32 * 32));
        assert_eq!(load_calib_images(dir.to_str().unwrap(), 32, 1).unwrap().len(), 1, "max_n caps the set");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn calibration_without_images_or_a_checkpoint_is_an_error() {
        assert!(try_calibrate_from_weights("/nonexistent/w.safetensors", &[vec![0.0; 3]]).unwrap_err().contains("w.safetensors"));
        assert!(try_calibrate_from_weights("/nonexistent/w.safetensors", &[]).unwrap_err().contains("at least one"));
    }
}
