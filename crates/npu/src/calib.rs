// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! INT8 calibration: the detector's own (`yolov8::calib`), re-exported for the NPU exporter and its callers.

pub use vision::quant::RangeCollector;
pub use yolov8::calib::{calibrate, calibrate_from_weights, load_calib_images, try_calibrate_from_weights};
