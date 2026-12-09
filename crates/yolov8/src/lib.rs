// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! YOLOv8-style anchor-free object detector (P0 skeleton).
//!
//! - [`config`] — [`YoloConfig`] + variant presets, implementing
//!   [`model::ModelConfig`].
//!
//! Backbone/neck/head forward+backward, DFL box decode, and the loss come in
//! later phases (P2/P3); this phase wires up only the config so the crate
//! compiles and slots into the workspace.

pub mod assign;
pub mod blocks;
pub mod boxmath;
pub mod calib;
pub mod caps;
pub mod config;
pub mod detection;
pub mod detection_report;
pub mod evaluate;
pub mod finetune;
pub mod head;
pub mod identity;
pub mod import;
pub mod infer;
pub mod init;
pub mod loss;
pub mod model;
pub mod net;
pub mod nms;
pub mod spec;
pub mod train;
pub mod train_vision;

/// The pixel forms a detection takes (8-bit photographs upload as their bytes).
pub use imaging::device::Pixels;
pub use boxmath::Letterbox;

/// The model id the catalog serves YOLOv8 under.
pub const MODEL: &str = "brain/yolov8";

pub use config::YoloConfig;
pub use init::init_model as init_weights;
pub use model::{GtBox, LossMode, Yolo};
pub use net::{Ctx, Shape};
pub use nms::{nms, nms_agnostic, Detection};

#[cfg(test)]
mod tests {
    use super::*;
    use ::model::ModelConfig;

    #[test]
    fn tiny_config_json_roundtrip() {
        let cfg = YoloConfig::tiny(2);
        let back = YoloConfig::from_json(&cfg.to_json());
        assert_eq!(back.input, cfg.input);
        assert_eq!(back.nc, 2);
        assert_eq!(back.reg_max, cfg.reg_max);
        assert_eq!(back.channels, cfg.channels);
        assert_eq!(back.strides, cfg.strides);
        // ModelConfig seam: vocab carries nc, block_size carries input.
        assert_eq!(back.vocab(), 2);
        assert_eq!(back.block_size(), cfg.input);
    }

    #[test]
    fn yolov8n_has_80_classes() {
        assert_eq!(YoloConfig::yolov8n().nc, 80);
    }
}
