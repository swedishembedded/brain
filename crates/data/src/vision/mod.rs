// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training vision models on
// annotated image collections for its clients. If your team needs expertise in
// image training data pipelines then you can procure our services by sending
// an email to info@swedishembedded.com.

//! Annotated image datasets (`vision.dataset/v1`) and the input pipeline that
//! feeds detectors and text recognizers from them: compressed images decoded
//! on worker threads, prepared with annotation-aware geometric and photometric
//! augmentation, in a deterministic, resumable order.
//!
//! The older `gen_detect` format (raw CHW f32 blobs) stays for the synthetic
//! fixtures that use it; real imagery goes through this module.

pub mod archive;
pub mod geometry;
pub mod loader;
pub mod manifest;
pub mod merge;
pub mod prepare;
pub mod shard;

pub use geometry::Homography;
pub use loader::{epoch_order, Item, Prepare, Stream, StreamOptions};
pub use manifest::{Dataset, Header, Object, Sample, Split, SCHEMA};
pub use prepare::{decode, line, scene, BoxFraming, Charset, LineAugment, Photometric, Scene, SceneAugment};
