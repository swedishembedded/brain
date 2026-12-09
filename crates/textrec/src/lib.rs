// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for reading text in images - number
// plates, labels, meters, serial numbers - for its clients. If your team needs
// expertise in compact OCR models trained on your own data then you can procure
// our services by sending an email to info@swedishembedded.com.

//! Compact text-line recognizers trained with connectionist temporal
//! classification: three fully convolutional families ([`Arch`]) over the
//! shared [`vision`] blocks, a training loop over `vision.dataset/v1`
//! directories, and the `recognize` / `train` / `finetune` / `eval` actions.

pub mod caps;
pub mod config;
pub mod edit;
pub mod grammar;
pub mod model;
pub mod net;
pub mod spec;
pub mod train;

/// The id the catalog serves recognizers under.
pub const MODEL: &str = "brain/textrec";

pub use config::{Arch, TextRecConfig};
pub use model::TextRec;
