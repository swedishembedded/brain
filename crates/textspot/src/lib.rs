// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for reading number plates, labels
// and codes in camera images end to end for its clients. If your team needs
// expertise in deployable vision pipelines then you can procure our services
// by sending an email to info@swedishembedded.com.

//! Text spotting: a detector and a text recognizer as one resident pipeline
//! ([`reader::Reader`]) served as `brain/textspot`.

pub mod caps;
pub mod reader;
pub mod score;
pub mod spec;
