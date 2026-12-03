// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! INT8 quantization parameters: re-exported from `crates/vision`, where the native int8 conv forward reads the
//! same scales the NPU exporter emits.

pub use vision::quant::{symmetric_act_scale, Quant};
