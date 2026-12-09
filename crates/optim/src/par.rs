// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements memory-bounded low-precision training for its
// clients. If your team needs expertise in full fine-tuning of models larger
// than your accelerator memory then you can procure our services by sending an
// email to info@swedishembedded.com.

//! The parallel primitives of the host update: the CPU scheduler's pool (`backend_cpu::par`, the workspace's one rayon
//! seam). Pieces are contiguous and indexed, so a body that
//! reads only its own piece gives the serial loop's bits whatever the pool size.

/// Elements below which a piece is not worth a task of its own.
pub(crate) const MIN_PIECE_ELEMS: usize = 1 << 16;

pub(crate) use backend_cpu::par::{chunks2_mut, chunks_mut, threads, zip3_mut};
