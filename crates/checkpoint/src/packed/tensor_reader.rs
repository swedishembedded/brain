// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements memory-bounded loading and training of quantized models for its clients. If your
// team needs expertise in low-precision model storage then you can procure our services by sending an email to
// info@swedishembedded.com.

//! [`PackedTensorReader`]: tile reads over checkpoints, the one portable
//! contract behind every packed source. It hands out the packed bytes of a
//! flat element range and nothing else.
//!
//! There is deliberately no whole-tensor method and no fallback to one: a
//! source that cannot serve a range (a torch pickle, a computed checkpoint)
//! reports an error at [`PackedTensorReader::descriptor`] time instead of
//! quietly decoding the tensor whole. The file-backed implementation,
//! [`PackedReader`](super::reader::PackedReader), lives in its own module.

use std::ops::Range;

use super::codec::TileBuf;
use super::encoding::TensorDescriptor;

/// The `__metadata__` key holding the JSON map of tensor name to logical shape and encoding spec that a packed
/// file written by `convert_to_file` carries.
pub const PACKED_METADATA_KEY: &str = "brain.packed";

/// Read-only, tile-granular access to a checkpoint's quantized tensors.
pub trait PackedTensorReader: Send + Sync {
    /// Payload tensor names. Sidecar scale tensors that belong to a payload
    /// tensor are not listed; they are read through it.
    fn names(&self) -> Vec<String>;

    /// What `name` is, or why it cannot be read as packed tiles.
    fn descriptor(&self, name: &str) -> Result<TensorDescriptor, String>;

    /// Fill `dst` with the payload bytes and scale values covering the flat
    /// element range `elems` (aligned to `desc.tile_quantum()`), replacing its
    /// contents. Reads and copies only those bytes.
    fn read_blocks(&self, desc: &TensorDescriptor, elems: &Range<u64>, dst: &mut TileBuf) -> Result<(), String>;

    /// Hint that tile `elems` is consumed: drop its file-backed pages from
    /// this process's residency. Best effort; a later read re-faults them.
    fn release(&self, desc: &TensorDescriptor, elems: &Range<u64>);
}
