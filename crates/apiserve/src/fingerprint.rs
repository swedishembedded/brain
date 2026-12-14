// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The fingerprint a model card and a reply both name the served weights by, so a caller pins a result to the weights
//! that produced it.

use residency::AdapterIdentity;
use sha2::{Digest, Sha256};

/// What a reply and a card name the weights by: `fp_` and the first 16 hex digits of the SHA-256 of the base weights'
/// digest and, for an adapter, the adapter file's digest. A caller pins a result to the weights that produced it with
/// it; it changes whenever either digest does. `None` while the base digest is unknown, never a placeholder.
pub fn system_fingerprint(base_digest: Option<&str>, adapter: Option<&AdapterIdentity>) -> Option<String> {
    let base = base_digest?;
    let mut hash = Sha256::new();
    hash.update(base.as_bytes());
    if let Some(adapter) = adapter {
        hash.update(b"\n");
        hash.update(adapter.digest.as_bytes());
    }
    let hex: String = hash.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect();
    Some(format!("fp_{hex}"))
}
