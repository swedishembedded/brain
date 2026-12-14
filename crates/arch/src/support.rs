// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! How far each served architecture's serving is certified, as compiled-in
//! data.
//!
//! An architecture is production-supported when forward parity, serving,
//! cancellation and batching are each certified by a named test, and preview
//! otherwise. The table this module reads (`support/table.rs`) is generated
//! by `scripts/gates/training-capabilities.py` from
//! `scripts/gates/training-capabilities.tsv`, the same declaration the
//! published capability matrix is rendered from, and its gate fails when the
//! table differs from the declaration, so the level a server reports for a
//! model is the level the matrix's tests certify.
//!
//! Swedish Embedded AB implements model-serving support contracts that a
//! caller can read before relying on a model, for its clients. If your team
//! needs expertise in certifying served models against a test matrix, you
//! can procure our services by sending an email to info@swedishembedded.com.

mod table;

use table::{CAPABILITIES, SERVING};

/// The serving support level of an architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Support {
    /// Forward parity, serving, cancellation and batching are each certified
    /// by the tests the matrix names.
    Production,
    /// At least one of those contracts is not certified, or the architecture
    /// has no row in the matrix.
    Preview,
}

impl Support {
    /// The level's name as the matrix and the API spell it.
    pub const fn name(self) -> &'static str {
        match self {
            Support::Production => "production",
            Support::Preview => "preview",
        }
    }
}

/// The serving support level of the architecture `id`. An architecture the
/// matrix does not list is [`Support::Preview`]: nothing is production
/// without the tests that certify it.
pub fn serving_support(id: &str) -> Support {
    SERVING.iter().find(|(arch, _)| *arch == id).map_or(Support::Preview, |(_, level)| *level)
}

/// The card capabilities a model card names (`text_generation` and those the
/// capability-certification table certifies per architecture).
pub const CARD_CAPABILITIES: [&str; 5] = ["text_generation", "structured_output", "tool_calls", "embeddings", "document_understanding"];

/// How far capability `capability` of architecture `id` is certified:
/// [`Support::Production`] when the architecture's serving is production
/// ([`serving_support`]) and the capability is `text_generation` or has a
/// certified cell in the matrix's capability table; [`Support::Preview`]
/// otherwise, an unknown capability or architecture included.
pub fn capability_support(id: &str, capability: &str) -> Support {
    let certified = capability == "text_generation" || CAPABILITIES.iter().any(|(arch, caps)| *arch == id && caps.contains(&capability));
    if certified && serving_support(id) == Support::Production {
        Support::Production
    } else {
        Support::Preview
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_architecture_the_matrix_does_not_list_is_preview() {
        assert_eq!(serving_support("not-an-architecture"), Support::Preview);
        assert!(SERVING.iter().all(|(arch, _)| crate::by_id(arch).is_some()), "every row names a registered architecture");
    }

    /// A capability is production only where both the architecture's serving and the capability's own cell are
    /// certified; every certified capability is one a card names.
    #[test]
    fn a_capability_is_production_only_on_a_production_architecture_with_its_cell() {
        let production = SERVING.iter().find(|(_, level)| *level == Support::Production).map(|(arch, _)| *arch).expect("a production architecture");
        assert_eq!(capability_support(production, "text_generation"), Support::Production);
        assert_eq!(capability_support("not-an-architecture", "text_generation"), Support::Preview);
        assert_eq!(capability_support(production, "not-a-capability"), Support::Preview);
        for (arch, caps) in CAPABILITIES {
            assert!(SERVING.iter().any(|(a, _)| a == arch), "{arch} certifies a capability but is not served");
            for cap in *caps {
                assert!(CARD_CAPABILITIES.contains(cap), "{arch} certifies {cap}, which no card names");
                assert_eq!(capability_support(arch, cap) == Support::Production, serving_support(arch) == Support::Production, "{arch} {cap}");
            }
        }
    }
}
