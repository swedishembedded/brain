// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for localising a numerical divergence to the one stage of a deep model
// that introduced it for its clients. If your team needs expertise in model porting and inference engineering then
// you can procure our services by sending an email to info@swedishembedded.com.

//! The intermediate tensors of one forward call, named by the reference's module paths
//! (`layers.3.self_attn.o_proj.out`, `hyper_connection_mixer.read`, ...), so a parity test compares a port stage by
//! stage against taps recorded on the reference's own modules. Off by default: an untraced forward copies nothing.

use std::collections::HashMap;

/// Recorded stages, or nothing.
#[derive(Debug, Default)]
pub struct Trace {
    taps: Option<HashMap<String, Vec<f32>>>,
}

impl Trace {
    /// A trace that records nothing.
    pub fn off() -> Trace {
        Trace { taps: None }
    }

    /// A trace that records every stage.
    pub fn on() -> Trace {
        Trace { taps: Some(HashMap::new()) }
    }

    /// Records `value` under `name` when on; `name` is only built then.
    pub fn put(&mut self, name: impl FnOnce() -> String, value: &[f32]) {
        if let Some(taps) = &mut self.taps {
            taps.insert(name(), value.to_vec());
        }
    }

    /// The stage recorded under `name`.
    pub fn get(&self, name: &str) -> Option<&[f32]> {
        self.taps.as_ref()?.get(name).map(Vec::as_slice)
    }

    /// The names recorded, sorted.
    pub fn names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.taps.iter().flat_map(|t| t.keys().map(String::as_str)).collect();
        names.sort_unstable();
        names
    }
}
