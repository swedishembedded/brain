// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for keeping the versions of an online-trained policy served exactly as long
// as a client needs them, for its clients. If your team needs expertise in serving a model while it trains then you
// can procure our services by sending an email to info@swedishembedded.com.

//! The naming and the retention of the versions a policy is served as, one discipline for adapters and for whole
//! weights: a version is served as a model of its own under [`version_id`], the newest `retain` of them stay served,
//! and a version a client refers to is held past that until it is let go.

use std::collections::{HashMap, HashSet, VecDeque};

/// The id version `version` of the policy published under `id` is served under: `id` with `-v<version>` added to
/// its last component (`org/repo:owner:name:latest-v7`, for an adapter and for whole weights alike: both are published under an id
/// with a tag),
/// never the published id itself. Both are adapter-shaped references ([`brain_modelref::ModelRef`]), so a client that
/// follows adapter ids follows these.
pub fn version_id(id: &str, version: u64) -> String {
    format!("{id}-v{version}")
}

/// The versions served for each published id, oldest first, with what is needed to withdraw each (`H`: the host it
/// rides on, or the files it holds), the retention of each id and the versions held past it.
pub struct Retention<H> {
    served: HashMap<String, VecDeque<(H, String)>>,
    retain: HashMap<String, usize>,
    held: HashSet<String>,
}

impl<H> Default for Retention<H> {
    fn default() -> Self {
        Retention { served: HashMap::new(), retain: HashMap::new(), held: HashSet::new() }
    }
}

impl<H> Retention<H> {
    /// Keep the `retain` newest versions of `id` that are not held.
    pub fn set_retain(&mut self, id: &str, retain: usize) {
        self.retain.insert(id.to_string(), retain);
    }

    /// Record `versioned` as the newest version of `id`, withdrawable through `handle`.
    pub fn push(&mut self, id: &str, handle: H, versioned: String) {
        self.served.entry(id.to_string()).or_default().push_back((handle, versioned));
    }

    /// Whether `versioned`, a version of `id`, is served.
    pub fn is_served(&self, id: &str, versioned: &str) -> bool {
        self.served.get(id).is_some_and(|kept| kept.iter().any(|(_, v)| v == versioned))
    }

    /// The ids of the versions of `id` served, oldest first.
    pub fn served(&self, id: &str) -> Vec<String> {
        self.served.get(id).map(|kept| kept.iter().map(|(_, v)| v.clone()).collect()).unwrap_or_default()
    }

    /// The newest version of `id` served.
    pub fn newest(&self, id: &str) -> Option<&str> {
        self.served.get(id)?.back().map(|(_, v)| v.as_str())
    }

    /// The handle of the served version `versioned`, whatever published id it belongs to.
    pub fn handle(&self, versioned: &str) -> Option<&H> {
        self.served.values().flatten().find(|(_, v)| v == versioned).map(|(handle, _)| handle)
    }

    /// Hold version `version` of `id` served while a client refers to it (`held`), or let it go again. Returns its
    /// version id and what letting go took off the retention: holding a version that is not served is refused.
    ///
    /// # Errors
    ///
    /// Holding a version that is no longer (or was never) served.
    pub fn hold(&mut self, id: &str, version: u64, held: bool) -> Result<(String, Vec<(H, String)>), String> {
        let versioned = version_id(id, version);
        if held {
            if !self.is_served(id, &versioned) {
                return Err(format!("version {version} of {id} is no longer served under {versioned}"));
            }
            self.held.insert(versioned.clone());
            return Ok((versioned, Vec::new()));
        }
        self.held.remove(&versioned);
        Ok((versioned, self.trim(id)))
    }

    /// Takes off the oldest versions of `id` that are not held while more than its retention are not held, and returns
    /// them to withdraw: held versions do not count toward the retention and are never taken off. The caller
    /// withdraws them outside its lock, since withdrawing waits for the serving executor, which may be waiting for
    /// the training that publishes under it.
    pub fn trim(&mut self, id: &str) -> Vec<(H, String)> {
        let retain = self.retain.get(id).copied().unwrap_or(0);
        let mut gone = Vec::new();
        let Some(kept) = self.served.get_mut(id) else { return gone };
        while kept.iter().filter(|(_, v)| !self.held.contains(v)).count() > retain {
            let Some(at) = kept.iter().position(|(_, v)| !self.held.contains(v)) else { break };
            gone.extend(kept.remove(at));
        }
        gone
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_version_id_is_adapter_shaped_for_an_adapter_and_for_whole_weights() {
        assert_eq!(version_id("org/online:run:4f2a9c1e:latest", 7), "org/online:run:4f2a9c1e:latest-v7");
        assert_eq!(version_id("Qwen/Qwen3-0.6B:lab:policy:latest", 2), "Qwen/Qwen3-0.6B:lab:policy:latest-v2");
        assert!(brain_modelref::ModelRef::parse("Qwen/Qwen3-0.6B:lab:policy-v2").is_err(), "an id without its tag is no adapter-shaped reference");
        for id in ["Qwen/Qwen3-0.6B:lab:canary:v1", "Qwen/Qwen3-0.6B:lab:policy:latest"] {
            assert_ne!(version_id(id, 1), id);
            assert!(brain_modelref::ModelRef::parse(&version_id(id, 12)).is_ok_and(|r| r.adapter().is_some()), "{id}");
        }
    }
}
