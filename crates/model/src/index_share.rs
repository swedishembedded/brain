// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for porting frontier model architectures onto one portable engine without
// silent numeric drift. If your team needs expertise in cross-layer KV and index sharing then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Cross-layer sharing of compressed KV, index keys, candidate masks and index lists between a source layer and the
//! layers that reuse it, declared once from a model's configuration instead of in model code.
//!
//! DeepSeek V4 (specification `.agents/roadmap/deepseek41.md` section 4.1, reference `SharedAttentionRuntime`,
//! `model.py:1169-1183`) runs the stack in order with one slot per shared thing and "the most recent source wins":
//!
//! - a **KV source** (`kv_source_layers`) compresses its own KV and owns the index keys derived from it; every later
//!   layer with a compression ratio reads the latest KV source's cache;
//! - an **index source** (`index_source_layers`) runs its own indexer (own queries and head weights) against the
//!   latest index keys and publishes its list; the layers after it reuse that list until the next index source;
//! - the **candidate source** (`candidate_source_layer`, itself an index source) publishes its block mask, and every
//!   LATER index source restricts its scores to it (two-level selection, `crate::lightning_index`);
//! - a layer with ratio 0 is window-only and touches none of it.
//!
//! [`LayerRoles::resolve`] turns those lists into one [`LayerRole`] per layer, refusing a configuration the reference
//! could not run (a reuse with no source before it, a source without compression, a reuse across a different ratio).
//! [`SharedState`] is the runtime handle: a source [`SharedState::publish`]es, a consumer [`SharedState::read`]s what
//! its role says it reads, and a read of anything but the expected producer's value is an error rather than a stale
//! slot. It is generic over the payload, so a host vector and a device buffer handle serve alike.

/// Where a layer gets one shared thing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Producer {
    /// The layer does not use it.
    None,
    /// The layer computes (and publishes) it.
    Own,
    /// The layer reuses what this earlier layer published.
    From(usize),
}

impl Producer {
    /// The layer whose value this one uses (itself for [`Producer::Own`]).
    pub fn layer(&self, me: usize) -> Option<usize> {
        match *self {
            Producer::None => None,
            Producer::Own => Some(me),
            Producer::From(l) => Some(l),
        }
    }
}

/// A layer's part in the two-level candidate selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidateRole {
    None,
    /// Publishes its block mask (the candidate source).
    Produce,
    /// Restricts its own scores to this source's mask.
    Consume(usize),
}

/// One layer's sharing role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerRole {
    /// Compression ratio (0: sliding window only).
    pub ratio: u32,
    /// The compressed KV cache.
    pub kv: Producer,
    /// The index keys (derived from the KV source's latents, so owned exactly by KV sources).
    pub index_keys: Producer,
    /// The index list the layer's sparse attention reads.
    pub topk: Producer,
    pub candidates: CandidateRole,
}

/// The kinds of shared values a [`SharedState`] holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Kv,
    IndexKeys,
    TopK,
    Candidates,
}

/// Every layer's [`LayerRole`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerRoles(pub Vec<LayerRole>);

impl LayerRoles {
    /// Resolve the roles of `ratios.len()` layers from the source lists. `candidate_source` is `None` (or a layer
    /// with no later index source) for single-level selection.
    pub fn resolve(ratios: &[u32], kv_sources: &[usize], index_sources: &[usize], candidate_source: Option<usize>) -> Result<LayerRoles, String> {
        let n = ratios.len();
        for (what, list) in [("kv source", kv_sources), ("index source", index_sources)] {
            for &l in list {
                if l >= n {
                    return Err(format!("{what} {l} is past the last layer ({n} layers)"));
                }
                if ratios[l] == 0 {
                    return Err(format!("{what} {l} has compression ratio 0"));
                }
            }
        }
        if let Some(c) = candidate_source {
            if !index_sources.contains(&c) {
                return Err(format!("candidate source {c} is not an index source"));
            }
        }
        let mut roles = Vec::with_capacity(n);
        let (mut last_kv, mut last_index): (Option<usize>, Option<usize>) = (None, None);
        for (l, &ratio) in ratios.iter().enumerate() {
            if ratio == 0 {
                roles.push(LayerRole { ratio, kv: Producer::None, index_keys: Producer::None, topk: Producer::None, candidates: CandidateRole::None });
                continue;
            }
            let is_kv = kv_sources.contains(&l);
            let is_index = index_sources.contains(&l);
            let kv = if is_kv {
                last_kv = Some(l);
                Producer::Own
            } else {
                let s = last_kv.ok_or_else(|| format!("layer {l} (ratio {ratio}) reuses compressed KV but no KV source precedes it"))?;
                if ratios[s] != ratio {
                    return Err(format!("layer {l} (ratio {ratio}) would reuse the KV of layer {s}, compressed at ratio {}", ratios[s]));
                }
                Producer::From(s)
            };
            let index_keys = match (is_kv, is_index) {
                (true, _) => Producer::Own,
                (false, true) => Producer::From(last_kv.expect("set above")),
                (false, false) => Producer::None,
            };
            let topk = if is_index {
                last_index = Some(l);
                Producer::Own
            } else {
                Producer::From(last_index.ok_or_else(|| format!("layer {l} (ratio {ratio}) reuses an index list but no index source precedes it"))?)
            };
            let candidates = match candidate_source {
                Some(c) if c == l => CandidateRole::Produce,
                Some(c) if is_index && c < l => CandidateRole::Consume(c),
                _ => CandidateRole::None,
            };
            if let Producer::From(s) = topk {
                if ratios[s] != ratio {
                    return Err(format!("layer {l} (ratio {ratio}) would reuse the index list of layer {s}, at ratio {}", ratios[s]));
                }
            }
            roles.push(LayerRole { ratio, kv, index_keys, topk, candidates });
        }
        Ok(LayerRoles(roles))
    }

    pub fn layer(&self, l: usize) -> &LayerRole {
        &self.0[l]
    }

    /// Whether layer `l` runs an indexer of its own.
    pub fn runs_indexer(&self, l: usize) -> bool {
        self.0[l].topk == Producer::Own
    }

    /// The layers that read slot `slot` from `source` (excluding `source` itself).
    pub fn consumers(&self, source: usize, slot: Slot) -> Vec<usize> {
        (0..self.0.len())
            .filter(|&l| {
                l != source
                    && match slot {
                        Slot::Kv => self.0[l].kv == Producer::From(source),
                        Slot::IndexKeys => self.0[l].index_keys == Producer::From(source),
                        Slot::TopK => self.0[l].topk == Producer::From(source),
                        Slot::Candidates => self.0[l].candidates == CandidateRole::Consume(source),
                    }
            })
            .collect()
    }
}

/// The value a source published, tagged with its layer.
#[derive(Clone, Debug)]
pub struct Published<B> {
    pub layer: usize,
    pub value: B,
}

/// The runtime handle of the shared slots, one per [`Slot`], most recent source wins.
#[derive(Clone, Debug)]
pub struct SharedState<B> {
    kv: Option<Published<B>>,
    index_keys: Option<Published<B>>,
    topk: Option<Published<B>>,
    candidates: Option<Published<B>>,
}

impl<B> Default for SharedState<B> {
    fn default() -> Self {
        SharedState { kv: None, index_keys: None, topk: None, candidates: None }
    }
}

impl<B> SharedState<B> {
    fn slot_mut(&mut self, slot: Slot) -> &mut Option<Published<B>> {
        match slot {
            Slot::Kv => &mut self.kv,
            Slot::IndexKeys => &mut self.index_keys,
            Slot::TopK => &mut self.topk,
            Slot::Candidates => &mut self.candidates,
        }
    }

    fn slot(&self, slot: Slot) -> &Option<Published<B>> {
        match slot {
            Slot::Kv => &self.kv,
            Slot::IndexKeys => &self.index_keys,
            Slot::TopK => &self.topk,
            Slot::Candidates => &self.candidates,
        }
    }

    /// Layer `layer` publishes `value` into `slot`; refused unless its role produces that slot.
    pub fn publish(&mut self, roles: &LayerRoles, layer: usize, slot: Slot, value: B) -> Result<(), String> {
        let r = roles.layer(layer);
        let own = match slot {
            Slot::Kv => r.kv == Producer::Own,
            Slot::IndexKeys => r.index_keys == Producer::Own,
            Slot::TopK => r.topk == Producer::Own,
            Slot::Candidates => r.candidates == CandidateRole::Produce,
        };
        if !own {
            return Err(format!("layer {layer} does not produce {slot:?} (role {r:?})"));
        }
        *self.slot_mut(slot) = Some(Published { layer, value });
        Ok(())
    }

    /// What layer `layer` reads from `slot`: the value its role names, refused when the slot holds another layer's
    /// value (or nothing).
    pub fn read(&self, roles: &LayerRoles, layer: usize, slot: Slot) -> Result<&B, String> {
        let r = roles.layer(layer);
        let want = match slot {
            Slot::Kv => r.kv.layer(layer),
            Slot::IndexKeys => r.index_keys.layer(layer),
            Slot::TopK => r.topk.layer(layer),
            Slot::Candidates => match r.candidates {
                CandidateRole::Consume(c) => Some(c),
                CandidateRole::Produce => Some(layer),
                CandidateRole::None => None,
            },
        }
        .ok_or_else(|| format!("layer {layer} does not use {slot:?} (role {r:?})"))?;
        match self.slot(slot) {
            Some(p) if p.layer == want => Ok(&p.value),
            Some(p) => Err(format!("layer {layer} reads {slot:?} of layer {want}, but the slot holds layer {}'s", p.layer)),
            None => Err(format!("layer {layer} reads {slot:?} of layer {want}, which has not published")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tiny DeepSeek V4.1 configuration of the reference goldens: ratios [0,0,2,2,2,1,1,1,1], KV sources {2,4,5},
    /// index sources {2,4,5,7}, candidate source 5.
    fn tiny() -> LayerRoles {
        LayerRoles::resolve(&[0, 0, 2, 2, 2, 1, 1, 1, 1], &[2, 4, 5], &[2, 4, 5, 7], Some(5)).expect("valid")
    }

    #[test]
    fn tiny_roles_match_the_reference_table() {
        let r = tiny();
        use CandidateRole as C;
        use Producer::*;
        let want = [
            (None, None, None, C::None),
            (None, None, None, C::None),
            (Own, Own, Own, C::None),
            (From(2), None, From(2), C::None),
            (Own, Own, Own, C::None),
            (Own, Own, Own, C::Produce),
            (From(5), None, From(5), C::None),
            (From(5), From(5), Own, C::Consume(5)),
            (From(5), None, From(7), C::None),
        ];
        for (l, w) in want.iter().enumerate() {
            let g = r.layer(l);
            assert_eq!((g.kv, g.index_keys, g.topk, g.candidates), *w, "layer {l}");
        }
        assert_eq!(r.consumers(5, Slot::Kv), vec![6, 7, 8]);
        assert_eq!(r.consumers(7, Slot::TopK), vec![8]);
        assert_eq!(r.consumers(5, Slot::Candidates), vec![7]);
    }

    #[test]
    fn the_real_layout_resolves() {
        // 40 layers: 0,1 window only; 2..19 ratio 2 (sources 2, 8, 14); 20..39 ratio 1 (source 20, reindex 24..36).
        let ratios: Vec<u32> = (0..40).map(|l| if l < 2 { 0 } else if l < 20 { 2 } else { 1 }).collect();
        let r = LayerRoles::resolve(&ratios, &[2, 8, 14, 20], &[2, 8, 14, 20, 24, 28, 32, 36], Some(20)).expect("valid");
        assert_eq!(r.layer(13).kv, Producer::From(8));
        assert_eq!(r.layer(28).index_keys, Producer::From(20));
        assert_eq!(r.layer(28).candidates, CandidateRole::Consume(20));
        assert_eq!(r.layer(31).topk, Producer::From(28));
        assert_eq!(r.layer(20).candidates, CandidateRole::Produce);
    }

    #[test]
    fn invalid_layouts_are_refused() {
        assert!(LayerRoles::resolve(&[0, 2], &[], &[1], None).is_err(), "reuse with no KV source");
        assert!(LayerRoles::resolve(&[0, 2], &[0], &[1], None).is_err(), "source without compression");
        assert!(LayerRoles::resolve(&[2, 1], &[0], &[0], None).is_err(), "KV reuse across ratios");
        assert!(LayerRoles::resolve(&[2, 2], &[0], &[0, 1], Some(1)).is_ok());
        assert!(LayerRoles::resolve(&[2, 2], &[0], &[0], Some(1)).is_err(), "candidate source not an index source");
    }

    #[test]
    fn shared_state_serves_only_the_expected_producer() {
        let r = tiny();
        let mut s: SharedState<&str> = SharedState::default();
        s.publish(&r, 2, Slot::TopK, "list2").unwrap();
        assert_eq!(*s.read(&r, 3, Slot::TopK).unwrap(), "list2");
        assert!(s.publish(&r, 3, Slot::TopK, "x").is_err(), "a reuse layer does not publish");
        assert!(s.read(&r, 6, Slot::TopK).is_err(), "layer 6 wants layer 5's list, the slot holds layer 2's");
        s.publish(&r, 5, Slot::TopK, "list5").unwrap();
        s.publish(&r, 5, Slot::Candidates, "cand5").unwrap();
        assert_eq!(*s.read(&r, 6, Slot::TopK).unwrap(), "list5");
        assert_eq!(*s.read(&r, 7, Slot::Candidates).unwrap(), "cand5");
        assert!(s.read(&r, 8, Slot::Candidates).is_err(), "layer 8 runs no indexer");
    }
}
