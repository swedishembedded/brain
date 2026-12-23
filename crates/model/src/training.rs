// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Training capabilities a [`crate::Model`] may offer beyond plain
//! next-token training, and the typed refusal for a model that lacks one.
//!
//! The per-token objectives (weighted SFT, DPO, GRPO, distillation) all reduce
//! to one forward of [`crate::Batch::LmWeighted`], a readback of the batch's
//! per-token log-probabilities, host-side per-token coefficients, and one
//! backward. [`TokenObjectives`] is that seam. A model that implements it gets
//! every objective in `rl` and the conformance suite without per-model glue; a
//! model that does not is refused with [`Unsupported`] when the run is
//! configured, instead of panicking inside the training loop.
//!
//! Adding an architecture: implement [`TokenObjectives`] on the model type and
//! return it from [`crate::Model::token_objectives`] and
//! [`crate::Model::token_objectives_mut`]. Nothing else in the objectives or
//! the SDK names the architecture.
//!
//! Swedish Embedded AB implements training stacks where preference
//! optimisation, reward-driven training and distillation work on every model
//! the stack supports and refuse cleanly on the ones it does not. If your team
//! needs expertise in generic fine-tuning infrastructure you can procure our
//! services by sending an email to info@swedishembedded.com.

use std::fmt;

use crate::Model;

/// A capability a model can lack, named in the refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capability {
    /// [`TokenObjectives`]: per-token weighted loss and log-probability readout.
    TokenObjectives,
    /// An implementation of the full-parameter and preference chat
    /// fine-tuners for the architecture.
    ChatFineTune,
    /// An implementation of the supervised chat LoRA fine-tuner for the
    /// architecture.
    ChatLoraFineTune,
    /// A trainer whose attention can read its keys and values through an int8 or fp8 KV cache's encoding
    /// ([`TokenObjectives::set_kv_roundtrip`]).
    KvRoundtrip,
    /// A trainer that reads rows packed with several documents ([`crate::Batch::LmPacked`],
    /// [`crate::Model::reads_packed_rows`]).
    PackedRows,
    /// A trainer whose MoE routers can be forced to the routing a rollout engine recorded
    /// ([`TokenObjectives::set_routing_replay`]).
    RoutingReplay,
    /// A trainer whose LM head takes extra targets per position beside the label in one backward
    /// ([`TokenObjectives::enable_sparse_targets`], [`crate::head_ce::SparseTargets`]).
    SparseTargets,
    /// Auxiliary objective terms beside the next-token loss ([`crate::objectives`], [`crate::Model::set_objectives`]).
    ObjectiveTerms,
    /// A frozen copy of the policy a run started from, to measure a reference under while the weights the run trains
    /// move: an adapter provides it by switching itself off, a run that trains the base's own weights has none.
    FrozenReference,
    /// A trainer whose MoE routing and expert gradients can be observed ([`crate::moe_diagnostics::MoeProbe`]).
    MoeDiagnostics,
}

impl Capability {
    /// The capability as a noun phrase, for messages ("does not provide token objectives yet").
    pub fn describe(self) -> &'static str {
        match self {
            Capability::TokenObjectives => "token objectives",
            Capability::ChatFineTune => "chat fine-tuning",
            Capability::ChatLoraFineTune => "chat LoRA fine-tuning",
            Capability::KvRoundtrip => "a KV-cache round trip in its attention",
            Capability::PackedRows => "training on packed rows (several documents per row)",
            Capability::RoutingReplay => "routing replay in its MoE routers",
            Capability::SparseTargets => "extra targets per position in its LM-head loss",
            Capability::FrozenReference => "a frozen reference policy beside weights trained in full",
            Capability::ObjectiveTerms => "auxiliary objective terms (z-loss, label smoothing, multi-token, intermediate heads, distillation, hidden-state alignment)",
            Capability::MoeDiagnostics => "MoE routing diagnostics",
        }
    }
}

/// A model was asked for a capability it does not provide. Returned at
/// configuration time (an objective's `prepare`, the SDK's builders) so the
/// refusal names the model and the missing capability.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unsupported {
    /// The model or architecture that was asked.
    pub model: String,
    pub capability: Capability,
}

impl Unsupported {
    pub fn new(model: impl Into<String>, capability: Capability) -> Unsupported {
        Unsupported { model: model.into(), capability }
    }

    /// The refusal for model type `M`, named by its last path segments
    /// (`qwen35::Qwen35`) since a [`Model`] carries no display name.
    pub fn of<M>(capability: Capability) -> Unsupported {
        let full = std::any::type_name::<M>();
        let short = full.split('<').next().unwrap_or(full);
        let mut parts: Vec<&str> = short.rsplit("::").take(2).collect();
        parts.reverse();
        Unsupported::new(parts.join("::"), capability)
    }
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} does not provide {} yet", self.model, self.capability.describe())
    }
}

impl std::error::Error for Unsupported {}

impl From<Unsupported> for std::io::Error {
    /// `ErrorKind::Unsupported` with the typed error as the source, so a
    /// caller of an `io::Result` API can still `downcast` it.
    fn from(e: Unsupported) -> std::io::Error {
        std::io::Error::new(std::io::ErrorKind::Unsupported, e)
    }
}

/// Per-token objectives over a causal-LM model: everything DPO, GRPO and
/// distillation need beyond ordinary [`crate::Batch::Lm`] training.
///
/// The calls compose in one micro-step: [`Self::enable_weighted_loss`] once
/// after construction; per step [`crate::Model::set_batch`],
/// [`crate::Model::forward`], [`Self::batch_token_logprobs`], the objective's
/// per-token coefficients on the host, [`Self::set_loss_weights`], then
/// [`crate::Model::backward`].
pub trait TokenObjectives {
    /// Opt into per-position weighted-loss training ([`crate::Batch::LmWeighted`])
    /// -- call once after construction, before the first backward. Ordinary
    /// (unweighted) training pays nothing for it until called.
    fn enable_weighted_loss(&mut self);

    /// Per-position `log p_theta(target_i)` for the batch most recently
    /// forwarded, length `b*t`, `0.0` at IGNORE positions. Valid only
    /// immediately after a completed forward, for the batch that forward ran
    /// on. When a logit scale is set it is the log-probability under the
    /// scaled logits (the distribution the loss differentiates).
    fn batch_token_logprobs(&self) -> Vec<f32>;

    /// Replace only the per-position CE-gradient weights for the batch already
    /// set, without disturbing the activations a completed forward left behind
    /// (what lets DPO/GRPO run on one forward and one backward per micro-step).
    /// Requires [`Self::enable_weighted_loss`].
    fn set_loss_weights(&self, weights: &[f32]);

    /// Divide the loss and gradient of the batch just set by `tokens` instead
    /// of its own count of supervised positions, so batches accumulated into
    /// one optimiser step share one denominator. Call after `set_batch`.
    fn set_loss_denominator(&self, tokens: f32);

    /// Multiply the logits by `scale` before the softmax inside the loss, the
    /// gradient and [`Self::batch_token_logprobs`]: the sampler-temperature
    /// correction (`scale = 1/T`), so the policy that is trained is the one
    /// that sampled. `1.0` is the identity; the value must be finite and
    /// positive. `Model::logits_all` returns the scaled logits while a scale
    /// is set, so reset it to `1.0` before scoring raw logits.
    fn set_logit_scale(&mut self, scale: f32);

    /// Round-trip the keys and values the attention reads through the encoding of a KV cache (`Some`), so that the
    /// teacher-forced forward and its backward see the numerics a server with that cache sampled with; `None` (the
    /// default state) reads them as they are. The gradient passes straight through the round trip. The default is a
    /// refusal naming the gap: a model that cannot apply it must not be asked to score a rollout as if it did.
    fn set_kv_roundtrip(&mut self, element: Option<crate::kv_tier::KvElement>) -> Result<(), String> {
        match element {
            None => Ok(()),
            Some(e) => Err(format!("this model's trainer cannot round-trip its keys and values through a {e:?} KV cache")),
        }
    }

    /// The MoE calls the trainer's forward makes, in forward order (a looped model lists one per visit of a layer), when
    /// it can replay recorded routing ([`Self::set_routing_replay`]); `None` (the default): it cannot. What a
    /// [`crate::routing::RoutingRecord`] is validated against.
    fn routing_calls(&self) -> Option<Vec<crate::routing::RouterCallShape>> {
        None
    }

    /// Force the routing of the batches forwarded from now on (`Some`): each MoE call of the forward routes every
    /// recorded position of the batch to the recorded experts, with the router's own weights over the current logits
    /// ([`crate::moe::router_fwd_replay`]), and routes unrecorded positions itself; the backward differentiates what
    /// the forward ran. `None` (the default state) routes everything itself. The replay's `batch` and `seq` must be
    /// the next batch's. The default is a refusal naming the gap: a model that cannot replay must not be asked to
    /// score a rollout as if it did.
    fn set_routing_replay(&self, replay: Option<std::sync::Arc<crate::routing::RoutingReplay>>) -> Result<(), String> {
        match replay {
            None => Ok(()),
            Some(_) => Err("this model's trainer cannot replay recorded MoE routing".to_string()),
        }
    }

    /// Opt into up to `k` extra targets per position beside the label ([`crate::head_ce::SparseTargets`]): the loss
    /// gains `sum_j c_j * (-log p(v_j))` per position, its gradient enters the one backward
    /// (`d logits = W softmax - w e_y - sum_j c_j e_{v_j}`, `W = w + sum_j c_j`), and the forward reads back
    /// `log p(v_j)`. Call once after [`Self::enable_weighted_loss`], before the first forward; a second call with the
    /// same `k` is a no-op, with another `k` an error. Each [`crate::Model::set_batch`] clears the ids (every slot
    /// unused), so a batch without extra targets trains as before. The model's own loss value
    /// ([`crate::Model::forward`]) stays the labels' alone. The default refuses: a model without it must not be asked
    /// to train an objective that needs it.
    fn enable_sparse_targets(&mut self, k: u32) -> Result<(), String> {
        Err(format!("this model's trainer cannot take {k} extra targets per position in its LM-head loss"))
    }

    /// The extra targets' ids of the batch just set, `[b * t * k]` in the layout of [`Self::set_loss_weights`]
    /// ([`crate::IGNORE`] marks an unused slot; only supervised positions may use one). Call after `set_batch` and
    /// before the forward that reads their log-probabilities.
    fn set_sparse_target_ids(&self, ids: &[u32]) -> Result<(), String> {
        let _ = ids;
        Err("this model's trainer takes no extra targets (enable_sparse_targets refused)".to_string())
    }

    /// The extra targets' coefficients for the backward of the batch already forwarded, `[b * t * k]`.
    fn set_sparse_target_weights(&self, coefs: &[f32]) -> Result<(), String> {
        let _ = coefs;
        Err("this model's trainer takes no extra targets (enable_sparse_targets refused)".to_string())
    }

    /// `log p_theta(v_j)` at every extra-target id of the batch most recently forwarded, `[b * t * k]` (under the
    /// logit scale, like [`Self::batch_token_logprobs`]), `0.0` at unused slots; `None` when extra targets are off.
    fn batch_sparse_target_logprobs(&self) -> Option<Vec<f32>> {
        None
    }

    /// Tokens whose logits the LM head keeps alive at once ([`crate::head_ce`]),
    /// `None` for a model that does not report it. What lets the conformance
    /// suite assert that a chunked head really was chunked.
    fn head_chunk_rows(&self) -> Option<u32> {
        None
    }
}

/// The model's [`TokenObjectives`], or the typed refusal naming `M`.
pub fn require_token_objectives<M: Model>(model: &mut M) -> Result<&mut dyn TokenObjectives, Unsupported> {
    match model.token_objectives_mut() {
        Some(objectives) => Ok(objectives),
        None => Err(Unsupported::of::<M>(Capability::TokenObjectives)),
    }
}

/// The model's [`TokenObjectives`] for a step that runs after the objective's
/// `prepare` already verified the capability with [`require_token_objectives`].
/// Reaching it on a model without the capability is a caller bug, reported
/// with the same typed message.
pub fn objectives<M: Model>(model: &M) -> &dyn TokenObjectives {
    model.token_objectives().unwrap_or_else(|| panic!("{}", Unsupported::of::<M>(Capability::TokenObjectives)))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake;

    #[test]
    fn refusal_names_the_model_and_the_capability() {
        let e = Unsupported::new("qwen35", Capability::TokenObjectives);
        assert_eq!(e.to_string(), "qwen35 does not provide token objectives yet");
    }

    #[test]
    fn refusal_for_a_type_uses_its_trailing_path() {
        let e = Unsupported::of::<Fake>(Capability::TokenObjectives);
        assert_eq!(e.model, "tests::Fake");
        assert!(e.to_string().ends_with("does not provide token objectives yet"));
    }

    #[test]
    fn refusal_survives_an_io_error_round_trip() {
        let io: std::io::Error = Unsupported::new("m", Capability::TokenObjectives).into();
        assert_eq!(io.kind(), std::io::ErrorKind::Unsupported);
        let back = io.get_ref().and_then(|e| e.downcast_ref::<Unsupported>()).expect("typed source");
        assert_eq!(back.capability, Capability::TokenObjectives);
    }
}
