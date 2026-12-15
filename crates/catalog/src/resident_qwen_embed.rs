// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! A Qwen3 embedding checkpoint behind the residency executor.
//!
//! A Qwen3-Embedding checkpoint has the same architecture and config as a chat
//! checkpoint of the family; what differs is how it is used. It is run through
//! the decoder, the hidden state of the last token (an end-of-text token is
//! appended) is taken, and it is L2-normalised ([`qwen3::embed`]). This
//! resident serves exactly the `embed` action under the checkpoint's own
//! catalog id, so `/v1/embeddings` resolves it and a chat request for it is
//! refused as an unknown capability.
//!
//! Requests are batched: the instance key is the input's length rounded up to
//! a power of two, and the requests grouped under one key run as one batched
//! forward of up to `batch` rows, each right-padded to the key's length. The
//! decoder is causal, so padding leaves every last-token state exact and an
//! embedding does not depend on what shares its batch. An input longer than
//! [`BATCHED_MAX_TOKENS`] (or one that does not tokenize) is embedded alone on
//! the decode path, whose attention holds no `[len, len]` score block per row.

use std::sync::Arc;

use capability::{ActionResult, ActionSpec, Invocation, Manifest, Progress};
use checkpoint::st::ModelCard;
use data::qwen_tokenizer::QwenBpe;
use qwen3::caps::{manifest, QwenProvider};
use qwen3::config::QwenConfig;
use qwen3::embed::{embed_ids, embed_outcome, embed_text, BatchEmbedder};
use residency::bridge::ProviderResident;
use residency::{Device, Instance, InstanceKey, MemCost, ResidentModel};

/// Rows of one batched forward when the operator names none (`--max-batch`).
pub const DEFAULT_BATCH: u32 = 8;

/// The longest input embedded in a batch, in tokens: a batched forward holds a
/// `[len, len]` attention block per head and row.
pub const BATCHED_MAX_TOKENS: u32 = 1024;

/// The shortest batched length: shorter inputs share one build.
const MIN_BATCHED_LEN: u32 = 32;

/// Whether `id` names an embedding checkpoint rather than a chat one. The
/// checkpoints share config and architecture, so the repository name is the
/// only thing that tells them apart.
#[must_use]
pub fn is_embedding_id(id: &str) -> bool {
    id.rsplit('/')
        .next()
        .is_some_and(|repo| repo.to_ascii_lowercase().contains("embedding"))
}

/// The manifest served for an embedding checkpoint: the `embed` action alone,
/// under the checkpoint's id.
#[must_use]
pub fn embedding_manifest(id: &str) -> Manifest {
    let mut m = manifest();
    m.model = id.to_string();
    m.actions.retain(|a| a.name == "embed");
    m.for_serving()
}

/// The resident for the embedding checkpoint at `weights` (a file or a
/// downloaded directory) with its tokenizer, batching up to `batch` requests
/// per forward. Its manifest states the vector width and the longest input
/// from the checkpoint's configuration, and its card names the weights by
/// revision and digest. A checkpoint whose configuration or tokenizer does not
/// open is served one request at a time, and the request reports why.
#[must_use]
pub fn embedding_resident(weights: &str, card: &ModelCard, tokenizer: Option<&str>, batch: u32) -> Arc<dyn ResidentModel> {
    let provider = QwenProvider::new().with_defaults(Some(weights.to_string()), tokenizer.map(str::to_string));
    let identity = llmserve::adapter_release::WeightsDigest::new(weights);
    identity.warm();
    let mut served = embedding_manifest(&card.id);
    let cfg = match qwen3::checkpoint_config(weights) {
        Ok(cfg) => {
            served = served.with_embedding_dim(u64::from(cfg.d_model)).with_max_context_tokens(u64::from(cfg.block_size));
            Some(cfg)
        }
        Err(e) => {
            eprintln!("brain: {}: the checkpoint's configuration did not open, so its card states no embedding_dim ({e})", card.id);
            None
        }
    };
    let single_identity = identity.clone();
    let single = ProviderResident::stateless_with_manifest(Arc::new(provider), served.clone()).with_weights_identity(move || single_identity.identity());
    let tok = match tokenizer.map(QwenBpe::from_file) {
        Some(Ok(tok)) => Some(Arc::new(tok)),
        Some(Err(e)) => {
            eprintln!("brain: {}: the tokenizer did not open, so requests are not batched ({e})", card.id);
            None
        }
        None => None,
    };
    let (Some(cfg), Some(tok)) = (cfg, tok) else { return Arc::new(single) };
    let spec = served.actions.iter().find(|a| a.name == "embed").cloned().expect("the served manifest is the embed action");
    Arc::new(QwenEmbedResident { manifest: served, spec, weights: weights.to_string(), tok, cfg, batch: batch.max(1), identity, single })
}

struct QwenEmbedResident {
    manifest: Manifest,
    /// The served `embed` spec every request is validated against.
    spec: ActionSpec,
    weights: String,
    tok: Arc<QwenBpe>,
    cfg: QwenConfig,
    batch: u32,
    identity: llmserve::adapter_release::WeightsDigest,
    /// The one-at-a-time decode path, for inputs not batched.
    single: ProviderResident,
}

impl QwenEmbedResident {
    /// The batched length an input of `n` tokens runs at, or `None` when it is not batched.
    fn batched_len(&self, n: usize) -> Option<u32> {
        let cap = BATCHED_MAX_TOKENS.min(self.cfg.block_size);
        let n = u32::try_from(n).ok().filter(|&n| n > 0 && n <= cap)?;
        Some(n.next_power_of_two().max(MIN_BATCHED_LEN).min(cap))
    }

    fn batched_key(key: &InstanceKey) -> Option<u32> {
        key.config.strip_prefix('t').and_then(|t| t.parse().ok())
    }
}

/// The token ids of a validated `embed` request.
fn request_ids(tok: &QwenBpe, inv: &Invocation) -> Result<Vec<u32>, String> {
    let text = embed_text(inv)?;
    let max_tokens = usize::try_from(inv.get_i64("max_tokens").unwrap_or(0)).unwrap_or(0);
    let ids = embed_ids(tok, &text, inv.get_str("instruction").filter(|s| !s.is_empty()).as_deref(), max_tokens);
    if ids.is_empty() {
        return Err("qwen embed: empty input".to_string());
    }
    Ok(ids)
}

impl ResidentModel for QwenEmbedResident {
    fn manifest(&self) -> Manifest {
        self.manifest.clone()
    }

    fn weights_identity(&self) -> residency::WeightsIdentity {
        self.identity.identity()
    }

    fn instance_key(&self, action: &str, inv: &Invocation) -> InstanceKey {
        // Tokenized on the dispatcher, so only inputs of one batched length group; a request that does not validate
        // or tokenize goes to the single path, which answers why.
        let batched = (action == "embed")
            .then(|| self.spec.validate(inv.clone()).and_then(|inv| request_ids(&self.tok, &inv)).ok())
            .flatten()
            .and_then(|ids| self.batched_len(ids.len()));
        match batched {
            Some(len) => InstanceKey::new(self.manifest.model.as_str(), format!("t{len}")),
            None => self.single.instance_key(action, inv),
        }
    }

    fn estimate(&self, key: &InstanceKey) -> MemCost {
        match Self::batched_key(key) {
            Some(len) => {
                let shard = qwen3::model::Shard::whole(self.cfg.n_layers as usize);
                MemCost::new(qwen3::footprint::estimate_vram_bytes(&self.cfg, &shard, gpu_core::select::Dtype::F32, self.batch, len, false, false), 0)
            }
            None => self.single.estimate(key),
        }
    }

    fn activate(&self, key: &InstanceKey, device: Device) -> Result<Box<dyn Instance>, String> {
        let Some(len) = Self::batched_key(key) else { return self.single.activate(key, device) };
        let embedder = residency::on_device(device, || BatchEmbedder::open(&self.weights, self.batch, len))??;
        Ok(Box::new(EmbedInstance { embedder, tok: self.tok.clone(), spec: self.spec.clone() }))
    }
}

/// One batched build: `embed` requests of at most its length, up to its rows per forward.
struct EmbedInstance {
    embedder: BatchEmbedder,
    tok: Arc<QwenBpe>,
    spec: ActionSpec,
}

impl Instance for EmbedInstance {
    fn run(&mut self, action: &str, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        self.run_batch(action, std::slice::from_ref(inv), &mut |_, p| progress(p)).pop().expect("one result per request")
    }

    fn run_batch(&mut self, action: &str, invs: &[Invocation], progress: &mut dyn FnMut(usize, Progress)) -> Vec<ActionResult> {
        let mut out: Vec<ActionResult> = invs.iter().map(|_| Err(format!("qwen embed: action '{action}' is not served by a batched build"))).collect();
        if action != "embed" {
            return out;
        }
        let mut ready: Vec<(usize, Vec<u32>)> = Vec::new();
        for (slot, inv) in invs.iter().enumerate() {
            let ids = inv.cancel.check().and_then(|()| self.spec.validate(inv.clone())).and_then(|inv| request_ids(&self.tok, &inv));
            match ids {
                Ok(ids) if ids.len() <= self.embedder.max_len() => ready.push((slot, ids)),
                Ok(ids) => out[slot] = Err(format!("qwen embed: an input of {} tokens reached a build of {} (instance key drift)", ids.len(), self.embedder.max_len())),
                Err(e) => out[slot] = Err(e),
            }
        }
        let total = ready.len().div_ceil(self.embedder.slots()) as u32;
        for (gi, group) in ready.chunks(self.embedder.slots()).enumerate() {
            let live: Vec<&(usize, Vec<u32>)> = group.iter().filter(|(slot, _)| invs[*slot].cancel.check().map_err(|e| out[*slot] = Err(e)).is_ok()).collect();
            let inputs: Vec<&[u32]> = live.iter().map(|(_, ids)| ids.as_slice()).collect();
            match self.embedder.last_states(&inputs) {
                Ok(states) => {
                    for ((slot, ids), state) in live.iter().zip(states) {
                        out[*slot] = Ok(embed_outcome(state, ids.len()));
                    }
                }
                Err(e) => live.iter().for_each(|(slot, _)| out[*slot] = Err(e.clone())),
            }
            let step = Progress::step(gi as u32 + 1, total, format!("batch {}/{total}", gi + 1));
            group.iter().for_each(|(slot, _)| progress(*slot, step.clone()));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_repository_named_embedding_is_an_embedding_checkpoint() {
        assert!(is_embedding_id("Qwen/Qwen3-Embedding-0.6B"));
        assert!(!is_embedding_id("Qwen/Qwen3-0.6B"));
        assert!(!is_embedding_id("Embedding-Labs/chat-model"));
    }

    #[test]
    fn the_served_manifest_is_the_embed_action_alone_under_the_checkpoints_id() {
        let m = embedding_manifest("Qwen/Qwen3-Embedding-0.6B");
        assert_eq!(m.model, "Qwen/Qwen3-Embedding-0.6B");
        let names: Vec<&str> = m.actions.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, ["embed"]);
        assert!(m.actions[0].params.iter().any(|p| p.name == "text"));
        assert!(
            m.actions[0].params.iter().all(|p| p.name != "weights"),
            "the checkpoint path is the host's, not the caller's"
        );
    }
}
