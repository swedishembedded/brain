// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! LFM2.5-Encoder behind the residency `Executor` - what makes the generic
//! D-Bus interface (`Run`/`Subscribe`, fd blobs) and the scheduler serve the
//! encoder with true concurrent batching.
//!
//! Concurrency shape (an encoder is one-shot — no KV continuation):
//! - **Tokenization runs on the dispatcher** (inside `instance_key`, off the
//!   device lane), so lane time is pure forward — the cheap pipelining that
//!   actually matters here; the heavy stage is one GPU forward.
//! - The instance key is the **exact token length**: equal-length requests
//!   share one built graph and batch into a TRUE batched forward (`b` slots,
//!   the tail chunk padded by REPEATING the last sequence, YOLO-style —
//!   sound under bidirectional attention, unlike token padding, which is NOT
//!   and is deliberately absent until zeroed-pad-states + kmask land).
//! - Different lengths build different instances; the LRU/budget machinery
//!   swaps them like any other resident.

use std::sync::Arc;

use capability::{ActionResult, Invocation, Manifest, Progress};
use checkpoint::st::ModelCard;
use data::qwen_tokenizer::QwenBpe;
use data::tokenizer::Tokenizer;
use residency::supervised::{HostSpec, HostedFamily};
use residency::{Device, Instance, InstanceKey, MemCost, ResidentModel};
use serde_json::{json, Value};

use lfm2::model::Lfm;

/// Attention-slab budget per forward (chunk 2048 at T=8192, H=16).
const SLAB_BUDGET: u64 = 512 << 20;
/// Probe capacity for fill_mask (masks per request).
const PROBE_CAP: u32 = 64;

/// Batched-forward slots per instance when the operator names none.
pub const DEFAULT_BATCH: u32 = 2;

/// The family name worker hosting knows LFM2.5 encoders by
/// (`brain serve --worker-hosted lfm`).
pub const FAMILY: &str = "lfm";

/// How a worker rebuilds an LFM2.5 encoder: from the id, weights, tokenizer
/// and batch its [`LfmResident::host_spec`] carries. Rebuilding reads the
/// tokenizer (and a downloaded directory's config), never the weights; the
/// worker reads those when it activates the resident on its card.
pub fn hosted() -> HostedFamily {
    HostedFamily { name: FAMILY, open: |args| open_hosted(args).map(residency::supervised::HostedModel::new) }
}

fn open_hosted(args: &Value) -> Result<Arc<dyn ResidentModel>, String> {
    let map = args.as_object().ok_or("an LFM2.5 host spec is not an object")?;
    if let Some(k) = map.keys().find(|k| !matches!(k.as_str(), "id" | "weights" | "tokenizer" | "batch")) {
        return Err(format!("an LFM2.5 host spec has an unknown field {k:?}"));
    }
    let text = |k: &str| map.get(k).and_then(Value::as_str).ok_or_else(|| format!("an LFM2.5 host spec has no {k}"));
    let batch = map.get("batch").and_then(Value::as_u64).and_then(|b| u32::try_from(b).ok()).ok_or("an LFM2.5 host spec has no batch")?;
    let card = ModelCard::new(text("id")?, FAMILY);
    Ok(Arc::new(LfmResident::from_card(text("weights")?, &card, Some(text("tokenizer")?), batch)?))
}

pub struct LfmResident {
    /// Catalog id (the model-card id): the manifest/instance-key key.
    id: String,
    weights: String,
    tokenizer_path: String,
    tok: Arc<QwenBpe>,
    /// Batched-forward slots per instance (`--max-batch`, default [`DEFAULT_BATCH`]).
    batch: u32,
    /// Bytes of the checkpoint (device weight footprint ≈ file size, fp32).
    weight_bytes: u64,
    /// The width of the vectors `embed` returns and the longest input it reads, from the checkpoint's configuration.
    dims: (u64, u64),
    /// The served weights' revision and digest, for the card and its fingerprint.
    identity: llmserve::adapter_release::WeightsDigest,
}

impl LfmResident {
    /// Explicit-path constructor (the perf harness builds it directly): the
    /// canonical brain/ fallback as the catalog id (see
    /// crates/modelref/src/alias.rs's module docs) -- a checkpoint named by
    /// path carries no upstream vendor/repo provenance.
    pub fn new(weights: &str, tokenizer_path: &str, batch: u32) -> Result<LfmResident, String> {
        Self::from_card(weights, &ModelCard::new("brain/lfm2", "lfm"), Some(tokenizer_path), batch)
    }

    /// Construct under the card's id. The encoder tokenizes eagerly, so a
    /// `tokenizer.json` is required (LFM embeds no vocab); `None`/empty errors.
    pub fn from_card(weights: &str, card: &ModelCard, tokenizer_path: Option<&str>, batch: u32) -> Result<LfmResident, String> {
        let tokenizer_path = tokenizer_path.filter(|t| !t.is_empty()).ok_or("lfm: a sibling tokenizer.json is required")?;
        let tok = Arc::new(QwenBpe::from_file(tokenizer_path)?);
        let batch = batch.max(1);
        // fp32 on the device: from the config for a downloaded directory (whose
        // files may be bf16), else the brain file's own size.
        let (cfg, weight_bytes) = if std::path::Path::new(weights).is_dir() {
            let cfg = std::fs::read_to_string(std::path::Path::new(weights).join("config.json")).map_err(|e| format!("lfm: {e}"))?;
            let cfg = lfm2::import::config_from_hf(&cfg)?;
            let bytes = cfg.param_list().into_iter().map(|(_, n)| n as u64 * 4).sum();
            (cfg, bytes)
        } else {
            let reader = checkpoint::weightio::WeightReader::open(weights).map_err(|e| format!("lfm: {e}"))?;
            (lfm2::config::LfmConfig::from_json(&reader.config()), std::fs::metadata(weights).map(|m| m.len()).unwrap_or(1 << 30))
        };
        let identity = llmserve::adapter_release::WeightsDigest::new(weights);
        identity.warm();
        Ok(LfmResident {
            id: card.id.clone(),
            weights: weights.to_string(),
            tokenizer_path: tokenizer_path.to_string(),
            tok,
            batch,
            weight_bytes,
            dims: (u64::from(cfg.d_model), u64::from(cfg.block_size)),
            identity,
        })
    }

    /// What a worker rebuilds this resident from ([`hosted`]).
    pub fn host_spec(&self) -> HostSpec {
        HostSpec { family: FAMILY.to_string(), args: json!({ "id": self.id, "weights": self.weights, "tokenizer": self.tokenizer_path, "batch": self.batch }) }
    }

    /// Tokenize an invocation exactly as the instance will (template prefix +
    /// text param or text blob). Errors surface at run time, not key time.
    fn ids_of(&self, inv: &Invocation) -> Option<Vec<u32>> {
        let text = match inv.get_str("text").filter(|t| !t.is_empty()) {
            Some(t) => t,
            None => String::from_utf8(inv.get_blob("text")?.bytes.clone()).ok()?,
        };
        let mut ids: Vec<u32> = self.tok.template_prefix().to_vec();
        ids.extend(self.tok.encode(&text));
        let max_tokens = inv.get_i64("max_tokens").unwrap_or(0);
        if max_tokens > 0 {
            ids.truncate(max_tokens as usize);
        }
        (!ids.is_empty()).then_some(ids)
    }
}

impl ResidentModel for LfmResident {
    fn manifest(&self) -> Manifest {
        // The model's own manifest, re-keyed to this model's catalog id so
        // variants coexist.
        let mut m = lfm2::caps::manifest().with_embedding_dim(self.dims.0).with_max_context_tokens(self.dims.1);
        m.model = self.id.clone();
        m
    }

    fn weights_identity(&self) -> residency::WeightsIdentity {
        self.identity.identity()
    }

    fn instance_key(&self, action: &str, inv: &Invocation) -> InstanceKey {
        if !lfm2::caps::BATCHED.contains(&action) {
            return InstanceKey::new(self.id.as_str(), WORKFLOW_KEY);
        }
        // Tokenize on the dispatcher; carry the length in the key so only
        // equal-length jobs group. Un-tokenizable requests share a key and
        // fail cleanly inside run().
        let len = self.ids_of(inv).map(|v| v.len()).unwrap_or(0);
        InstanceKey::new(self.id.as_str(), format!("t{len}"))
    }

    fn estimate(&self, key: &InstanceKey) -> MemCost {
        if key.config == WORKFLOW_KEY {
            // Fine-tuning holds the weights, their gradients and AdamW's two
            // moments: four copies, the dominant term at any batch.
            return MemCost::new(self.weight_bytes * 4, 0);
        }
        let t = key.config.strip_prefix('t').and_then(|s| s.parse::<u64>().ok()).unwrap_or(1024);
        let n = t * self.batch as u64;
        // Weights + the chunked regime's working set (fused qkv ~3nd, FFN ~3nf,
        // scratch ~12nd, slabs ≤ 2×SLAB_BUDGET) — a deliberate over-estimate so
        // the budget arithmetic errs toward eviction, never OOM.
        let act = n * 1024 * 4 * 30 + 2 * SLAB_BUDGET.min(1 << 30);
        MemCost::new(self.weight_bytes + act, 0)
    }

    fn activate(&self, key: &InstanceKey, device: Device) -> Result<Box<dyn Instance>, String> {
        if key.config == WORKFLOW_KEY {
            let provider = lfm2::caps::LfmProvider::new(Some(self.weights.clone()), Some(self.tokenizer_path.clone()));
            return Ok(Box::new(WorkflowInstance { provider, device }));
        }
        let t: u32 = key
            .config
            .strip_prefix('t')
            .and_then(|s| s.parse().ok())
            .filter(|&t| t > 0)
            .ok_or_else(|| format!("lfm: bad instance key '{}' (empty/untokenizable input)", key.config))?;
        // Stream weights from the mmap: peak host allocation is ~one tensor, not
        // a whole-model f32 copy on top of the device weights.
        // A downloaded directory is read as it is, through its renaming source.
        let model = if std::path::Path::new(&self.weights).is_dir() {
            let (cfg, src) = lfm2::import::open_dir(std::path::Path::new(&self.weights)).map_err(|e| format!("lfm: {e}"))?;
            residency::on_device(device, || Lfm::new_chunked(cfg, self.batch, t, &src, SLAB_BUDGET, PROBE_CAP))?
        } else {
            let reader = checkpoint::weightio::WeightReader::open(&self.weights).map_err(|e| format!("lfm: {e}"))?;
            residency::on_device(device, || Lfm::from_reader_chunked(&reader, self.batch, t, SLAB_BUDGET, PROBE_CAP))?
        };
        Ok(Box::new(LfmInstance { model, tok: self.tok.clone(), tokenizer_path: self.tokenizer_path.clone(), t, batch: self.batch as usize }))
    }
}

/// Instance key of the actions that are not batched inference: tokenizing,
/// fine-tuning, evaluation, import.
const WORKFLOW_KEY: &str = "workflow";

/// The provider's own actions, run on the device the scheduler assigned.
struct WorkflowInstance {
    provider: lfm2::caps::LfmProvider,
    device: Device,
}

impl Instance for WorkflowInstance {
    fn run(&mut self, action: &str, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        use capability::Provider;
        let act = self.provider.action(action).ok_or_else(|| format!("lfm: unknown action '{action}'"))?;
        residency::on_device(self.device, || act.run(inv, progress))?
    }
}

struct LfmInstance {
    model: Lfm,
    tok: Arc<QwenBpe>,
    tokenizer_path: String,
    t: u32,
    batch: usize,
}

impl LfmInstance {
    fn ids_of(&self, inv: &Invocation) -> Result<Vec<u32>, String> {
        let text = match inv.get_str("text").filter(|t| !t.is_empty()) {
            Some(t) => t,
            None => {
                let b = inv.get_blob("text").ok_or("lfm: provide the 'text' param or a 'text' input blob")?;
                String::from_utf8(b.bytes.clone()).map_err(|e| format!("lfm: text blob not UTF-8: {e}"))?
            }
        };
        let mut ids: Vec<u32> = self.tok.template_prefix().to_vec();
        ids.extend(self.tok.encode(&text));
        let max_tokens = inv.get_i64("max_tokens").unwrap_or(0);
        if max_tokens > 0 {
            ids.truncate(max_tokens as usize);
        }
        if ids.len() as u32 != self.t {
            return Err(format!("lfm: length {} does not match instance t{} (scheduler key drift)", ids.len(), self.t));
        }
        Ok(ids)
    }

    /// One TRUE batched forward over `jobs` (≤ batch, equal length): sequences
    /// laid out `[b_use, t]` and run at the GROUP's size (the model prebuilds a
    /// forward per group size, so a partial group never pays padding compute).
    fn forward_group(&mut self, action: &str, jobs: &[(usize, Vec<u32>, &Invocation)], out: &mut [ActionResult]) {
        let m = &self.model;
        let t = self.t as usize;
        let b_use = jobs.len() as u32;
        let mut flat: Vec<u32> = Vec::with_capacity(jobs.len() * t);
        for (_, ids, _) in jobs {
            flat.extend(ids);
        }
        m.set_tokens(&flat);

        match action {
            "fill_mask" => {
                // Probe rows across the whole [b*t] space, per job.
                let mask_id = self.tok.special_id("<|mask|>").unwrap_or(16);
                let mut rows: Vec<u32> = Vec::new();
                let mut spans: Vec<(usize, usize)> = Vec::new(); // per-job (start, count) in `rows`
                for (j, (_, ids, _)) in jobs.iter().enumerate() {
                    let start = rows.len();
                    rows.extend(ids.iter().enumerate().filter_map(|(i, &tk)| (tk == mask_id).then_some((j * t + i) as u32)));
                    spans.push((start, rows.len() - start));
                }
                if rows.len() as u32 > PROBE_CAP {
                    for (slot, _, _) in jobs {
                        out[*slot] = Err(format!("lfm fill_mask: {} masks in group > capacity {PROBE_CAP}", rows.len()));
                    }
                    return;
                }
                if rows.is_empty() {
                    for (slot, _, _) in jobs {
                        out[*slot] = Err("lfm fill_mask: no <|mask|> in the input".into());
                    }
                    return;
                }
                m.set_probe_rows(&rows);
                m.forward_group(b_use);
                let logits = m.read_probe_logits();
                let v = m.cfg.vocab as usize;
                for ((slot, _, inv), &(r0, rn)) in jobs.iter().zip(&spans) {
                    if rn == 0 {
                        out[*slot] = Err("lfm fill_mask: no <|mask|> in the input".into());
                        continue;
                    }
                    let topk = inv.get_i64("topk").unwrap_or(5).clamp(1, 64) as usize;
                    let results: Vec<serde_json::Value> = (r0..r0 + rn)
                        .map(|ri| {
                            let lrow = &logits[ri * v..(ri + 1) * v];
                            let mut idx: Vec<u32> = (0..v as u32).collect();
                            idx.sort_unstable_by(|&x, &y| lrow[y as usize].total_cmp(&lrow[x as usize]));
                            let toks: Vec<serde_json::Value> = idx[..topk]
                                .iter()
                                .map(|&id| serde_json::json!({"id": id, "token": self.tok.decode(&[id]), "logit": lrow[id as usize]}))
                                .collect();
                            serde_json::json!({"row": rows[ri] as usize % t, "tokens": toks})
                        })
                        .collect();
                    let payload = serde_json::to_vec(&results).unwrap_or_default();
                    out[*slot] = Ok(capability::Outcome::new()
                        .set("masks", serde_json::json!(rn))
                        .set("predictions", serde_json::json!(results))
                        .blob("predictions", capability::Blob::new(capability::Media::Text, payload)));
                }
            }
            "embed" => {
                m.forward_group(b_use);
                let d = m.cfg.d_model as usize;
                let hidden = m.read_hidden_rows(jobs.len() * t);
                for (j, (slot, _, _)) in jobs.iter().enumerate() {
                    let h = &hidden[j * t * d..(j + 1) * t * d];
                    let mut mean = vec![0.0f32; d];
                    for row in h.chunks_exact(d) {
                        for (mv, &x) in mean.iter_mut().zip(row) {
                            *mv += x;
                        }
                    }
                    for x in &mut mean {
                        *x /= t as f32;
                    }
                    let bytes: Vec<u8> = h.iter().flat_map(|f| f.to_le_bytes()).collect();
                    let blob = capability::Blob::new(capability::Media::Bytes, bytes)
                        .with_meta(serde_json::json!({"shape": [t, d], "dtype": "f32le"}));
                    out[*slot] = Ok(capability::Outcome::new()
                        .set("tokens", serde_json::json!(t))
                        .set("dim", serde_json::json!(d))
                        .set("mean", serde_json::json!(mean))
                        .blob("embeddings", blob));
                }
            }
            other => {
                for (slot, _, _) in jobs {
                    out[*slot] = Err(format!("lfm: unknown action {other}"));
                }
            }
        }
    }
}

impl Instance for LfmInstance {
    fn run(&mut self, action: &str, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        self.run_batch(action, std::slice::from_ref(inv), &mut |_i, p| progress(p)).pop().unwrap()
    }

    fn run_batch(&mut self, action: &str, invs: &[Invocation], progress: &mut dyn FnMut(usize, Progress)) -> Vec<ActionResult> {
        let mut out: Vec<ActionResult> = (0..invs.len()).map(|_| Err(String::new())).collect();
        // Tokenize all jobs (per-job errors stay per-job).
        let mut ready: Vec<(usize, Vec<u32>, &Invocation)> = Vec::new();
        for (slot, inv) in invs.iter().enumerate() {
            match self.ids_of(inv) {
                Ok(ids) => ready.push((slot, ids, inv)),
                Err(e) => out[slot] = Err(e),
            }
        }
        let total = ready.len().div_ceil(self.batch.max(1)) as u32;
        let groups: Vec<Vec<(usize, Vec<u32>, &Invocation)>> = {
            let mut gs = Vec::new();
            let mut it = ready.into_iter().peekable();
            while it.peek().is_some() {
                gs.push(it.by_ref().take(self.batch).collect());
            }
            gs
        };
        for (gi, group) in groups.iter().enumerate() {
            self.forward_group(action, group, &mut out);
            let msg = format!("batch {}/{total}", gi + 1);
            for i in 0..invs.len() {
                progress(i, Progress::step(gi as u32 + 1, total, msg.clone()));
            }
        }
        let _ = &self.tokenizer_path; // key identity; kept for diagnostics
        out
    }
}
