// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for speculative decoding with a model's own multi-token-prediction head
// for its clients. If your team needs expertise in model porting and inference engineering then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The MTP head's forward on the host (llama.cpp's `graph_mtp`), for a catch-up chunk or one draft step.
//!
//! The block is the decoder's own layer code ([`crate::layer`]) run as decoder layer `num_hidden_layers` (llama.cpp's
//! `blk.<layers>` index, and the index its tensors are traced under) over a view of the weights that serves the
//! head's `mtp.blocks.0.*` tensors under that layer's names. The fusion in front of it and the head's final mixer are
//! here. The head's state is its QSA cache, one row per position of the sequence: the caller runs every position the
//! target has run through the head too (its catch-up), so the head's next position is the target's.

use checkpoint::TensorSource;
use gpu_core::select::Dtype;
use gpu_core::Gpu;
use model::gated_residual::Shape;
use model::hostmath::{linear_rows, rmsnorm_rows};
use model::qsa::QsaCache;

use crate::config::{LayerType, TextConfig};
use crate::gdn_layer::GdnGeometry;
use crate::layer::{LayerState, Layers, ResidualWeights};
use crate::moe_layer::MoeGeometry;
use crate::qsa_layer::QsaGeometry;
use crate::trace::Trace;
use crate::weights::{Run, Weights};

/// One sequence's state in the head: the block's QSA cache.
pub struct MtpState {
    block: LayerState,
}

impl MtpState {
    /// Positions the head has run.
    pub fn len(&self) -> usize {
        self.cache().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The block's QSA cache.
    pub fn cache(&self) -> &QsaCache {
        self.block.qsa().expect("the MTP block is a QSA layer")
    }
}

impl Clone for MtpState {
    fn clone(&self) -> MtpState {
        MtpState { block: LayerState::Qsa { cache: self.cache().clone(), ple: None } }
    }
}

/// What one call of the head produced.
pub struct MtpStep {
    /// `[rows, vocab]`: row `r` scores the token after `tokens[r]`.
    pub logits: Vec<f32>,
    /// `[rows, hc * hidden]`: the block's output streams, the `h` of the next chained draft step.
    pub hidden: Vec<f32>,
}

/// The head of a Qwen4 text configuration, running on one device.
pub struct MtpHead {
    gpu: Gpu,
    layers: Layers,
    /// The decoder index the block runs as: the decoder's depth.
    block: usize,
}

/// The weights `inner` serves, with the head's block (`mtp.blocks.0.*`) also under decoder layer `block`'s names, so the
/// decoder's own layer code (host and device) runs it. Its stored form is renamed the same way, so a device load keeps
/// every tensor's stored encoding.
pub(crate) struct BlockView<'a> {
    inner: &'a dyn Weights,
    prefix: String,
}

impl<'a> BlockView<'a> {
    /// `inner` with `mtp.blocks.0.*` also served as `blocks.<block>.*`.
    pub(crate) fn new(inner: &'a dyn Weights, block: usize) -> BlockView<'a> {
        BlockView { inner, prefix: format!("blocks.{block}.") }
    }

    fn name(&self, name: &str) -> String {
        rename(&self.prefix, name)
    }
}

/// `name` under decoder layer `prefix` (`blocks.<n>.`) as the head's block tensor, any other name as it is.
fn rename(prefix: &str, name: &str) -> String {
    match name.strip_prefix(prefix) {
        Some(leaf) => format!("mtp.blocks.0.{leaf}"),
        None => name.to_string(),
    }
}

impl Weights for BlockView<'_> {
    fn numel(&self, name: &str) -> Result<u64, String> {
        self.inner.numel(&self.name(name))
    }

    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
        self.inner.read(&self.name(name), start, len)
    }

    fn ple_rows(&self, layer: usize, _rows: &[u64]) -> Result<Vec<f32>, String> {
        Err(format!("the MTP head reads no N-gram table (asked for layer {layer})"))
    }

    fn stored(&self) -> Option<Box<dyn TensorSource + '_>> {
        Some(Box::new(RenamedSource { inner: self.inner.stored()?, prefix: self.prefix.clone() }))
    }

    fn stored_tier(&self, name: &str) -> Result<Dtype, String> {
        self.inner.stored_tier(&self.name(name))
    }
}

/// A stored view read under [`BlockView`]'s names: every read forwarded under the head's own name.
struct RenamedSource<'a> {
    inner: Box<dyn TensorSource + 'a>,
    prefix: String,
}

impl TensorSource for RenamedSource<'_> {
    fn with_tensor(&self, name: &str, f: &mut dyn FnMut(&[f32])) -> bool {
        TensorSource::with_tensor(&*self.inner, &rename(&self.prefix, name), f)
    }
    fn raw_words(&self, name: &str) -> Option<&[u32]> {
        self.inner.raw_words(&rename(&self.prefix, name))
    }
    fn with_tensor_chunks(&self, name: &str, max_elems: usize, f: &mut dyn FnMut(u64, &[f32])) -> bool {
        self.inner.with_tensor_chunks(&rename(&self.prefix, name), max_elems, f)
    }
    fn with_tensor_range(&self, name: &str, start: usize, len: usize, f: &mut dyn FnMut(&[f32])) -> bool {
        TensorSource::with_tensor_range(&*self.inner, &rename(&self.prefix, name), start, len, f)
    }
    fn with_tensor_u32_chunks(&self, name: &str, max_elems: usize, f: &mut dyn FnMut(u64, &[u32])) -> bool {
        self.inner.with_tensor_u32_chunks(&rename(&self.prefix, name), max_elems, f)
    }
    fn numel(&self, name: &str) -> Option<usize> {
        self.inner.numel(&rename(&self.prefix, name))
    }
    fn raw_blocks(&self, name: &str) -> Option<(checkpoint::gguf::BlockLayout, std::borrow::Cow<'_, [u8]>)> {
        self.inner.raw_blocks(&rename(&self.prefix, name))
    }
    fn raw_block_layout(&self, name: &str) -> Option<checkpoint::gguf::BlockLayout> {
        self.inner.raw_block_layout(&rename(&self.prefix, name))
    }
    fn advise_drop(&self, name: &str) {
        self.inner.advise_drop(&rename(&self.prefix, name))
    }
    fn packed_descriptor(&self, name: &str) -> Option<checkpoint::packed::TensorDescriptor> {
        self.inner.packed_descriptor(&rename(&self.prefix, name))
    }
    fn load_packed(&self, names: &[&str], req: &checkpoint::packed::LoadRequest<'_>, sink: &mut dyn checkpoint::packed::TensorSink) -> Result<Option<checkpoint::packed::LoadReport>, String> {
        let renamed: Vec<String> = names.iter().map(|n| rename(&self.prefix, n)).collect();
        self.inner.load_packed(&renamed.iter().map(String::as_str).collect::<Vec<_>>(), req, sink)
    }
}

/// Refuses a head llama.cpp's graph does not describe: anything but one hybrid full-attention block that shares the
/// target's embedding, head and rotary base.
pub(crate) fn check_layout(text: &TextConfig) -> Result<(), String> {
    let m = &text.mtp;
    if !m.hybrid || m.layer_types != [LayerType::FullAttention] {
        return Err(format!("qwen4exp mtp: one hybrid full-attention block is the known layout, got hybrid {} and {:?}", m.hybrid, m.layer_types));
    }
    if m.use_dedicated_embeddings {
        return Err("qwen4exp mtp: a head with dedicated embeddings has no known layout".into());
    }
    // llama.cpp builds the block with the model's rotary base; a head with another one is a different model.
    if m.rope_theta != text.rope.theta {
        return Err(format!("qwen4exp mtp: rope_theta {} differs from the model's {}", m.rope_theta, text.rope.theta));
    }
    Ok(())
}

impl MtpHead {
    /// The head `text` describes, on `gpu`, whose pipeline list must hold [`crate::model::pipelines`]; a head
    /// [`check_layout`] refuses is refused.
    pub fn new(gpu: Gpu, text: &TextConfig) -> Result<MtpHead, String> {
        if let Some((name, _)) = crate::model::pipelines().into_iter().find(|(name, _)| gpu.kernel_index(name).is_none()) {
            return Err(format!("qwen4exp mtp: kernel {name} is not in the device's pipeline list"));
        }
        check_layout(text)?;
        let residual = Shape { hc: text.hc.count, d: text.hidden_size, rank: text.hc.lowrank, eps: text.rms_norm_eps };
        let layers = Layers { residual, gdn: GdnGeometry::new(text, &gpu), qsa: QsaGeometry::new(text)?, moe: MoeGeometry::new(text, &gpu), text: text.clone() };
        Ok(MtpHead { gpu, layers, block: text.num_hidden_layers })
    }

    pub fn text(&self) -> &TextConfig {
        &self.layers.text
    }

    /// The state of a sequence the head has seen nothing of.
    pub fn fresh_state(&self) -> MtpState {
        MtpState { block: LayerState::Qsa { cache: QsaCache::new(), ple: None } }
    }

    /// The head over `tokens` (`x_p` for consecutive positions `p` starting at `state.len()`) paired with `hidden
    /// [rows, hc * hidden]` (`h_{p-1}` of each), reading its parameters, the embedding and the head from `w`; advances
    /// `state`. Every stage is recorded in `trace` when it is on (the block under `layers.<num_hidden_layers>.*`).
    pub fn forward(&self, w: &dyn Weights, state: &mut MtpState, tokens: &[u32], hidden: &[f32], trace: &mut Trace) -> Result<MtpStep, String> {
        let text = self.text();
        let (d, hc, vocab) = (text.hidden_size, text.hc.count, text.vocab_size);
        let (rows, eps) = (tokens.len(), text.rms_norm_eps as f32);
        if rows == 0 {
            return Err("qwen4exp mtp: no tokens to run".into());
        }
        if hidden.len() != rows * hc * d {
            return Err(format!("qwen4exp mtp: {} hidden values for {rows} tokens of {hc} streams of {d}", hidden.len()));
        }
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(format!("qwen4exp mtp: token id {t} is outside the {vocab}-token vocabulary"));
        }
        trace.put(|| "mtp.tokens".into(), &tokens.iter().map(|&t| t as f32).collect::<Vec<_>>());
        trace.put(|| "mtp.hidden".into(), hidden);

        let param = |leaf: &str| w.tensor(&format!("mtp.{leaf}.weight"));
        let mut embedded = Vec::with_capacity(rows * d);
        for &t in tokens {
            embedded.extend(w.read("tok.weight", t as u64 * d as u64, d as u64)?);
        }
        let e = rmsnorm_rows(&embedded, &param("pre_fc_norm_embedding")?, rows, d, eps);
        let n = rmsnorm_rows(hidden, &param("pre_fc_norm_hidden")?, rows, hc * d, eps);
        trace.put(|| "mtp.pre_fc_norm_embedding.out".into(), &e);
        trace.put(|| "mtp.pre_fc_norm_hidden.out".into(), &n);
        let from_embedding = linear_rows(&e, &param("fc_embedding")?, rows, d, d);
        let mut x = linear_rows(&n, &param("fc_hidden")?, rows * hc, d, d);
        for (stream, row) in x.chunks_exact_mut(d).enumerate() {
            row.iter_mut().zip(&from_embedding[stream / hc * d..][..d]).for_each(|(x, e)| *x += e);
        }
        trace.put(|| "mtp.fc.out".into(), &x);

        let view = BlockView::new(w, self.block);
        self.layers.forward(Run { g: &self.gpu, w: &view }, self.block, &mut state.block, tokens, &mut x, None, trace)?;

        let mixer = ResidualWeights::read(w, "mtp.hyper_connection_mixer", false)?;
        let read = mixer.mixer(self.layers.residual)?.forward(&x, rows)?;
        trace.put(|| "mtp.hyper_connection_mixer.in".into(), &x);
        trace.put(|| "mtp.hyper_connection_mixer.hc_norm.out".into(), &read.saved.normed);
        trace.put(|| "mtp.hyper_connection_mixer.read".into(), &read.read);
        let logits = crate::model::lm_head(w, text, &read.read)?;
        trace.put(|| "mtp.logits".into(), &logits);
        Ok(MtpStep { logits, hidden: x })
    }
}
