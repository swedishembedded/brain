// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for seeing what a language model learns while it pretrains for its
// clients. If your team needs expertise in mechanistic measurement of transformer models then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Qwen3's [`ProbeSeams`]: one recorded forward of the current batch with every layer's attention queries and keys
//! (after the QK norm, RoPE and any query factor: what the attention kernels read), its MLP hidden activations (the
//! down projection's input) and the residual stream at every boundary read back, and the final norm and LM head the
//! logit lens applies. Nothing in the training forward changes: the reads hook the same recorded passes
//! [`model::editing::EditSeams::capture`] does.
//!
//! Every layer shares one set of temporaries (a layer overwrites the previous one's), so a layer's queries, keys and
//! hidden activations are read right after its own segment is submitted; the residual stream keeps a buffer per
//! boundary and is read once the forward has run. A batch the build trims (fewer rows or positions than the block)
//! is read in its computed layout and placed back into the block's, the uncomputed positions zero.

use model::probes::{Capture, Lens, ProbeGeometry, ProbeSeams};

use super::{Qwen, SegmentEdge};

impl Qwen {
    fn refuse_probe(&self) -> Result<(), String> {
        if self.decode_only {
            return Err("qwen3: a probe capture needs a batched build; this one is decode-only".into());
        }
        if self.res_saved.is_some() {
            return Err("qwen3: a probe capture reads the residual stream, which this build keeps in a narrow format".into());
        }
        if !self.shard.is_whole(self.cfg.n_layers as usize) || self.resident.is_some() {
            return Err("qwen3: a probe capture needs every layer of the model in one build".into());
        }
        if self.hires.is_some() || self.nlsa.is_some() || self.kmask_on.get() || self.mrope.get() || !self.splice.is_empty() {
            return Err("qwen3: a probe capture reads the plain causal attention over a residual stream of model width; this build runs HiRes streams, native sparse attention, a key mask or spliced embeddings".into());
        }
        Ok(())
    }

    /// `[run_rows * run, width]` values placed into `[b * t, width]`, the uncomputed positions zero.
    fn block_of(&self, computed: Vec<f32>, width: usize) -> Vec<f32> {
        let (b, t, rows, run) = (self.b as usize, self.t as usize, self.batch_run() as usize, self.run_len() as usize);
        if rows == b && run == t {
            return computed;
        }
        let mut out = vec![0.0; b * t * width];
        for r in 0..rows {
            out[r * t * width..(r * t + run) * width].copy_from_slice(&computed[r * run * width..(r + 1) * run * width]);
        }
        out
    }
}

impl ProbeSeams for Qwen {
    fn probe_geometry(&self) -> Result<ProbeGeometry, String> {
        self.refuse_probe()?;
        let c = &self.cfg;
        Ok(ProbeGeometry {
            layers: c.n_layers as usize,
            width: c.d_model as usize,
            heads: c.n_heads as usize,
            kv_heads: c.n_kv_heads as usize,
            head_dim: c.head_dim as usize,
            mlp_width: c.d_ff as usize,
            score_scale: 1.0 / f64::from(c.head_dim).sqrt(),
        })
    }

    fn capture_probe(&self) -> Result<Capture, String> {
        self.refuse_probe()?;
        let layers = self.cfg.n_layers as usize;
        let n = (self.batch_run() * self.run_len()) as usize;
        let (d, hq, hkv, ff) = (self.cfg.d_model as usize, self.cfg.q_dim() as usize, self.cfg.kv_dim() as usize, self.cfg.d_ff as usize);
        let mut queries = vec![Vec::new(); layers];
        let mut keys = vec![Vec::new(); layers];
        let mut mlp_hidden = vec![Vec::new(); layers];
        let tape = if self.whole_block() { None } else { Some(self.run_tape(self.batch_run(), self.run_len(), None)) };
        let fwd = tape.as_ref().map_or(&self.fwd_steps, |t| &t.0);
        fwd.submit_hooked(&self.gpu, &mut |edge| {
            let SegmentEdge::After(layer) = edge else { return };
            if layer >= layers {
                return;
            }
            let lb = &self.layers[layer];
            // Without the QK norm the projections are rotated in place, so the routed buffers are the pre-norm ones.
            let (q, k) = if self.cfg.qk_norm { (&lb.q, &lb.k) } else { (&lb.q_pre, &lb.k_pre) };
            queries[layer] = self.gpu.read(q, n * hq);
            keys[layer] = self.gpu.read(k, n * hkv);
            mlp_hidden[layer] = self.gpu.read(&lb.h, n * ff);
        });
        if queries.iter().any(Vec::is_empty) {
            return Err("qwen3: the recorded forward did not stop after every layer, so a layer's captures were overwritten".into());
        }
        let residuals = (0..=layers).map(|b| self.block_of(self.gpu.read(&self.res[b], n * d), d)).collect();
        Ok(Capture {
            rows: self.b as usize,
            t: self.t as usize,
            residuals,
            queries: queries.into_iter().map(|q| self.block_of(q, hq)).collect(),
            keys: keys.into_iter().map(|k| self.block_of(k, hkv)).collect(),
            mlp_hidden: mlp_hidden.into_iter().map(|h| self.block_of(h, ff)).collect(),
        })
    }

    fn lens(&self) -> Result<Lens, String> {
        self.refuse_probe()?;
        if self.logit_scale.is_some() {
            return Err("qwen3: the logit lens applies the plain head; this build scales its logits".into());
        }
        Ok(Lens {
            norm_gain: self.read_weight("norm.weight"),
            eps: f64::from(self.cfg.rms_eps),
            head: self.read_weight(self.cfg.head_weight()),
            vocab: self.cfg.vocab as usize,
            logit_scale: 1.0,
        })
    }
}
