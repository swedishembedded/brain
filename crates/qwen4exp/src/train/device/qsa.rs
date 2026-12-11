// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for training sparse attention whose read is chosen by a learned indexer on
// accelerators for its clients. If your team needs expertise in budgeted attention and its device backward then you
// can procure our services by sending an email to info@swedishembedded.com.

//! The Qwen Sparse Attention token mixer of one sequence on the device, forward and backward given its selection
//! ([`crate::train`]'s `qsa` math):
//!
//! ```text
//! q_full = q_proj(x), per head [query | gate];  q = rope(rms(query; 1 + q_norm));  k = rope(rms(k_proj(x); 1 + k_norm))
//! out    = o_proj(native sparse attention over the selection(q, k, v_proj(x)) * sigmoid(gate))
//! ```
//!
//! The norms are `rmsnorm_streams` over head rows, the rotation `rope2d_partial` (its inverse, with `sign = -1`, is
//! the backward), the attention `model::lsa::native` (`lsa_native_fwd` and its two backward halves: 256-wide heads, at
//! most eight query heads per KV head; workgroup-barrier kernels, so not on the CPU JIT) over the selection packed by
//! `NativeShape::pack`, and the sigmoid gate `glu` over the per-head `[attention | gate]` rows the doubled `q_proj`
//! already lays out (its backward `glu_bwd` writes the gate's gradient where `q_proj`'s input gradient wants it).
//!
//! The selection is the indexer's, made on the host from the layer input (`crate::train::qsa::index_selection`, the
//! serving cache's code; the indexer is frozen), or replayed.

use gpu_core::{f, DeviceBuffer, Step};
use model::lsa::native::{NativeBackward, NativeKernels, NativeShape};
use model::lsa::Selection;
use model::rope_scaling::base_inv_freq;
use model::rope_table::inv_freq_rows;

use super::DeviceTrainer;

/// What a layer's forward keeps.
pub(crate) struct QsaActs {
    selection: Selection,
    native: NativeShape,
    index: DeviceBuffer,
    cos: DeviceBuffer,
    sin: DeviceBuffer,
    query: DeviceBuffer,
    kr: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    ctx: DeviceBuffer,
    stats: DeviceBuffer,
    /// Per head `[attention | gate]`, the gate's input.
    glu_in: DeviceBuffer,
    gated: DeviceBuffer,
}

impl QsaActs {
    pub(crate) fn selection(&self) -> &Selection {
        &self.selection
    }
}

fn name(layer: usize, leaf: &str) -> String {
    format!("blocks.{layer}.self_attn.{leaf}")
}

struct Kernels {
    native: NativeKernels,
    rope: usize,
    glu: usize,
    glu_bwd: usize,
}

impl Kernels {
    fn resolve(t: &DeviceTrainer) -> Kernels {
        let k = |n: &str| model::block::kernel_slot(&t.g, n);
        Kernels { native: NativeKernels { fwd: k("lsa_native_fwd"), bwd_dq: k("lsa_native_bwd_dq"), bwd_dkv: k("lsa_native_bwd_dkv") }, rope: k("rope2d_partial"), glu: k("glu"), glu_bwd: k("glu_bwd") }
    }
}

/// Rotates the first `2 * half` channels of every `head_dim`-wide head of `buf [rows, heads * head_dim]` in place by
/// the table rows (`sign = -1`: the inverse rotation, the backward).
fn rope(t: &DeviceTrainer, k: &Kernels, buf: &DeviceBuffer, (cos, sin): (&DeviceBuffer, &DeviceBuffer), rows: u32, heads: u32, sign: f32) -> Step {
    let (hd, half) = (t.text.head_dim as u32, (t.text.rotary_dim() / 2) as u32);
    t.g.step(k.rope, &[buf, cos, sin], &[rows, heads, half, heads * hd, 0, rows, f(sign), hd], rows * heads * half)
}

/// The mixer output `[rows, hidden]` of decoder layer `layer` for its input `x [rows, hidden]` at positions
/// `0..rows`, attending `replay`'s selection when given, else the indexer's.
pub(crate) fn forward(t: &DeviceTrainer, layer: usize, x: &DeviceBuffer, rows: u32, replay: Option<&Selection>) -> Result<(DeviceBuffer, QsaActs), String> {
    let sh = crate::train::qsa::shape(&t.text);
    sh.validate()?;
    let k = Kernels::resolve(t);
    let (d, n) = (t.text.hidden_size, rows as usize);
    let (heads, kvh, hd) = (sh.heads as u32, sh.kv_heads as u32, sh.head_dim as u32);
    let table = inv_freq_rows(&base_inv_freq(t.text.rotary_dim() as u32, t.text.rope.theta as f32), 0, n);
    let selection = match replay {
        Some(s) if s.rows() == n => s.clone(),
        Some(s) => return Err(format!("qsa layer {layer}: a replayed selection of {} rows for {n} tokens", s.rows())),
        None => {
            let host = t.g.read(x, n * d);
            let weight = |leaf: &str| t.indexer.get(&name(layer, leaf)).cloned().ok_or_else(|| format!("qwen4exp device trainer: no indexer tensor {}", name(layer, leaf)));
            crate::train::qsa::index_selection(&sh, &weight, &host, d, &table.cos, &table.sin)?
        }
    };
    let native = NativeShape { b: 1, t: rows, n_heads: heads, n_kv_heads: kvh, head_dim: hd, width: selection.width as u32 };
    let words = native.pack(std::slice::from_ref(&selection))?;
    let index = t.g.storage(words.len() as u64);
    t.g.write(&index, &words);
    let (cos, sin) = (t.g.storage_init("qsa_train_cos", &table.cos), t.g.storage_init("qsa_train_sin", &table.sin));

    let mut s = Vec::new();
    let q_full = t.lin(&mut s, &name(layer, "q_proj.weight"), x, rows);
    let query = t.g.storage(u64::from(rows * heads * hd));
    s.push(t.copy_rows(&q_full, &query, rows * heads, hd, (2 * hd, 0), (hd, 0)));
    let q_gain = t.gain(&mut s, &name(layer, "q_norm.weight"));
    let (q, step) = t.rms_streams(&query, &q_gain, rows * heads, 1, hd);
    s.push(step);
    s.push(rope(t, &k, &q, (&cos, &sin), rows, heads, 1.0));
    let kr = t.lin(&mut s, &name(layer, "k_proj.weight"), x, rows);
    let k_gain = t.gain(&mut s, &name(layer, "k_norm.weight"));
    let (kk, step) = t.rms_streams(&kr, &k_gain, rows * kvh, 1, hd);
    s.push(step);
    s.push(rope(t, &k, &kk, (&cos, &sin), rows, kvh, 1.0));
    let v = t.lin(&mut s, &name(layer, "v_proj.weight"), x, rows);
    let ctx = t.g.storage(u64::from(rows * heads * hd));
    let stats = t.g.storage(native.stats_words());
    s.push(native.forward(&t.g, &k.native, &q, &kk, &v, &index, &ctx, &stats)?);
    let glu_in = t.g.storage(u64::from(rows * 2 * heads * hd));
    s.push(t.copy_rows(&q_full, &glu_in, rows * heads, hd, (2 * hd, hd), (2 * hd, hd)));
    s.push(t.copy_rows(&ctx, &glu_in, rows * heads, hd, (hd, 0), (2 * hd, 0)));
    let gated = t.g.storage(u64::from(rows * heads * hd));
    s.push(t.g.step(k.glu, &[&glu_in, &gated], &[rows * heads, hd, 1], rows * heads * hd));
    let out = t.lin(&mut s, &name(layer, "o_proj.weight"), &gated, rows);
    t.g.submit(&[], &s);
    Ok((out, QsaActs { selection, native, index, cos, sin, query, kr, q, k: kk, v, ctx, stats, glu_in, gated }))
}

/// The backward of [`forward`] given its selection for `dout [rows, hidden]`: the input gradient; every trained
/// weight's gradient added. The indexer is not in the derivative.
pub(crate) fn backward(t: &DeviceTrainer, layer: usize, a: &QsaActs, x: &DeviceBuffer, dout: &DeviceBuffer, rows: u32) -> Result<DeviceBuffer, String> {
    let sh = crate::train::qsa::shape(&t.text);
    let k = Kernels::resolve(t);
    let (heads, kvh, hd) = (sh.heads as u32, sh.kv_heads as u32, sh.head_dim as u32);
    let mut s = Vec::new();
    let dgated = t.g.storage(u64::from(rows * heads * hd));
    t.lin_bwd(&mut s, &name(layer, "o_proj.weight"), &a.gated, dout, rows, Some((&dgated, false)));
    // Per head [d attention | d gate]: the gate half is already q_proj's input gradient for the gate rows.
    let dq_full = t.g.storage(u64::from(rows * 2 * heads * hd));
    s.push(t.g.step(k.glu_bwd, &[&dgated, &a.glu_in, &dq_full], &[rows * heads, hd, 1], rows * heads * hd));
    let dctx = t.g.storage(u64::from(rows * heads * hd));
    s.push(t.copy_rows(&dq_full, &dctx, rows * heads, hd, (2 * hd, 0), (hd, 0)));
    let (dq, dk, dv) = (t.g.storage(u64::from(rows * heads * hd)), t.g.storage(u64::from(rows * kvh * hd)), t.g.storage(u64::from(rows * kvh * hd)));
    let b = NativeBackward { q: &a.q, k: &a.k, v: &a.v, ctx: &a.ctx, d_ctx: &dctx, index: &a.index, stats: &a.stats, d_q: &dq, d_k: &dk, d_v: &dv };
    s.extend(a.native.backward(&t.g, &k.native, &b)?);
    s.push(rope(t, &k, &dq, (&a.cos, &a.sin), rows, heads, -1.0));
    s.push(rope(t, &k, &dk, (&a.cos, &a.sin), rows, kvh, -1.0));
    let (qn, kn) = (name(layer, "q_norm.weight"), name(layer, "k_norm.weight"));
    let q_gain = t.gain(&mut s, &qn);
    let dquery = t.rms_streams_bwd(&mut s, &qn, &a.query, &q_gain, &dq, rows * heads, 1, hd);
    let k_gain = t.gain(&mut s, &kn);
    let dkr = t.rms_streams_bwd(&mut s, &kn, &a.kr, &k_gain, &dk, rows * kvh, 1, hd);
    s.push(t.copy_rows(&dquery, &dq_full, rows * heads, hd, (hd, 0), (2 * hd, 0)));
    let dx = t.g.storage(u64::from(rows) * t.text.hidden_size as u64);
    t.lin_bwd(&mut s, &name(layer, "q_proj.weight"), x, &dq_full, rows, Some((&dx, false)));
    t.lin_bwd(&mut s, &name(layer, "k_proj.weight"), x, &dkr, rows, Some((&dx, true)));
    t.lin_bwd(&mut s, &name(layer, "v_proj.weight"), x, &dv, rows, Some((&dx, true)));
    t.g.submit(&[], &s);
    Ok(dx)
}
