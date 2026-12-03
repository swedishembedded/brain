// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The Z-Image single-stream transformer block as a recorded brain kernel graph.
//!
//! Mirrors diffusers `ZImageTransformerBlock.forward` (single-stream, global
//! modulation): a double-RMSNorm sandwich per sub-block with adaLN scale on the
//! pre-norm and adaLN gate on the post-norm, QK-normalized attention with
//! multi-axis interleaved RoPE, and a SwiGLU MLP. adaLN scale/gate are folded
//! into the four RMSNorm weights on the host (`rmsnorm(x,w)·scale =
//! rmsnorm(x,w·scale)`, `gate·rmsnorm(y,w)=rmsnorm(y,w·gate)`), so no scale/gate
//! kernels are needed.
//!
//! The step-builder ([`build_block_steps`]) and resident weights ([`BlockWeights`])
//! are shared: [`ZImageBlock`] owns a device and runs one block (the parity
//! reference), while the device-resident chain (`crate::dev`) uploads every
//! block's weights once and records the whole stack into one graph.

use std::collections::HashMap;

use gpu_core::select::Dtype;
use gpu_core::{f, DeviceBuffer, Gpu, Step};
use model::block::GemmVariants;
use model::dispatch::LoraW;
use model::lora::RuntimeLora;
use model::ops::{Act, Ops, Weight};

/// Z-Image RMSNorm epsilon (diffusers `norm_eps` / attention `eps`).
pub(crate) const EPS: f32 = 1e-5;

// Kernel-table indices (order matches KERNELS).
pub(crate) const K_RMSNORM: usize = 0;
pub(crate) const K_MATMUL: usize = 1;
pub(crate) const K_ROPE: usize = 2;
pub(crate) const K_PACK: usize = 3;
pub(crate) const K_SCORES: usize = 4;
pub(crate) const K_SOFTMAX: usize = 5;
pub(crate) const K_APPLY: usize = 6;
pub(crate) const K_SILU_MUL: usize = 7;
pub(crate) const K_ADD2: usize = 8;
pub(crate) const K_MATMUL_REG3: usize = 9;
pub(crate) const K_FLASH: usize = 10;
pub(crate) const K_FLASH_SPLIT: usize = 11;
/// The register-tiled flash pair, appended so every index above is unchanged.
pub(crate) const K_FLASH_REG: usize = 12;
pub(crate) const K_FLASH_REG2: usize = 13;
/// The epilogue of a runtime LoRA correction, `out += (A·x)·Bt` (see [`model::dispatch::lora_rows_off`]).
pub(crate) const K_LORA_DELTA: usize = 14;

/// The kernels this crate dispatches by index (the `K_*` constants name their positions). [`KERNELS`] is this
/// table followed by the shared façade's set.
const INDEXED_KERNELS: [(&str, &str); 15] = [
    ("rmsnorm", kernels::RMSNORM),
    ("matmul", kernels::MATMUL),
    ("rope_interleave_table", kernels::ROPE_INTERLEAVE_TABLE),
    ("pack_qkv", kernels::PACK_QKV),
    ("attn_scores_bidir", kernels::ATTN_SCORES_BIDIR),
    ("attn_softmax_bidir", kernels::ATTN_SOFTMAX_BIDIR),
    ("attn_apply_bidir", kernels::ATTN_APPLY_BIDIR),
    ("silu_mul", kernels::SILU_MUL),
    ("add2", kernels::ADD2),
    // GPU-only fast GEMM (software-pipelined register tiling). The CPU JIT can't
    // compile its barrier, so CPU uses the naive `matmul` (native AVX2 path).
    ("matmul_reg3", kernels::MATMUL_REG3),
    // Flash attention: fused scores/softmax/apply with online softmax, O(T·hd)
    // memory (no materialised [nh·T·T]). Enables high-resolution latents.
    ("flash_attn_bidir", kernels::FLASH_ATTN_BIDIR),
    ("flash_attn_bidir_split", kernels::FLASH_ATTN_BIDIR_SPLIT),
    ("flash_attn_bidir_reg", kernels::FLASH_ATTN_BIDIR_REG),
    ("flash_attn_bidir_reg2", kernels::FLASH_ATTN_BIDIR_REG2),
    ("lora_delta", kernels::LORA_DELTA),
];

/// Every kernel a `Gpu` running this crate's blocks registers: [`INDEXED_KERNELS`], then what
/// [`model::ops::Ops`] resolves by name. The int8 path's linears dispatch through it, so the selector, not this
/// crate, decides which packed-int8 kernel (or the float-read tile decode of a device without the packed dot)
/// serves each product. Each name once, [`INDEXED_KERNELS`]' spelling first.
pub(crate) static KERNELS: std::sync::LazyLock<Vec<(&'static str, &'static str)>> = std::sync::LazyLock::new(|| {
    let mut list = INDEXED_KERNELS.to_vec();
    model::ops::extend_kernel_list(&mut list, model::ops::kernel_list());
    // The float-read tile decode a device without a packed-int8 kernel reads its int8 weights through.
    model::ops::extend_kernel_list(&mut list, model::ops::frozen_base_kernels());
    list
});

/// Host tensors by name → `(shape, row-major f32 data)`. Implements
/// `checkpoint::TensorSource` (the impl lives in `checkpoint` itself — the
/// orphan rule blocks it here, see that impl's doc). Production builders no
/// longer construct a whole one of these -- they take a streaming
/// `&dyn checkpoint::TensorSource` (a mmap'd `WeightReader`, typically
/// wrapped in a `checkpoint::remap::RemapSource`) so a build's host peak
/// stays one tensor, never the whole model. `Tensors` survives as the
/// eager, in-memory shape that seam still needs to serve: test fixtures
/// (`ZImageBlock`, the golden-parity tests, `zimage_bench`) that already
/// have a small, wholly-materialized checkpoint in hand and have no reason
/// to build one.
pub type Tensors = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Shape parameters of one Z-Image block.
#[derive(Clone, Copy, Debug)]
pub struct BlockDims {
    pub dim: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    /// adaLN conditioning width = `min(dim, 256)`.
    pub cdim: u32,
    /// SwiGLU hidden width = `dim*8/3`.
    pub hidden: u32,
    /// How the self-attention is computed (see [`AttentionMode`]).
    pub attention: AttentionMode,
}

impl BlockDims {
    pub fn new(dim: u32, n_heads: u32) -> BlockDims {
        BlockDims { dim, n_heads, head_dim: dim / n_heads, cdim: dim.min(256), hidden: dim * 8 / 3, attention: AttentionMode::Auto }
    }
}

/// Which self-attention implementation a block records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AttentionMode {
    /// Materialised scores while they fit the device's per-binding limit,
    /// flash once they would not (see [`use_flash`]).
    #[default]
    Auto,
    /// Flash at any size (to benchmark or verify the fused kernel).
    Flash,
    /// Materialised at any size (to prove the out-of-memory it avoids).
    Materialized,
}

impl AttentionMode {
    pub fn parse(s: &str) -> Result<AttentionMode, String> {
        match s {
            "auto" => Ok(AttentionMode::Auto),
            "flash" => Ok(AttentionMode::Flash),
            "materialized" => Ok(AttentionMode::Materialized),
            other => Err(format!("attention must be auto, flash or materialized (got {other:?})")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            AttentionMode::Auto => "auto",
            AttentionMode::Flash => "flash",
            AttentionMode::Materialized => "materialized",
        }
    }
}

pub(crate) fn wf(gpu: &Gpu, buf: &DeviceBuffer, data: &[f32]) {
    let bits: Vec<u32> = data.iter().map(|v| v.to_bits()).collect();
    gpu.write(buf, &bits);
}

/// Per-upload chunk size, in elements - `paramstore`'s own constant, not a
/// copy of it, because the helpers below are thin wrappers over
/// `paramstore::upload::Uploader` rather than a second implementation of
/// bounded disk→VRAM transfer.
///
/// Scope limit worth knowing: these wrappers build one `Uploader` per call,
/// so they get its per-tensor staging reclaim but not its cross-tensor forced
/// drain, which only does anything when a single uploader spans a whole
/// model's load. Threading one uploader through z-image's block builders
/// would buy that too - a real change to their construction order, not a
/// drop-in.
const UPLOAD_CHUNK_WORDS: usize = paramstore::UPLOAD_CHUNK_WORDS;

/// Upload tensor `name` from `src` into a fresh device buffer, bounding host
/// scratch to one chunk (never one tensor) whenever the source can say its
/// size without decoding (`numel`) — every real source this crate builds
/// from (`Tensors`, a `WeightReader`/`RemapSource` pair) can. Falls back to
/// one unbounded `with_tensor` call only for a source that can't report
/// `numel` cheaply, reproducing exactly what every caller here did before
/// this existed. Panics if `name` is missing — every caller here already had
/// that panic, just spelled `t.get(..).unwrap_or_else(..)`.
pub(crate) fn upload_named(gpu: &Gpu, src: &dyn checkpoint::TensorSource, name: &str) -> DeviceBuffer {
    if let Some(numel) = upload_numel(src, name) {
        return paramstore::upload::Uploader::new(gpu).tensor(src, name, numel).unwrap_or_else(|e| panic!("zimage: {e}"));
    }
    // A source that cannot report its size without decoding: one unbounded
    // read, exactly as before. No real source this crate builds from is in
    // this class; it exists so an exotic `TensorSource` still works.
    let mut buf: Option<DeviceBuffer> = None;
    let found = src.with_tensor(name, &mut |data| {
        let b = gpu.storage(data.len() as u64);
        wf(gpu, &b, data);
        buf = Some(b);
    });
    assert!(found, "zimage: missing {name}");
    buf.expect("with_tensor found the tensor, so it must have set buf")
}

/// [`upload_named`], but into an already-allocated buffer instead of a fresh
/// one — the windowed engine's fixed slot pool calls this on every miss to
/// refresh a reused device buffer with a different block's data, so a
/// window's device footprint never grows past its build-time allocation no
/// matter how many distinct blocks rotate through it over a run.
pub(crate) fn upload_named_into(gpu: &Gpu, buf: &DeviceBuffer, src: &dyn checkpoint::TensorSource, name: &str) {
    let numel = upload_numel(src, name).unwrap_or_else(|| panic!("zimage: missing {name} (or its source cannot report a size)"));
    paramstore::upload::Uploader::new(gpu).tensor_into(buf, src, name, numel).unwrap_or_else(|e| panic!("zimage: {e}"));
}

/// The element count `upload_named*` will transfer: whatever the source can
/// state cheaply, preferring the zero-copy view's own length when there is
/// one (they agree; asking `raw_words` first also keeps the two helpers from
/// disagreeing about which tensors are uploadable).
fn upload_numel(src: &dyn checkpoint::TensorSource, name: &str) -> Option<usize> {
    src.raw_words(name).map(|w| w.len()).or_else(|| src.numel(name))
}

/// [`upload_named`], returning the host f32 values too (for the small,
/// explicitly-retained tensors — norm weights, adaLN projections — that are
/// read again every forward, not just uploaded once). Bounded the same way;
/// only ever called on tensors small enough that this is a modest, declared
/// retention, never the whole model.
pub(crate) fn read_named(src: &dyn checkpoint::TensorSource, name: &str) -> Vec<f32> {
    let mut out = Vec::new();
    let found = src.with_tensor_chunks(name, UPLOAD_CHUNK_WORDS, &mut |off, chunk| {
        let off = off as usize;
        if out.len() < off + chunk.len() {
            out.resize(off + chunk.len(), 0.0);
        }
        out[off..off + chunk.len()].copy_from_slice(chunk);
    });
    assert!(found, "zimage: missing {name}");
    out
}

/// Resident (upload-once) static weights of one block.
pub(crate) struct BlockWeights {
    pub wq: DeviceBuffer,
    pub wk: DeviceBuffer,
    pub wv: DeviceBuffer,
    pub wo: DeviceBuffer,
    pub nq: DeviceBuffer,
    pub nk: DeviceBuffer,
    pub w1: DeviceBuffer,
    pub w2: DeviceBuffer,
    pub w3: DeviceBuffer,
}

impl BlockWeights {
    pub fn upload(gpu: &Gpu, t: &dyn checkpoint::TensorSource, prefix: &str) -> BlockWeights {
        // Upload via storage()+write() (DEVICE_LOCAL + transient staging), NOT
        // storage_init(): create_buffer_init's mapped-at-creation path forces
        // weight buffers into an inefficient memory type on a non-ReBAR P40,
        // ballooning ~12 GB of weights to ~22 GB (OOM). Plain DEVICE_LOCAL
        // buffers pack tightly (a raw-alloc probe holds 22 GB cleanly).
        // upload_named additionally bounds host scratch to one chunk, never
        // one tensor, whenever the source can report `numel` cheaply.
        let dev = |n: &str| upload_named(gpu, t, &format!("{prefix}.{n}"));
        BlockWeights {
            wq: dev("attention.to_q.weight"),
            wk: dev("attention.to_k.weight"),
            wv: dev("attention.to_v.weight"),
            wo: dev("attention.to_out.0.weight"),
            nq: dev("attention.norm_q.weight"),
            nk: dev("attention.norm_k.weight"),
            w1: dev("feed_forward.w1.weight"),
            w2: dev("feed_forward.w2.weight"),
            w3: dev("feed_forward.w3.weight"),
        }
    }

    /// Allocate one block's device buffers at `d`'s shape, with no tensor
    /// data loaded yet — the windowed engine's fixed slot pool calls this
    /// exactly `budget` times at build, then reuses the same buffers for
    /// every block that slot ever holds via [`Self::load_into`]. Same sizes
    /// [`Self::upload`] would produce for a real checkpoint at this shape
    /// (`quantize_weight`'s row/col convention: `to_*`/`to_out` are
    /// `dim×dim`, `w1`/`w3` are `hidden×dim`, `w2` is `dim×hidden` — see
    /// `Int8Weights::upload`'s identical `(no, k)` sizing).
    pub fn alloc(gpu: &Gpu, d: BlockDims) -> BlockWeights {
        let (dim, hid, hd) = (d.dim as u64, d.hidden as u64, d.head_dim as u64);
        BlockWeights {
            wq: gpu.storage(dim * dim),
            wk: gpu.storage(dim * dim),
            wv: gpu.storage(dim * dim),
            wo: gpu.storage(dim * dim),
            nq: gpu.storage(hd),
            nk: gpu.storage(hd),
            w1: gpu.storage(hid * dim),
            w2: gpu.storage(dim * hid),
            w3: gpu.storage(hid * dim),
        }
    }

    /// Overwrite this slot's buffers with `prefix`'s block weights — reuses
    /// the allocation from [`Self::alloc`]; no new device buffer is ever
    /// created after build, which is what keeps a window's device footprint
    /// fixed regardless of how many distinct blocks rotate through it.
    pub fn load_into(&self, gpu: &Gpu, t: &dyn checkpoint::TensorSource, prefix: &str) {
        let dev = |buf: &DeviceBuffer, n: &str| upload_named_into(gpu, buf, t, &format!("{prefix}.{n}"));
        dev(&self.wq, "attention.to_q.weight");
        dev(&self.wk, "attention.to_k.weight");
        dev(&self.wv, "attention.to_v.weight");
        dev(&self.wo, "attention.to_out.0.weight");
        dev(&self.nq, "attention.norm_q.weight");
        dev(&self.nk, "attention.norm_k.weight");
        dev(&self.w1, "feed_forward.w1.weight");
        dev(&self.w2, "feed_forward.w2.weight");
        dev(&self.w3, "feed_forward.w3.weight");
    }
}

/// The host-only fields of [`NormBufs`] — see [`NormBufs::host_cache`].
#[derive(Clone)]
pub(crate) struct NormHostCache {
    raw_an1: Vec<f32>,
    raw_an2: Vec<f32>,
    raw_fn1: Vec<f32>,
    raw_fn2: Vec<f32>,
    adaln_w: Vec<f32>,
    adaln_b: Vec<f32>,
    modulation: bool,
}

impl NormHostCache {
    pub(crate) fn host_bytes(&self) -> u64 {
        4 * (self.raw_an1.len() + self.raw_an2.len() + self.raw_fn1.len() + self.raw_fn2.len() + self.adaln_w.len() + self.adaln_b.len()) as u64
    }
}

/// The four per-forward folded-norm buffers (rewritten each forward from the
/// timestep conditioning; see [`fold_adaln`]).
pub(crate) struct NormBufs {
    pub an1: DeviceBuffer,
    pub an2: DeviceBuffer,
    pub fn1: DeviceBuffer,
    pub fn2: DeviceBuffer,
    // Host copies of the raw norm weights + adaLN projection (for folding).
    pub raw_an1: Vec<f32>,
    pub raw_an2: Vec<f32>,
    pub raw_fn1: Vec<f32>,
    pub raw_fn2: Vec<f32>,
    pub adaln_w: Vec<f32>,
    pub adaln_b: Vec<f32>,
    pub modulation: bool,
}

impl NormBufs {
    pub fn new(gpu: &Gpu, t: &dyn checkpoint::TensorSource, prefix: &str, dim: u32, modulation: bool) -> NormBufs {
        let get = |n: &str| read_named(t, &format!("{prefix}.{n}"));
        NormBufs {
            an1: gpu.storage(dim as u64),
            an2: gpu.storage(dim as u64),
            fn1: gpu.storage(dim as u64),
            fn2: gpu.storage(dim as u64),
            raw_an1: get("attention_norm1.weight"),
            raw_an2: get("attention_norm2.weight"),
            raw_fn1: get("ffn_norm1.weight"),
            raw_fn2: get("ffn_norm2.weight"),
            adaln_w: if modulation { get("adaLN_modulation.0.weight") } else { Vec::new() },
            adaln_b: if modulation { get("adaLN_modulation.0.bias") } else { Vec::new() },
            modulation,
        }
    }

    /// Fold the timestep conditioning `c` into the four norm weights and upload.
    pub fn upload_folded(&self, gpu: &Gpu, c: &[f32], dim: usize, cdim: usize) {
        let (an1, an2, fn1, fn2) = fold_adaln(self, c, dim, cdim);
        wf(gpu, &self.an1, &an1);
        wf(gpu, &self.an2, &an2);
        wf(gpu, &self.fn1, &fn1);
        wf(gpu, &self.fn2, &fn2);
    }

    /// The host-only half of this block's norm state — nothing here is a
    /// checkpoint read away from being rebuilt cheaply, unlike the device
    /// buffers, which is exactly why a demote/promote cache retains this
    /// and not the whole `NormBufs`.
    pub(crate) fn host_cache(&self) -> NormHostCache {
        NormHostCache {
            raw_an1: self.raw_an1.clone(),
            raw_an2: self.raw_an2.clone(),
            raw_fn1: self.raw_fn1.clone(),
            raw_fn2: self.raw_fn2.clone(),
            adaln_w: self.adaln_w.clone(),
            adaln_b: self.adaln_b.clone(),
            modulation: self.modulation,
        }
    }

    /// Rebuild fresh `an1..fn2` device buffers and plug in `cache`'s host
    /// arrays — no checkpoint read. The norm-weight half of `promote`.
    pub(crate) fn from_cache(gpu: &Gpu, dim: u32, cache: NormHostCache) -> NormBufs {
        NormBufs {
            an1: gpu.storage(dim as u64),
            an2: gpu.storage(dim as u64),
            fn1: gpu.storage(dim as u64),
            fn2: gpu.storage(dim as u64),
            raw_an1: cache.raw_an1,
            raw_an2: cache.raw_an2,
            raw_fn1: cache.raw_fn1,
            raw_fn2: cache.raw_fn2,
            adaln_w: cache.adaln_w,
            adaln_b: cache.adaln_b,
            modulation: cache.modulation,
        }
    }

    /// Allocate one slot's fixed `an1`/`an2`/`fn1`/`fn2` device buffers with
    /// no host norm weights loaded yet — the windowed engine's fixed slot
    /// pool calls this once per slot; [`Self::reload_host`] refreshes the
    /// host arrays on a miss, reusing these same device buffers (they are
    /// rewritten every forward anyway, via [`Self::upload_folded`], so they
    /// need no reload themselves — only the host raw/adaLN arrays do).
    pub fn alloc(gpu: &Gpu, dim: u32, modulation: bool) -> NormBufs {
        NormBufs {
            an1: gpu.storage(dim as u64),
            an2: gpu.storage(dim as u64),
            fn1: gpu.storage(dim as u64),
            fn2: gpu.storage(dim as u64),
            raw_an1: Vec::new(),
            raw_an2: Vec::new(),
            raw_fn1: Vec::new(),
            raw_fn2: Vec::new(),
            adaln_w: Vec::new(),
            adaln_b: Vec::new(),
            modulation,
        }
    }

    /// Refresh the host-side norm/adaLN arrays for a new block identity —
    /// the counterpart to [`BlockWeights::load_into`] for the tiny host
    /// tensors [`fold_adaln`] reads every forward. The four device buffers
    /// are untouched here; they get rewritten by the next
    /// [`Self::upload_folded`] regardless of which block occupies the slot.
    pub fn reload_host(&mut self, t: &dyn checkpoint::TensorSource, prefix: &str) {
        let get = |n: &str| read_named(t, &format!("{prefix}.{n}"));
        self.raw_an1 = get("attention_norm1.weight");
        self.raw_an2 = get("attention_norm2.weight");
        self.raw_fn1 = get("ffn_norm1.weight");
        self.raw_fn2 = get("ffn_norm2.weight");
        if self.modulation {
            self.adaln_w = get("adaLN_modulation.0.weight");
            self.adaln_b = get("adaLN_modulation.0.bias");
        }
    }
}

/// adaLN fold: `mod = adaLN_w·c + adaLN_b` → `(scale_msa, gate_msa, scale_mlp,
/// gate_mlp)`; norms become `raw·(1+scale)` / `raw·tanh(gate)`. When
/// `modulation=false` the raw norm weights pass through unchanged.
pub(crate) fn fold_adaln(nb: &NormBufs, c: &[f32], dim: usize, cdim: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    if !nb.modulation {
        return (nb.raw_an1.clone(), nb.raw_an2.clone(), nb.raw_fn1.clone(), nb.raw_fn2.clone());
    }
    let mut m = vec![0f32; 4 * dim];
    for (i, mi) in m.iter_mut().enumerate() {
        let mut acc = nb.adaln_b[i];
        for (wj, &cj) in nb.adaln_w[i * cdim..i * cdim + cdim].iter().zip(c) {
            acc += wj * cj;
        }
        *mi = acc;
    }
    let fold_scale = |raw: &[f32], s: &[f32]| -> Vec<f32> { raw.iter().zip(s).map(|(&w, &sc)| w * (1.0 + sc)).collect() };
    let fold_gate = |raw: &[f32], g: &[f32]| -> Vec<f32> { raw.iter().zip(g).map(|(&w, &g)| w * g.tanh()).collect() };
    (
        fold_scale(&nb.raw_an1, &m[0..dim]),
        fold_gate(&nb.raw_an2, &m[dim..2 * dim]),
        fold_scale(&nb.raw_fn1, &m[2 * dim..3 * dim]),
        fold_gate(&nb.raw_fn2, &m[3 * dim..4 * dim]),
    )
}

/// Append one block's forward steps to `s`, reading `x_in` and the shared
/// `cos`/`sin` RoPE tables, and return the fresh output buffer (for chaining).
/// Reusable per-block intermediate buffers, sized for a stage's token count.
/// Allocated ONCE per stage and reused across its blocks (a forward needs no
/// per-block SSA), cutting a 30-layer stack from ~660 buffers to ~24 — wgpu's
/// block allocator otherwise wastes ~1.6× rounding each small buffer up.
///
/// `Clone` is an alias, not a copy: every field is a [`DeviceBuffer`], whose
/// clone is an `Arc` bump onto the SAME allocation. That is what lets one slab
/// be shared by every stage of a DiT ([`Scratch::shared`]) while each stage
/// still owns a handle keeping it alive.
#[derive(Clone)]
pub(crate) struct Scratch {
    n1: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    qn: DeviceBuffer,
    kn: DeviceBuffer,
    qr: DeviceBuffer,
    kr: DeviceBuffer,
    qkv: DeviceBuffer,
    scores: DeviceBuffer,
    probs: DeviceBuffer,
    ctx: DeviceBuffer,
    attn_out: DeviceBuffer,
    n2: DeviceBuffer,
    x1: DeviceBuffer,
    f1: DeviceBuffer,
    g: DeviceBuffer,
    u: DeviceBuffer,
    hsw: DeviceBuffer,
    ff: DeviceBuffer,
    f2: DeviceBuffer,
}

impl Scratch {
    pub fn new(gpu: &Gpu, d: BlockDims, t: u32) -> Scratch {
        Scratch::new_maybe_flash(gpu, d, t, use_flash(gpu, d, t))
    }

    /// Allocate block scratch. Under `flash`, the materialised `scores`/`probs`
    /// `[nh·t·t]` buffers are NOT allocated (a single dummy element each), which is
    /// the whole memory win — at high `t` those are gigabytes and hit the 2 GiB
    /// per-binding limit.
    pub fn new_maybe_flash(gpu: &Gpu, d: BlockDims, t: u32, flash: bool) -> Scratch {
        Scratch::alloc(gpu, d, t, attn_mat_elems(d.n_heads, t, flash))
    }

    /// ONE scratch slab for every stage of a DiT, instead of one per stage.
    ///
    /// A DiT's stages (`noise` over the image tokens, `context` over the caption
    /// tokens, `main` over both) run strictly one after another - each stage's
    /// `run` submits and then reads its output back to the host before the next
    /// one is touched - and every buffer here is a pure intra-block intermediate
    /// that no stage reads across that boundary. So the largest stage's slab
    /// serves all of them, and the smaller stages' allocations were pure
    /// duplication: at Z-Image-Turbo's shape (`dim` 3840, `hidden` 10240) a
    /// stage costs `18·t·dim + 3·t·hidden` floats ≈ 390 KiB per token, so a
    /// 1024×1024 generation was paying ~1.6 GiB for the `noise` stage's slab on
    /// top of the `main` stage's near-identical one.
    ///
    /// `stages` is `(tokens, flash)` per stage, with `flash` decided exactly as
    /// the stage's own [`build_block_steps`] will decide it - the materialised
    /// `[nh·t·t]` attention buffers must fit the largest stage that does NOT
    /// take the fused path.
    pub fn shared(gpu: &Gpu, d: BlockDims, stages: &[(u32, bool)]) -> Scratch {
        let t_max = stages.iter().map(|&(t, _)| t).max().unwrap_or(1);
        let attn_mat = stages.iter().map(|&(t, flash)| attn_mat_elems(d.n_heads, t, flash)).max().unwrap_or(1);
        Scratch::alloc(gpu, d, t_max, attn_mat)
    }

    fn alloc(gpu: &Gpu, d: BlockDims, t: u32, attn_mat: u64) -> Scratch {
        let td = (t * d.dim) as u64;
        let th = (t * d.hidden) as u64;
        let a = |n: u64| gpu.storage(n);
        Scratch {
            n1: a(td), q: a(td), k: a(td), v: a(td), qn: a(td), kn: a(td), qr: a(td), kr: a(td),
            qkv: a((t * 3 * d.dim) as u64),
            scores: a(attn_mat), probs: a(attn_mat),
            ctx: a(td), attn_out: a(td), n2: a(td), x1: a(td), f1: a(td),
            g: a(th), u: a(th), hsw: a(th), ff: a(td), f2: a(td),
        }
    }
}

/// Elements the materialised `scores`/`probs` buffers need for `nh` heads over
/// `t` tokens - one dummy element under `flash`, which allocates neither.
/// Computed in `u64`: `nh·t²` overflows a `u32` past ~12k tokens.
fn attn_mat_elems(nh: u32, t: u32, flash: bool) -> u64 {
    if flash {
        1
    } else {
        (nh as u64) * (t as u64) * (t as u64)
    }
}

/// Narrow a dispatch's thread count to the `u32` `Gpu::step` takes, computing
/// it in `u64` first.
///
/// The materialised attention covers `[nh·t·t]` score elements, one thread
/// each, and that product passes `u32::MAX` past t ≈ 11966 at Z-Image-Turbo's
/// 30 heads. A release build has overflow checks off, so a `u32` expression
/// wraps SILENTLY to a small count - and because the buffer itself is sized in
/// `u64` (see [`attn_mat_elems`]) there is no out-of-bounds write to catch it:
/// the kernel would simply cover a sliver of the scores and corrupt the output
/// with nothing raised anywhere. A dispatch cannot carry more than `u32::MAX`
/// threads at all, so a graph that needs one is refused by name instead.
fn dispatch_threads(n: u64, what: &str) -> Result<u32, String> {
    u32::try_from(n).map_err(|_| {
        format!("z-image: the {what} dispatch needs {n} threads, past the {} a dispatch can carry; this sequence length only runs on the fused flash path", u32::MAX)
    })
}

/// Whether to use flash attention (fused, O(t·hd) memory) instead of the
/// materialised scores→softmax→apply trio, for `nh` heads and `t` tokens on this
/// `gpu`.
///
/// The materialised path uses a tuned register-tiled GEMM, so where it FITS it is
/// at least as fast as the fused flash loops. So flash is a MEMORY escape hatch,
/// not a blanket speedup: auto-enable only once the `[nh·t·t]` scores buffer would
/// approach **this device's** per-binding limit (queried, not hard-coded — so it
/// scales from a 2 GiB-binding card up to a large-binding one). Below that,
/// materialised stays; above it, flash is the only thing that runs at all.
/// `d.attention` can force either path ([`AttentionMode::Flash`] to
/// benchmark/verify flash at any size, [`AttentionMode::Materialized`] to
/// prove the OOM).
pub(crate) fn use_flash(gpu: &Gpu, d: BlockDims, t: u32) -> bool {
    match d.attention {
        AttentionMode::Flash => return true,
        AttentionMode::Materialized => return false,
        AttentionMode::Auto => {}
    }
    let nh = d.n_heads;
    // Switch before the scores buffer reaches the binding ceiling (90% margin
    // leaves room for `probs` + allocator overhead).
    let scores = (nh as u64) * (t as u64) * (t as u64) * 4;
    scores > gpu.max_storage_binding_bytes() * 9 / 10
}

/// [`Scratch::shared`] for stages of `ts` tokens each, deciding every stage's
/// `flash` with the SAME expression [`build_block_steps`] uses to record it -
/// so the slab can never be sized for one path while the graph runs the other.
/// Flash only on the GPU (`reg_gemm` ⇒ GPU; the CPU JIT cannot compile the
/// barrier), which is why the flag is part of the decision and not just `t`.
pub(crate) fn shared_scratch(gpu: &Gpu, d: BlockDims, ts: &[u32], reg_gemm: bool) -> Scratch {
    let stages: Vec<(u32, bool)> = ts.iter().map(|&t| (t, reg_gemm && use_flash(gpu, d, t))).collect();
    Scratch::shared(gpu, d, &stages)
}

/// Append the self-attention (scores→softmax→apply) for one block, from the packed
/// `qkv` into `ctx`. `flash` fuses it into one tiled online-softmax kernel with
/// O(t·hd) memory; otherwise the materialised trio.
pub(crate) fn push_attention(gpu: &Gpu, s: &mut Vec<Step>, scr: &Scratch, nh: u32, t: u32, hd: u32, dim: u32, flash: bool) {
    if flash {
        s.push(model::block::flash_bidir_step(
            gpu,
            model::block::FlashIds {
                bidir: K_FLASH,
                split: Some(K_FLASH_SPLIT),
                reg: Some(K_FLASH_REG),
                reg2: Some(K_FLASH_REG2),
            },
            1, // Z-Image's S³-DiT graph is built for a single joint sequence
            nh,
            t,
            hd,
            dim,
            &scr.qkv,
            &scr.ctx,
        ));
    } else {
        // Every one of these counts is derived in u64 and narrowed once: the
        // scores dispatch covers `[nh·t·t]` elements and wraps a u32 past
        // t ≈ 12k, silently, in a release build (see `dispatch_threads`).
        let (nh64, t64, hd64) = (nh as u64, t as u64, hd as u64);
        let th = |n: u64, what: &str| dispatch_threads(n, what).unwrap_or_else(|e| panic!("{e}"));
        s.push(gpu.step(K_SCORES, &[&scr.qkv, &scr.scores], &[1, nh, t, hd, 3 * dim, 0, dim], th(nh64 * t64 * t64, "attention scores")));
        s.push(gpu.step(K_SOFTMAX, &[&scr.scores, &scr.probs], &[1, nh, t], th(nh64 * t64, "attention softmax")));
        s.push(gpu.step(K_APPLY, &[&scr.probs, &scr.qkv, &scr.ctx], &[1, nh, t, hd, 3 * dim, 2 * dim, dim], th(nh64 * t64 * hd64, "attention apply")));
    }
}

/// Append one block's forward steps to `s`, reading `x_in` + shared `cos`/`sin`,
/// reusing `scr`, and writing the result into `out` (which the caller must keep
/// distinct from `x_in` — a stage double-buffers the residual across blocks).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_block_steps(
    gpu: &Gpu,
    s: &mut Vec<Step>,
    w: &BlockWeights,
    nb: &NormBufs,
    x_in: &DeviceBuffer,
    out: &DeviceBuffer,
    scr: &Scratch,
    cos: &DeviceBuffer,
    sin: &DeviceBuffer,
    d: BlockDims,
    t: u32,
    reg_gemm: bool,
) {
    let (dim, nh, hd, hidden) = (d.dim, d.n_heads, d.head_dim, d.hidden);
    let half = hd / 2;
    // GPU: register-tiled matmul_reg3 (128×128 tile, 256 threads). CPU: naive
    // matmul (native AVX2 fast path; the JIT can't compile reg_gemm's barrier).
    let mm = |x: &DeviceBuffer, wt: &DeviceBuffer, o: &DeviceBuffer, m: u32, kk: u32, n: u32| {
        if reg_gemm {
            gpu.dispatch(K_MATMUL_REG3, &[x, wt, o], &[m, kk, n], gpu_core::Dispatch::Workgroups(m.div_ceil(128) * n.div_ceil(128)))
        } else {
            gpu.step(K_MATMUL, &[x, wt, o], &[m, kk, n], m * n)
        }
    };
    // attention
    s.push(gpu.step(K_RMSNORM, &[x_in, &nb.an1, &scr.n1], &[dim, t, f(EPS)], t));
    s.push(mm(&scr.n1, &w.wq, &scr.q, t, dim, dim));
    s.push(mm(&scr.n1, &w.wk, &scr.k, t, dim, dim));
    s.push(mm(&scr.n1, &w.wv, &scr.v, t, dim, dim));
    s.push(gpu.step(K_RMSNORM, &[&scr.q, &w.nq, &scr.qn], &[hd, t * nh, f(EPS)], t * nh));
    s.push(gpu.step(K_RMSNORM, &[&scr.k, &w.nk, &scr.kn], &[hd, t * nh, f(EPS)], t * nh));
    s.push(gpu.step(K_ROPE, &[&scr.qn, cos, sin, &scr.qr], &[t, nh, hd, half], t * nh * half));
    s.push(gpu.step(K_ROPE, &[&scr.kn, cos, sin, &scr.kr], &[t, nh, hd, half], t * nh * half));
    s.push(gpu.step(K_PACK, &[&scr.qr, &scr.kr, &scr.v, &scr.qkv], &[t, dim], t * 3 * dim));
    push_attention(gpu, s, scr, nh, t, hd, dim, reg_gemm && use_flash(gpu, d, t));
    s.push(mm(&scr.ctx, &w.wo, &scr.attn_out, t, dim, dim));
    s.push(gpu.step(K_RMSNORM, &[&scr.attn_out, &nb.an2, &scr.n2], &[dim, t, f(EPS)], t));
    s.push(gpu.step(K_ADD2, &[x_in, &scr.n2, &scr.x1], &[t * dim], t * dim));
    // MLP
    s.push(gpu.step(K_RMSNORM, &[&scr.x1, &nb.fn1, &scr.f1], &[dim, t, f(EPS)], t));
    s.push(mm(&scr.f1, &w.w1, &scr.g, t, dim, hidden));
    s.push(mm(&scr.f1, &w.w3, &scr.u, t, dim, hidden));
    s.push(gpu.step(K_SILU_MUL, &[&scr.g, &scr.u, &scr.hsw], &[t * hidden], t * hidden));
    s.push(mm(&scr.hsw, &w.w2, &scr.ff, t, hidden, dim));
    s.push(gpu.step(K_RMSNORM, &[&scr.ff, &nb.fn2, &scr.f2], &[dim, t, f(EPS)], t));
    s.push(gpu.step(K_ADD2, &[&scr.x1, &scr.f2, out], &[t * dim], t * dim));
}

// ---------------- int8 block path ----------------

/// Resident int8-quantized weights for one block: each linear as packed int8
/// (`u32`, 4-per-word) + its group scales. Norms stay f32 (not matmuls).
pub(crate) struct Int8Weights {
    // (packed int8 weight, per-channel scale buffer [N]).
    wq: (DeviceBuffer, DeviceBuffer),
    wk: (DeviceBuffer, DeviceBuffer),
    wv: (DeviceBuffer, DeviceBuffer),
    wo: (DeviceBuffer, DeviceBuffer),
    w1: (DeviceBuffer, DeviceBuffer),
    w2: (DeviceBuffer, DeviceBuffer),
    w3: (DeviceBuffer, DeviceBuffer),
    nq: DeviceBuffer, // QK-norm weights stay f32 (RMSNorm, not a matmul)
    nk: DeviceBuffer,
    /// This block's runtime LoRA corrections, empty on an unadapted build. The
    /// packed weights above are quantized from the checkpoint untouched either
    /// way, so an adapted and an unadapted build hold byte-identical weights
    /// and differ only by these.
    lora: Int8Lora,
}

/// **One block's runtime LoRA corrections, resident beside its int8 weights.**
///
/// Folding an adapter into an int8 weight requantizes it: a trained delta is
/// typically a fraction of one of the 256 levels, so most adapted weights
/// round straight back to the base code and the adapter is discarded
/// ([`model::dispatch::LoraW`] carries the measured statement). The weights
/// therefore stay exactly what the checkpoint says and the correction runs
/// beside them in fp32, reading the fp32 activation: `y = W·x + B·(A·x)`.
///
/// Every slot is independently optional - an adapter targeting only some
/// linears leaves the rest at the base weight at no dispatch cost. Z-Image's
/// adapters target the main blocks only, so the refiner blocks claim nothing.
#[derive(Default)]
struct Int8Lora {
    wq: Option<LoraW>,
    wk: Option<LoraW>,
    wv: Option<LoraW>,
    wo: Option<LoraW>,
    w1: Option<LoraW>,
    w2: Option<LoraW>,
    w3: Option<LoraW>,
}

impl Int8Lora {
    /// Claim this block's seven linears out of `lora` and upload what it holds
    /// for them. The adapter's keys are the checkpoint's own tensor names, so a
    /// whole `[out, in]` claim at offset 0 is each linear's rectangle; one no
    /// block claims is caught by `RuntimeLora::assert_fully_applied` once every
    /// block is built.
    fn claim(gpu: &Gpu, lora: Option<&RuntimeLora>, prefix: &str, d: BlockDims) -> Int8Lora {
        let Some(lora) = lora else { return Int8Lora::default() };
        let (dim, hid) = (d.dim as usize, d.hidden as usize);
        let take = |leaf: &str, out: usize, inn: usize| -> Option<LoraW> {
            let delta = lora.claim(&format!("{prefix}.{leaf}.weight"), inn, 0, out, 0, inn)?;
            let ab = gpu.storage(delta.pair.a.len() as u64);
            wf(gpu, &ab, &delta.pair.a);
            let bt = delta.b_transposed();
            let btb = gpu.storage(bt.len() as u64);
            wf(gpu, &btb, &bt);
            Some(LoraW { a: ab, bt: btb, r: delta.pair.r as u32 })
        };
        Int8Lora {
            wq: take("attention.to_q", dim, dim),
            wk: take("attention.to_k", dim, dim),
            wv: take("attention.to_v", dim, dim),
            wo: take("attention.to_out.0", dim, dim),
            w1: take("feed_forward.w1", hid, dim),
            w2: take("feed_forward.w2", dim, hid),
            w3: take("feed_forward.w3", hid, dim),
        }
    }
}

/// What the runtime LoRA corrections of every int8 stage share: the
/// `[rows, rank]` intermediate `A·x` (dead the moment its `lora_delta` has read
/// it, so one buffer serves every corrected linear of every block) and the fp32
/// GEMM tier that computes it.
pub(crate) struct LoraScratch {
    lt: DeviceBuffer,
    gemm: GemmVariants,
}

impl LoraScratch {
    /// `max_rows` is the widest stage's token count and `rank` the widest
    /// correction's rank - 0 on an unadapted build, which then binds nothing.
    pub fn new(gpu: &Gpu, max_rows: u32, rank: u32) -> LoraScratch {
        let gemm = if gpu.caps().workgroup_reductions { GemmVariants::Fast { gemv: None, tiled: K_MATMUL_REG3 } } else { GemmVariants::Reference(K_MATMUL) };
        // `+ 1`: a zero-length storage buffer is not one every backend hands out.
        LoraScratch { lt: gpu.storage(max_rows as u64 * rank as u64 + 1), gemm }
    }
}

impl Int8Weights {
    /// Quantize and upload one block from `t`, plus `lora`'s corrections for
    /// its linears (`None` on an unadapted build).
    pub fn upload(gpu: &Gpu, t: &dyn checkpoint::TensorSource, prefix: &str, d: BlockDims, lora: Option<&RuntimeLora>) -> Int8Weights {
        let mut w = upload_packed(gpu, &quantize_block(t, prefix, d));
        w.lora = Int8Lora::claim(gpu, lora, prefix, d);
        w
    }

    /// [`Self::upload`], but also returns a [`HostInt8Block`] snapshot of
    /// exactly what was quantized and uploaded — for a caller opting into
    /// `demote`/`promote` (see `ZImageDitI8::demote`), which retains the
    /// snapshot so a later `upload_from_cache` skips both the checkpoint
    /// read and the quantization this call just did.
    pub fn upload_with_cache(gpu: &Gpu, t: &dyn checkpoint::TensorSource, prefix: &str, d: BlockDims) -> (Int8Weights, HostInt8Block) {
        let host = quantize_block(t, prefix, d);
        (upload_packed(gpu, &host), host)
    }

    /// Re-upload from an already-quantized host cache — no checkpoint read,
    /// no re-quantization. The fast half of `promote`.
    pub fn upload_from_cache(gpu: &Gpu, c: &HostInt8Block) -> Int8Weights {
        upload_packed(gpu, c)
    }
}

/// Quantize one block's seven linears from `t` plus read its two f32 norm
/// weights — the checkpoint-read + compute half, shared by [`Int8Weights::
/// upload`]/[`Int8Weights::upload_with_cache`]. Each linear goes through
/// `model::int8::quantize_from`, which takes the zero-fp32 Q8_0 byte repack
/// whenever `t` can serve one and falls back to the bounded fp32 route
/// (never the whole model at once) only when it can't.
fn quantize_block(t: &dyn checkpoint::TensorSource, prefix: &str, d: BlockDims) -> HostInt8Block {
    let (dim, hid) = (d.dim as usize, d.hidden as usize);
    let q = |n: &str, no: usize, k: usize| {
        let name = format!("{prefix}.{n}");
        model::int8::quantize_from(t, &name, no, k).unwrap_or_else(|| panic!("zimage: missing {name}"))
    };
    HostInt8Block {
        wq: q("attention.to_q.weight", dim, dim),
        wk: q("attention.to_k.weight", dim, dim),
        wv: q("attention.to_v.weight", dim, dim),
        wo: q("attention.to_out.0.weight", dim, dim),
        w1: q("feed_forward.w1.weight", hid, dim),
        w2: q("feed_forward.w2.weight", dim, hid),
        w3: q("feed_forward.w3.weight", hid, dim),
        nq: read_named(t, &format!("{prefix}.attention.norm_q.weight")),
        nk: read_named(t, &format!("{prefix}.attention.norm_k.weight")),
    }
}

/// Allocate device buffers and write `host`'s int8+scale pairs and f32 norm
/// weights into them — the upload half shared by every `Int8Weights`
/// construction path (fresh quantize or cached reupload); `host` is exactly
/// as usable freshly-quantized as it is from a retained cache.
fn upload_packed(gpu: &Gpu, host: &HostInt8Block) -> Int8Weights {
    let up = |(packed, sw): &(Vec<u32>, Vec<f32>)| {
        let pb = gpu.storage(packed.len() as u64);
        gpu.write(&pb, packed);
        let sb = gpu.storage(sw.len() as u64);
        wf(gpu, &sb, sw);
        (pb, sb)
    };
    let f32b = |v: &[f32]| {
        let b = gpu.storage(v.len() as u64);
        wf(gpu, &b, v);
        b
    };
    Int8Weights {
        wq: up(&host.wq),
        wk: up(&host.wk),
        wv: up(&host.wv),
        wo: up(&host.wo),
        w1: up(&host.w1),
        w2: up(&host.w2),
        w3: up(&host.w3),
        nq: f32b(&host.nq),
        nk: f32b(&host.nk),
        lora: Int8Lora::default(),
    }
}

/// Host-side snapshot of one block's ALREADY-quantized weights (packed int8
/// alongside per-row f32 scales, plus the two small f32 norm weights) —
/// what [`quantize_block`] computes right before [`upload_packed`] writes
/// it to the device and (normally) it is dropped. Retained only when a
/// caller opts into demote/promote; [`Int8Weights::upload_from_cache`]
/// re-uploads from it with no checkpoint read and no re-quantization.
pub(crate) struct HostInt8Block {
    wq: (Vec<u32>, Vec<f32>),
    wk: (Vec<u32>, Vec<f32>),
    wv: (Vec<u32>, Vec<f32>),
    wo: (Vec<u32>, Vec<f32>),
    w1: (Vec<u32>, Vec<f32>),
    w2: (Vec<u32>, Vec<f32>),
    w3: (Vec<u32>, Vec<f32>),
    nq: Vec<f32>,
    nk: Vec<f32>,
}

impl HostInt8Block {
    /// Total bytes this snapshot holds — the real, measured cost of
    /// retaining it, not a guess (used to build an honest `estimate_at`).
    pub(crate) fn host_bytes(&self) -> u64 {
        let pair = |(p, s): &(Vec<u32>, Vec<f32>)| (p.len() * 4 + s.len() * 4) as u64;
        pair(&self.wq) + pair(&self.wk) + pair(&self.wv) + pair(&self.wo) + pair(&self.w1) + pair(&self.w2) + pair(&self.w3) + (self.nq.len() * 4 + self.nk.len() * 4) as u64
    }
}

/// Append one int8 block. Same math/graph as [`build_block_steps`] but the 7 linears are int8 products the shared
/// façade selects for the device ([`Ops::matmul`]): each activation is quantized once and shared by the linears
/// reading it (n1→q/k/v, f1→w1/w3), into `ops`' per-width scratch ([`Ops::act_shared_scratch`]), reused across every
/// block. Norm/RoPE/attention/SwiGLU stay f32. `ops` is built on `gpu`'s device and outlives the recorded steps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_block_steps_i8(
    ops: &Ops,
    gpu: &Gpu,
    s: &mut Vec<Step>,
    w: &Int8Weights,
    nb: &NormBufs,
    x_in: &DeviceBuffer,
    out: &DeviceBuffer,
    scr: &Scratch,
    lora: &LoraScratch,
    cos: &DeviceBuffer,
    sin: &DeviceBuffer,
    d: BlockDims,
    t: u32,
) {
    let (dim, nh, hd, hidden) = (d.dim, d.n_heads, d.head_dim, d.hidden);
    let half = hd / 2;
    // out = x @ wᵀ over the packed `[n, k]` weight `wp` (codes, group scales), then, if the linear is an adapter
    // target, `out += B·(A·x)` over the fp32 activation `x` that `act` is the int8 quantization of.
    let mm8 = |s: &mut Vec<Step>, act: &Act, x: &DeviceBuffer, wp: &(DeviceBuffer, DeviceBuffer), lo: &Option<LoraW>, o: &DeviceBuffer, k: u32, n: u32| {
        ops.matmul(s, &Weight::from_packed(Dtype::I8, wp.0.clone(), wp.1.clone(), n, k), act, o, 0);
        if let Some(lo) = lo {
            s.extend(model::dispatch::lora_rows_off(gpu, lora.gemm, K_LORA_DELTA, lo, &lora.lt, x, o, 0, 0, t, k, n));
        }
    };

    // attention
    s.push(gpu.step(K_RMSNORM, &[x_in, &nb.an1, &scr.n1], &[dim, t, f(EPS)], t));
    let a = ops.act_shared_scratch(s, &scr.n1, 0, t, dim);
    mm8(s, &a, &scr.n1, &w.wq, &w.lora.wq, &scr.q, dim, dim);
    mm8(s, &a, &scr.n1, &w.wk, &w.lora.wk, &scr.k, dim, dim);
    mm8(s, &a, &scr.n1, &w.wv, &w.lora.wv, &scr.v, dim, dim);
    s.push(gpu.step(K_RMSNORM, &[&scr.q, &w.nq, &scr.qn], &[hd, t * nh, f(EPS)], t * nh));
    s.push(gpu.step(K_RMSNORM, &[&scr.k, &w.nk, &scr.kn], &[hd, t * nh, f(EPS)], t * nh));
    s.push(gpu.step(K_ROPE, &[&scr.qn, cos, sin, &scr.qr], &[t, nh, hd, half], t * nh * half));
    s.push(gpu.step(K_ROPE, &[&scr.kn, cos, sin, &scr.kr], &[t, nh, hd, half], t * nh * half));
    s.push(gpu.step(K_PACK, &[&scr.qr, &scr.kr, &scr.v, &scr.qkv], &[t, dim], t * 3 * dim));
    push_attention(gpu, s, scr, nh, t, hd, dim, use_flash(gpu, d, t));
    let a = ops.act_shared_scratch(s, &scr.ctx, 0, t, dim);
    mm8(s, &a, &scr.ctx, &w.wo, &w.lora.wo, &scr.attn_out, dim, dim);
    s.push(gpu.step(K_RMSNORM, &[&scr.attn_out, &nb.an2, &scr.n2], &[dim, t, f(EPS)], t));
    s.push(gpu.step(K_ADD2, &[x_in, &scr.n2, &scr.x1], &[t * dim], t * dim));
    // MLP
    s.push(gpu.step(K_RMSNORM, &[&scr.x1, &nb.fn1, &scr.f1], &[dim, t, f(EPS)], t));
    let a = ops.act_shared_scratch(s, &scr.f1, 0, t, dim);
    mm8(s, &a, &scr.f1, &w.w1, &w.lora.w1, &scr.g, dim, hidden);
    mm8(s, &a, &scr.f1, &w.w3, &w.lora.w3, &scr.u, dim, hidden);
    s.push(gpu.step(K_SILU_MUL, &[&scr.g, &scr.u, &scr.hsw], &[t * hidden], t * hidden));
    let a = ops.act_shared_scratch(s, &scr.hsw, 0, t, hidden);
    mm8(s, &a, &scr.hsw, &w.w2, &w.lora.w2, &scr.ff, hidden, dim);
    s.push(gpu.step(K_RMSNORM, &[&scr.ff, &nb.fn2, &scr.f2], &[dim, t, f(EPS)], t));
    s.push(gpu.step(K_ADD2, &[&scr.x1, &scr.f2, out], &[t * dim], t * dim));
}

/// A single-block forward graph with weights resident, for a fixed token count.
/// This is the parity reference; the device-resident chain lives in `crate::dev`.
pub struct ZImageBlock {
    gpu: Gpu,
    d: BlockDims,
    t: u32,
    steps: Vec<Step>,
    x_in: DeviceBuffer,
    cos: DeviceBuffer,
    sin: DeviceBuffer,
    nb: NormBufs,
    out: DeviceBuffer,
    _scr: Scratch,
}

impl ZImageBlock {
    pub fn new(tensors: &Tensors, prefix: &str, d: BlockDims, t: u32, modulation: bool, device: Option<&str>) -> ZImageBlock {
        let reg_gemm = device != Some("cpu");
        let gpu = Gpu::open(device, &KERNELS);
        let w = BlockWeights::upload(&gpu, tensors, prefix);
        let nb = NormBufs::new(&gpu, tensors, prefix, d.dim, modulation);
        let half = d.head_dim / 2;
        let x_in = gpu.storage((t * d.dim) as u64);
        let cos = gpu.storage((t * half) as u64);
        let sin = gpu.storage((t * half) as u64);
        let mut steps = Vec::new();
        let scr = Scratch::new(&gpu, d, t);
        let out = gpu.storage((t * d.dim) as u64);
        build_block_steps(&gpu, &mut steps, &w, &nb, &x_in, &out, &scr, &cos, &sin, d, t, reg_gemm);
        ZImageBlock { gpu, d, t, steps, x_in, cos, sin, nb, out, _scr: scr }
    }

    /// Forward one block. `x`: `[t·dim]`; `c`: `[cdim]` adaLN conditioning
    /// (ignored when `modulation=false`); `cos`/`sin`: `[t·head_dim/2]`.
    pub fn forward(&self, x: &[f32], c: &[f32], cos: &[f32], sin: &[f32]) -> Vec<f32> {
        self.nb.upload_folded(&self.gpu, c, self.d.dim as usize, self.d.cdim as usize);
        wf(&self.gpu, &self.x_in, x);
        wf(&self.gpu, &self.cos, cos);
        wf(&self.gpu, &self.sin, sin);
        self.gpu.submit(&[], &self.steps);
        self.gpu.read(&self.out, (self.t * self.d.dim) as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The int8 DiT builds a `model::ops::Ops` on this crate's `Gpu`, which needs the whole façade set.
    #[test]
    fn the_kernel_list_registers_the_whole_ops_facade_set() {
        model::ops::assert_kernel_list_complete(&KERNELS);
    }

    /// The materialised attention dispatch covers `[nh·t·t]` score elements,
    /// one thread each. Computed in `u32` that product WRAPS at Z-Image-Turbo's
    /// 30 heads past t ≈ 11966 - and a release build has overflow checks off,
    /// so it wraps silently to a small, entirely plausible count. The buffer is
    /// sized correctly (`attn_mat_elems` is `u64`), so there is no out-of-bounds
    /// write to catch it: the kernel would just cover a sliver of the scores and
    /// corrupt every image with nothing raised anywhere.
    #[test]
    fn the_materialised_attention_thread_count_never_wraps_a_u32() {
        const NH: u32 = 30; // Z-Image-Turbo
        let t = 11_966u64;
        let want = (NH as u64) * t * t;
        assert!(want > u32::MAX as u64, "this is the first token count past the u32 ceiling at {NH} heads");
        // What a u32 computation produced instead: a small, plausible count.
        let wrapped = NH.wrapping_mul(t as u32).wrapping_mul(t as u32);
        assert!((wrapped as u64) < want / 1000, "the wrap is silent and enormous: {wrapped} vs {want}");

        let e = dispatch_threads(want, "attention scores").unwrap_err();
        assert!(e.contains("attention scores") && e.contains(&want.to_string()), "{e}");
        // Everything that fits passes through unchanged.
        assert_eq!(dispatch_threads((NH as u64) * 4096 * 4096, "attention scores").unwrap(), NH * 4096 * 4096);
        assert_eq!(dispatch_threads(u32::MAX as u64, "x").unwrap(), u32::MAX);
    }
}
