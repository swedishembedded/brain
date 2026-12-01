// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Shared host-side LoRA (low-rank adapter) machinery: the generic
//! `W_eff = W + (α/r)·B·A` pair - init, delta apply (plain and
//! strided-into-fused-tensor), the `dW → (dA, dB)` projection, and the Adam
//! moments - hoisted from `flux2::lora` / `s3dit::lora`, which carried it as
//! two near-verbatim copies (the next `chw_to_hwc`, per the hoist-and-migrate
//! policy). Each model keeps only what genuinely differs: its block walk
//! (which linears are targeted, fused-tensor offsets), serialization naming,
//! and its own init distribution (passed into [`Pair::new`] as a closure, so
//! existing seeds keep producing bit-identical adapters).
//!
//! Above the per-linear math sits the **fold** layer - [`Placement`] /
//! [`fold_placements`] (add a loaded adapter's deltas into a name-keyed host
//! tensor map) and [`fold_adapter_files`] (do that for a LIST of adapter
//! files, in order, each at its own strength). Same split as [`Pair::new`]'s:
//! the shared code owns the validation contract, the arithmetic and the
//! ordering; the caller supplies what is genuinely architecture-specific -
//! which tensors are targeted, the fused-tensor offsets, and how to load its
//! own trained-adapter container.
//!
//! [`read_external_adapter`] reads what the third-party ecosystem
//! (ai-toolkit / ComfyUI / diffusers / LyCORIS) writes, in the two shapes it
//! writes: **LoRA** (`ΔW = (α/r)·B·A`, a low-rank product) and **LoKr**
//! (`ΔW = mult·(W1 ⊗ W2)`, a Kronecker product, full rank in general). They
//! are different math with different scale conventions, so they are separate
//! variants of [`ExternalDelta`] rather than one reconstruction with two
//! spellings - and the choice is made per TARGET, so a stack may mix files of
//! either kind.
//!
//! [`device_adapter`] is the OTHER LoRA family in this codebase - device-side
//! param-list adapters (`.lora_a`/`.lora_b` tensors living in a `Model`'s own
//! `ParamStore`, not a host-side `Pair`) used by `qwen3`/`qwen35moe`/
//! `deepseek2`. It is a genuinely different representation from [`Pair`]
//! above (deliberately not merged into it - same reasoning as this module's
//! original split from `flux2`/`s3dit`), but its SAVE/FOLD logic was, until
//! self-improve roadmap P4, three near-verbatim copies (`qwen35moe::lora`'s
//! and `deepseek2::lora`'s own doc comments called theirs "a direct port" of
//! `qwen3::lora`'s). [`device_adapter`] ends that duplication; each of the
//! three crates' own `lora.rs` is now a thin wrapper supplying its
//! architecture's `LoraCfg`/family name.

use std::collections::HashMap;

use backend_cpu::par;

/// LoRA hyper-parameters. `alpha/rank` is the delta scale ([`LoraCfg::scale`]).
#[derive(Clone, Copy)]
pub struct LoraCfg {
    pub rank: usize,
    pub alpha: f32,
    pub seed: u64,
}

impl LoraCfg {
    /// A fresh adapter's hyper-parameters. `seed` draws the `A` factors'
    /// initial values: the run's own seed, so two runs that differ only in
    /// seed start from different adapters and equal seeds from equal ones.
    pub fn new(rank: usize, seed: u64) -> LoraCfg {
        LoraCfg { rank, alpha: rank as f32, seed }
    }

    /// Hyper-parameters for an adapter whose factors are read from a file:
    /// nothing is drawn, so the init seed is never consulted.
    pub fn loaded(rank: usize, alpha: f32) -> LoraCfg {
        LoraCfg { rank, alpha, seed: 0 }
    }
    pub fn scale(&self) -> f32 {
        crate::adapter::TargetHp::from(*self).scale()
    }
}

/// A single linear's adapter: `A [r×in]`, `B [out×r]`, plus Adam moments.
/// Weights are public so a model's serializer can read/overwrite `a`/`b`
/// directly (`to_tensors`/`from_tensors`); the moments stay private - they
/// are reset on reload by design.
#[derive(Clone)]
pub struct Pair {
    pub out: usize,
    pub inn: usize,
    pub r: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    ma: Vec<f32>,
    va: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
}

impl Pair {
    /// Standard LoRA init: `A` drawn from `init` (the caller's own small
    /// random distribution - kept caller-side so each model's existing seeds
    /// reproduce bit-identical adapters), `B = 0` (initial no-op).
    pub fn new(out: usize, inn: usize, r: usize, mut init: impl FnMut() -> f32) -> Pair {
        let a: Vec<f32> = (0..r * inn).map(|_| init()).collect();
        Pair {
            out,
            inn,
            r,
            a,
            b: vec![0.0; out * r],
            ma: vec![0.0; r * inn],
            va: vec![0.0; r * inn],
            mb: vec![0.0; out * r],
            vb: vec![0.0; out * r],
        }
    }

    /// A pair over ALREADY-TRAINED `A [r×in]` / `B [out×r]` weights - the
    /// read-only shape a fold needs, with the Adam moments left empty because
    /// nothing here will ever be stepped. Used by [`ExternalPair::add_delta`]
    /// so folding a third-party LoRA reuses [`Pair::delta`] rather than
    /// growing a second `B·A`.
    pub fn from_ab(out: usize, inn: usize, r: usize, a: Vec<f32>, b: Vec<f32>) -> Pair {
        Pair { out, inn, r, a, b, ma: Vec::new(), va: Vec::new(), mb: Vec::new(), vb: Vec::new() }
    }

    /// LoRA-FA: drop `A`'s Adam moments, making "never train `A`" structural
    /// rather than a promise every caller of [`Self::adam_step`]/
    /// [`Self::adam_a`] has to remember to keep. `adam_a` indexes `ma`/`va`
    /// at every position `da` has (`model::lora::adam`'s `for i in
    /// 0..p.len()`), so calling it after this is an immediate
    /// index-out-of-bounds panic, not a silent no-op - "we remember not to"
    /// becomes "it cannot".
    pub fn freeze_a(&mut self) {
        self.ma = Vec::new();
        self.va = Vec::new();
    }

    /// Has [`Self::freeze_a`] been called? What a caller building a param
    /// list checks before deciding whether `A` needs Adam state at all.
    pub fn a_is_frozen(&self) -> bool {
        self.ma.is_empty() && self.va.is_empty()
    }

    /// Whether this pair carries optimiser state, i.e. whether a further
    /// [`Self::adam_step`] would CONTINUE a run or start one.
    ///
    /// It matters for a pool. [`Self::from_ab`] and
    /// [`ExternalPair::add_delta`] build moment-free pairs on purpose - they
    /// exist to fold a finished adapter, and nothing there will be stepped.
    /// An adapter that will be trained further after a round trip through
    /// disk must come back with its moments, or every re-admission restarts
    /// its momentum while the run goes on looking healthy.
    pub fn has_moments(&self) -> bool {
        self.ma.len() == self.a.len() && self.mb.len() == self.b.len()
    }

    /// Give a moment-free pair fresh, zeroed optimiser state so it can be
    /// stepped at all. This is a RESTART, not a resume: use it when starting
    /// a new run from trained weights, never to paper over moments that
    /// should have been persisted.
    pub fn restart_moments(&mut self) {
        self.ma = vec![0.0; self.a.len()];
        self.va = vec![0.0; self.a.len()];
        self.mb = vec![0.0; self.b.len()];
        self.vb = vec![0.0; self.b.len()];
    }

    /// `w += scale·B·A` in `W`'s `[out×in]` row-major layout.
    pub fn delta(&self, scale: f32, w: &mut [f32]) {
        self.delta_strided(scale, w, 0, self.inn, 0);
    }

    /// `out_buf[(row0+o)·row_stride + col0 + i] += scale·(B·A)[o,i]` - the
    /// fused-tensor fold: row slices use `row0`, a column split uses
    /// `col0`/`row_stride`.
    pub fn delta_strided(&self, scale: f32, out_buf: &mut [f32], row0: usize, row_stride: usize, col0: usize) {
        // One output row per task. The rows are disjoint and each keeps its own
        // `k` loop in ascending order, so this is bit-identical to the serial
        // walk - which matters: a LoRA run's whole point is that `apply` at
        // `B = 0` reproduces the base weights exactly.
        let span = &mut out_buf[row0 * row_stride..(row0 + self.out) * row_stride];
        par::rows_mut(span, row_stride, |o, row| {
            let brow = &self.b[o * self.r..(o + 1) * self.r];
            let wrow = &mut row[col0..col0 + self.inn];
            for (k, &bk) in brow.iter().enumerate() {
                let bok = bk * scale;
                if bok == 0.0 {
                    continue;
                }
                let arow = &self.a[k * self.inn..(k + 1) * self.inn];
                for i in 0..self.inn {
                    wrow[i] += bok * arow[i];
                }
            }
        });
    }

    /// Project the base-weight grad `dW [out×in]` to `(dA [r×in], dB [out×r])`:
    /// `dA = scale·Bᵀ·dW`, `dB = scale·dW·Aᵀ`.
    /// Both halves run over the same `dW` but are parallel on different axes,
    /// because that is what keeps each of them bit-identical to the serial
    /// walk: `dB`'s rows are independent per output row, while `dA`'s entries
    /// are a SUM over output rows, so its tasks split the `r` adapter rows and
    /// keep the `o` accumulation in ascending order. A `dA` split over `o`
    /// would reassociate that sum and move a training trajectory's last bits.
    pub fn project(&self, dw: &[f32], scale: f32) -> (Vec<f32>, Vec<f32>) {
        let mut da = vec![0.0f32; self.r * self.inn];
        let mut db = vec![0.0f32; self.out * self.r];
        par::rows_mut(&mut db, self.r, |o, dbrow| {
            let dwrow = &dw[o * self.inn..(o + 1) * self.inn];
            for (k, slot) in dbrow.iter_mut().enumerate() {
                let arow = &self.a[k * self.inn..(k + 1) * self.inn];
                let mut acc = 0.0f32;
                for i in 0..self.inn {
                    acc += dwrow[i] * arow[i];
                }
                *slot = acc * scale;
            }
        });
        par::rows_mut(&mut da, self.inn, |k, darow| {
            for o in 0..self.out {
                let bok = self.b[o * self.r + k] * scale;
                if bok == 0.0 {
                    continue;
                }
                let dwrow = &dw[o * self.inn..(o + 1) * self.inn];
                for i in 0..self.inn {
                    darow[i] += bok * dwrow[i];
                }
            }
        });
        (da, db)
    }

    /// One Adam step on `A` alone (β 0.9/0.999, eps 1e-8, no weight decay).
    /// Split out from [`Pair::adam_step`] so LoRA+ can give `A`/`B`
    /// different effective learning rates while a plain `lr_ratio == 1.0`
    /// caller reproduces today's single call bit-for-bit.
    pub fn adam_a(&mut self, da: &[f32], lr: f32, t: u64) {
        adam(&mut self.a, &mut self.ma, &mut self.va, da, lr, t);
    }

    /// One Adam step on `B` alone. See [`Pair::adam_a`].
    pub fn adam_b(&mut self, db: &[f32], lr: f32, t: u64) {
        adam(&mut self.b, &mut self.mb, &mut self.vb, db, lr, t);
    }

    /// One Adam step on `A,B` (β 0.9/0.999, eps 1e-8, no weight decay).
    pub fn adam_step(&mut self, da: &[f32], db: &[f32], lr: f32, t: u64) {
        self.adam_a(da, lr, t);
        self.adam_b(db, lr, t);
    }
}

/// A `[rows, cols]` row-major matrix read straight out of an adapter file -
/// one Kronecker factor, or one factor's reconstruction. See [`Lokr`].
#[derive(Clone)]
pub struct Factor {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Factor {
    fn new(shape: &[usize], data: Vec<f32>, what: &str) -> Result<Factor, String> {
        if shape.len() != 2 || shape[0] * shape[1] != data.len() {
            return Err(format!("{what} is {shape:?}, expected a 2-D matrix matching its data"));
        }
        Ok(Factor { rows: shape[0], cols: shape[1], data })
    }

    /// `self · rhs`, the reconstruction of a factor a file stored low-rank
    /// (`lokr_w1 = lokr_w1_a @ lokr_w1_b`).
    fn matmul(&self, rhs: &Factor, what: &str) -> Result<Factor, String> {
        if self.cols != rhs.rows {
            return Err(format!(
                "{what}: [{}, {}] @ [{}, {}] do not compose",
                self.rows, self.cols, rhs.rows, rhs.cols
            ));
        }
        let mut out = vec![0.0f32; self.rows * rhs.cols];
        for i in 0..self.rows {
            for k in 0..self.cols {
                let s = self.data[i * self.cols + k];
                if s == 0.0 {
                    continue;
                }
                let (r, o) = (&rhs.data[k * rhs.cols..(k + 1) * rhs.cols], &mut out[i * rhs.cols..(i + 1) * rhs.cols]);
                for j in 0..rhs.cols {
                    o[j] += s * r[j];
                }
            }
        }
        Ok(Factor { rows: self.rows, cols: rhs.cols, data: out })
    }
}

/// A **LoKr** (low-rank Kronecker) adapter for one linear:
/// `ΔW = mult · (W1 ⊗ W2)`, `[w1.rows·w2.rows, w1.cols·w2.cols]`.
///
/// Genuinely different math from LoRA, not a naming variant of it: LoRA's
/// delta is a low-rank PRODUCT `B·A`, LoKr's is a Kronecker product of two
/// small factors, which is full rank in general.
pub struct Lokr {
    pub w1: Factor,
    pub w2: Factor,
}

/// Which family a third-party file uses for one target, with that family's
/// own factors. See [`read_external_adapter`].
pub enum ExternalDelta {
    /// `ΔW = mult · B·A`, `A [r×in]` ("down"), `B [out×r]` ("up").
    Lora { r: usize, a: Vec<f32>, b: Vec<f32> },
    /// `ΔW = mult · (W1 ⊗ W2)`.
    Lokr(Lokr),
}

/// One linear's adapter exactly as a THIRD-PARTY file stores it, with the
/// base tensor key it targets already resolved. See [`read_external_adapter`].
pub struct ExternalPair {
    /// The base tensor this adapts, in the model's own naming
    /// (`<stem>.weight`, the `diffusion_model.` or `base_model.model.`
    /// prefix stripped).
    pub base_key: String,
    /// The adapter's own stem, for error messages.
    pub stem: String,
    pub out: usize,
    pub inn: usize,
    /// The file's own rank for this target: LoRA's `r`, LoKr's decomposition
    /// dimension, or 0 for a LoKr whose factors are both stored full (which
    /// has no rank - see [`ExternalPair::alpha_mult`]).
    pub r: usize,
    /// The multiplier the file's own `.alpha` resolves to, ON TOP of the
    /// caller's strength.
    ///
    /// * **LoRA**: `alpha/r`, or 1.0 when the file carries no `.alpha`.
    ///   ai-toolkit writes `alpha == rank` and strips the key on PEFT-format
    ///   saves; ComfyUI's adapter uses 1.0 outright when it is missing.
    /// * **LoKr**: `alpha/dim` ONLY when a factor is stored decomposed, `dim`
    ///   being that decomposition's inner dimension; **1.0 when both factors
    ///   are stored full, whatever the file's `.alpha` says**. Both reference
    ///   implementations do exactly this (ComfyUI leaves its `dim` unset and
    ///   falls back to `alpha = 1.0`; LyCORIS overwrites `alpha` with
    ///   `lora_dim` in full-factor mode so `alpha/dim == 1`), and real
    ///   ai-toolkit LoKr files rely on it - they store a sentinel `alpha`
    ///   around 1e10 that would destroy the weights if it were honoured.
    pub alpha_mult: f32,
    /// The family and its factors.
    pub delta: ExternalDelta,
}

impl ExternalPair {
    /// `"lora"` or `"lokr"` - which family this target's delta comes from.
    pub fn family(&self) -> &'static str {
        match self.delta {
            ExternalDelta::Lora { .. } => "lora",
            ExternalDelta::Lokr(_) => "lokr",
        }
    }

    /// This pair as a [`RuntimeDelta`] over the whole `[out, in]` tensor, or
    /// `None` for a family that HAS no low-rank form.
    ///
    /// LoKr is that family: its delta is a Kronecker product, full rank in
    /// general, so there is no `B·(A·x)` to evaluate beside the base matmul -
    /// it can only be folded. Saying so by returning `None` (rather than
    /// approximating it) keeps the caller's choice explicit: a stack
    /// containing a LoKr folds, as it always did.
    pub fn runtime_delta(&self, strength: f32) -> Option<RuntimeDelta> {
        let ExternalDelta::Lora { r, a, b } = &self.delta else { return None };
        let s = strength * self.alpha_mult;
        Some(RuntimeDelta {
            key: self.base_key.clone(),
            row0: 0,
            row_stride: self.inn,
            col0: 0,
            elems: self.out * self.inn,
            pair: Pair::from_ab(self.out, self.inn, *r, a.clone(), b.iter().map(|v| v * s).collect()),
        })
    }

    /// Add `scale · alpha_mult · ΔW` into `w`, the base tensor's row-major
    /// `[out, in]` data.
    pub fn add_delta(&self, scale: f32, w: &mut [f32]) {
        let s = scale * self.alpha_mult;
        match &self.delta {
            // Reuses the ONE `B·A` implementation ([`Pair::delta`]) rather
            // than growing a second one.
            ExternalDelta::Lora { r, a, b } => {
                Pair::from_ab(self.out, self.inn, *r, a.clone(), b.clone()).delta(s, w)
            }
            ExternalDelta::Lokr(kr) => kron_delta(kr, s, w),
        }
    }
}

/// `w[i1·r2+i2, j1·c2+j2] += scale · W1[i1,j1] · W2[i2,j2]` - the Kronecker
/// product, accumulated straight into the base tensor rather than
/// materialized. On klein-9b's `qkv` the product is `[12288, 4096]`, 50M
/// floats; building it only to add it once would double the peak for nothing.
///
/// One task per output row. The rows are disjoint and each keeps its `j1`
/// walk in ascending order, so this is bit-identical to the serial version -
/// the same property [`Pair::delta_strided`] is written for, and for the same
/// reason: a fold whose result depended on the thread count would make an
/// adapted generation irreproducible.
fn kron_delta(kr: &Lokr, scale: f32, w: &mut [f32]) {
    let (r1, c1) = (kr.w1.rows, kr.w1.cols);
    let (r2, c2) = (kr.w2.rows, kr.w2.cols);
    let stride = c1 * c2;
    debug_assert_eq!(w.len(), r1 * r2 * stride);
    par::rows_mut(w, stride, |o, row| {
        let (i1, i2) = (o / r2, o % r2);
        let w2row = &kr.w2.data[i2 * c2..(i2 + 1) * c2];
        for j1 in 0..c1 {
            let s = kr.w1.data[i1 * c1 + j1] * scale;
            if s == 0.0 {
                continue;
            }
            let chunk = &mut row[j1 * c2..(j1 + 1) * c2];
            for j2 in 0..c2 {
                chunk[j2] += s * w2row[j2];
            }
        }
    });
}

/// The `(A-suffix, B-suffix)` spellings a third-party adapter may use, in the
/// aliases ComfyUI's own loader accepts. `A`/"down" first, `B`/"up" second.
/// PEFT's own spelling keeps the adapter's name (`default` unless one was
/// given) when a state dict is saved without stripping it.
const EXTERNAL_SUFFIXES: [(&str, &str); 4] = [
    (".lora_A.weight", ".lora_B.weight"),
    (".lora_A.default.weight", ".lora_B.default.weight"),
    (".lora_down.weight", ".lora_up.weight"),
    (".lora.down.weight", ".lora.up.weight"),
];

/// The LyCORIS / kohya-ss LoKr factor spellings, per target stem. A factor is
/// either stored whole (`lokr_w1`) or as its own low-rank pair
/// (`lokr_w1_a` @ `lokr_w1_b`), and a single file may do it differently for
/// `w1` than for `w2`.
const LOKR_SUFFIXES: [&str; 6] =
    [".lokr_w1", ".lokr_w2", ".lokr_w1_a", ".lokr_w1_b", ".lokr_w2_a", ".lokr_w2_b"];

/// The base tensor stem a third-party adapter key's stem targets: without the
/// `diffusion_model.` prefix ComfyUI exports carry, or the
/// `base_model.model.` wrapper of an adapter PEFT saved.
fn base_stem(stem: &str) -> &str {
    stem.strip_prefix("diffusion_model.").or_else(|| stem.strip_prefix("base_model.model.")).unwrap_or(stem)
}

/// Read a third-party (ai-toolkit / ComfyUI / diffusers / LyCORIS)
/// `.safetensors` adapter into per-linear [`ExternalPair`]s, resolving each to
/// the base tensor key it targets.
///
/// Key matching is ComfyUI's: strip a leading `diffusion_model.` or PEFT's
/// `base_model.model.` wrapper (`base_stem`), strip the family suffix, and the remaining stem plus `.weight` is the base tensor.
/// `.alpha`, when present, is read as the scalar it is.
///
/// **Two families, decided per target stem**, because one file adapts every
/// linear the same way but a STACK may mix files:
/// * **LoRA** - `.lora_A/.lora_B` (and the `.lora_down/.lora_up`,
///   `.lora.down/.lora.up` aliases). `ΔW = (α/r)·B·A`.
/// * **LoKr** - `.lokr_w1`/`.lokr_w2`, either of which may instead be stored
///   as its own low-rank pair (`.lokr_w1_a` @ `.lokr_w1_b`).
///   `ΔW = mult·(W1 ⊗ W2)`. See [`ExternalPair::alpha_mult`] for the scale
///   convention, which is NOT LoRA's.
///
/// **Every key must be understood.** An unrecognised name, a half pair, a
/// mismatched `r`, or a stem carrying both families is an error naming the
/// tensor - never a skip. A loader that quietly drops keys returns base-model
/// output that looks like a successful adapted run, which is the single worst
/// outcome for this feature.
pub fn read_external_adapter(path: &str) -> Result<Vec<ExternalPair>, String> {
    let header_alpha = header_alpha(path)?;
    let tensors = checkpoint::safetensors::read(path)?;
    let mut a: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
    let mut b: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
    // stem -> suffix (without the leading dot) -> factor.
    let mut kr: HashMap<String, HashMap<&'static str, Factor>> = HashMap::new();
    let mut alpha: HashMap<String, f32> = HashMap::new();
    for t in tensors {
        let name = t.name.as_str();
        // `__metadata__` never reaches here (the reader drops it); anything
        // else that is not an adapter key means we do not understand the file.
        let mut matched = false;
        for (sa, sb) in EXTERNAL_SUFFIXES {
            if let Some(stem) = name.strip_suffix(sa) {
                a.insert(stem.to_string(), (t.shape.clone(), t.data.clone()));
                matched = true;
                break;
            }
            if let Some(stem) = name.strip_suffix(sb) {
                b.insert(stem.to_string(), (t.shape.clone(), t.data.clone()));
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }
        // Refused by name, and BEFORE its shape is checked: `lokr_t2` is the
        // convolutional CP-decomposition factor, 4-D in the wild, which no
        // linear target can be. Reading the rest of such a file would
        // half-apply the adapter.
        if name.ends_with(".lokr_t2") {
            return Err(format!(
                "lora {path}: '{name}' is a LoKr key this loader does not implement \
                 (lokr_t2 is the convolutional factor; only linear targets are supported)"
            ));
        }
        // Longest first: `.lokr_w1_a` must not be read as `.lokr_w1` plus a
        // stem ending in `_a`.
        let mut best: Option<&'static str> = None;
        for s in LOKR_SUFFIXES {
            if name.ends_with(s) && best.is_none_or(|prev| s.len() > prev.len()) {
                best = Some(s);
            }
        }
        if let Some(s) = best {
            let stem = name.strip_suffix(s).expect("matched above").to_string();
            let f = Factor::new(&t.shape, t.data, &format!("lora {path}: '{name}'"))?;
            kr.entry(stem).or_default().insert(&s[1..], f);
            continue;
        }
        if let Some(stem) = name.strip_suffix(".alpha") {
            let v = t
                .data
                .first()
                .copied()
                .ok_or_else(|| format!("lora {path}: '{name}' is an empty alpha scalar"))?;
            alpha.insert(stem.to_string(), v);
            continue;
        }
        return Err(format!(
            "lora {path}: unrecognised tensor '{name}' (expected a \
             .lora_A/.lora_B, .lora_down/.lora_up, .lokr_w1/.lokr_w2 \
             (optionally _a/_b) or .alpha key)"
        ));
    }
    if a.is_empty() && kr.is_empty() {
        return Err(format!("lora {path}: no LoRA or LoKr pairs found in this file"));
    }
    for stem in b.keys() {
        if !a.contains_key(stem) {
            return Err(format!("lora {path}: '{stem}' has an up/B half but no down/A half"));
        }
    }
    for stem in kr.keys() {
        if a.contains_key(stem) || b.contains_key(stem) {
            return Err(format!(
                "lora {path}: '{stem}' carries BOTH LoRA and LoKr keys - the two are different \
                 deltas, and there is no defined way to read a target as both"
            ));
        }
    }
    let mut stems: Vec<String> = a.keys().chain(kr.keys()).cloned().collect();
    stems.sort();
    let mut out = Vec::with_capacity(stems.len());
    for stem in stems {
        let base_key = format!("{}.weight", base_stem(&stem));
        let al = alpha.get(&stem).copied().or(header_alpha);
        let pair = match kr.remove(&stem) {
            Some(factors) => read_lokr(path, &stem, base_key, factors, al)?,
            None => {
                let (ashape, adata) = a.remove(&stem).expect("stem came from a or kr");
                let (bshape, bdata) = b
                    .remove(&stem)
                    .ok_or_else(|| format!("lora {path}: '{stem}' has a down/A half but no up/B half"))?;
                if ashape.len() != 2 || bshape.len() != 2 {
                    return Err(format!(
                        "lora {path}: '{stem}' is {ashape:?}/{bshape:?}, expected two 2-D matrices"
                    ));
                }
                let (r, inn) = (ashape[0], ashape[1]);
                let (o, rb) = (bshape[0], bshape[1]);
                if r != rb {
                    return Err(format!(
                        "lora {path}: '{stem}' rank disagrees - A is {ashape:?} (r={r}), B is {bshape:?} (r={rb})"
                    ));
                }
                if adata.len() != r * inn || bdata.len() != o * r {
                    return Err(format!("lora {path}: '{stem}' tensor data does not match its shape"));
                }
                ExternalPair {
                    base_key,
                    stem: stem.clone(),
                    out: o,
                    inn,
                    r,
                    // Both references resolve an absent `.alpha` to a
                    // multiplier of exactly 1.0: ai-toolkit writes
                    // alpha == rank (so alpha/r == 1) and strips the key on
                    // PEFT-format saves; ComfyUI's adapter uses `alpha = 1.0`
                    // outright when the tensor is missing.
                    alpha_mult: al.map(|v| v / r as f32).unwrap_or(1.0),
                    delta: ExternalDelta::Lora { r, a: adata, b: bdata },
                }
            }
        };
        out.push(pair);
    }
    Ok(out)
}

/// The file-wide `alpha` a diffusers-side PEFT trainer records once in the
/// safetensors header instead of per target, or `None` when the header
/// carries none. A value that is not a number is refused: reading it as
/// absent would apply the adapter at `r/alpha` times its trained strength.
fn header_alpha(path: &str) -> Result<Option<f32>, String> {
    let meta = checkpoint::st::read_metadata(path).map_err(|e| format!("lora {path}: cannot read the header: {e}"))?;
    let Some(v) = meta.get("alpha") else { return Ok(None) };
    match v.trim().parse::<f32>() {
        Ok(a) if a.is_finite() && a > 0.0 => Ok(Some(a)),
        _ => Err(format!("lora {path}: the header's alpha {v:?} is not a positive number")),
    }
}

/// One LoKr target: resolve `W1`/`W2` (reconstructing either from its own
/// `_a`/`_b` pair when the file stored it that way) and the scale.
///
/// The scale follows ComfyUI's `weight_adapter/lokr.py` exactly: `dim` is set
/// only by a DECOMPOSED factor's inner dimension (`w2`'s winning over `w1`'s
/// when both are decomposed, which is the order that file assigns them in),
/// and the multiplier is `alpha/dim` only when both an alpha and a `dim`
/// exist - otherwise 1.0. LyCORIS reaches the same number from the other end
/// by writing `alpha = lora_dim` in full-factor mode. See
/// [`ExternalPair::alpha_mult`].
fn read_lokr(
    path: &str,
    stem: &str,
    base_key: String,
    mut factors: HashMap<&'static str, Factor>,
    alpha: Option<f32>,
) -> Result<ExternalPair, String> {
    let mut dim = None;
    let mut take = |whole: &str, af: &str, bf: &str, dim: &mut Option<usize>| -> Result<Factor, String> {
        match factors.remove(whole) {
            Some(f) => Ok(f),
            None => {
                let (fa, fb) = (factors.remove(af), factors.remove(bf));
                match (fa, fb) {
                    (Some(fa), Some(fb)) => {
                        // ComfyUI reads the decomposition dimension off the
                        // `_b` half: `dim = w1_b.shape[0]`.
                        *dim = Some(fb.rows);
                        fa.matmul(&fb, &format!("lora {path}: '{stem}.{af}' @ '{stem}.{bf}'"))
                    }
                    _ => Err(format!(
                        "lora {path}: '{stem}' has neither a whole '{whole}' nor a complete \
                         '{af}'/'{bf}' pair"
                    )),
                }
            }
        }
    };
    let w1 = take("lokr_w1", "lokr_w1_a", "lokr_w1_b", &mut dim)?;
    let w2 = take("lokr_w2", "lokr_w2_a", "lokr_w2_b", &mut dim)?;
    if let Some((leftover, _)) = factors.into_iter().next() {
        return Err(format!("lora {path}: '{stem}.{leftover}' is a LoKr key this loader does not implement"));
    }
    Ok(ExternalPair {
        base_key,
        stem: stem.to_string(),
        out: w1.rows * w2.rows,
        inn: w1.cols * w2.cols,
        r: dim.unwrap_or(0),
        alpha_mult: match (alpha, dim) {
            (Some(al), Some(d)) => al / d as f32,
            _ => 1.0,
        },
        delta: ExternalDelta::Lokr(Lokr { w1, w2 }),
    })
}

/// A name-keyed host tensor map: `name -> (shape, row-major data)`. Every
/// architecture in this workspace already spells its own alias for exactly
/// this type (`flux2::import::Tensors`, `wan::model::Tensors`,
/// `vae::blocks::Tensors`, `s3dit::block::Tensors`, ...), so a shared fold can
/// take one map and serve all of them without any crate changing its type.
pub type Tensors = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Where ONE [`Pair`]'s delta lands inside a base tensor.
///
/// Two cases, and only two, occur across this workspace's models:
/// * an UNFUSED linear - the pair covers the whole `[out, in]` tensor
///   ([`Placement::whole`]); and
/// * a FUSED matrix - a checkpoint stores several linears stacked into one
///   tensor (`flux2`'s `qkv`, `mlp.0`, `linear1`) or side by side
///   (`linear2`'s column split), and the pair owns one rectangle of it
///   ([`Placement::fused`]).
///
/// The rectangle is expressed exactly as [`Pair::delta_strided`] takes it, so
/// this type is a description of a fold, not a second implementation of one.
pub struct Placement<'a> {
    /// The base tensor this delta is added into.
    pub key: String,
    pub pair: &'a Pair,
    /// How many values the base tensor must hold IN TOTAL - the whole fused
    /// tensor's size, not this rectangle's. It is the one number that catches
    /// an adapter built for a different variant before anything is written.
    pub elems: usize,
    /// First row of the rectangle within the base tensor.
    pub row0: usize,
    /// The base tensor's row length (`pair.inn` for an unfused linear).
    pub row_stride: usize,
    /// First column of the rectangle within a row.
    pub col0: usize,
}

impl<'a> Placement<'a> {
    /// The whole of an unfused `[out, in]` tensor.
    pub fn whole(key: impl Into<String>, pair: &'a Pair) -> Placement<'a> {
        Placement { key: key.into(), pair, elems: pair.out * pair.inn, row0: 0, row_stride: pair.inn, col0: 0 }
    }

    /// One rectangle of a fused tensor holding `elems` values in rows of
    /// `row_stride`, starting at `(row0, col0)`.
    pub fn fused(key: impl Into<String>, pair: &'a Pair, elems: usize, row0: usize, row_stride: usize, col0: usize) -> Placement<'a> {
        Placement { key: key.into(), pair, elems, row0, row_stride, col0 }
    }
}

/// The RUNTIME counterpart of a [`Placement`]: the same rectangle of the same
/// base tensor, but carried as the low-rank factors themselves so a forward can
/// evaluate `y = W·x + B·(A·x)` instead of the weight being rebuilt as
/// `W + s·B·A`.
///
/// The two are interchangeable at fp32 and emphatically NOT at int8, which is
/// the whole reason this type exists - see [`crate::dispatch::LoraW`] for the
/// measured failure mode of folding into a quantized weight grid. A build
/// therefore picks per linear: fold where the destination is fp32 (exact, and
/// free at runtime), correct at runtime where the destination is quantized.
///
/// `pair.b` carries the adapter's `α/r` scale and the caller's strength
/// ALREADY multiplied in, so both consumers - [`Self::fold_into`] and a device
/// upload - use it as-is and cannot disagree about the scale.
pub struct RuntimeDelta {
    /// The base tensor this corrects.
    pub key: String,
    /// First row of the rectangle within the base tensor.
    pub row0: usize,
    /// The base tensor's row length (`pair.inn` for an unfused linear).
    pub row_stride: usize,
    /// First column of the rectangle within a row.
    pub col0: usize,
    /// How many values the base tensor holds IN TOTAL - the same
    /// wrong-variant check [`Placement::elems`] is there for.
    pub elems: usize,
    /// `A [r, inn]` / `B [out, r]`, scale folded into `B`.
    pub pair: Pair,
}

impl RuntimeDelta {
    /// The runtime form of one placement at `scale` (the adapter's `α/r`
    /// times the caller's strength).
    pub fn from_placement(p: &Placement<'_>, scale: f32) -> RuntimeDelta {
        RuntimeDelta {
            key: p.key.clone(),
            row0: p.row0,
            row_stride: p.row_stride,
            col0: p.col0,
            elems: p.elems,
            pair: Pair::from_ab(p.pair.out, p.pair.inn, p.pair.r, p.pair.a.clone(), p.pair.b.iter().map(|v| v * scale).collect()),
        }
    }

    /// The rows `row0..row0 + out` of this delta, relative to its own first
    /// row, as a delta of their own: what a build that uploads one stored
    /// tensor as several linears (a fused projection's halves) claims per
    /// linear. `A` is shared, `B` keeps only the band's rows.
    pub fn row_band(&self, row0: usize, out: usize) -> Result<RuntimeDelta, String> {
        if out == 0 || row0 + out > self.pair.out {
            return Err(format!("lora: rows {row0}..{} of {} are outside its {} rows", row0 + out, self.key, self.pair.out));
        }
        let r = self.pair.r;
        let b = self.pair.b[row0 * r..(row0 + out) * r].to_vec();
        Ok(RuntimeDelta {
            key: self.key.clone(),
            row0: self.row0 + row0,
            row_stride: self.row_stride,
            col0: self.col0,
            elems: self.elems,
            pair: Pair::from_ab(out, self.pair.inn, r, self.pair.a.clone(), b),
        })
    }

    /// The columns `col0..col0 + inn` of this delta, relative to its own
    /// first column: what a build that uploads one stored tensor as column
    /// blocks (a down projection over two concatenated activations) claims
    /// per block. `B` is shared, `A` keeps only the band's columns.
    pub fn col_band(&self, col0: usize, inn: usize) -> Result<RuntimeDelta, String> {
        if inn == 0 || col0 + inn > self.pair.inn {
            return Err(format!("lora: columns {col0}..{} of {} are outside its {} columns", col0 + inn, self.key, self.pair.inn));
        }
        let (r, full) = (self.pair.r, self.pair.inn);
        let a = (0..r).flat_map(|i| self.pair.a[i * full + col0..i * full + col0 + inn].iter().copied()).collect();
        Ok(RuntimeDelta {
            key: self.key.clone(),
            row0: self.row0,
            row_stride: self.row_stride,
            col0: self.col0 + col0,
            elems: self.elems,
            pair: Pair::from_ab(self.pair.out, inn, r, a, self.pair.b.clone()),
        })
    }

    /// Does this delta correct exactly the rectangle a build is about to
    /// upload? Every field must agree: a partial match is a different linear,
    /// and applying a delta to the wrong rows is worse than not applying it.
    pub fn covers(&self, key: &str, row_stride: usize, row0: usize, out: usize, col0: usize, inn: usize) -> bool {
        self.key == key && self.row_stride == row_stride && self.row0 == row0 && self.col0 == col0 && self.pair.out == out && self.pair.inn == inn
    }

    /// Absorb a second adapter's delta over the SAME rectangle by
    /// concatenating on the rank axis: `s₁B₁A₁ + s₂B₂A₂ = [s₁B₁ | s₂B₂] ·
    /// [A₁; A₂]`. That is the documented stacking semantics (deltas over one
    /// linear SUM) reached with one rank-`r₁+r₂` correction rather than two
    /// passes over the output.
    pub fn absorb(&mut self, other: &Pair) {
        assert_eq!((self.pair.out, self.pair.inn), (other.out, other.inn), "RuntimeDelta::absorb: shapes differ");
        let (r1, r2) = (self.pair.r, other.r);
        let mut b = Vec::with_capacity(self.pair.out * (r1 + r2));
        for o in 0..self.pair.out {
            b.extend_from_slice(&self.pair.b[o * r1..(o + 1) * r1]);
            b.extend_from_slice(&other.b[o * r2..(o + 1) * r2]);
        }
        let mut a = std::mem::take(&mut self.pair.a);
        a.extend_from_slice(&other.a);
        self.pair = Pair::from_ab(self.pair.out, self.pair.inn, r1 + r2, a, b);
    }

    /// Fold this delta into the base weight after all - what a build does for
    /// a linear it is going to upload at **fp32**, where folding is exact and a
    /// runtime correction would only cost dispatches.
    ///
    /// `w` is the `[out, inn]` rectangle ALREADY EXTRACTED from the fused
    /// tensor (the shape a build hands to its uploader), not the fused tensor
    /// itself - the rectangle's own offsets are therefore zero here, and
    /// [`Self::row0`]/[`Self::col0`] describe where a caller found it, not how
    /// to index what it passes. The ONE `B·A` implementation
    /// ([`Pair::delta_strided`], via [`Pair::delta`]) does the arithmetic, so
    /// the two dispositions of the same delta cannot drift.
    pub fn fold_into(&self, w: &mut [f32]) {
        assert_eq!(w.len(), self.pair.out * self.pair.inn, "RuntimeDelta::fold_into wants the extracted [out, inn] rectangle");
        self.pair.delta(1.0, w);
    }

    /// `B [out, r]` transposed to `[r, out]` - the layout
    /// [`crate::dispatch::LoraW`] uploads, so the accumulate kernel's `B` read
    /// is coalesced.
    pub fn b_transposed(&self) -> Vec<f32> {
        let (out, r) = (self.pair.out, self.pair.r);
        let mut bt = vec![0.0f32; r * out];
        for o in 0..out {
            for k in 0..r {
                bt[k * out + o] = self.pair.b[o * r + k];
            }
        }
        bt
    }
}

/// A base [`checkpoint::TensorSource`] read with a [`RuntimeLora`]'s
/// corrections folded in ([`RuntimeLora::folded`]). Every read goes through
/// the base's bounded chunked reader: a targeted tensor is folded a block of
/// whole rows at a time (row `o` of a correction needs only row `o` of `B`),
/// so folding never holds more than one chunk beyond what the caller asked
/// for. Every other tensor is the base's own, packed views included.
pub struct FoldedTensors<'a> {
    base: &'a dyn checkpoint::TensorSource,
    lora: &'a RuntimeLora,
}

/// Values per chunk [`FoldedTensors`] reads a tensor in.
const FOLD_CHUNK: usize = 1 << 22;

impl FoldedTensors<'_> {
    fn targeted(&self, name: &str) -> bool {
        self.lora.deltas.iter().any(|d| d.key == name)
    }

    /// `name` in ordered chunks of whole rows, each with every correction
    /// aimed at its rows folded in; the corrections are marked applied.
    fn folded_chunks(&self, name: &str, max_elems: usize, f: &mut dyn FnMut(u64, &[f32])) -> bool {
        let deltas: Vec<(&RuntimeDelta, &std::cell::Cell<bool>)> = self.lora.deltas.iter().zip(&self.lora.used).filter(|(d, _)| d.key == name).collect();
        let stride = deltas[0].0.row_stride;
        let corrections: Vec<&RuntimeDelta> = deltas.iter().map(|(d, _)| *d).collect();
        assert!(deltas.iter().all(|(d, _)| d.row_stride == stride), "lora: the corrections of {name} disagree on its row length");
        let found = self.base.with_tensor_chunks(name, (max_elems / stride).max(1) * stride, &mut |off, chunk| {
            assert!((off as usize).is_multiple_of(stride) && chunk.len().is_multiple_of(stride), "lora: {name}: a chunk of {} values at {off} is not whole rows of {stride}", chunk.len());
            let first = off as usize / stride;
            let mut out = chunk.to_vec();
            // One task per row: rows are disjoint and each sums its rank in
            // order, so the fold is the same whatever the thread count.
            par::rows_mut(&mut out, stride, |i, row_out| {
                let row = first + i;
                for d in &corrections {
                    if row < d.row0 || row >= d.row0 + d.pair.out {
                        continue;
                    }
                    let (r, inn) = (d.pair.r, d.pair.inn);
                    let b = &d.pair.b[(row - d.row0) * r..][..r];
                    let w = &mut row_out[d.col0..][..inn];
                    for (k, &bk) in b.iter().enumerate() {
                        for (wi, &ai) in w.iter_mut().zip(&d.pair.a[k * inn..(k + 1) * inn]) {
                            *wi += bk * ai;
                        }
                    }
                }
            });
            f(off, &out);
        });
        if found {
            deltas.iter().for_each(|(_, used)| used.set(true));
        }
        found
    }

    fn chunks(&self, name: &str, max_elems: usize, f: &mut dyn FnMut(u64, &[f32])) -> bool {
        if self.targeted(name) { self.folded_chunks(name, max_elems, f) } else { self.base.with_tensor_chunks(name, max_elems, f) }
    }
}

impl checkpoint::TensorSource for FoldedTensors<'_> {
    fn with_tensor(&self, name: &str, f: &mut dyn FnMut(&[f32])) -> bool {
        let mut whole = Vec::new();
        let found = self.chunks(name, FOLD_CHUNK, &mut |_, part| whole.extend_from_slice(part));
        if found {
            f(&whole);
        }
        found
    }

    fn with_tensor_chunks(&self, name: &str, max_elems: usize, f: &mut dyn FnMut(u64, &[f32])) -> bool {
        self.chunks(name, max_elems, f)
    }

    fn with_tensor_range(&self, name: &str, start: usize, len: usize, f: &mut dyn FnMut(&[f32])) -> bool {
        let mut range = Vec::with_capacity(len);
        let found = self.chunks(name, FOLD_CHUNK, &mut |off, part| {
            let (lo, hi) = (off as usize, off as usize + part.len());
            let (from, to) = (start.max(lo), (start + len).min(hi));
            if from < to {
                range.extend_from_slice(&part[from - lo..to - lo]);
            }
        });
        if !found || range.len() != len {
            return false;
        }
        f(&range);
        true
    }

    /// None of the stored views of a targeted tensor holds its folded values.
    fn raw_words(&self, name: &str) -> Option<&[u32]> {
        if self.targeted(name) { None } else { self.base.raw_words(name) }
    }

    fn with_tensor_u32_chunks(&self, name: &str, max_elems: usize, f: &mut dyn FnMut(u64, &[u32])) -> bool {
        !self.targeted(name) && self.base.with_tensor_u32_chunks(name, max_elems, f)
    }

    fn raw_blocks(&self, name: &str) -> Option<(checkpoint::gguf::BlockLayout, std::borrow::Cow<'_, [u8]>)> {
        if self.targeted(name) { None } else { self.base.raw_blocks(name) }
    }

    fn raw_block_layout(&self, name: &str) -> Option<checkpoint::gguf::BlockLayout> {
        if self.targeted(name) { None } else { self.base.raw_block_layout(name) }
    }

    fn numel(&self, name: &str) -> Option<usize> {
        self.base.numel(name)
    }

    fn advise_drop(&self, name: &str) {
        self.base.advise_drop(name)
    }

    fn packed_descriptor(&self, name: &str) -> Option<checkpoint::packed::TensorDescriptor> {
        if self.targeted(name) { None } else { self.base.packed_descriptor(name) }
    }

    fn load_packed(&self, names: &[&str], req: &checkpoint::packed::LoadRequest<'_>, sink: &mut dyn checkpoint::packed::TensorSink) -> Result<Option<checkpoint::packed::LoadReport>, String> {
        if names.iter().any(|n| self.targeted(n)) {
            return Ok(None);
        }
        self.base.load_packed(names, req, sink)
    }
}

/// Every [`RuntimeDelta`] a model build must apply, with **consumption
/// tracking**.
///
/// The tracking is the point. A fold validates every target against the tensor
/// map before writing anything, so an adapter aimed at a tensor this variant
/// does not have is a named error. A runtime correction is claimed by the
/// build as it walks its own linears, and a rectangle nothing claims would
/// otherwise vanish in silence - returning base-model output from a run the
/// user believes is adapted, the exact failure `fold_placements` refuses to
/// allow. [`Self::unapplied`] is what a build asserts on when it is done.
pub struct RuntimeLora {
    deltas: Vec<RuntimeDelta>,
    used: Vec<std::cell::Cell<bool>>,
}

impl RuntimeLora {
    /// Collect deltas, merging any two that cover the same rectangle (an
    /// adapter stack) into one rank-concatenated correction.
    pub fn new(deltas: Vec<RuntimeDelta>) -> RuntimeLora {
        let mut merged: Vec<RuntimeDelta> = Vec::with_capacity(deltas.len());
        for d in deltas {
            match merged.iter_mut().find(|m| m.covers(&d.key, d.row_stride, d.row0, d.pair.out, d.col0, d.pair.inn)) {
                Some(m) => m.absorb(&d.pair),
                None => merged.push(d),
            }
        }
        let used = merged.iter().map(|_| std::cell::Cell::new(false)).collect();
        RuntimeLora { deltas: merged, used }
    }

    pub fn is_empty(&self) -> bool {
        self.deltas.is_empty()
    }

    pub fn len(&self) -> usize {
        self.deltas.len()
    }

    /// The largest rank any single correction carries - what sizes a build's
    /// `[rows, r]` activation scratch.
    pub fn max_rank(&self) -> usize {
        self.deltas.iter().map(|d| d.pair.r).max().unwrap_or(0)
    }

    /// Every correction, after stack merging - what a caller checks an
    /// adapter's coverage against without having to re-derive the
    /// architecture's own walk.
    pub fn deltas(&self) -> &[RuntimeDelta] {
        &self.deltas
    }

    /// The delta for exactly this rectangle, marked applied. `None` when the
    /// build's linear is not an adapter target, which is the common case.
    pub fn claim(&self, key: &str, row_stride: usize, row0: usize, out: usize, col0: usize, inn: usize) -> Option<&RuntimeDelta> {
        let i = self.deltas.iter().position(|d| d.covers(key, row_stride, row0, out, col0, inn))?;
        self.used[i].set(true);
        Some(&self.deltas[i])
    }

    /// `base` with every correction folded into the tensor it targets as that
    /// tensor is read - what a build that uploads at fp32, where a fold is
    /// exact, reads through instead of attaching each correction beside its
    /// linear. A tensor's corrections are claimed when it is first read.
    pub fn folded<'a>(&'a self, base: &'a dyn checkpoint::TensorSource) -> FoldedTensors<'a> {
        FoldedTensors { base, lora: self }
    }

    /// Every rectangle no linear claimed, as `key[row0..][col0..]` labels -
    /// empty when the build covered the adapter completely.
    pub fn unapplied(&self) -> Vec<String> {
        self.deltas
            .iter()
            .zip(&self.used)
            .filter(|(_, u)| !u.get())
            .map(|(d, _)| format!("{} rows {}..{} cols {}..{}", d.key, d.row0, d.row0 + d.pair.out, d.col0, d.col0 + d.pair.inn))
            .collect()
    }

    /// Panic naming every rectangle the build failed to apply. Called once a
    /// build has walked all of its linears.
    pub fn assert_fully_applied(&self) {
        let missed = self.unapplied();
        assert!(missed.is_empty(), "lora: {} adapter rectangles were never applied by the model build: {}", missed.len(), missed.join(", "));
    }

    /// Validate every delta's target against the checkpoint's own declared
    /// shapes BEFORE a build starts - the same "a rejected adapter changes
    /// nothing" contract [`fold_placements`] gives, expressed against shapes
    /// rather than a materialized map.
    pub fn validate(&self, numel: &dyn Fn(&str) -> Option<usize>) -> Result<(), String> {
        for d in &self.deltas {
            match numel(&d.key) {
                None => return Err(format!("lora: base tensor {} missing", d.key)),
                Some(n) if n != d.elems => return Err(format!("lora: {} is {n} elems, adapter expects {}", d.key, d.elems)),
                Some(_) => {}
            }
        }
        Ok(())
    }
}

/// Add `scale·(B·A)` into `ts` for every placement, in list order.
///
/// **Every placement is validated against `ts` BEFORE anything is written**,
/// so a rejected adapter leaves the map exactly as it was rather than half
/// folded. That matters more here than the extra pass costs: the map is what a
/// model is then built from, and a half-folded map builds a model that is
/// neither the base nor the adapted one, from a call that returned an error
/// the caller may well have logged and continued past.
///
/// An absent or mis-sized target is an error naming the tensor - never a skip.
/// A loader that quietly drops a target returns base-model output from a run
/// the user believes is adapted, which is the worst outcome this layer has.
///
/// An empty list is a byte-for-byte no-op and touches nothing.
pub fn fold_placements(ts: &mut Tensors, scale: f32, ps: &[Placement<'_>]) -> Result<(), String> {
    for p in ps {
        match ts.get(&p.key) {
            None => return Err(format!("lora: base tensor {} missing", p.key)),
            Some((_, data)) if data.len() != p.elems => {
                return Err(format!("lora: {} is {} elems, adapter expects {}", p.key, data.len(), p.elems))
            }
            Some(_) => {}
        }
    }
    for p in ps {
        let w = &mut ts.get_mut(&p.key).expect("validated above").1;
        p.pair.delta_strided(scale, w, p.row0, p.row_stride, p.col0);
    }
    Ok(())
}

/// What one adapter's fold moved, for the caller to log. A run that claims to
/// be adapted should be able to say how much of the model it actually changed,
/// so a silent no-op cannot hide behind a clean exit.
#[derive(Clone, Debug, PartialEq)]
pub struct FoldReport {
    pub path: String,
    /// Which adapter family the file turned out to be: `"brain"` for the
    /// caller's own trained container, or a third-party file's own family -
    /// `"lora"`, `"lokr"`, or `"lora+lokr"` for one that uses both across
    /// different targets. Worth saying out loud: the families are different
    /// math, and "the adapter loaded" is not the same claim as "it loaded as
    /// what you think it is".
    pub family: &'static str,
    /// Adapted linears (a full-coverage FLUX.2 klein-9b adapter has 112).
    pub pairs: usize,
    /// The file's rank, or the largest one if it is not uniform. 0 for a LoKr
    /// whose factors are all stored full, which has no rank.
    pub rank: usize,
    /// The strength the delta was scaled by.
    pub strength: f32,
}

impl FoldReport {
    /// True for a third-party `.safetensors` file, false for the caller's own
    /// trained-adapter container.
    pub fn external(&self) -> bool {
        self.family != "brain"
    }
}

impl std::fmt::Display for FoldReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "folded {} adapter {} - {} linears, rank {}, strength {}", self.family, self.path, self.pairs, self.rank, self.strength)
    }
}

/// Fold a LIST of adapter files into one tensor map - the multi-adapter
/// primitive. `specs` is `(path, strength)` in the order the caller wants them
/// applied.
///
/// ## Order
///
/// Adapters fold **in list order onto the same map**: adapter *n+1* reads the
/// map adapter *n* already changed, so the fold is a composition, not a set.
/// With additive low-rank deltas the arithmetic is
/// `W' = W + Σᵢ sᵢ·(αᵢ/rᵢ)·Bᵢ·Aᵢ`, i.e. each strength multiplies only its own
/// adapter's delta. Two adapters over the same linear therefore SUM there -
/// they do not average, and the second does not replace the first - so
/// stacking a face adapter at 1.0 with a style adapter at 1.0 moves that
/// weight by the sum of both trained deltas, which is usually more than either
/// was validated at. Lowering each one's strength is the dial for that; the
/// order itself only reaches the result through float rounding, which is why
/// it is defined rather than left to a hash map's iteration.
///
/// ## Format
///
/// A `.safetensors` path is a THIRD-PARTY (ai-toolkit / ComfyUI / diffusers)
/// adapter over whole fused matrices and is handled here, by
/// [`fold_external_into`]. Anything else is the architecture's own trained
/// container and goes to `native`, which must load it and fold it at the given
/// strength, returning `(adapted linears, rank)` for the report. Only the
/// architecture knows its own block walk and fused offsets, so that half stays
/// a closure - exactly as [`Pair::new`] keeps the init distribution caller-side.
///
/// `arch` names the architecture in error messages ("...which this FLUX.2
/// variant does not have").
///
/// An empty `specs` is a byte-for-byte no-op: nothing is read, nothing is
/// loaded, and the map is not touched.
pub fn fold_adapter_files(
    ts: &mut Tensors,
    specs: &[(&str, f32)],
    arch: &str,
    mut native: impl FnMut(&str, &mut Tensors, f32) -> Result<(usize, usize), String>,
) -> Result<Vec<FoldReport>, String> {
    let mut out = Vec::with_capacity(specs.len());
    for &(path, strength) in specs {
        if path.ends_with(".safetensors") {
            let info = fold_external_into(path, ts, strength, arch)?;
            out.push(FoldReport { path: path.to_string(), family: info.family, pairs: info.pairs, rank: info.rank, strength });
        } else {
            let (pairs, rank) = native(path, ts, strength)?;
            out.push(FoldReport { path: path.to_string(), family: "brain", pairs, rank, strength });
        }
    }
    Ok(out)
}

/// What [`fold_external_into`] folded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExternalFold {
    /// Adapted linears.
    pub pairs: usize,
    /// The file's rank, or the largest one if it is not uniform. 0 for a LoKr
    /// stored with full factors, which has no rank.
    pub rank: usize,
    /// The `strength` the delta was scaled by.
    pub scale: f32,
    /// `"lora"`, `"lokr"`, or `"lora+lokr"`.
    pub family: &'static str,
}

/// Fold a THIRD-PARTY (ai-toolkit / ComfyUI / diffusers / LyCORIS)
/// `.safetensors` adapter into a base tensor map, so an unchanged generation
/// run produces adapter-conditioned output.
///
/// This is the other direction from an architecture's own trained container:
/// that one holds per-slice pairs over `q`/`k`/`v` separately, while a
/// third-party file adapts the FUSED matrices - one shared `A` for the whole
/// `qkv` - which is a strictly simpler fold, because every target is then a
/// whole tensor at offset 0.
///
/// ## Semantics, taken from the reference implementations
///
/// **LoRA**: `W += strength · (alpha/r) · B·A`, matching ComfyUI's weight
/// adapter (`comfy/weight_adapter/lora.py`: `weight += (strength * alpha) *
/// mm(mat1, mat2)` with `mat1` the up/`lora_B` and `mat2` the down/`lora_A`,
/// and `alpha = v[2]/rank` or `1.0` when no `.alpha` tensor is present) and
/// ai-toolkit's trainer (`toolkit/network_mixins.py`: `scale = alpha /
/// lora_dim`, alpha initialised to the rank and stripped from PEFT-format
/// saves). `B·A` needs no transpose: both store PyTorch `nn.Linear` weights
/// `[out, in]`, which is already brain's row-major manifest layout.
///
/// **LoKr**: `W += strength · mult · (W1 ⊗ W2)`, matching
/// `comfy/weight_adapter/lokr.py` (`weight += (strength * alpha) *
/// torch.kron(w1, w2)`), with `mult` per [`ExternalPair::alpha_mult`] - which
/// for a full-factor file is 1.0 and NOT the stored alpha.
///
/// `strength` is ComfyUI's `strength_model` - a user dial, default 1.0, NOT a
/// value read from the file.
///
/// `arch` names the architecture in the "this adapter targets a tensor you do
/// not have" message, which is the message a wrong-base-model adapter
/// produces and therefore the one that has to say which base was expected.
///
/// Every target is validated against the base map BEFORE anything is written,
/// so a rejected adapter leaves the weights untouched rather than half folded.
pub fn fold_external_into(path: &str, ts: &mut Tensors, strength: f32, arch: &str) -> Result<ExternalFold, String> {
    let pairs = read_external_adapter(path)?;
    // A key that matches nothing is a hard error naming the tensor: silently
    // skipping it would return base-model output from a run the user believes
    // is adapted. This layer can also say WHY a name is unknown - the adapter
    // is for another model - and name the adapter's own stem alongside it.
    for p in &pairs {
        match ts.get(&p.base_key) {
            None => {
                return Err(format!(
                    "lora {path}: adapter targets '{}' (from '{}'), which this {arch} variant \
                     does not have - wrong base model for this adapter?",
                    p.base_key, p.stem
                ))
            }
            Some((shape, data)) if shape.as_slice() != [p.out, p.inn] || data.len() != p.out * p.inn => {
                return Err(format!(
                    "lora {path}: '{}' is {shape:?} ({} values), but the {} adapter for it is [{}, {}]",
                    p.base_key,
                    data.len(),
                    p.family(),
                    p.out,
                    p.inn
                ))
            }
            Some(_) => {}
        }
    }
    let rank = pairs.iter().map(|p| p.r).max().unwrap_or(0);
    let family = match (pairs.iter().any(|p| p.family() == "lora"), pairs.iter().any(|p| p.family() == "lokr")) {
        (true, true) => "lora+lokr",
        (false, true) => "lokr",
        _ => "lora",
    };
    // Each target carries its own alpha multiplier and its own family's math,
    // so the deltas are added one at a time, in file order.
    for p in &pairs {
        let w = &mut ts.get_mut(&p.base_key).expect("validated above").1;
        p.add_delta(strength, w);
    }
    Ok(ExternalFold { pairs: pairs.len(), rank, scale: strength, family })
}

/// In-place bias-corrected Adam at the default hyperparameters
/// ([`crate::Adam::default`]), no weight decay.
pub fn adam(p: &mut [f32], m: &mut [f32], v: &mut [f32], g: &[f32], lr: f32, t: u64) {
    crate::Adam::default().update_slice(t as u32, lr, 0.0, 1.0, p, m, v, g);
}

/// Project `dw` onto `p`'s adapter grads and Adam-step them - the one-liner
/// every per-linear walk calls.
pub fn proj_step(p: &mut Pair, dw: &[f32], scale: f32, lr: f32, t: u64) {
    let (da, db) = p.project(dw, scale);
    p.adam_step(&da, &db, lr, t);
}

/// A cheap deterministic standard-normal (xorshift + paired uniform-to-normal transform half) - the
/// init distribution `s3dit::lora` seeds `A` with.
pub fn randn(s: &mut u64) -> f64 {
    let mut nx = || {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        ((*s >> 11) as f64 / (1u64 << 53) as f64).clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON)
    };
    let (u1, u2) = (nx(), nx());
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Device-side param-list LoRA adapters - see this module's own top doc
/// comment on why this is a separate family from [`Pair`] above, not a
/// unification of the two representations. `qwen3`/`qwen35moe`/`deepseek2`
/// each keep their own `LoraCfg` type (rank/alpha/targets, plus an
/// architecture-specific `targets_leaf` matcher `param_list()` consults -
/// genuinely different per architecture, not folded in here) and their own
/// public `save_adapter`/`fold_adapter_into` signatures; each is now a thin
/// wrapper over this module's generic versions, so the actual save/fold I/O
/// and the `fold_delta` math exist exactly once.
pub mod device_adapter {
    use std::collections::HashMap;

    use checkpoint::st::{Adapter, ModelCard};

    use crate::adapter::kind::{LORA_A, LORA_B};
    use crate::adapter::SAVED_SUFFIX;
    use crate::Model;

    /// Write only `model`'s adapter tensors - never the frozen base - to
    /// `path`, carrying a `ModelCard` with `variant_of: base_id` and an
    /// `Adapter` descriptor, so the adapter is discoverable and reloadable
    /// without the base's shape being re-derived by guesswork. `family` is the
    /// `ModelCard`'s architecture tag (e.g. `"qwen"`, `"qwen35"`,
    /// `"deepseekv2"`).
    pub fn save_adapter<M: Model>(
        path: &str,
        model: &M,
        rank: u32,
        alpha: f32,
        targets: &[String],
        card_id: &str,
        base_id: &str,
        family: &str,
        dataset_id: Option<&str>,
    ) -> std::io::Result<()> {
        save_adapter_with_lineage(path, model, rank, alpha, targets, card_id, base_id, family, dataset_id, None)
    }

    /// [`save_adapter`], with the training run that produced the adapter
    /// recorded on its card (`ModelCard::training`) in the same write.
    pub fn save_adapter_with_lineage<M: Model>(
        path: &str,
        model: &M,
        rank: u32,
        alpha: f32,
        targets: &[String],
        card_id: &str,
        base_id: &str,
        family: &str,
        dataset_id: Option<&str>,
        training: Option<checkpoint::st::TrainingProvenance>,
    ) -> std::io::Result<()> {
        let lora = crate::adapter::device::LoraCfg::new(rank, alpha, targets.to_vec());
        save_lora_with_lineage(path, model, &lora, card_id, base_id, family, dataset_id, training)
    }

    /// Pad one site's factors to `rank_to` and fold its scale into `B`, so a
    /// file whose targets differ in rank and alpha reads as one uniform
    /// adapter (rank `rank_to`, scale 1) in every consumer: the extra rank
    /// rows of `A` and columns of `B` are zero, which adds nothing to the
    /// product.
    fn normalized_pair(a: &[f32], b: &[f32], rank: usize, scale: f32, rank_to: usize) -> (Vec<f32>, Vec<f32>) {
        let (inn, out) = (a.len() / rank, b.len() / rank);
        let mut a2 = a.to_vec();
        a2.resize(rank_to * inn, 0.0);
        let mut b2 = vec![0.0f32; out * rank_to];
        for o in 0..out {
            for k in 0..rank {
                b2[o * rank_to + k] = b[o * rank + k] * scale;
            }
        }
        (a2, b2)
    }

    /// [`save_adapter_with_lineage`] for a model built from a `LoraCfg`:
    /// the file carries the scale each target trained with (an rsLoRA scale
    /// in the card's alpha; targets with their own rank or alpha padded to
    /// the widest rank with their scale folded into `B`).
    pub fn save_lora_with_lineage<M: Model>(
        path: &str,
        model: &M,
        lora: &crate::adapter::device::LoraCfg,
        card_id: &str,
        base_id: &str,
        family: &str,
        dataset_id: Option<&str>,
        training: Option<checkpoint::st::TrainingProvenance>,
    ) -> std::io::Result<()> {
        use crate::adapter::device::{is_adapter_param, shape_of};
        use crate::adapter::kind::{lokr_factors, DeviceKind, LOKR_W1, LOKR_W2};
        let kind = lora.kind;
        let uniform = lora.is_uniform();
        if !uniform && kind != DeviceKind::Lora {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("per-target rank and alpha are LoRA's; a {} adapter takes one setting", kind.name())));
        }
        let (rank, alpha) = if uniform { (lora.rank, lora.card_alpha()) } else { (lora.max_rank(), lora.max_rank() as f32) };
        let r = rank as usize;
        let targets = &lora.targets;
        let dims: std::collections::HashMap<String, (usize, usize)> = model.adapter_sites().into_iter().map(|site| (site.name, (site.spec.out, site.spec.inn))).collect();
        // Stacked expert pairs are written with their real rank-3 shapes, `A [E, r, in]` and `B [E, out, r]`.
        let expert_dims: std::collections::HashMap<String, (usize, usize, usize)> = model.adapter_expert_sites().into_iter().map(|site| (site.name, (site.experts, site.out, site.inn))).collect();
        if !expert_dims.is_empty() && kind != DeviceKind::Lora {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("stacked expert sites take LoRA pairs; a {} adapter has none", kind.name())));
        }
        // The adapter is every adapter tensor the model holds, not only the
        // optimised ones: LoRA-FA's `A` is frozen (it has no
        // gradient, so `param_names` omits it) yet the adapter is not
        // complete, or foldable, without it.
        let names: Vec<String> = model.param_names().into_iter().chain(model.frozen_adapter_param_names()).filter(|n| is_adapter_param(n)).collect();
        assert!(!names.is_empty(), "save_adapter: no adapter tensors in the param store");
        // The base tensors this adapter trains in full: written whole, beside the factors.
        let mut saved_names: Vec<String> = model.param_names().into_iter().filter(|n| !is_adapter_param(n) && lora.saves(n)).collect();
        saved_names.sort();
        let saved_tensors: Vec<(String, Vec<u64>, Vec<f32>)> = saved_names.iter().map(|n| { let data = model.read_weight(n); (format!("{n}{SAVED_SUFFIX}"), vec![data.len() as u64], data) }).collect();
        let mut data: std::collections::HashMap<String, Vec<f32>> = names.iter().map(|n| (n.clone(), model.read_weight(n))).collect();
        if !uniform {
            for base in names.iter().filter_map(|n| n.strip_suffix(LORA_A)).map(str::to_string).collect::<Vec<_>>() {
                let hp = lora.hp_for(&base);
                let (an, bn) = (format!("{base}{LORA_A}"), format!("{base}{LORA_B}"));
                let (a, b) = (data.remove(&an).expect("listed"), data.remove(&bn).unwrap_or_else(|| panic!("save_adapter: {bn} is missing")));
                // A stacked pair is normalized expert by expert.
                let experts = expert_dims.get(&base).map_or(1, |d| d.0);
                let (mut a2, mut b2) = (Vec::new(), Vec::new());
                for (a_e, b_e) in a.chunks(a.len() / experts).zip(b.chunks(b.len() / experts)) {
                    let (a_n, b_n) = normalized_pair(a_e, b_e, hp.rank, hp.scale(), r);
                    a2.extend(a_n);
                    b2.extend(b_n);
                }
                data.insert(an, a2);
                data.insert(bn, b2);
            }
        }
        let stacked_shape = |name: &str, len: usize| -> Option<std::io::Result<Vec<usize>>> {
            let (base, a) = match (name.strip_suffix(LORA_A), name.strip_suffix(LORA_B)) {
                (Some(base), _) => (base, true),
                (_, Some(base)) => (base, false),
                _ => return None,
            };
            let &(e, out, inn) = expert_dims.get(base)?;
            let shape = if a { vec![e, r, inn] } else { vec![e, out, r] };
            Some(if shape.iter().product::<usize>() == len {
                Ok(shape)
            } else {
                Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("save_adapter: {name} holds {len} values, not the {shape:?} of a rank-{r} pair over {e} experts of [{out}, {inn}]")))
            })
        };
        let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = names
            .into_iter()
            .map(|name| {
                let values = data.remove(&name).expect("every listed name has data");
                if let Some(shape) = stacked_shape(&name, values.len()) {
                    return shape.map(|shape| (name, shape.into_iter().map(|d| d as u64).collect(), values));
                }
                // Real 2-D shape, not the flattened `[len]` this used to
                // write - recovered by the kind's own definition from the
                // length and rank (LoRA, IA3), or from the linear's recorded
                // dimensions (a Kronecker factor has no other source).
                let shape: Vec<usize> = if let Some(base) = name.strip_suffix(LOKR_W1).or_else(|| name.strip_suffix(LOKR_W2)) {
                    let (out, inn) = *dims.get(base).unwrap_or_else(|| panic!("save_adapter: the model does not list {base} as an adapter site"));
                    let (a, c, b, d) = lokr_factors(out, inn);
                    if name.ends_with(LOKR_W1) { vec![a, b] } else { vec![c, d] }
                } else {
                    shape_of(&name, r, values.len()).unwrap_or_else(|| panic!("save_adapter: {name} holds {} elements, not a whole rank-{r} matrix", values.len()))
                };
                Ok((name, shape.into_iter().map(|d| d as u64).collect(), values))
            })
            .collect::<std::io::Result<_>>()?;

        // The leaf each pair's site answers to, as the model names it: a card's `targets` are leaves, and a site's leaf
        // is the model's to say (`attn_res.attn_queries.0` is an `attn_queries` site), not its name's last segment.
        let paired: std::collections::BTreeSet<&str> = tensors.iter().filter_map(|(n, _, _)| n.strip_suffix(LORA_A)).collect();
        let site_leaves: std::collections::BTreeMap<String, &str> =
            model.adapter_sites().into_iter().map(|s| (s.name, s.leaf)).chain(model.adapter_expert_sites().into_iter().map(|s| (s.name, s.leaf))).filter(|(name, _)| paired.contains(name.as_str())).collect();
        // A configuration that names no targets (a snapshot taken by the training loop, which builds no adapter of its
        // own) writes the leaves the model's pairs answer to, so the card names exactly the linears its tensors correct.
        let targets: Vec<String> = if targets.is_empty() { site_leaves.values().map(|leaf| leaf.to_string()).collect::<std::collections::BTreeSet<_>>().into_iter().collect() } else { targets.to_vec() };
        let mut card = ModelCard::new(card_id, family);
        card.variant_of = Some(base_id.to_string());
        card.adapter = Some(Adapter {
            kind: kind.name().to_string(),
            rank: Some(rank),
            base: Some(base_id.to_string()),
            alpha: Some(alpha),
            targets: Some(targets.clone()),
            dataset_id: dataset_id.map(str::to_string),
            per_target: None,
            modules_to_save: (!saved_names.is_empty()).then(|| saved_names.clone()),
        });
        card.training = training;

        let mut config = serde_json::json!({ "rank": rank, "alpha": alpha, "targets": targets });
        if !dims.is_empty() {
            config["sites"] = dims.iter().map(|(k, (o, i))| (k.clone(), serde_json::json!([o, i]))).collect::<serde_json::Map<_, _>>().into();
        }
        if !site_leaves.is_empty() {
            config[LEAVES_KEY] = serde_json::to_value(&site_leaves).expect("a map of strings serializes");
        }
        let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = tensors.into_iter().chain(saved_tensors).collect();
        checkpoint::st::save_safetensors(path, &tensors, &config, Some(&card))
    }

    /// One linear's factors to write with [`save_pairs`]: the base weight it
    /// corrects, the leaf of that weight's site (what a card's `targets` name),
    /// `(out, in)`, and `A [rank, in]` and `B [out, rank]` at scale 1.
    pub struct PairToSave<'a> {
        pub base: &'a str,
        pub leaf: &'a str,
        pub dims: (usize, usize),
        pub a: &'a [f32],
        pub b: &'a [f32],
    }

    /// Write factors computed without a model build (a direct edit's update)
    /// as a LoRA adapter file every reader of [`save_adapter`]'s files takes:
    /// one rank for every pair, alpha equal to it (scale 1), the card naming
    /// `base_id` and the pairs' leaves, and the sites' dimensions recorded.
    #[allow(clippy::too_many_arguments)]
    pub fn save_pairs(path: &str, rank: u32, pairs: &[PairToSave<'_>], card_id: &str, base_id: &str, family: &str, training: Option<checkpoint::st::TrainingProvenance>) -> std::io::Result<()> {
        let invalid = |why: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, why);
        if pairs.is_empty() || rank == 0 {
            return Err(invalid("save_pairs: an adapter needs at least one pair of a positive rank".into()));
        }
        let r = rank as usize;
        let mut tensors = Vec::with_capacity(pairs.len() * 2);
        let mut sites = serde_json::Map::new();
        let mut leaves = std::collections::BTreeMap::new();
        for p in pairs {
            let (out, inn) = p.dims;
            if p.a.len() != r * inn || p.b.len() != out * r {
                return Err(invalid(format!("save_pairs: {} holds A of {} and B of {} values, not rank {r} over [{out}, {inn}]", p.base, p.a.len(), p.b.len())));
            }
            tensors.push((format!("{}{LORA_A}", p.base), vec![rank as u64, inn as u64], p.a.to_vec()));
            tensors.push((format!("{}{LORA_B}", p.base), vec![out as u64, rank as u64], p.b.to_vec()));
            sites.insert(p.base.to_string(), serde_json::json!([out, inn]));
            leaves.insert(p.base.to_string(), p.leaf);
        }
        let targets: Vec<String> = leaves.values().map(|l| l.to_string()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        let alpha = rank as f32;
        let mut card = ModelCard::new(card_id, family);
        card.variant_of = Some(base_id.to_string());
        card.adapter = Some(Adapter {
            kind: "lora".to_string(),
            rank: Some(rank),
            base: Some(base_id.to_string()),
            alpha: Some(alpha),
            targets: Some(targets.clone()),
            dataset_id: None,
            per_target: None,
            modules_to_save: None,
        });
        card.training = training;
        let mut config = serde_json::json!({ "rank": rank, "alpha": alpha, "targets": targets, "sites": sites });
        config[LEAVES_KEY] = serde_json::to_value(&leaves).expect("a map of strings serializes");
        checkpoint::st::save_safetensors(path, &tensors, &config, Some(&card))
    }

    /// One linear's low-rank pair as an adapter file stores it: `A [r, in]`
    /// and `B [out, r]`, row-major, UNSCALED - the adapter's `alpha/rank`
    /// lives once on [`DeviceAdapter`], not multiplied into either factor.
    #[derive(Clone)]
    pub struct AdapterSite {
        /// The base weight this pair corrects (e.g. `blocks.0.attn.wq.weight`).
        pub base: String,
        pub a: Vec<f32>,
        pub b: Vec<f32>,
    }

    impl AdapterSite {
        /// `(out, in)` of the base weight this pair corrects, for a rank-`r`
        /// adapter.
        pub fn dims(&self, r: u32) -> (usize, usize) {
            (self.b.len() / r as usize, self.a.len() / r as usize)
        }
    }

    /// An adapter written by [`save_adapter`], read into host memory and
    /// validated, with no base model involved. Both dispositions of an
    /// adapter start here: [`fold_adapter_into`] adds its delta into a host
    /// base, and a model that applies it at runtime uploads the pairs beside
    /// an unmodified resident base.
    #[derive(Clone)]
    pub struct DeviceAdapter {
        pub rank: u32,
        pub alpha: f32,
        /// Every targeted linear, sorted by base name.
        pub sites: Vec<AdapterSite>,
        /// Base tensors the adapter carries in full (PEFT's `modules_to_save`), sorted by name: each REPLACES the
        /// base's tensor of that name wherever the adapter applies. Empty for an adapter of factors only.
        pub saved: Vec<SavedTensor>,
        /// Stacked expert pairs (per-expert factors over an `[experts, out, in]` bank), sorted by base name. Only the
        /// readers that take them fill it ([`read_adapter_with_experts`], [`parse_adapter_with_experts`]); the linear
        /// readers refuse a file that holds one, so a consumer that knows only [`Self::sites`] never drops one.
        pub experts: Vec<ExpertPair>,
        /// The leaf of the site each pair corrects as the model that saved it declares the site, by pair base name,
        /// when the file records it ([`LEAVES_KEY`]); empty for a file that records none. Read it through
        /// [`DeviceAdapter::leaf`].
        pub leaves: std::collections::BTreeMap<String, String>,
    }

    /// One stacked expert pair as an adapter file stores it: `A [experts, r, in]` and `B [experts, out, r]`,
    /// row-major, UNSCALED (the adapter's `alpha / rank` applies, as for [`AdapterSite`]). Expert `e`'s pair corrects
    /// expert `e`'s `[out, in]` matrix of the bank `base` names.
    #[derive(Clone, Debug, PartialEq)]
    pub struct ExpertPair {
        /// The expert bank this pair corrects (e.g. `layers.20.mlp.experts.w13`).
        pub base: String,
        /// Experts in the bank.
        pub experts: usize,
        pub a: Vec<f32>,
        pub b: Vec<f32>,
    }

    impl ExpertPair {
        /// `(out, in)` of each expert's matrix, for a rank-`r` adapter.
        pub fn dims(&self, r: u32) -> (usize, usize) {
            let per = self.experts * r as usize;
            (self.b.len() / per, self.a.len() / per)
        }

        /// Expert `e`'s `(A [r, in], B [out, r])`.
        pub fn expert(&self, e: usize, r: u32) -> (&[f32], &[f32]) {
            let (out, inn) = self.dims(r);
            let r = r as usize;
            (&self.a[e * r * inn..(e + 1) * r * inn], &self.b[e * out * r..(e + 1) * out * r])
        }
    }

    /// A base tensor an adapter carries in full: `data` is the whole tensor, in the base's own layout.
    #[derive(Clone, Debug, PartialEq)]
    pub struct SavedTensor {
        /// The base tensor's name (a norm gain, a gate scalar, a linear).
        pub base: String,
        pub data: Vec<f32>,
    }

    impl DeviceAdapter {
        /// The factor the low-rank product is scaled by: `alpha / rank`.
        pub fn scale(&self) -> f32 {
            self.alpha / self.rank as f32
        }

        /// The leaf of the site the pair over `base` corrects (the unit a card's `targets` and a bank's targets name):
        /// the recorded one ([`Self::leaves`]), else the base name's last component without `.weight`.
        pub fn leaf<'a>(&'a self, base: &'a str) -> &'a str {
            self.leaves.get(base).map_or_else(|| leaf_of(base), String::as_str)
        }
    }

    fn invalid(path: &str, what: String) -> std::io::Error {
        std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{path}: {what}"))
    }

    /// Read and validate an adapter file written by [`save_adapter`].
    ///
    /// Everything the file claims is checked before a caller sees it: the
    /// card must describe a `"lora"` adapter with a rank, every `.lora_a`
    /// needs its `.lora_b` (and the reverse), and both factors must be whole
    /// multiples of the rank. A card with per-target ranks is refused: this
    /// family writes one rank for every target, and applying the scalar pair
    /// to a file that says otherwise would scale some targets wrongly.
    ///
    /// A stacked expert pair (rank-3 factors, [`ExpertPair`]) is refused by name: this reader's consumers apply linear
    /// pairs only. [`read_adapter_with_experts`] takes both.
    pub fn read_adapter(adapter_path: &str) -> std::io::Result<DeviceAdapter> {
        adapter_from_model(checkpoint::st::load_safetensors(adapter_path)?, adapter_path, false).map(|(adapter, _card)| adapter)
    }

    /// [`read_adapter`] for a consumer that also applies stacked expert pairs: they land in [`DeviceAdapter::experts`],
    /// each checked to be `A [experts, rank, in]` and `B [experts, out, rank]` at the card's rank.
    pub fn read_adapter_with_experts(adapter_path: &str) -> std::io::Result<DeviceAdapter> {
        adapter_from_model(checkpoint::st::load_safetensors(adapter_path)?, adapter_path, true).map(|(adapter, _card)| adapter)
    }

    /// [`read_adapter`] over bytes the caller already holds, so the bytes a
    /// caller hashed or verified are the very bytes the factors come from -
    /// there is no second read of the file for it to change under. Returns the
    /// file's card too, parsed from the same bytes, for a caller that checks
    /// what the card says (its base, its family). `origin` only names the
    /// bytes in an error.
    pub fn parse_adapter(bytes: &[u8], origin: &str) -> std::io::Result<(DeviceAdapter, ModelCard)> {
        adapter_from_model(checkpoint::st::parse_safetensors(bytes).map_err(|e| invalid(origin, e))?, origin, false)
    }

    /// [`parse_adapter`] taking stacked expert pairs too, as [`read_adapter_with_experts`].
    pub fn parse_adapter_with_experts(bytes: &[u8], origin: &str) -> std::io::Result<(DeviceAdapter, ModelCard)> {
        adapter_from_model(checkpoint::st::parse_safetensors(bytes).map_err(|e| invalid(origin, e))?, origin, true)
    }

    /// How a pair's two factors are shaped in the file: a linear pair (`A [r, in]`, `B [out, r]`, or the flat `[len]`
    /// earlier writers used) or a stacked expert pair with its expert count.
    enum PairShape {
        Linear,
        Stacked { experts: usize, out: usize, inn: usize },
    }

    /// The shape of `base`'s pair at rank `r`, from the header shapes of its factors; anything but a linear pair (1-D or
    /// 2-D factors) or a stacked pair (`A [E, r, in]`, `B [E, out, r]`, the same `E`) is refused naming both shapes.
    fn pair_shape(base: &str, r: usize, a: &[usize], b: &[usize]) -> Result<PairShape, String> {
        match (a, b) {
            (&[ea, ra, inn], &[eb, out, rb]) => {
                if ea == 0 || ea != eb || ra != r || rb != r || inn == 0 || out == 0 {
                    return Err(format!("{base}: a stacked expert pair needs A [experts, {r}, in] and B [experts, out, {r}] over one expert count, the file holds A {a:?} and B {b:?}"));
                }
                Ok(PairShape::Stacked { experts: ea, out, inn })
            }
            _ if a.len() <= 2 && b.len() <= 2 => Ok(PairShape::Linear),
            _ => Err(format!("{base}: factors shaped A {a:?} and B {b:?} are neither a linear pair (A [rank, in], B [out, rank]) nor a stacked expert pair (A [experts, rank, in], B [experts, out, rank])")),
        }
    }

    /// The validation both readers share. Consumes `st`: the factors move out
    /// of its tensor map instead of being copied.
    fn adapter_from_model(mut st: checkpoint::st::StModel, adapter_path: &str, take_experts: bool) -> std::io::Result<(DeviceAdapter, ModelCard)> {
        let card = st.card().ok_or_else(|| invalid(adapter_path, "has no ModelCard".into()))?;
        let a = card.adapter.as_ref().ok_or_else(|| invalid(adapter_path, "its card has no adapter descriptor".into()))?;
        // `Adapter.kind` is load-bearing: the math below IS the lora
        // product, and a DoRA/LoKr file applied through it would be silently
        // wrong - the "loader that quietly drops keys" failure
        // `read_external_adapter` refuses for third-party files.
        if a.kind != "lora" {
            return Err(invalid(adapter_path, format!("a {:?} adapter has no low-rank form, so the low-rank serving paths cannot take it (fold it with adapter::file::AdapterFile, or attach it as a runtime overlay)", a.kind)));
        }
        if a.per_target.is_some() {
            return Err(invalid(adapter_path, "declares per-target rank/alpha, which device adapters do not carry".into()));
        }
        let rank = a.rank.ok_or_else(|| invalid(adapter_path, "adapter has no rank".into()))?;
        if rank == 0 {
            return Err(invalid(adapter_path, "adapter rank is 0".into()));
        }
        let alpha = a.alpha.unwrap_or(rank as f32);

        if let Some(orphan) = st.tensors.keys().filter_map(|n| n.strip_suffix(LORA_B)).find(|base| !st.tensors.contains_key(&format!("{base}{LORA_A}"))) {
            return Err(invalid(adapter_path, format!("{orphan}{LORA_B} has no matching {LORA_A}")));
        }
        let mut names: Vec<String> = st.tensors.keys().filter_map(|n| n.strip_suffix(LORA_A)).map(str::to_string).collect();
        names.sort();
        let r = rank as usize;
        let mut sites = Vec::with_capacity(names.len());
        let mut experts = Vec::new();
        for base in names {
            let (an, bn) = (format!("{base}{LORA_A}"), format!("{base}{LORA_B}"));
            let a = st.tensors.remove(&an).expect("listed above");
            let b = st.tensors.remove(&bn).ok_or_else(|| invalid(adapter_path, format!("missing {base}{LORA_B}")))?;
            let shape_of = |name: &str| st.shapes.get(name).cloned().ok_or_else(|| invalid(adapter_path, format!("{name} has no shape in the file's header")));
            let (a_shape, b_shape) = (shape_of(&an)?, shape_of(&bn)?);
            match pair_shape(&base, r, &a_shape, &b_shape).map_err(|why| invalid(adapter_path, why))? {
                PairShape::Linear => {
                    if a.is_empty() || b.is_empty() || !a.len().is_multiple_of(r) || b.len() % r != 0 {
                        return Err(invalid(adapter_path, format!("{base}: factor sizes {} / {} are not whole rank-{rank} matrices", a.len(), b.len())));
                    }
                    sites.push(AdapterSite { base, a, b });
                }
                PairShape::Stacked { experts: e, out, inn } => {
                    if !take_experts {
                        return Err(invalid(
                            adapter_path,
                            format!("{base}: a stacked expert pair (A {a_shape:?}, B {b_shape:?}); this reader applies linear pairs only - read it with read_adapter_with_experts and serve it through an adapter bank that targets expert sites"),
                        ));
                    }
                    debug_assert_eq!((a.len(), b.len()), (e * r * inn, e * out * r), "the header shapes describe the data");
                    experts.push(ExpertPair { base, experts: e, a, b });
                }
            }
        }
        if sites.is_empty() && experts.is_empty() {
            return Err(invalid(adapter_path, "contains no adapter pairs".into()));
        }
        let bases: Vec<&str> = sites.iter().map(|s| s.base.as_str()).chain(experts.iter().map(|p| p.base.as_str())).collect();
        let leaves = recorded_leaves(&st, &bases).map_err(|why| invalid(adapter_path, why))?;
        if let Some(declared) = a.targets.as_deref() {
            check_declared_targets(declared, bases.iter().map(|b| leaves.get(*b).map_or_else(|| leaf_of(b), String::as_str))).map_err(|why| invalid(adapter_path, why))?;
        }
        // The full tensors: the card lists them, the file holds each as `<name>.saved`; a listed one the file lacks,
        // or one the card does not list, is a file that disagrees with its card.
        let mut listed = a.modules_to_save.clone().unwrap_or_default();
        listed.sort();
        listed.dedup();
        let mut saved = Vec::with_capacity(listed.len());
        for base in listed {
            let data = st.tensors.remove(&format!("{base}{SAVED_SUFFIX}")).ok_or_else(|| invalid(adapter_path, format!("its card lists {base} in modules_to_save but the file holds no {base}{SAVED_SUFFIX}")))?;
            saved.push(SavedTensor { base, data });
        }
        if let Some(unlisted) = st.tensors.keys().find(|n| n.ends_with(SAVED_SUFFIX)) {
            return Err(invalid(adapter_path, format!("{unlisted} is a saved tensor its card does not list in modules_to_save")));
        }
        Ok((DeviceAdapter { rank, alpha, sites, saved, experts, leaves }, card))
    }

    /// The key of the adapter config's map from each pair's base name to the leaf of the site it corrects, as the model
    /// that saved it declares the site ([`crate::adapter::LinearSite::leaf`], [`crate::adapter::sites::ExpertSite::leaf`]).
    pub const LEAVES_KEY: &str = "leaves";

    /// The base-to-leaf map a writer recorded ([`LEAVES_KEY`]) for the pairs over `bases`, empty for a file written
    /// before writers recorded it. A config that does not parse, a map that is not an object of strings, one that names
    /// a tensor the file holds no pair for, or one that misses a pair, is refused.
    fn recorded_leaves(st: &checkpoint::st::StModel, bases: &[&str]) -> Result<std::collections::BTreeMap<String, String>, String> {
        let Some(text) = st.metadata.get(checkpoint::st::CONFIG_KEY) else { return Ok(Default::default()) };
        let config: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("its config does not parse: {e}"))?;
        let Some(map) = config.get(LEAVES_KEY) else { return Ok(Default::default()) };
        let map: std::collections::BTreeMap<String, String> = serde_json::from_value(map.clone()).map_err(|e| format!("its config's {LEAVES_KEY:?} is not a map of tensor names to leaf names: {e}"))?;
        if let Some(extra) = map.keys().find(|k| !bases.contains(&k.as_str())) {
            return Err(format!("its config records the leaf of {extra}, which the file holds no pair for"));
        }
        if let Some(missing) = bases.iter().find(|b| !map.contains_key(**b)) {
            return Err(format!("its config records no leaf for {missing}"));
        }
        Ok(map)
    }

    /// The leaf a site corrects when the file records none: its base weight's last name component
    /// (`blocks.0.attn.wq.weight` is `wq`).
    fn leaf_of(base: &str) -> &str {
        let name = base.strip_suffix(".weight").unwrap_or(base);
        name.rsplit('.').next().unwrap_or(name)
    }

    /// The card's declared `targets` must be exactly the leaves its tensors
    /// correct (`found`, one per pair). A card claiming attention over MLP tensors (or the reverse)
    /// would be bound and served as something it is not; the message names
    /// both sets so the mismatch is visible without opening the file.
    fn check_declared_targets<'a>(declared: &[String], found: impl Iterator<Item = &'a str>) -> Result<(), String> {
        let found: std::collections::BTreeSet<&str> = found.collect();
        let declared: std::collections::BTreeSet<&str> = declared.iter().map(String::as_str).collect();
        if declared == found {
            return Ok(());
        }
        let list = |set: &std::collections::BTreeSet<&str>| set.iter().copied().collect::<Vec<_>>().join(", ");
        Err(format!(
            "its card declares targets [{}] but its tensors correct [{}]; the card and the tensors must name the same linears",
            list(&declared),
            list(&found)
        ))
    }

    /// Fold an adapter saved by [`save_adapter`] into a base model's host
    /// tensor map (name -> row-major `[out, in]` data), in place. `base`
    /// must already contain every targeted linear's weight under its plain
    /// name; this only reads the `.lora_a`/`.lora_b` pair alongside it and
    /// adds the low-rank delta. Returns `(rank, alpha)` read back from the
    /// adapter's own `ModelCard` - the fold itself needs no `targets` (only
    /// the tensor names actually present in the file), so callers build
    /// their own crate-local `LoraCfg` from this plus whatever `targets`
    /// they already know.
    ///
    /// Every target is checked against `base` before any weight is written,
    /// so a refused adapter leaves `base` untouched.
    ///
    /// A stacked expert pair ([`ExpertPair`]) folds into an f32 expert bank held as one tensor `[experts, out, in]`
    /// under its base name, expert by expert. (A bank kept in its quantized encoding has no fold: the delta would have
    /// to be re-quantized onto the bank's grid, or the bank widened to f32; such an adapter is served beside the bank,
    /// [`crate::adapter::bank::AdapterBank::correct_experts`], and [`FoldedSource`] refuses it.)
    pub fn fold_adapter_into(base: &mut HashMap<String, Vec<f32>>, adapter_path: &str) -> std::io::Result<(u32, f32)> {
        let adapter = read_adapter_with_experts(adapter_path)?;
        for pair in &adapter.experts {
            let (out, inn) = pair.dims(adapter.rank);
            let w = base.get(&pair.base).ok_or_else(|| invalid(adapter_path, format!("base has no expert bank named {}", pair.base)))?;
            if w.len() != pair.experts * out * inn {
                return Err(invalid(adapter_path, format!("{}: adapter is {} x [{out}, {inn}] but the base bank holds {} values", pair.base, pair.experts, w.len())));
            }
        }
        for site in &adapter.sites {
            let (out, inn) = site.dims(adapter.rank);
            let w = base.get(&site.base).ok_or_else(|| invalid(adapter_path, format!("base has no weight named {}", site.base)))?;
            if w.len() != out * inn {
                return Err(invalid(adapter_path, format!("{}: adapter is [{out}, {inn}] but the base weight holds {} values", site.base, w.len())));
            }
        }
        for saved in &adapter.saved {
            let w = base.get(&saved.base).ok_or_else(|| invalid(adapter_path, format!("base has no tensor named {} for the adapter to replace", saved.base)))?;
            if w.len() != saved.data.len() {
                return Err(invalid(adapter_path, format!("{}: the adapter carries {} values but the base tensor holds {}", saved.base, saved.data.len(), w.len())));
            }
        }
        let scale = adapter.scale();
        for site in &adapter.sites {
            let w = base.get_mut(&site.base).expect("checked above");
            fold_delta(w, &site.a, &site.b, adapter.rank as usize, scale);
        }
        for pair in &adapter.experts {
            let (out, inn) = pair.dims(adapter.rank);
            let w = base.get_mut(&pair.base).expect("checked above");
            for (e, w_e) in w.chunks_exact_mut(out * inn).enumerate() {
                let (a, b) = pair.expert(e, adapter.rank);
                fold_delta(w_e, a, b, adapter.rank as usize, scale);
            }
        }
        for saved in adapter.saved {
            base.insert(saved.base, saved.data);
        }
        Ok((adapter.rank, adapter.alpha))
    }

    /// Elements of one block a folded linear is read in when a whole tensor is asked for.
    const FOLD_CHUNK_ELEMS: usize = 1 << 22;

    /// A base [`checkpoint::TensorSource`] with an adapter's low-rank delta folded into each targeted linear AS THE
    /// LINEAR IS READ: the per-tensor counterpart of [`fold_adapter_into`], for a base too large to hold as a host
    /// map. Every other tensor is the base's own, packed views included; a folded linear has no packed view (its
    /// values are no longer the stored ones) and is read as f32, one tensor at a time.
    pub struct FoldedSource<'a> {
        base: Box<dyn checkpoint::TensorSource + 'a>,
        adapter: DeviceAdapter,
    }

    impl<'a> FoldedSource<'a> {
        /// Fold the adapter at `adapter_path` into `base`. Every target is checked against the base's tensor size
        /// where the base knows it, so an adapter for another shape is refused here, not at the first read. A stacked
        /// expert pair is refused by name ([`read_adapter`]): a streamed base's expert banks stay in their stored
        /// encoding, beside which such an adapter is served, not folded.
        pub fn open(base: Box<dyn checkpoint::TensorSource + 'a>, adapter_path: &str) -> std::io::Result<FoldedSource<'a>> {
            let adapter = read_adapter(adapter_path)?;
            for site in &adapter.sites {
                let (out, inn) = site.dims(adapter.rank);
                match base.numel(&site.base) {
                    Some(n) if n != out * inn => return Err(invalid(adapter_path, format!("{}: adapter is [{out}, {inn}] but the base weight holds {n} values", site.base))),
                    _ => {}
                }
            }
            for saved in &adapter.saved {
                match base.numel(&saved.base) {
                    Some(n) if n != saved.data.len() => return Err(invalid(adapter_path, format!("{}: the adapter carries {} values but the base tensor holds {n}", saved.base, saved.data.len()))),
                    Some(_) => {}
                    None => return Err(invalid(adapter_path, format!("the base has no tensor named {} for the adapter to replace", saved.base))),
                }
            }
            Ok(FoldedSource { base, adapter })
        }

        /// The `(rank, alpha)` of the folded adapter.
        pub fn rank_alpha(&self) -> (u32, f32) {
            (self.adapter.rank, self.adapter.alpha)
        }

        fn site(&self, name: &str) -> Option<&AdapterSite> {
            self.adapter.sites.binary_search_by(|s| s.base.as_str().cmp(name)).ok().map(|i| &self.adapter.sites[i])
        }

        /// The full tensor the adapter carries in place of the base's `name`.
        fn replaced(&self, name: &str) -> Option<&[f32]> {
            self.adapter.saved.binary_search_by(|s| s.base.as_str().cmp(name)).ok().map(|i| self.adapter.saved[i].data.as_slice())
        }
    }

    impl checkpoint::TensorSource for FoldedSource<'_> {
        fn with_tensor(&self, name: &str, f: &mut dyn FnMut(&[f32])) -> bool {
            if let Some(data) = self.replaced(name) {
                f(data);
                return true;
            }
            if self.site(name).is_none() {
                return self.base.with_tensor(name, f);
            }
            let mut whole = Vec::new();
            let found = self.with_tensor_chunks(name, FOLD_CHUNK_ELEMS, &mut |_, part| whole.extend_from_slice(part));
            if found {
                f(&whole);
            }
            found
        }

        /// A targeted linear is folded a block of whole rows at a time (row `o` of the delta needs only row `o` of
        /// `B`), so reading it takes one block of host memory, not the matrix.
        fn with_tensor_chunks(&self, name: &str, max_elems: usize, f: &mut dyn FnMut(u64, &[f32])) -> bool {
            if let Some(data) = self.replaced(name) {
                for (i, chunk) in data.chunks(max_elems.max(1)).enumerate() {
                    f((i * max_elems.max(1)) as u64, chunk);
                }
                return true;
            }
            let Some(site) = self.site(name) else { return self.base.with_tensor_chunks(name, max_elems, f) };
            let (rank, scale) = (self.adapter.rank as usize, self.adapter.scale());
            let inn = site.a.len() / rank;
            self.base.with_tensor_chunks(name, (max_elems / inn).max(1) * inn, &mut |off, chunk| {
                assert!((off as usize).is_multiple_of(inn) && chunk.len().is_multiple_of(inn), "{name}: a chunk of {} values at {off} is not whole rows of {inn}", chunk.len());
                let (row0, rows) = (off as usize / inn, chunk.len() / inn);
                let mut folded = chunk.to_vec();
                fold_delta(&mut folded, &site.a, &site.b[row0 * rank..(row0 + rows) * rank], rank, scale);
                f(off, &folded);
            })
        }

        fn raw_words(&self, name: &str) -> Option<&[u32]> {
            if self.site(name).is_some() || self.replaced(name).is_some() { None } else { self.base.raw_words(name) }
        }

        fn numel(&self, name: &str) -> Option<usize> {
            self.base.numel(name)
        }

        fn advise_drop(&self, name: &str) {
            self.base.advise_drop(name)
        }

        fn packed_descriptor(&self, name: &str) -> Option<checkpoint::packed::TensorDescriptor> {
            if self.site(name).is_some() || self.replaced(name).is_some() { None } else { self.base.packed_descriptor(name) }
        }

        fn load_packed(&self, names: &[&str], req: &checkpoint::packed::LoadRequest<'_>, sink: &mut dyn checkpoint::packed::TensorSink) -> Result<Option<checkpoint::packed::LoadReport>, String> {
            if names.iter().any(|n| self.site(n).is_some() || self.replaced(n).is_some()) {
                return Ok(None);
            }
            self.base.load_packed(names, req, sink)
        }
    }

    /// `W[o,i] += scale * sum_k B[o,k] * A[k,i]`, `A` is `[r,in]`, `B` is
    /// `[out,r]`, both row-major - the convention every device-adapter
    /// model's unfolded LoRA forward computes.
    pub fn fold_delta(w: &mut [f32], a: &[f32], b: &[f32], r: usize, scale: f32) {
        let inn = a.len() / r;
        let out = b.len() / r;
        assert_eq!(w.len(), out * inn, "fold_delta: base weight shape does not match adapter rank/dims");
        for o in 0..out {
            let brow = &b[o * r..o * r + r];
            let wrow = &mut w[o * inn..o * inn + inn];
            for (k, &bok) in brow.iter().enumerate() {
                if bok == 0.0 {
                    continue;
                }
                let bok = bok * scale;
                let arow = &a[k * inn..k * inn + inn];
                for i in 0..inn {
                    wrow[i] += bok * arow[i];
                }
            }
        }
    }
}

/// [`Pair`]'s gradient pair, as consumed by `crate::adapter::AdapterKind::step`.
pub struct LoraGrads {
    pub da: Vec<f32>,
    pub db: Vec<f32>,
}

use crate::adapter::kind::{LORA_A, LORA_B};

/// [`Pair`] wearing the generic [`crate::adapter::AdapterKind`] seam. `Pair`
/// itself is untouched by this wrapper - every method below calls straight
/// through to it, so every existing seed reproduces bit-identical adapters
/// and the documented parallel-split axis contract on [`Pair::project`]
/// (dB splits on output rows, dA splits on the rank axis) is preserved by
/// construction rather than re-derived.
pub struct LoraPair {
    pair: Pair,
    spec: crate::adapter::TargetSpec,
    hp: crate::adapter::TargetHp,
}

impl LoraPair {
    /// The underlying [`Pair`], e.g. for a caller that still wants the
    /// non-generic `delta`/`delta_strided`/`project` directly.
    pub fn pair(&self) -> &Pair {
        &self.pair
    }

    /// The underlying [`Pair`], mutably - e.g. for a device trainer that
    /// uploads/downloads `A`/`B` directly rather than through
    /// [`crate::adapter::AdapterKind`]'s `delta_into`/`project`/`step`.
    pub fn pair_mut(&mut self) -> &mut Pair {
        &mut self.pair
    }
}

impl crate::adapter::AdapterDefinition for LoraPair {
    fn kind_name() -> &'static str {
        "lora"
    }

    fn params(hp: &crate::adapter::TargetHp, spec: &crate::adapter::TargetSpec) -> Vec<crate::adapter::ParamSpec> {
        use crate::adapter::{ParamInit, ParamSpec};
        vec![
            ParamSpec { suffix: LORA_A, shape: vec![hp.rank, spec.inn], init: ParamInit::Drawn },
            ParamSpec { suffix: LORA_B, shape: vec![spec.out, hp.rank], init: ParamInit::Zeros },
        ]
    }

    fn suffixes() -> &'static [&'static str] {
        &[LORA_A, LORA_B]
    }

    fn shape_from_len(suffix: &str, rank: usize, len: usize) -> Option<Vec<usize>> {
        if rank == 0 || len == 0 || !len.is_multiple_of(rank) {
            return None;
        }
        match suffix {
            LORA_A => Some(vec![rank, len / rank]),
            LORA_B => Some(vec![len / rank, rank]),
            _ => None,
        }
    }
}

impl crate::adapter::AdapterExecution for LoraPair {
    type Grads = LoraGrads;

    fn delta_into(&self, strength: f32, dst: &mut [f32]) {
        self.pair.delta_strided(self.hp.scale() * strength, dst, self.spec.row0, self.spec.row_stride, self.spec.col0);
    }

    fn project(&self, dw: &[f32]) -> LoraGrads {
        let (da, db) = self.pair.project(dw, self.hp.scale());
        LoraGrads { da, db }
    }

    /// LoRA's delta IS a product of two small factors, so the runtime form is
    /// the same `A`/`B` the fold would multiply out - handed over unmultiplied
    /// so a quantized base never has to see the dense `B·A` at all.
    fn low_rank(&self) -> Option<crate::adapter::LowRank<'_>> {
        Some(crate::adapter::LowRank { a: &self.pair.a, b: &self.pair.b, rank: self.pair.r, scale: self.hp.scale() })
    }
}

impl crate::adapter::AdapterGroups for LoraPair {
    fn groups(hp: &crate::adapter::TargetHp) -> Vec<crate::adapter::ParamGroup> {
        use crate::adapter::ParamGroup;
        vec![
            ParamGroup { suffix: LORA_A, trainable: !hp.freeze_a, lr_mult: 1.0 },
            ParamGroup { suffix: LORA_B, trainable: true, lr_mult: hp.lr_ratio },
        ]
    }
}

impl crate::adapter::AdapterOptimization for LoraPair {
    fn step(&mut self, g: &LoraGrads, lr: f32, t: u64) {
        let groups = <Self as crate::adapter::AdapterGroups>::groups(&self.hp);
        if groups[0].trainable {
            self.pair.adam_a(&g.da, lr * groups[0].lr_mult, t);
        }
        if groups[1].trainable {
            self.pair.adam_b(&g.db, lr * groups[1].lr_mult, t);
        }
    }
}

impl crate::adapter::AdapterKind for LoraPair {
    fn new(spec: crate::adapter::TargetSpec, hp: crate::adapter::TargetHp, init: &mut dyn FnMut() -> f32) -> LoraPair {
        // LoRA dropout needs the adapter's INPUT activation `x` (mask
        // `drop(x)` before `A·x`) - this host path's whole shape is
        // `project(dw: &[f32])`, projecting a dense `dL/dW_eff` that never
        // carries `x` at all, so there is no dW to project once masking
        // makes the adapter non-linear in a single step. A silently-ignored
        // dropout is exactly the "config field parsed but never read"
        // failure this fails loudly instead - see
        // `crate::adapter::AdapterKind`'s doc for which paths CAN apply it
        // (a device trainer with `x` at the adapter's input; none of this
        // workspace's device model crates wire a dropout config through
        // yet, tracked as open work).
        assert_eq!(
            hp.dropout, 0.0,
            "LoraPair: dropout requires an activation-aware path (this host dense-dW-projection path never sees the adapter's input x)"
        );
        let mut pair = Pair::new(spec.out, spec.inn, hp.rank, init);
        if hp.freeze_a {
            pair.freeze_a();
        }
        LoraPair { pair, spec, hp }
    }

    fn spec(&self) -> crate::adapter::TargetSpec {
        self.spec
    }

    fn hp(&self) -> &crate::adapter::TargetHp {
        &self.hp
    }

    fn to_tensors(&self) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
        vec![
            (LORA_A, vec![self.pair.r, self.pair.inn], self.pair.a.clone()),
            (LORA_B, vec![self.pair.out, self.pair.r], self.pair.b.clone()),
        ]
    }

    fn load_tensors(&mut self, get: &dyn Fn(&str) -> Option<(Vec<usize>, Vec<f32>)>) -> Result<(), String> {
        // An EMPTY shape means the source genuinely does not carry one (e.g.
        // ltxv's checkpoint round-trip loses shape - `crate::checkpoint`'s
        // safetensors path is the source of truth there, not this adapter),
        // not "shape [0]" - fall back to a length check in that case rather
        // than reject every such reader. A non-empty, WRONG shape is still a
        // hard error: wan's own reason (an A/B swap is length-compatible on
        // square targets) is exactly why a real shape must be checked when
        // one is available.
        if let Some((shape, data)) = get(LORA_A) {
            let want = [self.pair.r, self.pair.inn];
            if !shape.is_empty() && shape != want {
                return Err(format!("LoraPair::load_tensors: {LORA_A} shape {shape:?} does not match {want:?}"));
            }
            if data.len() != want[0] * want[1] {
                return Err(format!("LoraPair::load_tensors: {LORA_A} has {} elements, expected {}", data.len(), want[0] * want[1]));
            }
            self.pair.a = data;
        }
        if let Some((shape, data)) = get(LORA_B) {
            let want = [self.pair.out, self.pair.r];
            if !shape.is_empty() && shape != want {
                return Err(format!("LoraPair::load_tensors: {LORA_B} shape {shape:?} does not match {want:?}"));
            }
            if data.len() != want[0] * want[1] {
                return Err(format!("LoraPair::load_tensors: {LORA_B} has {} elements, expected {}", data.len(), want[0] * want[1]));
            }
            self.pair.b = data;
        }
        Ok(())
    }
}

/// Saving an adapter so it can be TRAINED FURTHER, not merely folded.
///
/// [`device_adapter::save_adapter`] writes an adapter's weights and nothing
/// else, which is exactly right for what it exists for: a finetune trains
/// once, saves, and the result is folded or served. A pool is different.
/// There, an adapter is written out when something else needs its slot and
/// read back when it is wanted again, and in between it is expected to keep
/// learning. An adapter that loses its Adam moments on every eviction
/// restarts its momentum every time, and nothing in the run reports it.
///
/// The format is a SUPERSET of the existing one: the same `<key>.lora_a` /
/// `<key>.lora_b` tensors plus `<key>.lora_a.m` and friends. Readers that
/// select on the `.lora_a` suffix - `device_adapter::fold_adapter_into`
/// does - do not match the moment tensors and are unaffected, so a pool
/// adapter can still be folded by the ordinary path.
pub mod resumable {
    use super::{LORA_A, LORA_B};
    use checkpoint::st::{Adapter, ModelCard};

    use super::Pair;

    /// Write `pairs` with their optimiser state. `alpha` is recorded for the
    /// benefit of the ordinary fold path; the rank is read off the pairs,
    /// which must agree, since the file carries one rank for the adapter.
    pub fn save(path: &str, pairs: &[(String, Pair)], alpha: f32, card_id: &str, base_id: &str, family: &str) -> std::io::Result<()> {
        assert!(!pairs.is_empty(), "resumable::save: nothing to write");
        let rank = pairs[0].1.r;
        assert!(pairs.iter().all(|(_, p)| p.r == rank), "resumable::save: one file carries one rank, got a mixture");

        let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::with_capacity(pairs.len() * 6);
        for (key, p) in pairs {
            let (a_shape, b_shape) = (vec![p.r as u64, p.inn as u64], vec![p.out as u64, p.r as u64]);
            tensors.push((format!("{key}{LORA_A}"), a_shape.clone(), p.a.clone()));
            tensors.push((format!("{key}{LORA_B}"), b_shape.clone(), p.b.clone()));
            if p.has_moments() {
                tensors.push((format!("{key}{LORA_A}.m"), a_shape.clone(), p.ma.clone()));
                tensors.push((format!("{key}{LORA_A}.v"), a_shape, p.va.clone()));
                tensors.push((format!("{key}{LORA_B}.m"), b_shape.clone(), p.mb.clone()));
                tensors.push((format!("{key}{LORA_B}.v"), b_shape, p.vb.clone()));
            }
        }

        let mut card = ModelCard::new(card_id, family);
        card.variant_of = Some(base_id.to_string());
        card.adapter = Some(Adapter {
            kind: "lora".to_string(),
            rank: Some(rank as u32),
            base: Some(base_id.to_string()),
            alpha: Some(alpha),
            targets: Some(pairs.iter().map(|(k, _)| k.clone()).collect()),
            dataset_id: None,
            per_target: None, modules_to_save: None,
        });
        let config = serde_json::json!({ "rank": rank, "alpha": alpha, "resumable": true });
        checkpoint::st::save_safetensors(path, &tensors, &config, Some(&card))
    }

    /// Read back what [`save`] wrote, moments included where they were
    /// written.
    ///
    /// A file saved from a moment-free pair loads as a moment-free pair
    /// rather than as one with zeroed state: the two are different claims,
    /// and only [`Pair::has_moments`] distinguishes "this can resume" from
    /// "this would restart".
    pub fn load(path: &str) -> std::io::Result<Vec<(String, Pair)>> {
        let st = checkpoint::st::load_safetensors(path)?;
        let rank = st
            .card()
            .and_then(|c| c.adapter.as_ref().and_then(|a| a.rank))
            .unwrap_or_else(|| panic!("resumable::load: {path} carries no adapter rank")) as usize;

        let mut keys: Vec<&str> = st.tensors.keys().filter_map(|n| n.strip_suffix(LORA_A)).collect();
        keys.sort();
        let mut out = Vec::with_capacity(keys.len());
        for key in keys {
            let a = st.tensors.get(&format!("{key}{LORA_A}")).expect("checked by the filter above").clone();
            let b = st
                .tensors
                .get(&format!("{key}{LORA_B}"))
                .unwrap_or_else(|| panic!("resumable::load: {path} has {key}{LORA_A} with no matching {LORA_B}"))
                .clone();
            let inn = a.len() / rank;
            let o = b.len() / rank;
            let mut p = Pair::from_ab(o, inn, rank, a, b);
            let m = |suffix: &str| st.tensors.get(&format!("{key}.{suffix}")).cloned();
            if let (Some(ma), Some(va), Some(mb), Some(vb)) =
                (m("lora_a.m"), m("lora_a.v"), m("lora_b.m"), m("lora_b.v"))
            {
                p.ma = ma;
                p.va = va;
                p.mb = mb;
                p.vb = vb;
            }
            out.push((key.to_string(), p));
        }
        Ok(out)
    }
}
