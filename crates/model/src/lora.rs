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
//! The OTHER LoRA family - device-side param-list adapters (`.lora_a`/`.lora_b`
//! tensors living in a `Model`'s own `ParamStore`, not a host-side `Pair`) - is
//! saved, read and folded by [`crate::adapter::file`].

use std::collections::HashMap;

use backend_cpu::par;

/// A host [`Pair`] adapter's hyper-parameters: rank, alpha (`alpha/rank` is the delta scale,
/// [`HostLoraCfg::scale`]) and the seed of the initial draw. The device adapters' configuration, which also names
/// targets and a kind, is [`crate::adapter::device::LoraCfg`].
#[derive(Clone, Copy)]
pub struct HostLoraCfg {
    pub rank: usize,
    pub alpha: f32,
    pub seed: u64,
}

impl HostLoraCfg {
    /// A fresh adapter's hyper-parameters. `seed` draws the `A` factors'
    /// initial values: the run's own seed, so two runs that differ only in
    /// seed start from different adapters and equal seeds from equal ones.
    pub fn new(rank: usize, seed: u64) -> HostLoraCfg {
        HostLoraCfg { rank, alpha: rank as f32, seed }
    }

    /// Hyper-parameters for an adapter whose factors are read from a file:
    /// nothing is drawn, so the init seed is never consulted.
    pub fn loaded(rank: usize, alpha: f32) -> HostLoraCfg {
        HostLoraCfg { rank, alpha, seed: 0 }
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
    /// nothing here will ever be stepped (a third-party LoRA's runtime
    /// correction, [`ExternalPair::runtime_delta`]).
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
    /// `col0`/`row_stride` ([`crate::adapter::delta::low_rank_strided`]).
    pub fn delta_strided(&self, scale: f32, out_buf: &mut [f32], row0: usize, row_stride: usize, col0: usize) {
        crate::adapter::delta::low_rank_strided(out_buf, &self.a, &self.b, self.r, scale, row0, row_stride, col0);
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
            ExternalDelta::Lora { r, a, b } => crate::adapter::delta::low_rank(w, a, b, *r, s),
            ExternalDelta::Lokr(kr) => crate::adapter::delta::kronecker(w, &kr.w1.data, (kr.w1.rows, kr.w1.cols), &kr.w2.data, (kr.w2.rows, kr.w2.cols), s),
        }
    }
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
/// [`crate::adapter::file::save_adapter`] writes an adapter's weights and nothing
/// else, which is exactly right for what it exists for: a finetune trains
/// once, saves, and the result is folded or served. A pool is different.
/// There, an adapter is written out when something else needs its slot and
/// read back when it is wanted again, and in between it is expected to keep
/// learning. An adapter that loses its Adam moments on every eviction
/// restarts its momentum every time, and nothing in the run reports it.
///
/// The format is a SUPERSET of the existing one: the same `<key>.lora_a` /
/// `<key>.lora_b` tensors plus `<key>.lora_a.m` and friends. Readers that
/// select on the `.lora_a` suffix - `adapter::file::fold_adapter_into`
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
