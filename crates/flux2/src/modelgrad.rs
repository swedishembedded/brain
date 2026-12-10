// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Full FLUX.2 Klein **training** reference (host): forward + analytic backward
//! for the whole DiT under the rectified-flow velocity-MSE loss. This chains the
//! block reference ([`crate::grad`]) across the double- and single-stream
//! stacks and wraps it with the pieces a block doesn't have: the img/txt
//! embedders, the final modulated-LN + linear head, and the whole conditioning
//! path (timestep sinusoid → `time_in` MLP → the three global modulation
//! linears + the final-layer adaLN).
//!
//! The conditioning grad is the structural point: every modulated-LN site and
//! gate contributes `d_shift/d_scale/d_gate`, accumulated **across the whole
//! block stack** (the modulation is global - all double blocks share the same
//! four sites, all single blocks the same one), then routed through the
//! modulation linears into `d(silu(vec))`, through `silu'`, and back through
//! the `time_in` MLP - the coupling that trains the network as one.
//!
//! Generic over [`Fp`] like `grad`: the f64 instantiation is the FD-gradcheck
//! oracle (`tests/model_grad.rs`, `gradcheck::check_flux2`); the f32
//! instantiation is the host training path `finetune` drives. Same code, one
//! implementation.

use crate::config::Flux2Config;
use crate::grad::{
    double_backward, double_forward, layernorm, layernorm_bwd, linear, linear_bwd, single_backward,
    single_forward, dsilu, silu, Dims, DoubleCache, DoubleGrads, DoubleMods, DoubleW, Mod,
    ModGrad, SingleCache, SingleGrads, SingleW, StreamW,
};
use model::hostmath::scalar::Fp;
use model::saved::{BlockStack, SavedPolicy};

/// Minimal config for the training reference - the [`Flux2Config`] fields the
/// host path needs plus the training latent grid (`lh×lw` tokens) and the
/// reference images, if any, conditioning it.
#[derive(Clone, Debug)]
pub struct Cfg {
    pub in_channels: usize,
    pub context_in_dim: usize,
    pub hidden: usize,
    pub n_heads: usize,
    pub depth_double: usize,
    pub depth_single: usize,
    pub mlp: usize,
    pub txt_len: usize,
    pub lh: usize,
    pub lw: usize,
    pub axes_dim: [usize; 4],
    pub rope_theta: f64,
    /// Each conditioning reference image's latent grid `(h, w)` in tokens, in
    /// sequence order - the same list generation hands
    /// [`crate::refcond::JointLayout`]. Empty is caption-only training, which
    /// is what every `Cfg` was before paired training existed.
    ///
    /// The reference tokens ride in the image half of the joint sequence and
    /// are attended over, but the head never predicts a velocity for them
    /// ([`Cfg::n_gen`] against [`Cfg::n_img`]), so the loss stays the target
    /// image's own flow-matching objective.
    pub refs: Vec<(usize, usize)>,
}

impl Cfg {
    /// Derive from a [`Flux2Config`] at latent grid `lh×lw`, caption-only.
    pub fn from_flux2(c: &Flux2Config, lh: usize, lw: usize) -> Cfg {
        Cfg::from_flux2_with_refs(c, lh, lw, Vec::new())
    }

    /// [`Cfg::from_flux2`] conditioned on reference images at latent grids
    /// `refs` - the paired (reference → target) training layout.
    pub fn from_flux2_with_refs(c: &Flux2Config, lh: usize, lw: usize, refs: Vec<(usize, usize)>) -> Cfg {
        Cfg {
            in_channels: c.in_channels,
            context_in_dim: c.context_in_dim,
            hidden: c.hidden,
            n_heads: c.n_heads,
            depth_double: c.depth_double,
            depth_single: c.depth_single,
            mlp: c.mlp_hidden(),
            txt_len: c.txt_len,
            lh,
            lw,
            axes_dim: c.axes_dim,
            rope_theta: c.rope_theta,
            refs,
        }
    }

    /// The joint token layout this config evaluates - the SAME type
    /// [`crate::pipeline`] builds its position ids and joint token slab from.
    pub fn layout(&self) -> crate::refcond::JointLayout {
        crate::refcond::JointLayout::with_refs(self.txt_len, self.lh, self.lw, self.refs.clone())
    }

    /// Tiny klein-topology config for gradchecks and unit tests (head_dim 8 =
    /// Σ axes_dim - per-axis dims must be even for the interleaved RoPE pairs
    /// to exist; 2×2 latent grid).
    pub fn tiny() -> Cfg {
        Cfg {
            in_channels: 4,
            context_in_dim: 6,
            hidden: 16,
            n_heads: 2,
            depth_double: 2,
            depth_single: 2,
            mlp: 12,
            txt_len: 3,
            lh: 2,
            lw: 2,
            axes_dim: [2, 2, 2, 2],
            rope_theta: 2000.0,
            refs: Vec::new(),
        }
    }

    /// [`Cfg::tiny`] conditioned on one 2×2 reference image - the paired
    /// training topology, for gradchecks and unit tests.
    pub fn tiny_paired() -> Cfg {
        Cfg { refs: vec![(2, 2)], ..Cfg::tiny() }
    }

    /// Latent tokens of the image being TRAINED: the ones `x₀`, the noise, the
    /// velocity target and the head's prediction are all sized in.
    pub fn n_gen(&self) -> usize {
        self.lh * self.lw
    }
    /// Conditioning tokens the reference images contribute.
    pub fn n_ref(&self) -> usize {
        self.refs.iter().map(|&(h, w)| h * w).sum()
    }
    /// Rows in the image half of the joint sequence: generated **plus**
    /// reference. Equal to [`Cfg::n_gen`] for caption-only training.
    pub fn n_img(&self) -> usize {
        self.n_gen() + self.n_ref()
    }
    pub fn n(&self) -> usize {
        self.txt_len + self.n_img()
    }
    pub fn head_dim(&self) -> usize {
        self.hidden / self.n_heads
    }
    pub fn dims(&self) -> Dims {
        Dims { nt: self.txt_len, ni: self.n_img(), d: self.hidden, nh: self.n_heads, mlp: self.mlp }
    }
}

/// All trainable weights of the model (host, generic scalar). Blocks hold the
/// SPLIT projections; [`ModelWeights::from_tensors`] performs the same fused →
/// split slicing `model.rs` does at device-build time.
#[derive(Clone)]
pub struct ModelWeights<T> {
    pub img_in: Vec<T>,      // [D, in_channels]
    pub txt_in: Vec<T>,      // [D, context_in_dim]
    pub time_a: Vec<T>,      // [D, 256] time_in.in_layer
    pub time_b: Vec<T>,      // [D, D]   time_in.out_layer
    pub mod_img: Vec<T>,     // [6D, D]
    pub mod_txt: Vec<T>,     // [6D, D]
    pub mod_single: Vec<T>,  // [3D, D]
    pub final_adaln: Vec<T>, // [2D, D] (BFL chunk order: shift, scale)
    pub final_w: Vec<T>,     // [in_channels, D]
    pub dbl: Vec<DoubleW<T>>,
    pub sgl: Vec<SingleW<T>>,
}

/// Grads mirroring [`ModelWeights`]. The per-block grads keep their `dx` and
/// modulation-site contributions (harmless extras, useful in tests); the
/// accumulated site grads are already folded into the `mod_*`/`final_adaln`/
/// `time_*` fields here.
#[derive(Clone)]
pub struct ModelGrads<T> {
    pub img_in: Vec<T>,
    pub txt_in: Vec<T>,
    pub time_a: Vec<T>,
    pub time_b: Vec<T>,
    pub mod_img: Vec<T>,
    pub mod_txt: Vec<T>,
    pub mod_single: Vec<T>,
    pub final_adaln: Vec<T>,
    pub final_w: Vec<T>,
    pub dbl: Vec<DoubleGrads<T>>,
    pub sgl: Vec<SingleGrads<T>>,
}

/// Timestep sinusoid width: `timestep_embedding` emits `[TDIM]` and
/// `time_in.in_layer` is `[hidden, TDIM]`.
pub const TDIM: usize = 256;

/// `timestep_embedding(t·1000, 256)`: 128 freqs, **cos first** - the generic-`T`
/// twin of `model::hostmath::timestep_embedding` (angles in f64, like the device
/// path). It is a deliberate second implementation: AGENTS.md exception 1 - a
/// gradcheck oracle that shared code with the thing it checks would prove
/// nothing, and this one instantiates at `f64` for the FD check.
pub fn timestep_embedding<T: Fp>(t: f64) -> Vec<T> {
    let half = TDIM / 2;
    let x = t * 1000.0;
    let mut emb = vec![T::ZERO; TDIM];
    for i in 0..half {
        let freq = (-(10000.0f64.ln()) * i as f64 / half as f64).exp();
        let arg = x * freq;
        emb[i] = T::from_f64(arg.cos());
        emb[half + i] = T::from_f64(arg.sin());
    }
    emb
}

fn chunk<T: Fp>(m: &[T], c: usize, d: usize) -> Vec<T> {
    m[c * d..(c + 1) * d].to_vec()
}

/// Build one (shift, scale, gate) site from modulation output `m` at triple `c`.
fn site<T: Fp>(m: &[T], c: usize, d: usize) -> Mod<T> {
    Mod { shift: chunk(m, 3 * c, d), scale: chunk(m, 3 * c + 1, d), gate: chunk(m, 3 * c + 2, d) }
}

/// Saved forward state for the backward pass.
pub struct ModelCache<T> {
    te: Vec<T>,
    hpre: Vec<T>,
    h: Vec<T>,
    vec_: Vec<T>,
    sv: Vec<T>,
    dmods: DoubleMods<T>,
    smod: Mod<T>,
    fin: Mod<T>, // gate empty
    img_tokens: Vec<T>,
    ctx: Vec<T>,
    dbl_c: BlockStack<Vec<T>, DoubleCache<T>>,
    sgl_c: BlockStack<Vec<T>, SingleCache<T>>,
    /// The RoPE tables a recomputing backward rebuilds a block's cache from (with the block's input and the
    /// modulation sites above); `None` when keeping.
    rope: Option<Rope<T>>,
    xhat_f: Vec<T>, // final-LN xhat over the image rows
    inv_f: Vec<T>,
    n_f: Vec<T>, // modulated final-LN output (the head's input)
}

/// The joint RoPE tables, held by a recomputing cache.
struct Rope<T> {
    cos: Vec<T>,
    sin: Vec<T>,
}

impl<T> ModelCache<T> {
    /// Block caches this cache holds: one per block when keeping, none when recomputing.
    pub fn held_block_caches(&self) -> usize {
        self.dbl_c.held_caches() + self.sgl_c.held_caches()
    }
}

/// The model inputs [`forward`] reads. `img_tokens:[n_img·in_channels]` (the target's packed latent tokens followed
/// by every reference's - [`crate::refcond::JointLayout`]'s order), `ctx:[txt_len·context_in_dim]`, `t`: the model
/// time input, `cos/sin:[n·head_dim/2]` (joint tables, text rows first).
pub struct Inputs<'a, T> {
    pub img_tokens: &'a [T],
    pub ctx: &'a [T],
    pub t: f64,
    pub cos: &'a [T],
    pub sin: &'a [T],
}

/// Full forward over `inputs`, keeping what `saved` names for [`backward`]: every block's cache
/// ([`SavedPolicy::Keep`]) or only every block's input, each block's cache rebuilt as the backward reaches it
/// ([`SavedPolicy::Recompute`], `model::saved::BlockStack`). Returns the velocity prediction for the GENERATED image
/// tokens only `[n_gen·in_channels]` plus the cache: the reference rows condition the sequence through attention, and
/// the head does not predict for them - exactly what `Flux2Model::forward_batch`'s `n_pred` does at inference. A
/// narrow saved format is refused.
pub fn forward<T: Fp>(cfg: &Cfg, w: &ModelWeights<T>, inputs: &Inputs<'_, T>, saved: SavedPolicy) -> Result<(Vec<T>, ModelCache<T>), String> {
    let Inputs { img_tokens, ctx, t, cos, sin } = *inputs;
    let (d, cin) = (cfg.hidden, cfg.in_channels);
    let (nt, ni, n) = (cfg.txt_len, cfg.n_img(), cfg.n());
    let ng = cfg.n_gen();
    assert_eq!(img_tokens.len(), ni * cin, "img tokens size");
    assert_eq!(ctx.len(), nt * cfg.context_in_dim, "ctx size");
    assert_eq!(cos.len(), n * cfg.head_dim() / 2, "rope table size");

    // conditioning: timestep MLP (bias-free, silu between) → vec → silu → mods
    let te = timestep_embedding::<T>(t);
    let hpre = linear(&te, 1, TDIM, &w.time_a, d);
    let h: Vec<T> = hpre.iter().map(|&v| silu(v)).collect();
    let vec_ = linear(&h, 1, d, &w.time_b, d);
    let sv: Vec<T> = vec_.iter().map(|&v| silu(v)).collect();
    let m_img = linear(&sv, 1, d, &w.mod_img, 6 * d);
    let m_txt = linear(&sv, 1, d, &w.mod_txt, 6 * d);
    let m_sgl = linear(&sv, 1, d, &w.mod_single, 3 * d);
    let m_fin = linear(&sv, 1, d, &w.final_adaln, 2 * d);
    let dmods = DoubleMods {
        img1: site(&m_img, 0, d),
        img2: site(&m_img, 1, d),
        txt1: site(&m_txt, 0, d),
        txt2: site(&m_txt, 1, d),
    };
    let smod = site(&m_sgl, 0, d);
    // final layer chunk order (BFL): shift first, then scale; no gate
    let fin = Mod { shift: chunk(&m_fin, 0, d), scale: chunk(&m_fin, 1, d), gate: Vec::new() };

    // embed both streams into the joint slab x = [txt | img]
    let mut x = linear(ctx, nt, cfg.context_in_dim, &w.txt_in, d);
    x.extend(linear(img_tokens, ni, cin, &w.img_in, d));

    let dims = cfg.dims();
    let mut dbl_c = BlockStack::new("flux2", saved)?;
    for bw in &w.dbl {
        let (o, c) = double_forward(dims, bw, &x, &dmods, cos, sin);
        dbl_c.push(&x, c);
        x = o;
    }
    let mut sgl_c = BlockStack::new("flux2", saved)?;
    for bw in &w.sgl {
        let (o, c) = single_forward(dims, bw, &x, &smod, cos, sin);
        sgl_c.push(&x, c);
        x = o;
    }
    let rope = saved.recomputes().then(|| Rope { cos: cos.to_vec(), sin: sin.to_vec() });

    // final layer on the GENERATED image rows: modulated LN → linear to
    // in_channels. The reference rows sit past them in the same slab and are
    // deliberately not read - nothing predicts a velocity for a photograph.
    let (xhat_f, inv_f) = layernorm(&x[nt * d..(nt + ng) * d], ng, d);
    let mut n_f = vec![T::ZERO; ng * d];
    for r in 0..ng {
        for c in 0..d {
            n_f[r * d + c] = (T::ONE + fin.scale[c]) * xhat_f[r * d + c] + fin.shift[c];
        }
    }
    let pred = linear(&n_f, ng, d, &w.final_w, cin);

    let cache = ModelCache {
        te, hpre, h, vec_, sv, dmods, smod, fin,
        img_tokens: img_tokens.to_vec(), ctx: ctx.to_vec(),
        dbl_c, sgl_c, rope, xhat_f, inv_f, n_f,
    };
    Ok((pred, cache))
}

/// Velocity-MSE rectified-flow loss + its `dpred`: `L = mean((pred − v)²)`.
pub fn loss<T: Fp>(pred: &[T], v_target: &[T]) -> (f64, Vec<T>) {
    loss_weighted(pred, v_target, &[])
}

/// [`loss`] with a per-element weight: `L = Σᵢ wᵢ·(predᵢ − vᵢ)² / n`, and
/// `dpredᵢ = 2·wᵢ·(predᵢ − vᵢ)/n`. An EMPTY `w` is the unweighted loss, bit for
/// bit - the multiply is not merely by one, it is not performed.
///
/// **What the weight is for.** In a paired edit - declutter a room, relight a
/// product, remove an object - the target latent is nearly the reference
/// latent, so the great majority of tokens carry a velocity the model can hit
/// by copying the reference across. A uniform mean over those tokens is
/// dominated by that easy sub-problem: the gradient from the handful of tokens
/// the edit actually changes is a small fraction of the total, and a loss that
/// has flattened may simply be the loss of a competent copier. This is the
/// defect a region-aware reweighting addresses (arXiv:2604.23763 §3.5, which
/// states it as "the gradient is dominated by the easy 'predict zero velocity'
/// sub-problem and the editor under-fits the small set of tokens that actually
/// change", and measures L1 0.2132 → 0.1483 from the reweight alone).
///
/// The weights are the CALLER's to build and to normalise -
/// [`crate::finetune::change_weights`] is the one that derives them from a
/// pair. Keeping their mean at 1 is what leaves the reported loss on the same
/// scale as an unweighted run's, which is the only reason the two are
/// comparable at all.
pub fn loss_weighted<T: Fp>(pred: &[T], v_target: &[T], w: &[T]) -> (f64, Vec<T>) {
    debug_assert!(w.is_empty() || w.len() == pred.len(), "a loss weight covers every predicted element or none");
    let n = T::from_f64(pred.len() as f64);
    let two = T::from_f64(2.0);
    let mut l = 0.0;
    let mut dpred = vec![T::ZERO; pred.len()];
    for i in 0..pred.len() {
        let e = pred[i] - v_target[i];
        if w.is_empty() {
            l += (e * e / n).to_f64();
            dpred[i] = two * e / n;
        } else {
            l += (w[i] * e * e / n).to_f64();
            dpred[i] = two * w[i] * e / n;
        }
    }
    (l, dpred)
}

/// Where [`backward_into`] hands each block's gradients the moment they are
/// complete, in the reverse order the backward walks the stack.
///
/// The backward already produces one block at a time; only the *collecting*
/// caller needs them all at once. A consumer that reduces a block's grads to
/// something small - a LoRA projection, an optimiser step - implements this
/// and never holds the whole-model set, which at klein-9B is one fp32 copy of
/// the model per training step. [`backward`] is the collecting implementation,
/// so nothing about the numbers changes: the same `DoubleGrads`/`SingleGrads`
/// values, fully populated (`dx` included), reach the sink either way.
pub trait GradSink<T> {
    /// Double block `i`'s gradients (blocks arrive last-to-first).
    fn double(&mut self, i: usize, g: DoubleGrads<T>);
    /// Single block `i`'s gradients (blocks arrive last-to-first).
    fn single(&mut self, i: usize, g: SingleGrads<T>);
}

/// The sink [`backward`] itself uses: keep every block, in index order.
struct Collect<T> {
    dbl: Vec<Option<DoubleGrads<T>>>,
    sgl: Vec<Option<SingleGrads<T>>>,
}

impl<T> GradSink<T> for Collect<T> {
    fn double(&mut self, i: usize, g: DoubleGrads<T>) {
        self.dbl[i] = Some(g);
    }
    fn single(&mut self, i: usize, g: SingleGrads<T>) {
        self.sgl[i] = Some(g);
    }
}

/// Full backward from `dpred` (grad of the loss w.r.t. the predicted image
/// tokens). Accumulates the conditioning grad from EVERY modulation site plus
/// the final-layer adaLN and routes it back through the `time_in` MLP.
pub fn backward<T: Fp>(cfg: &Cfg, w: &ModelWeights<T>, cache: &ModelCache<T>, dpred: &[T]) -> ModelGrads<T> {
    let mut c = Collect::<T> {
        dbl: (0..w.dbl.len()).map(|_| None).collect(),
        sgl: (0..w.sgl.len()).map(|_| None).collect(),
    };
    let mut g = backward_into(cfg, w, cache, dpred, &mut c);
    g.dbl = c.dbl.into_iter().map(|b| b.expect("every double block backward ran")).collect();
    g.sgl = c.sgl.into_iter().map(|b| b.expect("every single block backward ran")).collect();
    g
}

/// [`backward`] with the per-block gradients streamed to `sink` instead of
/// collected. The returned [`ModelGrads`] carries the **global** parameters
/// only (embedders, modulation linears, `time_in`, final layer); its `dbl` and
/// `sgl` are empty, because those went to the sink.
///
/// This is the same code path `backward` runs - `backward` is a thin
/// collecting sink over it - so a caller choosing the streaming form gets
/// bit-identical gradients, one block's worth of them at a time.
pub fn backward_into<T: Fp>(
    cfg: &Cfg,
    w: &ModelWeights<T>,
    cache: &ModelCache<T>,
    dpred: &[T],
    sink: &mut dyn GradSink<T>,
) -> ModelGrads<T> {
    let (d, cin) = (cfg.hidden, cfg.in_channels);
    let (nt, ni, n) = (cfg.txt_len, cfg.n_img(), cfg.n());
    let ng = cfg.n_gen();
    let dims = cfg.dims();

    // ---- final layer (generated image rows only) ----
    let (dn_f, g_final_w) = linear_bwd(&cache.n_f, ng, d, &w.final_w, cin, dpred);
    let mut fin_g = ModGrad::<T>::zeros(d); // gate slot unused for the final site
    let mut dxhat_f = vec![T::ZERO; ng * d];
    for r in 0..ng {
        for c in 0..d {
            let g = dn_f[r * d + c];
            fin_g.scale[c] += g * cache.xhat_f[r * d + c];
            fin_g.shift[c] += g;
            dxhat_f[r * d + c] = (T::ONE + cache.fin.scale[c]) * g;
        }
    }
    let dx_img = layernorm_bwd(&cache.xhat_f, &cache.inv_f, ng, d, &dxhat_f);
    // Text rows AND reference rows enter the block stack's backward at zero:
    // the head reads neither. They pick up gradient from attention on the way
    // down, which is how a reference conditions the trained weights at all.
    let mut dx = vec![T::ZERO; n * d];
    dx[nt * d..(nt + ng) * d].copy_from_slice(&dx_img);

    // ---- single blocks (reverse), site grads accumulated across the stack ----
    let mut sgl_site = ModGrad::<T>::zeros(d);
    let rebuild_single = |i: usize, x: &Vec<T>| {
        let r = cache.rope.as_ref().expect("a recomputing cache holds what its blocks rebuild from");
        single_forward(dims, &w.sgl[i], x, &cache.smod, &r.cos, &r.sin).1
    };
    cache.sgl_c.rev_for_each(rebuild_single, |i, ca| {
        let g = single_backward(dims, &w.sgl[i], &cache.smod, ca, &dx);
        dx = g.dx.clone();
        sgl_site.add(&g.m);
        sink.single(i, g);
    });

    // ---- double blocks (reverse) ----
    let (mut s_img1, mut s_img2) = (ModGrad::<T>::zeros(d), ModGrad::<T>::zeros(d));
    let (mut s_txt1, mut s_txt2) = (ModGrad::<T>::zeros(d), ModGrad::<T>::zeros(d));
    let rebuild_double = |i: usize, x: &Vec<T>| {
        let r = cache.rope.as_ref().expect("a recomputing cache holds what its blocks rebuild from");
        double_forward(dims, &w.dbl[i], x, &cache.dmods, &r.cos, &r.sin).1
    };
    cache.dbl_c.rev_for_each(rebuild_double, |i, ca| {
        let g = double_backward(dims, &w.dbl[i], &cache.dmods, ca, &dx);
        dx = g.dx.clone();
        s_img1.add(&g.img1);
        s_img2.add(&g.img2);
        s_txt1.add(&g.txt1);
        s_txt2.add(&g.txt2);
        sink.double(i, g);
    });

    // ---- embedders (inputs are data → weight grads only) ----
    let (_dc, g_txt_in) = linear_bwd(&cache.ctx, nt, cfg.context_in_dim, &w.txt_in, d, &dx[..nt * d]);
    let (_di, g_img_in) = linear_bwd(&cache.img_tokens, ni, cin, &w.img_in, d, &dx[nt * d..]);

    // ---- modulation linears: site grads → d_m vectors → weight grads + d_sv ----
    let mut d_m_img = vec![T::ZERO; 6 * d];
    let mut d_m_txt = vec![T::ZERO; 6 * d];
    let mut d_m_sgl = vec![T::ZERO; 3 * d];
    let mut d_m_fin = vec![T::ZERO; 2 * d];
    let put = |dst: &mut [T], c: usize, mg: &ModGrad<T>| {
        dst[3 * c * d..(3 * c + 1) * d].copy_from_slice(&mg.shift);
        dst[(3 * c + 1) * d..(3 * c + 2) * d].copy_from_slice(&mg.scale);
        dst[(3 * c + 2) * d..(3 * c + 3) * d].copy_from_slice(&mg.gate);
    };
    put(&mut d_m_img, 0, &s_img1);
    put(&mut d_m_img, 1, &s_img2);
    put(&mut d_m_txt, 0, &s_txt1);
    put(&mut d_m_txt, 1, &s_txt2);
    put(&mut d_m_sgl, 0, &sgl_site);
    d_m_fin[..d].copy_from_slice(&fin_g.shift); // BFL: shift rows first
    d_m_fin[d..].copy_from_slice(&fin_g.scale);

    let mut d_sv = vec![T::ZERO; d];
    let mut mod_bwd = |mat: &[T], dm: &[T], rows: usize| -> Vec<T> {
        let (dsv, gw) = linear_bwd(&cache.sv, 1, d, mat, rows, dm);
        for (a, b) in d_sv.iter_mut().zip(dsv) {
            *a += b;
        }
        gw
    };
    let g_mod_img = mod_bwd(&w.mod_img, &d_m_img, 6 * d);
    let g_mod_txt = mod_bwd(&w.mod_txt, &d_m_txt, 6 * d);
    let g_mod_single = mod_bwd(&w.mod_single, &d_m_sgl, 3 * d);
    let g_final_adaln = mod_bwd(&w.final_adaln, &d_m_fin, 2 * d);

    // ---- time_in MLP: sv = silu(vec), vec = time_b @ silu(time_a @ te) ----
    let d_vec: Vec<T> = d_sv.iter().zip(&cache.vec_).map(|(&g, &v)| g * dsilu(v)).collect();
    let (d_h, g_time_b) = linear_bwd(&cache.h, 1, d, &w.time_b, d, &d_vec);
    let d_hpre: Vec<T> = d_h.iter().zip(&cache.hpre).map(|(&g, &v)| g * dsilu(v)).collect();
    let (_dte, g_time_a) = linear_bwd(&cache.te, 1, TDIM, &w.time_a, d, &d_hpre);

    ModelGrads {
        img_in: g_img_in,
        txt_in: g_txt_in,
        time_a: g_time_a,
        time_b: g_time_b,
        mod_img: g_mod_img,
        mod_txt: g_mod_txt,
        mod_single: g_mod_single,
        final_adaln: g_final_adaln,
        final_w: g_final_w,
        dbl: Vec::new(),
        sgl: Vec::new(),
    }
}

// ---- flow-matching batch ----

/// One training example, ready for [`forward`].
#[derive(Clone)]
pub struct Batch<T> {
    /// The image half of the joint sequence `[n_img·in_channels]`: the noised
    /// target `x_σ` for the generated rows, then every reference's clean
    /// tokens.
    pub img: Vec<T>,
    pub ctx: Vec<T>,
    pub t: f64, // model time input (= σ; klein integrates σ 1→0)
    pub cos: Vec<T>,
    pub sin: Vec<T>,
    pub target: Vec<T>, // velocity v = ε − x₀, over the generated rows only
    /// Per-element loss weight over the generated rows ([`loss_weighted`]), or
    /// EMPTY for the plain unweighted mean. Built by
    /// [`crate::finetune::change_weights`] for a paired run that asked for it;
    /// empty everywhere else, including every caption-only batch.
    pub w: Vec<T>,
}

/// Build one caption-only rectified-flow batch - [`make_flow_batch_paired`]
/// with no reference images, which is what every `Cfg` without `refs`
/// produces.
pub fn make_flow_batch<T: Fp>(cfg: &Cfg, x0: &[T], ctx: &[T], sigma: f64, noise: &[T]) -> Batch<T> {
    make_flow_batch_paired(cfg, x0, &[], ctx, sigma, noise)
}

/// Build one rectified-flow batch from a clean TARGET latent-token set `x0`
/// (`[n_gen·in_channels]`), the conditioning `refs` tokens
/// (`[n_ref·in_channels]`, every reference concatenated in `cfg.refs` order),
/// caption features `ctx`, noise level `σ ∈ (0,1]` and standard-normal `noise`
/// (same length as `x0`): `x_σ = (1−σ)·x₀ + σ·ε`, target `v = ε − x₀`, model
/// time `t = σ` - exactly the convention [`crate::pipeline`]'s Euler integrator
/// inverts (`x += dt·v` with σ stepping 1→0).
///
/// **Only the target is noised.** A reference is a photograph the model is
/// shown, not something it is asked to denoise, so its tokens enter the
/// sequence clean at every σ - which is exactly what the sampler hands the
/// model at every step of a `--ref` generation.
///
/// The joint sequence, its position ids and its RoPE tables all come from
/// [`crate::refcond::JointLayout`], the same construction
/// [`crate::pipeline`]'s `--ref` path uses. That sharing is the point: an
/// adapter trained here is trained on the token layout generation actually
/// presents, and the two cannot drift without the shared type changing under
/// both.
pub fn make_flow_batch_paired<T: Fp>(cfg: &Cfg, x0: &[T], refs: &[T], ctx: &[T], sigma: f64, noise: &[T]) -> Batch<T> {
    let cin = cfg.in_channels;
    assert_eq!(x0.len(), cfg.n_gen() * cin, "target latent size");
    assert_eq!(refs.len(), cfg.n_ref() * cin, "reference token size");
    assert_eq!(noise.len(), x0.len(), "noise size");
    assert_eq!(ctx.len(), cfg.txt_len * cfg.context_in_dim, "caption size");
    let s = T::from_f64(sigma);
    let x_sigma: Vec<T> = x0.iter().zip(noise).map(|(&x, &e)| (T::ONE - s) * x + s * e).collect();
    let target: Vec<T> = x0.iter().zip(noise).map(|(&x, &e)| e - x).collect();

    let layout = cfg.layout();
    let mut img = x_sigma;
    img.extend_from_slice(refs);
    debug_assert_eq!(img.len(), layout.n_img() * cin);

    let tables = layout.rope(cfg.axes_dim, cfg.rope_theta);
    let cast = |v: &[f32]| -> Vec<T> { v.iter().map(|&x| T::from_f64(x as f64)).collect() };
    Batch { img, ctx: ctx.to_vec(), t: sigma, cos: cast(&tables.cos), sin: cast(&tables.sin), target, w: Vec::new() }
}

impl<T> Batch<T> {
    /// This batch as [`forward`]'s inputs.
    pub fn inputs(&self) -> Inputs<'_, T> {
        Inputs { img_tokens: &self.img, ctx: &self.ctx, t: self.t, cos: &self.cos, sin: &self.sin }
    }
}

/// One training evaluation: forward + loss + backward. The f32 instantiation
/// is the finetune trainer's step core.
pub fn grads<T: Fp>(cfg: &Cfg, w: &ModelWeights<T>, b: &Batch<T>) -> (f64, ModelGrads<T>) {
    grads_saved(cfg, w, b, SavedPolicy::Keep).expect("keeping every block is always available")
}

/// [`grads`] keeping what `saved` names of the forward for the backward (see [`forward`]).
pub fn grads_saved<T: Fp>(cfg: &Cfg, w: &ModelWeights<T>, b: &Batch<T>, saved: SavedPolicy) -> Result<(f64, ModelGrads<T>), String> {
    let (pred, cache) = forward(cfg, w, &b.inputs(), saved)?;
    let (l, dpred) = loss_weighted(&pred, &b.target, &b.w);
    Ok((l, backward(cfg, w, &cache, &dpred)))
}

/// [`grads`] with the per-block gradients streamed to `sink`
/// ([`backward_into`]) instead of collected into one whole-model
/// [`ModelGrads`]. The returned grads carry the global parameters only.
///
/// This is what the host trainer runs: a LoRA step reduces each block's dense
/// `dW` to its rank-`r` projection and has no use for the block after that, so
/// holding the whole set costs a second fp32 copy of the model for nothing.
pub fn grads_into<T: Fp>(cfg: &Cfg, w: &ModelWeights<T>, b: &Batch<T>, sink: &mut dyn GradSink<T>) -> (f64, ModelGrads<T>) {
    grads_into_saved(cfg, w, b, sink, SavedPolicy::Keep).expect("keeping every block is always available")
}

/// [`grads_into`] keeping what `saved` names of the forward for the backward (see [`forward`]).
pub fn grads_into_saved<T: Fp>(
    cfg: &Cfg,
    w: &ModelWeights<T>,
    b: &Batch<T>,
    sink: &mut dyn GradSink<T>,
    saved: SavedPolicy,
) -> Result<(f64, ModelGrads<T>), String> {
    let (pred, cache) = forward(cfg, w, &b.inputs(), saved)?;
    let (l, dpred) = loss_weighted(&pred, &b.target, &b.w);
    Ok((l, backward_into(cfg, w, &cache, &dpred, sink)))
}

// ---- weight construction ----

/// Take one tensor OUT of the map, by name. The whole-model weight set is the
/// same bytes in a different arrangement, so a `from_tensors` that cloned
/// would hold the model twice at its peak - 72 GB for klein-9B, which is what
/// stands between that model and a box with 184 GB of RAM shared by several
/// jobs. Removing as it converts keeps the peak at one copy plus the tensor in
/// flight.
fn take(ts: &mut crate::import::Tensors, name: &str) -> Result<Vec<f32>, String> {
    ts.remove(name).map(|(_, v)| v).ok_or_else(|| format!("from_tensors: missing {name}"))
}

fn rows(v: &[f32], cols: usize, r0: usize, r1: usize) -> Vec<f32> {
    v[r0 * cols..r1 * cols].to_vec()
}

/// One double-block stream, split out of the fused checkpoint tensors.
fn take_stream(ts: &mut crate::import::Tensors, p: &str, d: usize, mlp: usize) -> Result<StreamW<f32>, String> {
    let qkv = take(ts, &format!("{p}_attn.qkv.weight"))?;
    let (wq, wk, wv) = (rows(&qkv, d, 0, d), rows(&qkv, d, d, 2 * d), rows(&qkv, d, 2 * d, 3 * d));
    drop(qkv);
    let m0 = take(ts, &format!("{p}_mlp.0.weight"))?;
    // SwiGLU chunk order: x1 (silu-gated) is the FIRST half
    let (w1, w3) = (rows(&m0, d, 0, mlp), rows(&m0, d, mlp, 2 * mlp));
    drop(m0);
    Ok(StreamW {
        wq,
        wk,
        wv,
        nq: take(ts, &format!("{p}_attn.norm.query_norm.scale"))?,
        nk: take(ts, &format!("{p}_attn.norm.key_norm.scale"))?,
        wo: take(ts, &format!("{p}_attn.proj.weight"))?,
        w1,
        w3,
        w2: take(ts, &format!("{p}_mlp.2.weight"))?,
    })
}

impl ModelWeights<f32> {
    /// Build host training weights from imported (BFL-named) tensors, splitting
    /// the fused `qkv`/`mlp.0`/`linear1`/`linear2` exactly as
    /// [`crate::model::Flux2Model::new`] does (row slices; linear2 column
    /// split) - validated against the device forward by
    /// `tests/host_forward_parity.rs`.
    ///
    /// **Consumes `ts`**: every tensor it reads is REMOVED from the map (see
    /// [`take`]). A caller that still needs the fused layout afterwards has to
    /// clone the map first, and at klein scale it should think hard about
    /// whether it does.
    /// Total bytes of fp32 weights this set holds - one copy of the model.
    ///
    /// The host trainer's memory is counted in these: a step holds the frozen
    /// base and the `apply`ed effective copy, and `run` reports the number
    /// before it starts rather than leaving a caller to discover it.
    pub fn param_bytes(&self) -> usize {
        let mut n = self.img_in.len() + self.txt_in.len() + self.time_a.len() + self.time_b.len();
        n += self.mod_img.len() + self.mod_txt.len() + self.mod_single.len();
        n += self.final_adaln.len() + self.final_w.len();
        for b in &self.dbl {
            for st in [&b.img, &b.txt] {
                n += st.wq.len() + st.wk.len() + st.wv.len() + st.nq.len() + st.nk.len();
                n += st.wo.len() + st.w1.len() + st.w3.len() + st.w2.len();
            }
        }
        for b in &self.sgl {
            n += b.wq.len() + b.wk.len() + b.wv.len() + b.nq.len() + b.nk.len();
            n += b.w1.len() + b.w3.len() + b.wo_a.len() + b.wo_b.len();
        }
        n * std::mem::size_of::<f32>()
    }

    pub fn from_tensors(cfg: &Cfg, ts: &mut crate::import::Tensors) -> Result<ModelWeights<f32>, String> {
        let (d, mlp) = (cfg.hidden, cfg.mlp);
        let mut dbl = Vec::with_capacity(cfg.depth_double);
        for b in 0..cfg.depth_double {
            dbl.push(DoubleW {
                img: take_stream(ts, &format!("double_blocks.{b}.img"), d, mlp)?,
                txt: take_stream(ts, &format!("double_blocks.{b}.txt"), d, mlp)?,
            });
        }
        let mut sgl = Vec::with_capacity(cfg.depth_single);
        for b in 0..cfg.depth_single {
            let p = format!("single_blocks.{b}");
            let l1 = take(ts, &format!("{p}.linear1.weight"))?;
            let (wq, wk, wv) = (rows(&l1, d, 0, d), rows(&l1, d, d, 2 * d), rows(&l1, d, 2 * d, 3 * d));
            let (w1, w3) = (rows(&l1, d, 3 * d, 3 * d + mlp), rows(&l1, d, 3 * d + mlp, 3 * d + 2 * mlp));
            drop(l1);
            let l2 = take(ts, &format!("{p}.linear2.weight"))?;
            // linear2 is [D, D+mlp]; split its input (column) dim
            let mut wo_a = Vec::with_capacity(d * d);
            let mut wo_b = Vec::with_capacity(d * mlp);
            for r in 0..d {
                wo_a.extend_from_slice(&l2[r * (d + mlp)..r * (d + mlp) + d]);
                wo_b.extend_from_slice(&l2[r * (d + mlp) + d..(r + 1) * (d + mlp)]);
            }
            drop(l2);
            sgl.push(SingleW {
                wq,
                wk,
                wv,
                nq: take(ts, &format!("{p}.norm.query_norm.scale"))?,
                nk: take(ts, &format!("{p}.norm.key_norm.scale"))?,
                w1,
                w3,
                wo_a,
                wo_b,
            })
        }
        Ok(ModelWeights {
            img_in: take(ts, "img_in.weight")?,
            txt_in: take(ts, "txt_in.weight")?,
            time_a: take(ts, "time_in.in_layer.weight")?,
            time_b: take(ts, "time_in.out_layer.weight")?,
            mod_img: take(ts, "double_stream_modulation_img.lin.weight")?,
            mod_txt: take(ts, "double_stream_modulation_txt.lin.weight")?,
            mod_single: take(ts, "single_stream_modulation.lin.weight")?,
            final_adaln: take(ts, "final_layer.adaLN_modulation.1.weight")?,
            final_w: take(ts, "final_layer.linear.weight")?,
            dbl,
            sgl,
        })
    }
}

/// Deterministic random init at any scalar type - for gradchecks and synthetic
/// training tests (real runs import a checkpoint).
pub fn init_model<T: Fp>(cfg: &Cfg, seed: u64) -> ModelWeights<T> {
    let mut rng = data::rng::Rng::new(seed);
    let mut v = |n: usize, s: f64| -> Vec<T> {
        (0..n).map(|_| T::from_f64((rng.next_f64() - 0.5) * 2.0 * s)).collect()
    };
    let (d, hd, mlp) = (cfg.hidden, cfg.head_dim(), cfg.mlp);
    let stream = |v: &mut dyn FnMut(usize, f64) -> Vec<T>| StreamW {
        wq: v(d * d, 0.2),
        wk: v(d * d, 0.2),
        wv: v(d * d, 0.2),
        nq: v(hd, 0.1).iter().map(|&x| T::ONE + x).collect(),
        nk: v(hd, 0.1).iter().map(|&x| T::ONE + x).collect(),
        wo: v(d * d, 0.2),
        w1: v(mlp * d, 0.2),
        w3: v(mlp * d, 0.2),
        w2: v(d * mlp, 0.2),
    };
    let dbl = (0..cfg.depth_double).map(|_| DoubleW { img: stream(&mut v), txt: stream(&mut v) }).collect();
    let sgl = (0..cfg.depth_single)
        .map(|_| SingleW {
            wq: v(d * d, 0.2),
            wk: v(d * d, 0.2),
            wv: v(d * d, 0.2),
            nq: v(hd, 0.1).iter().map(|&x| T::ONE + x).collect(),
            nk: v(hd, 0.1).iter().map(|&x| T::ONE + x).collect(),
            w1: v(mlp * d, 0.2),
            w3: v(mlp * d, 0.2),
            wo_a: v(d * d, 0.2),
            wo_b: v(d * mlp, 0.2),
        })
        .collect();
    ModelWeights {
        img_in: v(d * cfg.in_channels, 0.2),
        txt_in: v(d * cfg.context_in_dim, 0.2),
        time_a: v(d * TDIM, 0.05),
        time_b: v(d * d, 0.05),
        mod_img: v(6 * d * d, 0.05),
        mod_txt: v(6 * d * d, 0.05),
        mod_single: v(3 * d * d, 0.05),
        final_adaln: v(2 * d * d, 0.05),
        final_w: v(cfg.in_channels * d, 0.2),
        dbl,
        sgl,
    }
}

// ---- parameter enumeration (FD tests + gradcheck::check_flux2) ----

fn stream_params<'a, T>(p: &str, s: &'a mut StreamW<T>, out: &mut Vec<(String, &'a mut Vec<T>)>) {
    out.push((format!("{p}.wq"), &mut s.wq));
    out.push((format!("{p}.wk"), &mut s.wk));
    out.push((format!("{p}.wv"), &mut s.wv));
    out.push((format!("{p}.nq"), &mut s.nq));
    out.push((format!("{p}.nk"), &mut s.nk));
    out.push((format!("{p}.wo"), &mut s.wo));
    out.push((format!("{p}.w1"), &mut s.w1));
    out.push((format!("{p}.w3"), &mut s.w3));
    out.push((format!("{p}.w2"), &mut s.w2));
}

/// Every trainable tensor, named, in a fixed order (mutable views).
pub fn params_mut<T>(w: &mut ModelWeights<T>) -> Vec<(String, &mut Vec<T>)> {
    let mut v: Vec<(String, &mut Vec<T>)> = vec![
        ("img_in".into(), &mut w.img_in),
        ("txt_in".into(), &mut w.txt_in),
        ("time_a".into(), &mut w.time_a),
        ("time_b".into(), &mut w.time_b),
        ("mod_img".into(), &mut w.mod_img),
        ("mod_txt".into(), &mut w.mod_txt),
        ("mod_single".into(), &mut w.mod_single),
        ("final_adaln".into(), &mut w.final_adaln),
        ("final_w".into(), &mut w.final_w),
    ];
    for (i, b) in w.dbl.iter_mut().enumerate() {
        stream_params(&format!("dbl{i}.img"), &mut b.img, &mut v);
        stream_params(&format!("dbl{i}.txt"), &mut b.txt, &mut v);
    }
    for (i, b) in w.sgl.iter_mut().enumerate() {
        let p = format!("sgl{i}");
        v.push((format!("{p}.wq"), &mut b.wq));
        v.push((format!("{p}.wk"), &mut b.wk));
        v.push((format!("{p}.wv"), &mut b.wv));
        v.push((format!("{p}.nq"), &mut b.nq));
        v.push((format!("{p}.nk"), &mut b.nk));
        v.push((format!("{p}.w1"), &mut b.w1));
        v.push((format!("{p}.w3"), &mut b.w3));
        v.push((format!("{p}.wo_a"), &mut b.wo_a));
        v.push((format!("{p}.wo_b"), &mut b.wo_b));
    }
    v
}

/// Gradient views in the SAME order as [`params_mut`].
pub fn grad_views<T>(g: &ModelGrads<T>) -> Vec<(String, &Vec<T>)> {
    let mut v: Vec<(String, &Vec<T>)> = vec![
        ("img_in".into(), &g.img_in),
        ("txt_in".into(), &g.txt_in),
        ("time_a".into(), &g.time_a),
        ("time_b".into(), &g.time_b),
        ("mod_img".into(), &g.mod_img),
        ("mod_txt".into(), &g.mod_txt),
        ("mod_single".into(), &g.mod_single),
        ("final_adaln".into(), &g.final_adaln),
        ("final_w".into(), &g.final_w),
    ];
    for (i, b) in g.dbl.iter().enumerate() {
        for (name, s) in [("img", &b.img), ("txt", &b.txt)] {
            let p = format!("dbl{i}.{name}");
            v.push((format!("{p}.wq"), &s.wq));
            v.push((format!("{p}.wk"), &s.wk));
            v.push((format!("{p}.wv"), &s.wv));
            v.push((format!("{p}.nq"), &s.nq));
            v.push((format!("{p}.nk"), &s.nk));
            v.push((format!("{p}.wo"), &s.wo));
            v.push((format!("{p}.w1"), &s.w1));
            v.push((format!("{p}.w3"), &s.w3));
            v.push((format!("{p}.w2"), &s.w2));
        }
    }
    for (i, b) in g.sgl.iter().enumerate() {
        let p = format!("sgl{i}");
        v.push((format!("{p}.wq"), &b.wq));
        v.push((format!("{p}.wk"), &b.wk));
        v.push((format!("{p}.wv"), &b.wv));
        v.push((format!("{p}.nq"), &b.nq));
        v.push((format!("{p}.nk"), &b.nk));
        v.push((format!("{p}.w1"), &b.w1));
        v.push((format!("{p}.w3"), &b.w3));
        v.push((format!("{p}.wo_a"), &b.wo_a));
        v.push((format!("{p}.wo_b"), &b.wo_b));
    }
    v
}
