// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The full tiny YOLOv8 detector model (P3): backbone -> PAN-FPN neck ->
//! 3-scale decoupled head, wired into the architecture-agnostic
//! [`model::Model`] seam. The compute backend is selected at runtime via
//! [`Gpu::new`] (honouring `--device` / `BRAIN_DEVICE`): native CPU-JIT or wgpu.
//!
//! ## Graph
//! ```text
//! Backbone (strides /2 each Conv-s2):
//!   x -> Conv(s2) -> Conv(s2) -> C2f -> Conv(s2) -> C2f(=P3,/8)
//!     -> Conv(s2) -> C2f(=P4,/16) -> Conv(s2) -> C2f -> SPPF(=P5,/32)
//! Neck (PAN-FPN):
//!   top-down: up(P5) ++ P4 -> C2f(=T4); up(T4) ++ P3 -> C2f(=N3)
//!   bottom-up: down(N3) ++ T4 -> C2f(=N4); down(N4) ++ P5 -> C2f(=N5)
//! Head: ScaleHead on (N3,N4,N5) -> raw cls/box logits over A anchors.
//! ```
//! Backbone features P3/P4 each feed two consumers (a backbone Conv-s2 and a
//! neck concat); their grads are accumulated out-of-place via `add2` (the
//! multi-consumer pattern from P2's SPPF). P5 likewise feeds the top-down
//! upsample and the bottom-up concat.
//!
//! ## Loss-mode seam (P4)
//! [`LossMode::Proxy`] is implemented fully — it is the architecture-correctness
//! gate. A fixed seeded pseudo-random vector `r` (length = total raw-logit
//! elements, one slice per head branch in that branch's NCHW layout) defines
//! `L = Σ_k r_k · rawlogit_k`. `backward()` seeds every head branch's raw-logit
//! grad buffer with its slice of `r` (constant dL/draw = r) and runs the entire
//! reverse Step chain — exercising every conv/bn/silu/concat/upsample/pool +
//! head conv backward.
//!
//! [`LossMode::Detection`] is a documented STUB for P4: `set_targets` /
//! [`Yolo::raw_logits`] / [`Yolo::seed_head_grads`] are the hooks P4 fills with
//! the assigner + BCE+CIoU+DFL loss. The architecture here does not change.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use serde_json::Value;

use gpu_core::{DeviceBuffer, Gpu};
use optim::Optim;
use model::saved::SavedPolicy;
use paramstore::ParamStore;

use crate::blocks::{Conv, C2f, SPPF};
use crate::head::Head;
use crate::net;
use vision::plumbing::{Acc, Cat, Up};
use crate::net::{Ctx, Shape, ADAMW, CLIP_COEF, GRADNORM_SQ, GRAD_SCALE, GRAD_SCALE_BUF, PIPELINES, ADD2};
use crate::boxmath::Letterbox;
use crate::YoloConfig;

/// Grey letterbox pad (114/255), the Ultralytics convention; with normalised `[0,1]` inputs that is 0.447.
const LETTERBOX_FILL: f32 = 114.0 / 255.0;

/// A ground-truth box for the (P4) detection loss. Normalised xywh + class id.
#[derive(Clone, Copy, Debug)]
pub struct GtBox {
    pub img: u32,
    pub cls: u32,
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

/// Which loss the model differentiates. See the module docs for the P4 seam.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LossMode {
    /// `L = <r, raw_logits>` for a fixed seeded `r`. The architecture gate.
    Proxy,
    /// Real detection loss (assigner + BCE+CIoU+DFL) — STUB, wired in P4.
    Detection,
}

// ===========================================================================
// ===========================================================================
// The model.
// ===========================================================================

pub struct Yolo {
    pub gpu: Gpu,
    pub cfg: YoloConfig,
    pub ps: ParamStore,
    /// What the backward keeps of the forward ([`Yolo::set_saved_policy`]).
    saved: SavedPolicy,
    opt: Optim,
    b: u32,
    mode: Cell<LossMode>,
    /// Backbone+neck frozen for a fine-tune (see [`Yolo::freeze_backbone`]).
    /// Read by [`Yolo::set_eval`] / [`Yolo::set_update_running`] so the freeze
    /// survives the mode toggles a training loop makes after it is set.
    frozen_trunk: Cell<bool>,
    /// Box/DFL head frozen for a fine-tune (see [`Yolo::freeze_reg_head`]).
    frozen_reg: Cell<bool>,
    /// Class branch's shared hidden convs frozen (see [`Yolo::freeze_cls_hidden`]).
    frozen_cls_hidden: Cell<bool>,

    // input image buffer [N,3,H,W]
    img: DeviceBuffer,

    // ---- backbone ----
    b_conv0: Conv,
    b_conv1: Conv,
    b_c2f0: C2f,
    b_conv2: Conv,
    b_c2f1: C2f, // -> P3
    b_conv3: Conv,
    b_c2f2: C2f, // -> P4
    b_conv4: Conv,
    b_c2f3: C2f,
    b_sppf: SPPF, // -> P5

    // ---- neck (PAN-FPN) ----
    up5: Up,       // upsample P5
    cat_p5p4: Cat, // [up5 | P4]
    n_t4: C2f,     // top-down P4 stage
    up4: Up,       // upsample T4
    cat_t4p3: Cat, // [up4 | P3]
    n_n3: C2f,     // neck-P3 (head input 0)
    dn3: Conv,     // downsample N3 (stride 2)
    cat_n3t4: Cat, // [dn3 | T4]
    n_n4: C2f,     // neck-P4 (head input 1)
    dn4: Conv,     // downsample N4 (stride 2)
    cat_n4p5: Cat, // [dn4 | P5]
    n_n5: C2f,     // neck-P5 (head input 2)

    // ---- head ----
    head: Head,

    // ---- backward grad buffers for neck/head feature edges ----
    // head input grads (one per scale), produced by ScaleHead::backward.
    d_n3: DeviceBuffer,
    d_n4: DeviceBuffer,
    d_n5: DeviceBuffer,
    // C2f/Up input-grad scratch buffers.
    d_t4_from_up4: DeviceBuffer, // grad into T4 via up4 path
    d_t4_total: Acc,             // T4 grad = up4-path + concat-path
    d_p3_from_n3: DeviceBuffer,  // grad into P3 via N3.cv1
    d_p3_total: Acc,             // P3 grad = backbone-conv path + neck-concat path
    d_p4_from_t4: DeviceBuffer,  // grad into P4 via cat_p5p4
    d_p4_total: Acc,             // P4 grad = backbone-conv path + neck-concat path
    d_p5_from_up5: DeviceBuffer, // grad into P5 via up5
    d_p5_total: Acc,             // P5 grad = sppf-out path (cat_n4p5) + up5 path
    // generic per-stage input-grad scratch (sized to that stage's input).
    d_catp5p4: DeviceBuffer,
    d_catt4p3: DeviceBuffer,
    d_catn3t4: DeviceBuffer,
    d_catn4p5: DeviceBuffer,
    d_n3_in: DeviceBuffer, // grad into N3 from dn3 (= grad wrt n_n3 output)
    d_n4_in: DeviceBuffer, // grad into N4 from dn4
    d_dn3_in: DeviceBuffer,
    d_dn4_in: DeviceBuffer,
    // backbone input-grad scratch (chain back to image; unused after b_conv0).
    d_back: RefCell<Vec<DeviceBuffer>>,

    // ---- proxy loss ----
    /// Per-head-branch fixed proxy vector `r` (NCHW layout, one Vec per branch
    /// in head order: scale0.cls, scale0.reg, scale1.cls, ...).
    r: Vec<Vec<f32>>,
    /// Device grad buffers seeded with `r` for each head branch (head order).
    d_logit: Vec<DeviceBuffer>,
    /// The head's logits flattened across scales into the loss's anchor rows
    /// on the device, `[N, A, nc]` and `[N, A, 4*reg_max]` - written by
    /// [`Yolo::raw_logits`], read back once and read in place by the loss
    /// kernels.
    cls_flat: DeviceBuffer,
    box_flat: DeviceBuffer,
    /// The loss gradient in the same anchor-row layouts, uploaded whole and
    /// permuted into `d_logit` on the device.
    d_cls_flat: DeviceBuffer,
    d_box_flat: DeviceBuffer,

    // ---- detection loss (P4) ----
    /// Ground-truth boxes for the current batch (set via `set_targets`).
    gts: RefCell<Vec<GtBox>>,
    /// The device buffers [`Yolo::set_image_letterboxed`] stages a frame through, kept for the next frame of the same size.
    letterbox_scratch: RefCell<imaging::LetterboxScratch>,
    /// Frozen assignment: once `Some`, the detection forward/backward reuse it
    /// instead of re-running the (non-differentiable) assigner. This is what the
    /// gradcheck relies on so finite-difference weight perturbations do not move
    /// the assignment and create discontinuities. `None` = recompute each call.
    frozen: RefCell<Option<crate::loss::Assignment>>,
    /// Scalar detection loss from the most recent `detection_eval` (debug aid).
    det_loss: Cell<f32>,
    /// Per-class gradient gate, `nc` long, `1.0` = learn (see
    /// [`Yolo::train_only_classes`]). `None` = every class learns.
    cls_grad_mask: RefCell<Option<Vec<f32>>>,
    /// The calibrated activation scales that put the eval forward's conv units on the int8 path
    /// ([`Yolo::enable_int8`]); `None` is the fp32 forward.
    int8: RefCell<Option<vision::Quant>>,
    /// Whether the head grad buffers (`d_logit`) already hold the detection
    /// loss's gradient for the logits the last forward cached. A Detection
    /// [`Yolo::forward`] computes that gradient anyway (`detection_eval` is the
    /// loss and its gradient in one pass), so [`Yolo::backward`] reuses it
    /// instead of reading the logits back and running the whole loss a second
    /// time. Cleared by anything that would change it: another forward, new
    /// targets, a frozen or released assignment, a mode or class-gate change.
    head_grads_seeded: Cell<bool>,
}

impl Yolo {
    /// Load a model from a checkpoint, sized for batch `b`: a brain
    /// `.safetensors` (config read from its header), or an Ultralytics
    /// YOLOv8n `.pt` as downloaded, read through [`crate::import::import_yolov8n`]
    /// with nothing written to disk. The `t`
    /// (sequence) seam is unused by detection so it is passed as 0. Mirrors
    /// [`gpt2::Gpt::load`].
    pub fn load(path: &str, b: u32) -> Yolo {
        Yolo::load_at(path, b, 0)
    }

    /// [`Yolo::load`] with the inference input side overridden (`0` = the
    /// checkpoint's own).
    ///
    /// The net is fully convolutional and the head builds its anchor grid from
    /// the input side, so the SAME weights run at any multiple of the largest
    /// stride - and the resolution they were *trained* at is not necessarily
    /// the one they should be *run* at. A fine-tune that adds a class on a
    /// small, cheap dataset records that small `input` in the checkpoint
    /// config, which then silently becomes the inference geometry for the
    /// pretrained classes too, at a scale they were never trained for. That is
    /// a real, measured loss (COCO `person` recall on a held-out set fell from
    /// 10/10 at 640 to 3/10 at 256 on weights that are bit-for-bit identical),
    /// so the two are separable here rather than fused in the checkpoint.
    pub fn load_at(path: &str, b: u32, input: u32) -> Yolo {
        Yolo::try_load_at(path, b, input).unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`Yolo::load_at`] reporting an unreadable or foreign checkpoint as an error.
    pub fn try_load_at(path: &str, b: u32, input: u32) -> Result<Yolo, String> {
        let (mut cfg, init) = read_checkpoint(path)?;
        if input > 0 {
            cfg.input = input;
        }
        Ok(Yolo::new(cfg, b, 0, &init))
    }

    pub fn new(cfg: YoloConfig, b: u32, _t: u32, init: &HashMap<String, Vec<f32>>) -> Yolo {
        // Honour an EXPLICIT backend choice (`brain ... --device cpu|gpu`) so
        // `--device gpu` actually runs the WGSL kernels on the wgpu/GPU backend,
        // while still defaulting to the native CPU-JIT when nothing was selected
        // (preserving the `cargo test` / tooling convention that yolo is CPU).
        let gpu = if gpu_core::backend_selected() {
            Gpu::new(&optim::with_moment_kernels(PIPELINES))
        } else {
            Gpu::new_cpu(PIPELINES)
        };
        Yolo::new_on(gpu, cfg, b, _t, init)
    }

    /// Build on an existing device handle — see `Gpt::new_on`.
    pub fn new_on(gpu: Gpu, cfg: YoloConfig, b: u32, _t: u32, init: &HashMap<String, Vec<f32>>) -> Yolo {
        let ps = ParamStore::new(&gpu, ModelConfigParamList::param_list(&cfg), init);
        let opt = Optim::new(ADAMW, GRADNORM_SQ, GRAD_SCALE, CLIP_COEF, GRAD_SCALE_BUF);

        let train = true;
        let ctx = Ctx::new(&gpu, net::ids());
        let side = cfg.input;
        let img_shape = Shape::new(b, 3, side, side);
        let img = gpu.buffer("img", (img_shape.numel() as u64) * 4, gpu_core::BufUsage::STORAGE | gpu_core::BufUsage::COPY_DST);

        // Explicit per-stage layout (P12 canonical yolov8n; tiny shares the shape).
        let bch = cfg.backbone_ch; // out-ch of backbone stages 0..=9
        let bd = cfg.backbone_depth; // C2f depths for stages 2,4,6,8
        let nck = cfg.neck_ch; // out-ch of neck.0..=5
        let ndepth = cfg.neck_depth.max(1);

        // ---- backbone ----
        // stem: two stride-2 convs (/4).
        let b_conv0 = Conv::new(&ctx, "backbone.0", img_shape, bch[0], 3, 2, 1, train);
        let b_conv1 = Conv::new(&ctx, "backbone.1", b_conv0.out_shape, bch[1], 3, 2, 1, train);
        let b_c2f0 = C2f::new(&ctx, "backbone.2", b_conv1.out_shape, bch[2], bd[0], true, train);
        let b_conv2 = Conv::new(&ctx, "backbone.3", b_c2f0.out_shape, bch[3], 3, 2, 1, train); // /8
        let b_c2f1 = C2f::new(&ctx, "backbone.4", b_conv2.out_shape, bch[4], bd[1], true, train); // P3
        let b_conv3 = Conv::new(&ctx, "backbone.5", b_c2f1.out_shape, bch[5], 3, 2, 1, train); // /16
        let b_c2f2 = C2f::new(&ctx, "backbone.6", b_conv3.out_shape, bch[6], bd[2], true, train); // P4
        let b_conv4 = Conv::new(&ctx, "backbone.7", b_c2f2.out_shape, bch[7], 3, 2, 1, train); // /32
        let b_c2f3 = C2f::new(&ctx, "backbone.8", b_conv4.out_shape, bch[8], bd[3], true, train);
        let b_sppf = SPPF::new(&ctx, "backbone.9", b_c2f3.out_shape, bch[9], train); // P5

        let p3 = b_c2f1.out_shape; // [b,P3,/8,/8]
        let p4 = b_c2f2.out_shape; // [b,P4,/16,/16]
        let p5 = b_sppf.out_shape; // [b,P5,/32,/32]

        // ---- neck (PAN-FPN) ----
        // top-down
        let up5 = Up::new(&ctx, p5);
        let cat_p5p4 = Cat::new(&ctx, up5.out_shape, p4);
        let n_t4 = C2f::new(&ctx, "neck.0", cat_p5p4.out_shape(), nck[0], ndepth, false, train);
        let t4 = n_t4.out_shape;
        let up4 = Up::new(&ctx, t4);
        let cat_t4p3 = Cat::new(&ctx, up4.out_shape, p3);
        let n_n3 = C2f::new(&ctx, "neck.1", cat_t4p3.out_shape(), nck[1], ndepth, false, train);
        let n3 = n_n3.out_shape;
        // bottom-up
        let dn3 = Conv::new(&ctx, "neck.2", n3, nck[2], 3, 2, 1, train); // down to /16
        let cat_n3t4 = Cat::new(&ctx, dn3.out_shape, t4);
        let n_n4 = C2f::new(&ctx, "neck.3", cat_n3t4.out_shape(), nck[3], ndepth, false, train);
        let n4 = n_n4.out_shape;
        let dn4 = Conv::new(&ctx, "neck.4", n4, nck[4], 3, 2, 1, train); // down to /32
        let cat_n4p5 = Cat::new(&ctx, dn4.out_shape, p5);
        let n_n5 = C2f::new(&ctx, "neck.5", cat_n4p5.out_shape(), nck[5], ndepth, false, train);
        let n5 = n_n5.out_shape;

        // ---- head ----
        let cls_mid = cfg.cls_mid;
        let reg_mid = cfg.reg_mid;
        let head = Head::new(
            &ctx,
            "head",
            [n3, n4, n5],
            cfg.nc,
            cfg.reg_max,
            cls_mid,
            reg_mid,
            cfg.strides,
            train,
        );

        // ---- backward scratch ----
        let d_n3 = ctx.act(n3.numel());
        let d_n4 = ctx.act(n4.numel());
        let d_n5 = ctx.act(n5.numel());
        let d_t4_from_up4 = ctx.act(t4.numel());
        let d_t4_total = Acc::new(&ctx, t4);
        let d_p3_from_n3 = ctx.act(p3.numel());
        let d_p3_total = Acc::new(&ctx, p3);
        let d_p4_from_t4 = ctx.act(p4.numel());
        let d_p4_total = Acc::new(&ctx, p4);
        let d_p5_from_up5 = ctx.act(p5.numel());
        let d_p5_total = Acc::new(&ctx, p5);
        let d_catp5p4 = ctx.act(cat_p5p4.out_shape().numel());
        let d_catt4p3 = ctx.act(cat_t4p3.out_shape().numel());
        let d_catn3t4 = ctx.act(cat_n3t4.out_shape().numel());
        let d_catn4p5 = ctx.act(cat_n4p5.out_shape().numel());
        let d_n3_in = ctx.act(n3.numel());
        let d_n4_in = ctx.act(n4.numel());
        // dn3/dn4 backward write grad wrt their INPUT (n3 / n4 resp.).
        let d_dn3_in = ctx.act(n3.numel());
        let d_dn4_in = ctx.act(n4.numel());

        // backbone input-grad scratch: one per backbone stage input, except the
        // stem's - its input is the image, which takes no gradient.
        let back_shapes = [
            b_conv0.out_shape,
            b_conv1.out_shape,
            b_c2f0.out_shape,
            b_conv2.out_shape,
            b_c2f1.out_shape, // P3
            b_conv3.out_shape,
            b_c2f2.out_shape, // P4
            b_conv4.out_shape,
            b_c2f3.out_shape,
        ];
        let d_back: Vec<DeviceBuffer> = back_shapes.iter().map(|s| ctx.act(s.numel())).collect();

        // ---- proxy vectors ----
        let mut r: Vec<Vec<f32>> = Vec::new();
        let mut d_logit: Vec<DeviceBuffer> = Vec::new();
        let mut seed = 0xC0FFEEu64;
        for sc in &head.scales {
            for branch_shape in [sc.cls.out_shape, sc.reg.out_shape] {
                let n = branch_shape.numel();
                let rv = proxy_vec(&mut seed, n);
                r.push(rv);
                d_logit.push(ctx.act(n));
            }
        }
        let anchor_rows = b * head.num_anchors();
        let (cls_rows, box_rows) = (anchor_rows * cfg.nc, anchor_rows * 4 * cfg.reg_max);

        Yolo {
            saved: SavedPolicy::Keep,
            cls_flat: ctx.act(cls_rows),
            box_flat: ctx.act(box_rows),
            d_cls_flat: ctx.act(cls_rows),
            d_box_flat: ctx.act(box_rows),
            gpu,
            cfg,
            ps,
            opt,
            b,
            mode: Cell::new(LossMode::Proxy),
            frozen_trunk: Cell::new(false),
            frozen_reg: Cell::new(false),
            frozen_cls_hidden: Cell::new(false),
            img,
            b_conv0,
            b_conv1,
            b_c2f0,
            b_conv2,
            b_c2f1,
            b_conv3,
            b_c2f2,
            b_conv4,
            b_c2f3,
            b_sppf,
            up5,
            cat_p5p4,
            n_t4,
            up4,
            cat_t4p3,
            n_n3,
            dn3,
            cat_n3t4,
            n_n4,
            dn4,
            cat_n4p5,
            n_n5,
            head,
            d_n3,
            d_n4,
            d_n5,
            d_t4_from_up4,
            d_t4_total,
            d_p3_from_n3,
            d_p3_total,
            d_p4_from_t4,
            d_p4_total,
            d_p5_from_up5,
            d_p5_total,
            d_catp5p4,
            d_catt4p3,
            d_catn3t4,
            d_catn4p5,
            d_n3_in,
            d_n4_in,
            d_dn3_in,
            d_dn4_in,
            d_back: RefCell::new(d_back),
            r,
            d_logit,
            gts: RefCell::new(Vec::new()),
            letterbox_scratch: RefCell::new(imaging::LetterboxScratch::default()),
            frozen: RefCell::new(None),
            det_loss: Cell::new(0.0),
            cls_grad_mask: RefCell::new(None),
            int8: RefCell::new(None),
            head_grads_seeded: Cell::new(false),
        }
    }

    pub fn set_mode(&self, mode: LossMode) {
        self.mode.set(mode);
        self.head_grads_seeded.set(false);
    }

    /// Is `name` a backbone/neck (shared feature-extractor) parameter?
    fn is_trunk_param(name: &str) -> bool {
        name.starts_with("backbone.") || name.starts_with("neck.")
    }

    /// Is `name` a box/DFL regression-head parameter?
    fn is_reg_param(name: &str) -> bool {
        name.starts_with("head.") && name.contains(".reg.")
    }

    /// Freeze the shared feature extractor (backbone + PAN-FPN neck) for a
    /// fine-tune, returning how many parameters were frozen.
    ///
    /// This is what protects a pretrained detector's OTHER classes when it is
    /// fine-tuned on a narrow dataset: teaching one new class on images that
    /// contain only that class's subject would otherwise drag the shared
    /// features away from what the untouched classes depend on.
    ///
    /// A backbone can drift by TWO independent routes, and freezing only the
    /// first leaves a "frozen" backbone that still moves:
    ///
    /// 1. the optimiser applying gradients - stopped by
    ///    [`paramstore::ParamStore::freeze_where`];
    /// 2. BatchNorm running mean/variance, which the FORWARD pass updates with
    ///    no gradient involved at all - stopped by pinning those modules to
    ///    eval-mode BN with running-stat updates off.
    ///
    /// Both are applied here, and [`Yolo::set_eval`]/[`Yolo::set_update_running`]
    /// keep honouring them afterwards, so a training loop that later flips the
    /// whole network into train mode cannot silently unfreeze the trunk.
    pub fn freeze_backbone(&mut self) -> usize {
        self.frozen_trunk.set(true);
        let n = self.ps.freeze_where(Yolo::is_trunk_param);
        self.pin_frozen_norm();
        n
    }

    /// Freeze the box/DFL regression branch of all 3 scale heads, returning how
    /// many parameters were frozen.
    ///
    /// Sound for "add one class to a pretrained detector" because YOLOv8's box
    /// head is CLASS-AGNOSTIC: each anchor emits one `4*reg_max` DFL box
    /// distribution shared by every class, not a box per class. A pretrained
    /// head already localises the new class's subject correctly (an added
    /// person-like class is bounded exactly as `person` was), so retraining the
    /// branch can only move the boxes the other classes rely on.
    pub fn freeze_reg_head(&mut self) -> usize {
        self.frozen_reg.set(true);
        let n = self.ps.freeze_where(Yolo::is_reg_param);
        self.pin_frozen_norm();
        n
    }

    /// Is `name` one of the class branch's SHARED hidden convs (`head.{s}.cls.0`
    /// / `.1`) - everything in the class branch except the final per-class 1x1?
    fn is_cls_hidden_param(name: &str) -> bool {
        name.starts_with("head.")
            && name.contains(".cls.")
            && !name.ends_with(".cls.2.weight")
            && !name.ends_with(".cls.2.bias")
    }

    /// Freeze the class branch's two shared hidden convs, leaving ONLY the final
    /// per-class 1x1 trainable. Returns how many parameters were frozen.
    ///
    /// This is what makes "the pretrained classes are preserved" a provable
    /// claim rather than a hope. [`Yolo::train_only_classes`] pins a class's own
    /// final-layer row, but that row reads the hidden convs' output, and those
    /// are shared by every class - so training them on a narrow dataset changes
    /// what every untouched class SEES even while its own weights sit
    /// bit-identical, and its logits collapse anyway. With this freeze the
    /// untouched classes are a function of frozen inputs and frozen weights end
    /// to end, so their detections are bit-identical.
    ///
    /// The cost is capacity: an added class is then a linear probe on features
    /// that were trained to separate the ORIGINAL classes, which is enough to
    /// re-weight existing evidence but not to represent a distinction those
    /// features never encoded. That trade - preservation against capacity - is
    /// real and unavoidable here, so it is a caller's choice, not a default.
    pub fn freeze_cls_hidden(&mut self) -> usize {
        self.frozen_cls_hidden.set(true);
        let n = self.ps.freeze_where(Yolo::is_cls_hidden_param);
        self.pin_frozen_norm();
        n
    }

    /// Restrict class learning to `classes`; every other class's loss gradient
    /// is dropped where the head receives it.
    ///
    /// Needed whenever a pretrained detector is fine-tuned on data that does not
    /// contain all of its classes. The detection loss scores BCE over the FULL
    /// `[anchors x nc]` grid against a target that is zero everywhere except the
    /// assigned `(anchor, class)` cells, so a class that never appears in the
    /// data is not merely unsupervised - it is actively and relentlessly pushed
    /// toward "never fire", on every anchor of every image. Fine-tuning a
    /// COCO detector on person-only images therefore DESTROYS the other 78
    /// classes unless their gradient is gated off, which is what this does.
    ///
    /// Gating here rather than at the optimiser also stops those classes from
    /// reshaping anything UPSTREAM of them (the class branch's shared hidden
    /// convs, and the trunk when it is not frozen).
    ///
    /// Note: this zeroes the GRADIENT. AdamW's decoupled weight decay is not a
    /// gradient and still shrinks every element of a tensor it steps, so
    /// bit-exact preservation of the gated classes additionally needs `wd = 0`.
    pub fn train_only_classes(&self, classes: &[u32]) {
        let mut mask = vec![0.0f32; self.cfg.nc as usize];
        for &c in classes {
            match mask.get_mut(c as usize) {
                Some(m) => *m = 1.0,
                None => panic!("train_only_classes: class {c} out of range for nc={}", self.cfg.nc),
            }
        }
        *self.cls_grad_mask.borrow_mut() = Some(mask);
        self.head_grads_seeded.set(false);
    }

    /// Re-assert eval-mode BN + no running-stat updates on whatever is frozen.
    fn pin_frozen_norm(&self) {
        if self.frozen_trunk.get() {
            self.set_trunk_norm(true, false);
        }
        if self.frozen_reg.get() {
            for s in &self.head.scales {
                s.reg.set_eval(true);
                s.reg.set_update_running(false);
            }
        }
        if self.frozen_cls_hidden.get() {
            // `Branch::set_eval` covers exactly the two hidden convs - the final
            // 1x1 has no BatchNorm, so this cannot pin the trainable part.
            for s in &self.head.scales {
                s.cls.set_eval(true);
                s.cls.set_update_running(false);
            }
        }
    }

    /// Set BN eval-mode / running-stat updates across the backbone + neck.
    fn set_trunk_norm(&self, eval: bool, update_running: bool) {
        for m in self.trunk_norm_targets() {
            m.set_eval(eval);
            m.set_update_running(update_running);
        }
    }

    /// Every backbone + neck module carrying BatchNorm, as one list - so
    /// `set_eval`, `set_update_running` and the freeze cannot disagree about
    /// what "the trunk" is.
    fn trunk_norm_targets(&self) -> [&dyn NormToggle; 16] {
        [
            &self.b_conv0,
            &self.b_conv1,
            &self.b_c2f0,
            &self.b_conv2,
            &self.b_c2f1,
            &self.b_conv3,
            &self.b_c2f2,
            &self.b_conv4,
            &self.b_c2f3,
            &self.b_sppf,
            &self.n_t4,
            &self.n_n3,
            &self.dn3,
            &self.n_n4,
            &self.dn4,
            &self.n_n5,
        ]
    }

    /// Flip the WHOLE network's BatchNorm between eval-mode (running stats, used
    /// for inference / [`Yolo::detect`]) and train-mode (batch stats). This is an
    /// inference-only toggle: it changes only which BN kernel each `Conv` forward
    /// dispatches — no buffers, no graph edges, no parameters change — so it is
    /// safe to flip back and forth around an inference call. Training paths
    /// (the loss gradchecks) leave this untouched and stay in train-mode BN.
    pub fn set_eval(&self, eval: bool) {
        for m in self.trunk_norm_targets() {
            m.set_eval(eval);
        }
        self.head.set_eval(eval);
        // Anything frozen stays pinned regardless of what was just broadcast.
        self.pin_frozen_norm();
    }

    /// Enable/disable the BN running-stat momentum EMA update across the WHOLE
    /// network (backbone + neck + head). Must be ON during real training so every
    /// `Conv`'s `bn.run_mean`/`bn.run_var` track the data — those running stats
    /// are what eval-mode BN (and hence [`Yolo::detect`]) reads. Left OFF for the
    /// gradchecks, whose finite-difference forward passes must stay deterministic.
    pub fn set_update_running(&self, on: bool) {
        for m in self.trunk_norm_targets() {
            m.set_update_running(on);
        }
        self.head.set_update_running(on);
        self.pin_frozen_norm();
    }

    /// Keep what `policy` names of the forward: every unit's normed intermediates ([`SavedPolicy::Keep`]), or only
    /// each unit's output, the post-conv and post-BN intermediates rebuilt from its input before its backward
    /// ([`SavedPolicy::Recompute`], `vision::blocks::Conv::set_recompute`). A detector has no layer-boundary residual
    /// stream to hold narrow, so a narrow saved format is refused by name, as is going back to keeping everything.
    pub fn set_saved_policy(&mut self, policy: SavedPolicy) -> Result<(), String> {
        if let SavedPolicy::Quantized(format) = policy {
            return Err(format!("yolov8 recomputes its units' intermediates from their f32 inputs; {format:?} saved boundaries do not apply"));
        }
        if !self.saved.narrows_to(policy) {
            return Err(format!("yolov8: a build keeping {:?} cannot go back to {policy:?}", self.saved));
        }
        if policy.recomputes() {
            for m in self.trunk_norm_targets() {
                m.set_recompute(true);
            }
            self.head.set_recompute(true);
        }
        self.saved = policy;
        Ok(())
    }

    /// Upload the image batch `[N*3*H*W]` (f32 CHW).
    pub fn set_image(&self, inputs: &[f32]) {
        let want = (self.b * 3 * self.cfg.input * self.cfg.input) as usize;
        assert_eq!(inputs.len(), want, "image size mismatch: {} != {}", inputs.len(), want);
        self.gpu.write(&self.img, bytemuck::cast_slice(inputs));
    }

    /// Letterbox the interleaved-RGB HWC image `src` (`w0 x h0`, `0..1`) on the device into slot `slot` of the
    /// input batch: one upload of the decoded image, then `imaging::Ctx::letterbox_hwc_into`, bitwise equal to
    /// `boxmath::letterbox_rgb` + [`Self::set_image`]. Returns the transform for un-letterboxing boxes.
    pub fn set_image_letterboxed(&self, slot: u32, src: &[f32], w0: u32, h0: u32) -> Letterbox {
        self.set_pixels_letterboxed(slot, imaging::device::Pixels::F32(src), w0, h0)
    }

    /// [`Self::set_image_letterboxed`] of either pixel form: a decoded photograph's 8-bit RGB is uploaded as its
    /// bytes and widened on the device, bitwise equal to its `byte / 255` floats.
    pub fn set_pixels_letterboxed(&self, slot: u32, src: imaging::device::Pixels<'_>, w0: u32, h0: u32) -> Letterbox {
        assert!(slot < self.b, "slot {slot} out of the model batch {}", self.b);
        let ctx = imaging::Ctx::new(&self.gpu);
        ctx.letterbox_pixels_reusing(&mut self.letterbox_scratch.borrow_mut(), src, w0, h0, self.cfg.input, LETTERBOX_FILL, &self.img, self.b, slot)
    }

    /// P4: set the ground-truth boxes for the detection loss. The assigner reads
    /// these to build the per-anchor target tensors. Changing targets clears any
    /// frozen assignment.
    pub fn set_targets(&self, gts: &[GtBox]) {
        *self.gts.borrow_mut() = gts.to_vec();
        *self.frozen.borrow_mut() = None;
        self.head_grads_seeded.set(false);
    }

    /// P4: compute the Task-Aligned assignment ONCE from the current logits and
    /// hold it, so subsequent `forward()`/`backward()` calls (e.g. the
    /// gradcheck's weight perturbations) reuse the same assignment instead of
    /// re-running the assigner. Without this the finite-difference perturbations
    /// would move the (piecewise-constant) assignment and the central difference
    /// would straddle a discontinuity. Requires `set_image`/`set_targets` first.
    pub fn freeze_assignment(&self) {
        self.forward_net();
        let cls = self.flatten_logits();
        let anchors = self.head.anchor_geometry();
        let dist = self.decode_dist();
        let inp = self.loss_input(&cls, &anchors, &dist);
        let asg = crate::loss::compute_assignment(&inp, &self.gts.borrow(), self.cfg.input as f32);
        *self.frozen.borrow_mut() = Some(asg);
        self.head_grads_seeded.set(false);
    }

    /// Drop a frozen assignment (return to per-forward recomputation).
    pub fn unfreeze_assignment(&self) {
        *self.frozen.borrow_mut() = None;
        self.head_grads_seeded.set(false);
    }

    /// Flatten the head's logits into the loss's anchor rows on the device
    /// (`cls_flat`, `box_flat`) and read back the class logits - the only ones
    /// the loss needs on the host.
    fn flatten_logits(&self) -> Vec<f32> {
        let ctx = self.ctx();
        self.gpu.submit(&[], &self.head.flatten_steps(&ctx, &self.cls_flat, &self.box_flat));
        self.gpu.read(&self.cls_flat, (self.b * self.head.num_anchors() * self.cfg.nc) as usize)
    }

    /// The DFL distances of the box logits [`Self::flatten_logits`] left on
    /// the device.
    fn decode_dist(&self) -> Vec<f32> {
        let na = (self.b * self.head.num_anchors()) as usize;
        crate::infer::dfl_decode_dist_on(&self.gpu, &self.box_flat, na, self.cfg.reg_max as usize)
    }

    /// Assemble the loss-module input view: the host class logits, and both
    /// flat logit tensors where [`Self::flatten_logits`] left them on the device.
    fn loss_input<'a>(&'a self, cls: &'a [f32], anchors: &'a [crate::assign::Anchor], dist: &'a [f32]) -> crate::loss::LossInput<'a> {
        crate::loss::LossInput {
            gpu: &self.gpu,
            n: self.b as usize,
            a: self.head.num_anchors() as usize,
            nc: self.cfg.nc as usize,
            reg_max: self.cfg.reg_max as usize,
            anchors,
            cls_logits: cls,
            device: crate::loss::DeviceLogits { cls: &self.cls_flat, boxes: &self.box_flat },
            dist,
            gains: crate::loss::Gains::default(),
        }
    }

    /// Run the full detection loss (forward + backward grads) against the current
    /// logits, using a frozen assignment if present else recomputing it.
    /// Caches the scalar loss and scatters the flat cls/box logit grads into the
    /// per-branch NCHW head grad buffers. Returns the scalar loss.
    fn detection_eval(&self) -> f32 {
        let t = std::time::Instant::now();
        let cls = self.flatten_logits();
        gpu_core::profile::stage_time("yolov8 loss.flatten+cls readback", t);
        let anchors = self.head.anchor_geometry();
        let t = std::time::Instant::now();
        let dist = self.decode_dist();
        gpu_core::profile::stage_time("yolov8 loss.decode", t);
        let inp = self.loss_input(&cls, &anchors, &dist);

        // The frozen assignment (or a fresh one) — clone out to drop the borrow.
        let t = std::time::Instant::now();
        let asg = match self.frozen.borrow().as_ref() {
            Some(a) => a.clone(),
            None => crate::loss::compute_assignment(&inp, &self.gts.borrow(), self.cfg.input as f32),
        };
        gpu_core::profile::stage_time("yolov8 loss.assign", t);
        let t = std::time::Instant::now();
        let out = crate::loss::eval(&inp, &asg);
        gpu_core::profile::stage_time("yolov8 loss.eval", t);
        self.det_loss.set(out.loss);
        let t = std::time::Instant::now();
        self.scatter_head_grads(&out.d_cls, &out.fg_rows, &out.d_box_rows);
        gpu_core::profile::stage_time("yolov8 loss.scatter+upload", t);
        out.loss
    }

    /// Scatter flat cls grads `[N,A,nc]` and the box grads of the fg rows
    /// `fg_rows` (`d_box_rows`, `[fg, 4*reg_max]`; every other row is zero) into
    /// the per-branch NCHW head grad buffers `self.d_logit` (head order:
    /// s0.cls,s0.reg,s1.cls,s1.reg,s2.cls,s2.reg). On the device: the class
    /// gradient is uploaded whole, the box rows are scattered into a cleared
    /// flat tensor, and each scale's window is permuted into its branch's buffer
    /// ([`Head::unflatten_steps`], the inverse of the forward's flatten).
    fn scatter_head_grads(&self, d_cls: &[f32], fg_rows: &[u32], d_box_rows: &[f32]) {
        // Per-class gradient gate (see `train_only_classes`). Applied HERE, the
        // one point every class gradient passes through on its way from the loss
        // into the network; a gate of exactly 0 writes 0 whatever the gradient.
        let mask = self.cls_grad_mask.borrow();
        let gated: Option<Vec<f32>> = mask.as_ref().map(|m| {
            let nc = m.len();
            d_cls.iter().enumerate().map(|(i, &v)| if m[i % nc] == 0.0 { 0.0 } else { v * m[i % nc] }).collect()
        });
        self.gpu.write(&self.d_cls_flat, bytemuck::cast_slice(gated.as_deref().unwrap_or(d_cls)));
        let ctx = self.ctx();
        let mut steps = Vec::new();
        // Kept alive until the submission below has recorded them.
        let fg = (!fg_rows.is_empty()).then(|| {
            let rows = self.gpu.storage(fg_rows.len() as u64);
            self.gpu.write(&rows, fg_rows);
            (rows, self.gpu.storage_init("d_box_rows", d_box_rows))
        });
        if let Some((rows, grads)) = &fg {
            let row = 4 * self.cfg.reg_max;
            let n_rows = self.b * self.head.num_anchors();
            let n_fg = fg_rows.len() as u32;
            steps.push(ctx.step(net::ROW_SCATTER, &[rows, grads, &self.d_box_flat], &[n_fg, row, n_rows], n_fg * row));
        }
        steps.extend(self.head.unflatten_steps(&ctx, &self.d_cls_flat, &self.d_box_flat, &self.d_logit));
        // The box gradient is zero outside the fg rows: clear it first.
        self.gpu.submit(&[&self.d_box_flat], &steps);
    }

    fn ctx(&self) -> Ctx<'_> {
        Ctx::new(&self.gpu, net::ids())
    }

    /// Run the whole backbone+neck+head forward. Returns nothing; outputs live
    /// in the head branch buffers (read by [`Self::loss`] / `raw_logits`).
    fn forward_net(&self) {
        let int8 = self.int8.borrow();
        match int8.as_ref() {
            Some(quant) => self.forward_net_with(&Ctx::with_int8(&self.gpu, net::ids(), quant)),
            None => self.forward_net_with(&self.ctx()),
        }
    }

    /// Run the eval forward's conv units on int8 operands: every unit whose calibrated activation scale `quant` holds
    /// and whose shape the device serves (Cin a multiple of 16) quantises its input, convolves with dp4a over
    /// per-channel int8 weights folded with the BatchNorm and dequantises through the fused activation epilogue; the
    /// stem and the head's final projections, and any unit `quant` does not name, stay fp32. The scales come from
    /// [`crate::calib::calibrate`] over representative images (never the images the accuracy is judged on). Training
    /// forwards ignore it. Each unit's int8 weights are taken from the weights it holds at its first eval forward, so
    /// weights written afterwards need a train-mode forward (which drops them) or a fresh model. Errors where the device has no int8 forward (a CUDA card with `dp4a` is required), so the
    /// opt-in is never silently the fp32 path.
    pub fn enable_int8(&self, quant: vision::Quant) -> Result<(), String> {
        if !self.gpu.has_conv2d_i8() {
            return Err(format!("the int8 forward needs a CUDA device with dp4a (this one is '{}')", self.gpu.kind()));
        }
        if quant.is_empty() {
            return Err("the int8 forward needs calibrated activation scales (an empty set was given)".into());
        }
        *self.int8.borrow_mut() = Some(quant);
        Ok(())
    }

    /// Back to the fp32 forward ([`Yolo::enable_int8`]).
    pub fn disable_int8(&self) {
        *self.int8.borrow_mut() = None;
    }

    /// Whether the eval forward runs on the int8 path ([`Yolo::enable_int8`]).
    pub fn is_int8(&self) -> bool {
        self.int8.borrow().is_some()
    }

    /// Run the full forward under an installed [`crate::net::ActTap`] — the NPU
    /// INT8 calibrator / fake-quant simulator path. Every `Conv` routes its input
    /// activation through the tap (range collection or in-place quant→dequant).
    /// Must be in eval-mode BN ([`Yolo::set_eval(true)`]) like normal inference.
    pub fn forward_net_tapped(&self, tap: &dyn crate::net::ActTap) {
        let ctx = Ctx::with_tap(&self.gpu, net::ids(), tap);
        self.forward_net_with(&ctx);
    }

    /// Shared forward body, parameterized by the [`Ctx`] (so the tapped and
    /// untapped paths share one definition).
    fn forward_net_with(&self, ctx: &Ctx) {
        let ps = &self.ps;
        // New logits: whatever gradient the head buffers hold is for the old ones.
        self.head_grads_seeded.set(false);
        // The whole network forward repeats submission for submission from one
        // step to the next (no host read inside it), so it is one pass: a
        // backend that records passes issues it as one and replays it.
        let _pass = self.gpu.pass_scope();

        // ---- backbone ----
        self.b_conv0.forward(ctx, ps, &self.img);
        self.b_conv1.forward(ctx, ps, self.b_conv0.out());
        self.b_c2f0.forward(ctx, ps, self.b_conv1.out());
        self.b_conv2.forward(ctx, ps, self.b_c2f0.out());
        self.b_c2f1.forward(ctx, ps, self.b_conv2.out()); // P3
        self.b_conv3.forward(ctx, ps, self.b_c2f1.out());
        self.b_c2f2.forward(ctx, ps, self.b_conv3.out()); // P4
        self.b_conv4.forward(ctx, ps, self.b_c2f2.out());
        self.b_c2f3.forward(ctx, ps, self.b_conv4.out());
        self.b_sppf.forward(ctx, ps, self.b_c2f3.out()); // P5

        let p3 = self.b_c2f1.out();
        let p4 = self.b_c2f2.out();
        let p5 = self.b_sppf.out();

        // ---- neck top-down ----
        self.up5.forward(ctx, p5);
        self.cat_p5p4.forward(ctx, &self.up5.out, p4);
        self.n_t4.forward(ctx, ps, &self.cat_p5p4.out);
        let t4 = self.n_t4.out();
        self.up4.forward(ctx, t4);
        self.cat_t4p3.forward(ctx, &self.up4.out, p3);
        self.n_n3.forward(ctx, ps, &self.cat_t4p3.out);
        let n3 = self.n_n3.out();

        // ---- neck bottom-up ----
        self.dn3.forward(ctx, ps, n3);
        self.cat_n3t4.forward(ctx, self.dn3.out(), t4);
        self.n_n4.forward(ctx, ps, &self.cat_n3t4.out);
        let n4 = self.n_n4.out();
        self.dn4.forward(ctx, ps, n4);
        self.cat_n4p5.forward(ctx, self.dn4.out(), p5);
        self.n_n5.forward(ctx, ps, &self.cat_n4p5.out);
        let n5 = self.n_n5.out();

        // ---- head ----
        self.head.forward(ctx, ps, &[n3, n4, n5]);
    }

    /// Proxy loss `L = Σ_branch <r_branch, branch_out>`.
    fn proxy_loss(&self) -> f32 {
        let mut acc = 0.0f32;
        let mut idx = 0;
        for sc in &self.head.scales {
            for branch in [&sc.cls, &sc.reg] {
                let n = self.r[idx].len();
                let out = self.gpu.read(branch.out(), n);
                acc += out.iter().zip(&self.r[idx]).map(|(o, rr)| o * rr).sum::<f32>();
                idx += 1;
            }
        }
        acc
    }

    pub fn forward(&self) -> f32 {
        let t = std::time::Instant::now();
        self.forward_net();
        self.gpu.poll_wait();
        gpu_core::profile::stage_time("yolov8 forward_net", t);
        match self.mode.get() {
            LossMode::Proxy => self.proxy_loss(),
            LossMode::Detection => {
                let loss = self.detection_eval();
                self.head_grads_seeded.set(true);
                loss
            }
        }
    }

    /// Seed every head branch's raw-logit grad buffer (Detection: from the P4
    /// loss kernels; Proxy: with the fixed `r`). Returns the per-branch device
    /// grad buffers in head order so [`Self::backward_net`] can consume them.
    fn seed_head_grads(&self) {
        match self.mode.get() {
            LossMode::Proxy => {
                for (i, rv) in self.r.iter().enumerate() {
                    self.gpu.write(&self.d_logit[i], bytemuck::cast_slice(rv));
                }
            }
            LossMode::Detection => {
                // The detection loss writes dL/draw into self.d_logit[i] (cls
                // then reg per scale). A Detection forward has just done exactly
                // that for the cached logits, and nothing since has changed them
                // (see `head_grads_seeded`), so only a backward without its
                // forward runs the loss again - over the same cached logits,
                // reusing the frozen assignment when present.
                if !self.head_grads_seeded.get() {
                    self.detection_eval();
                    self.head_grads_seeded.set(true);
                }
            }
        }
    }

    pub fn backward(&self) {
        self.seed_head_grads();
        self.backward_net();
    }

    /// Reverse Step chain: head -> neck -> backbone, accumulating multi-consumer
    /// grads (P3/P4/P5/T4) out-of-place via `add2`.
    fn backward_net(&self) {
        let ctx = self.ctx();
        let ps = &self.ps;
        // One pass, like the forward (see `forward_net_with`).
        let _pass = self.gpu.pass_scope();
        let n3 = self.n_n3.out();
        let n4 = self.n_n4.out();

        // ---- head backward (per scale): seeds d_n3/d_n4/d_n5 ----
        // d_logit order: [s0.cls, s0.reg, s1.cls, s1.reg, s2.cls, s2.reg].
        self.head.scales[0].backward(&ctx, ps, n3, &self.d_logit[0], &self.d_logit[1], &self.d_n3);
        self.head.scales[1].backward(&ctx, ps, n4, &self.d_logit[2], &self.d_logit[3], &self.d_n4);
        self.head.scales[2].backward(&ctx, ps, self.n_n5.out(), &self.d_logit[4], &self.d_logit[5], &self.d_n5);

        // ---- neck bottom-up backward ----
        // n_n5 = C2f(cat_n4p5);  d(cat_n4p5) -> split into d(dn4_out) and d(p5_via_cat)
        self.n_n5.backward(&ctx, ps, &self.cat_n4p5.out, &self.d_n5, &self.d_catn4p5);
        self.cat_n4p5.backward(&ctx, &self.d_catn4p5); // -> d_a=dn4_out grad, d_b=p5-path grad
        // dn4: Conv(n4) -> grad wrt n4 input
        self.dn4.backward(&ctx, ps, n4, &self.cat_n4p5.d_a, &self.d_dn4_in);
        // p5 path via cat_n4p5.d_b accumulated later.

        // n_n4 = C2f(cat_n3t4); grad wrt n4 output = d_dn4_in (from dn4) + d_n4 (head)
        self.d_n4_in_acc(&ctx);
        self.n_n4.backward(&ctx, ps, &self.cat_n3t4.out, &self.d_n4_in, &self.d_catn3t4);
        self.cat_n3t4.backward(&ctx, &self.d_catn3t4); // d_a=dn3_out grad, d_b=t4-path grad
        // dn3: Conv(n3) -> grad wrt n3 input
        self.dn3.backward(&ctx, ps, n3, &self.cat_n3t4.d_a, &self.d_dn3_in);

        // ---- neck top-down backward ----
        // n_n3 = C2f(cat_t4p3); grad wrt n3 output = d_dn3_in (from dn3) + d_n3 (head)
        self.d_n3_in_acc(&ctx);
        self.n_n3.backward(&ctx, ps, &self.cat_t4p3.out, &self.d_n3_in, &self.d_catt4p3);
        self.cat_t4p3.backward(&ctx, &self.d_catt4p3); // d_a=up4_out grad, d_b=p3-via-concat grad
        // up4 backward -> grad wrt T4 (via up4 path)
        self.up4.backward(&ctx, &self.cat_t4p3.d_a);
        // copy up4.d_in into d_t4_from_up4 (own it before T4 grad is combined).
        self.copy(&self.up4.d_in, &self.d_t4_from_up4, self.n_t4.out_shape.numel());

        // T4 grad = up4-path (d_t4_from_up4) + concat-path (cat_n3t4.d_b).
        self.d_t4_total.add(&ctx, &self.d_t4_from_up4, &self.cat_n3t4.d_b);
        // n_t4 = C2f(cat_p5p4); grad wrt T4 output = d_t4_total
        self.n_t4.backward(&ctx, ps, &self.cat_p5p4.out, &self.d_t4_total.out, &self.d_catp5p4);
        self.cat_p5p4.backward(&ctx, &self.d_catp5p4); // d_a=up5_out grad, d_b=p4-via-concat grad
        // up5 backward -> grad wrt P5 (via up5 path)
        self.up5.backward(&ctx, &self.cat_p5p4.d_a);
        self.copy(&self.up5.d_in, &self.d_p5_from_up5, self.b_sppf.out_shape.numel());

        // ---- accumulate backbone feature grads (multi-consumer) ----
        // P5 grad = sppf-out path (cat_n4p5.d_b) + up5 path (d_p5_from_up5).
        self.d_p5_total.add(&ctx, &self.cat_n4p5.d_b, &self.d_p5_from_up5);
        // P4 grad = backbone-conv path (b_conv4) + neck-concat path (cat_p5p4.d_b).
        self.copy(&self.cat_p5p4.d_b, &self.d_p4_from_t4, self.b_c2f2.out_shape.numel());
        // P3 grad = backbone-conv path (b_conv3) + neck-concat path (cat_t4p3.d_b).
        self.copy(&self.cat_t4p3.d_b, &self.d_p3_from_n3, self.b_c2f1.out_shape.numel());

        // ---- backbone backward (reverse), routing the P3/P4/P5 grads in ----
        // d[k] = grad wrt the output of backbone stage k.
        let d = self.d_back.borrow_mut();
        // sppf: input grad -> d[8] (= grad wrt b_c2f3 output)
        self.b_sppf.backward(&ctx, ps, self.b_c2f3.out(), &self.d_p5_total.out, &d[8]);
        self.b_c2f3.backward(&ctx, ps, self.b_conv4.out(), &d[8], &d[7]);
        // d[6] receives grad wrt P4 from the backbone-conv4 path.
        self.b_conv4.backward(&ctx, ps, self.b_c2f2.out(), &d[7], &d[6]);
        // add the neck path (cat_p5p4 -> d_p4_from_t4) to get the total P4 grad.
        self.d_p4_total.add(&ctx, &d[6], &self.d_p4_from_t4);
        self.b_c2f2.backward(&ctx, ps, self.b_conv3.out(), &self.d_p4_total.out, &d[5]);
        self.b_conv3.backward(&ctx, ps, self.b_c2f1.out(), &d[5], &d[4]);
        // d[4] holds grad wrt P3 from backbone-conv3 path; add the neck path.
        self.d_p3_total.add(&ctx, &d[4], &self.d_p3_from_n3);
        self.b_c2f1.backward(&ctx, ps, self.b_conv2.out(), &self.d_p3_total.out, &d[3]);
        self.b_conv2.backward(&ctx, ps, self.b_c2f0.out(), &d[3], &d[2]);
        self.b_c2f0.backward(&ctx, ps, self.b_conv1.out(), &d[2], &d[1]);
        self.b_conv1.backward(&ctx, ps, self.b_conv0.out(), &d[1], &d[0]);
        // The stem's input is the image: parameter gradients only.
        self.b_conv0.backward_params(&ctx, ps, &self.img, &d[0]);
    }

    /// d_n4_in = d_dn4_in (from dn4 backward) + d_n4 (from head).
    fn d_n4_in_acc(&self, ctx: &Ctx) {
        let n = self.n_n4.out_shape.numel();
        let s = ctx.step(ADD2, &[&self.d_dn4_in, &self.d_n4, &self.d_n4_in], &[n], n);
        ctx.gpu.submit(&[], &[s]);
    }
    /// d_n3_in = d_dn3_in (from dn3 backward) + d_n3 (from head).
    fn d_n3_in_acc(&self, ctx: &Ctx) {
        let n = self.n_n3.out_shape.numel();
        let s = ctx.step(ADD2, &[&self.d_dn3_in, &self.d_n3, &self.d_n3_in], &[n], n);
        ctx.gpu.submit(&[], &[s]);
    }

    /// Snapshot a transient grad buffer (`src`) into an owned buffer (`dst`)
    /// before its producer is reused later in the backward chain: a device-side
    /// copy (`region_copy` over one row of the whole width), ordered after the
    /// steps that wrote `src` like any other dispatch - no host round trip.
    fn copy(&self, src: &DeviceBuffer, dst: &DeviceBuffer, numel: u32) {
        let s = self.gpu.step(net::REGION_COPY, &[src, dst], &[1, numel, numel, 0], numel);
        self.gpu.submit(&[], &[s]);
    }

    pub fn zero_grads(&self) {
        self.ps.zero_grads(&self.gpu);
    }
    pub fn poll_wait(&self) {
        self.gpu.poll_wait();
    }
    pub fn adamw_step(&self, t: u32, lr: f32, wd: f32, adam: model::Adam, clip: Option<f32>, extra_scale: f32) {
        self.opt.step(&self.gpu, &self.ps, t, lr, wd, adam, clip, extra_scale);
    }
    pub fn read_grad(&self, name: &str) -> Vec<f32> {
        self.ps.read_grad(&self.gpu, name)
    }
    pub fn read_weight(&self, name: &str) -> Vec<f32> {
        self.ps.read_weight(&self.gpu, name)
    }
    pub fn write_weight(&self, name: &str, data: &[f32]) {
        self.gpu.write(self.ps.w(name), bytemuck::cast_slice(data));
    }

    /// P6 inference accessors. The configured batch size.
    pub fn batch(&self) -> u32 {
        self.b
    }
    /// Total anchor count across the 3 scales.
    pub fn num_anchors(&self) -> u32 {
        self.head.num_anchors()
    }
    /// Per-anchor geometry (pixel center, feature anchor point, stride),
    /// scale-major — the DFL decode needs the anchor point + stride.
    pub fn anchor_geometry(&self) -> Vec<crate::assign::Anchor> {
        self.head.anchor_geometry()
    }
    /// Run the backbone+neck+head forward only (no loss). P6 inference path.
    pub fn forward_net_pub(&self) {
        self.forward_net();
    }
    /// Whether the network is currently in eval-mode BN (running stats). All
    /// Convs share the same mode after `set_eval`, so we read the stem's.
    pub fn is_eval(&self) -> bool {
        self.b_conv0.is_eval()
    }

    /// The forward's detection outputs as the host decode consumes them: the class logits `[N,A,nc]` and, per
    /// anchor, the four DFL-decoded side distances `[N*A,4]` (feature units). The box logits are decoded on the device
    /// they were computed on, so the `4*reg_max` logits per anchor are never read back.
    pub fn class_logits_and_distances(&self) -> (Vec<f32>, Vec<f32>) {
        (self.flatten_logits(), self.decode_dist())
    }

    /// P4 SEAM: read the concatenated raw cls/box logits `[N,A,nc]` /
    /// `[N,A,4*reg_max]` (the loss module's input).
    pub fn raw_logits(&self) -> (Vec<f32>, Vec<f32>) {
        let ctx = self.ctx();
        self.gpu.submit(&[], &self.head.flatten_steps(&ctx, &self.cls_flat, &self.box_flat));
        let na = (self.b * self.head.num_anchors()) as usize;
        (self.gpu.read(&self.cls_flat, na * self.cfg.nc as usize), self.gpu.read(&self.box_flat, na * 4 * self.cfg.reg_max as usize))
    }

    pub fn save(&self, path: &str) {
        self.try_save(path).unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`Yolo::save`] reporting a write failure as an error.
    pub fn try_save(&self, path: &str) -> Result<(), String> {
        let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = self
            .ps
            .params
            .iter()
            .map(|(name, _)| (name.clone(), vec![self.ps.numel(name) as u64], self.read_weight(name)))
            .collect();
        // "brain/yolov8" is the id the model store files a YOLOv8 checkpoint
        // under (`YoloSpec`, `YoloResident::from_store`), so a checkpoint saved here
        // is found like a pulled one.
        let card = checkpoint::st::ModelCard::new(crate::caps::MODEL, "yolo");
        checkpoint::st::save_safetensors(path, &tensors, &self.cfg.to_json(), Some(&card)).map_err(|e| format!("writing {path}: {e}"))
    }
}

/// A checkpoint's own config and every tensor by name: a brain `.safetensors`,
/// or an Ultralytics YOLOv8n `.pt` read in place.
pub fn read_checkpoint(path: &str) -> Result<(YoloConfig, HashMap<String, Vec<f32>>), String> {
    let c = crate::import::open(path).and_then(|r| checkpoint::load_reader(&r))?;
    let cfg = YoloConfig::from_json(&c.header["config"]);
    Ok((cfg, c.into_by_role("")))
}

/// The two BatchNorm mode toggles every backbone/neck block shares, so [`Yolo`]
/// can address its trunk as ONE list instead of repeating the 16-module spelling
/// per operation (where `set_eval` and `set_update_running` could drift apart,
/// and a freeze could disagree with both about what "the trunk" is).
trait NormToggle {
    fn set_eval(&self, eval: bool);
    fn set_update_running(&self, on: bool);
    fn set_recompute(&self, on: bool);
}

macro_rules! impl_norm_toggle {
    ($($t:ty),* $(,)?) => {$(
        impl NormToggle for $t {
            fn set_eval(&self, eval: bool) {
                <$t>::set_eval(self, eval)
            }
            fn set_update_running(&self, on: bool) {
                <$t>::set_update_running(self, on)
            }
            fn set_recompute(&self, on: bool) {
                <$t>::set_recompute(self, on)
            }
        }
    )*};
}
impl_norm_toggle!(Conv, C2f, SPPF);

/// A reproducible pseudo-random vector in (-1, 1) for the proxy loss.
fn proxy_vec(seed: &mut u64, n: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity(n as usize);
    for _ in 0..n {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (*seed >> 32) as u32;
        // Small amplitude keeps the proxy loss + its gradients numerically
        // modest, so the directional-derivative dot product (a sum over
        // hundreds of thousands of weight terms) and the central-difference
        // forward passes stay well-conditioned in fp32 on the CPU JIT.
        out.push(((u as f32 / u32::MAX as f32) * 2.0 - 1.0) * 0.1);
    }
    out
}

// Helper trait to call YoloConfig::param_list without ambiguity vs ModelConfig.
trait ModelConfigParamList {
    fn param_list(&self) -> Vec<(String, usize)>;
}
impl ModelConfigParamList for YoloConfig {
    fn param_list(&self) -> Vec<(String, usize)> {
        <YoloConfig as model::ModelConfig>::param_list(self)
    }
}

// ---- model::Model seam ----

impl model::Model for Yolo {
    fn set_saved_policy(&mut self, policy: SavedPolicy) -> Result<(), String> {
        Yolo::set_saved_policy(self, policy)
    }
    fn optimizer_state(&mut self) -> Option<model::OptimizerState<'_>> {
        Some(model::OptimizerState { gpu: &self.gpu, store: &mut self.ps, optim: &self.opt })
    }

    fn optimizer_parts(&self) -> Option<model::OptimizerParts<'_>> {
        Some(model::OptimizerParts { gpu: &self.gpu, store: &self.ps, optim: &self.opt })
    }

    type Config = YoloConfig;

    fn new(cfg: YoloConfig, b: u32, t: u32, init: &HashMap<String, Vec<f32>>) -> Self {
        Yolo::new(cfg, b, t, init)
    }

    fn init_weights(cfg: &YoloConfig, seed: u64) -> HashMap<String, Vec<f32>> {
        crate::init::init_model(cfg, seed)
    }

    fn config(&self) -> &YoloConfig {
        &self.cfg
    }

    fn set_batch(&self, batch: model::Batch) {
        match batch {
            // Detection targets arrive via `set_targets`, NOT the `targets`
            // slice (which the detection loss ignores). We upload only the image.
            model::Batch::Tensor { inputs, .. } => Yolo::set_image(self, inputs),
            _ => panic!("yolov8::Yolo only supports Batch::Tensor"),
        }
    }

    fn forward(&self) -> f32 {
        Yolo::forward(self)
    }
    fn backward(&self) {
        Yolo::backward(self)
    }
    fn zero_grads(&self) {
        Yolo::zero_grads(self)
    }
    fn adamw_step(&self, t: u32, lr: f32, wd: f32, adam: model::Adam, clip: Option<f32>, extra_scale: f32) {
        Yolo::adamw_step(self, t, lr, wd, adam, clip, extra_scale)
    }
    fn poll_wait(&self) {
        Yolo::poll_wait(self)
    }
    fn param_names(&self) -> Vec<String> {
        self.ps.params.iter().map(|(n, _)| n.clone()).collect()
    }
    fn read_weight(&self, name: &str) -> Vec<f32> {
        Yolo::read_weight(self, name)
    }
    fn write_weight(&self, name: &str, data: &[f32]) {
        Yolo::write_weight(self, name, data)
    }
    fn read_grad(&self, name: &str) -> Vec<f32> {
        Yolo::read_grad(self, name)
    }
    fn logits_all(&self, _tokens: &[u32]) -> Option<Vec<f32>> {
        None
    }
    fn save(&self, path: &str) {
        Yolo::save(self, path)
    }
    fn config_json(&self) -> Value {
        self.cfg.to_json()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The logits the loss reads - flattened across scales ON THE DEVICE by
    /// `raw_logits` - are exactly the host repack (`repack_heads_to_flat`, the
    /// NPU path's layout) of the per-scale maps, bit for bit: one anchor
    /// ordering, whichever side assembles it.
    #[test]
    fn the_device_flatten_is_the_host_repack() {
        let cfg = YoloConfig::tiny(3);
        let b = 2u32;
        let init = crate::init_weights(&cfg, 0xF1A7);
        let model = Yolo::new_on(Gpu::new_cpu(PIPELINES), cfg.clone(), b, 0, &init);
        let side = cfg.input as usize;
        let img: Vec<f32> = data::rng::Lcg::new(data::rng::random_seed()).vec(b as usize * 3 * side * side);
        model.set_image(&img);
        model.forward_net();
        let (cls, boxl) = model.raw_logits();

        let a = model.head.num_anchors() as usize;
        let read = |br: &crate::head::Branch| (model.gpu.read(br.out(), br.out_shape.numel() as usize), br.out_shape.h, br.out_shape.w);
        let cls_maps: Vec<_> = model.head.scales.iter().map(|s| read(&s.cls)).collect();
        let box_maps: Vec<_> = model.head.scales.iter().map(|s| read(&s.reg)).collect();
        fn refs(m: &[(Vec<f32>, u32, u32)]) -> Vec<(&[f32], u32, u32)> {
            m.iter().map(|(d, h, w)| (d.as_slice(), *h, *w)).collect()
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let host_cls = crate::head::repack_heads_to_flat(&refs(&cls_maps), b as usize, cfg.nc as usize, a);
        let host_box = crate::head::repack_heads_to_flat(&refs(&box_maps), b as usize, 4 * cfg.reg_max as usize, a);
        assert_eq!(bits(&cls), bits(&host_cls), "class logits");
        assert_eq!(bits(&boxl), bits(&host_box), "box logits");
    }
}
