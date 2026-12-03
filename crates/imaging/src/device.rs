// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The device path: every per-pixel operation, as a dispatch of an existing
//! kernel.
//!
//! ## The rule this module implements
//!
//! `AGENTS.md`: *host math does not run on the accelerator* — a host loop is
//! invisible to `--device` and a benchmark of it reports host numbers under a
//! device label. Resizing a 4K frame is 8 M elements; that is a kernel's job.
//! The kernels already exist, and this module dispatches them. It re-implements
//! none of them.
//!
//! ## Kernel indices are resolved BY NAME
//!
//! `Gpu::step(kind, ..)` takes a position into whatever `PIPELINES` array the
//! *owning model* handed to `Gpu::new`, so a bare index means nothing outside
//! that model. [`ImagingKernelIds`] resolves each kernel by name against the
//! live handle, exactly as `vision::ConvKernelIds` does for the conv blocks —
//! two families, two seams, one mechanism. A caller that never registered
//! `pad2d` gets a panic naming `pad2d` at the dispatch, not a silently wrong
//! kernel producing plausible pixels.
//!
//! Use [`PIPELINES`] to register the whole set (`Gpu::new(imaging::PIPELINES)`),
//! or append the names you need to a model's own list — order is irrelevant.
//!
//! ## Params were read before dispatching, and are written out here
//!
//! A mismatched param list is silently wrong,
//! not a crash (`silu_mul` cost a forward cosine of 0.504). Every dispatch
//! below states its kernel's `Params` field order in a comment immediately
//! above it. Keep those comments truthful; they are the contract.
//!
//! ## Eager, not recorded
//!
//! Each operation records one or a few `Step`s and submits them. This is a
//! preprocessing/postprocessing façade, not a training graph: it allocates its
//! own output and returns it. Models that need the ops fused into a recorded
//! graph should dispatch the kernels directly with the `Params` documented here
//! rather than have this module grow a second, recording API.

use gpu_core::{DeviceBuffer, Gpu};
use vision::Shape;

use crate::color::Normalization;
use crate::letterbox::Letterbox;
use crate::pixels::Rect;

/// A kernel this handle did not register. Re-exported from `vision` — one
/// sentinel, not two.
pub use vision::ids::NONE;

/// Every kernel `imaging` dispatches, ready for `Gpu::new(imaging::PIPELINES)`.
///
/// A model with its own pipeline list does not need this: it can append the
/// names it wants and [`ImagingKernelIds::resolve_on`] will find them wherever
/// they sit.
///
/// `region_copy` is deliberately absent. It copies `dst[i] = src[i]` at
/// *identical* indices in both buffers, so it can neither compact a tile out of
/// an image nor place one back — `crop2d` and `pad2d` are the pair that can.
pub const PIPELINES: &[(&str, &str)] = &[
    // ---- resampling. Same Params, same bindings, different tap stencil.
    ("resize_nearest", kernels::RESIZE_NEAREST),
    ("resize_bilinear", kernels::RESIZE_BILINEAR),
    ("resize_bicubic", kernels::RESIZE_BICUBIC),
    // ---- geometry. crop2d is pad2d's exact adjoint with the same Params.
    ("pad2d", kernels::PAD2D),
    ("crop2d", kernels::CROP2D),
    // ---- layout. NCHW <-> NLC, where L = H*W and C is trailing: NLC *is* the
    // interleaved HWC layout, so these are the device twins of
    // `pixels::{chw_to_hwc, hwc_to_chw}`.
    ("nchw_nlc", kernels::NCHW_NLC),
    ("nlc_nchw", kernels::NLC_NCHW),
    // An 8-bit photograph's bytes (packed four to a word) into NCHW f32 in [0, 1].
    ("u8_nlc_nchw", kernels::U8_NLC_NCHW),
    // ---- per-channel affine `y = x*(1+s) + b`. brain's one affine kernel:
    // normalise, denormalise, negate, invert a mask, remap a value range.
    ("film_chan", kernels::FILM_CHAN),
    // ---- mask algebra (see `crate::mask`).
    ("mul", kernels::MUL),
    ("add2", kernels::ADD2),
    ("add_inplace", kernels::ADD_INPLACE),
    ("axpy", kernels::AXPY),
    ("maxpool2d", kernels::MAXPOOL2D),
    ("avgpool2d", kernels::AVGPOOL2D),
    ("conv2d_gd", kernels::CONV2D_GD),
    // brain's only `sign()`. The name is Kronos-historical (Binary Spherical
    // Quantization); with `inv_sqrt_k = 1` it is exactly
    // `torch.where(x > 0, +1, -1)`, which is what a hard threshold needs.
    ("bsq_quantize", kernels::BSQ_QUANTIZE),
    // `crate::tiling::BlendPlan`'s compositor: per-pixel weighted accumulate,
    // one value broadcast across every channel.
    ("blend_accumulate", kernels::BLEND_ACCUMULATE),
    // `Ctx::letterbox_hwc_into`: one image written into its slot of a batch buffer.
    ("chan_place", kernels::CHAN_PLACE),
];

/// Pipeline indices for the kernels this crate dispatches, resolved by name.
#[derive(Clone, Copy, Debug)]
pub struct ImagingKernelIds {
    pub resize_nearest: usize,
    pub resize_bilinear: usize,
    pub resize_bicubic: usize,
    pub pad2d: usize,
    pub crop2d: usize,
    pub nchw_nlc: usize,
    pub nlc_nchw: usize,
    pub u8_nlc_nchw: usize,
    pub film_chan: usize,
    pub mul: usize,
    pub add2: usize,
    pub add_inplace: usize,
    pub axpy: usize,
    pub maxpool2d: usize,
    pub avgpool2d: usize,
    pub conv2d_gd: usize,
    pub bsq_quantize: usize,
    pub blend_accumulate: usize,
    pub chan_place: usize,
}

impl ImagingKernelIds {
    /// Resolve against a pipeline list. Absent kernels become [`NONE`].
    pub fn resolve(pipelines: &[(&str, &str)]) -> ImagingKernelIds {
        let k = |name: &str| pipelines.iter().position(|(n, _)| *n == name).unwrap_or(NONE);
        ImagingKernelIds::build(k)
    }

    /// Resolve against a live handle's registered pipelines — the usual entry,
    /// because it works for a model that mixed these kernels into its own list.
    pub fn resolve_on(gpu: &Gpu) -> ImagingKernelIds {
        ImagingKernelIds::build(|name| gpu.kernel_index(name).unwrap_or(NONE))
    }

    fn build(k: impl Fn(&str) -> usize) -> ImagingKernelIds {
        ImagingKernelIds {
            resize_nearest: k("resize_nearest"),
            resize_bilinear: k("resize_bilinear"),
            resize_bicubic: k("resize_bicubic"),
            pad2d: k("pad2d"),
            crop2d: k("crop2d"),
            nchw_nlc: k("nchw_nlc"),
            nlc_nchw: k("nlc_nchw"),
            u8_nlc_nchw: k("u8_nlc_nchw"),
            film_chan: k("film_chan"),
            mul: k("mul"),
            add2: k("add2"),
            add_inplace: k("add_inplace"),
            axpy: k("axpy"),
            maxpool2d: k("maxpool2d"),
            avgpool2d: k("avgpool2d"),
            conv2d_gd: k("conv2d_gd"),
            bsq_quantize: k("bsq_quantize"),
            blend_accumulate: k("blend_accumulate"),
            chan_place: k("chan_place"),
        }
    }

    /// Assert a kernel was registered, panicking with its NAME if not.
    #[inline]
    pub fn need(&self, id: usize, what: &str) -> usize {
        assert_ne!(id, NONE, "kernel `{what}` is not registered — add it to this handle's PIPELINES");
        id
    }
}

/// Which resampling function a resize uses.
///
/// Each variant names the exact reference function it reproduces. They are not
/// quality tiers to be swapped freely: a model imported against one of them
/// produces different numbers under another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Filter {
    /// `resize_nearest.wgsl` mode 0, torch `nearest`, i.e. ONNX `asymmetric` +
    /// `nearest_mode = floor`, `src = floor(dst*in/out)`. Integer arithmetic;
    /// [`AlignCorners`] does not apply and is ignored.
    ///
    /// This is **not** the rule the letterbox uses: that is
    /// [`Filter::NearestHalfPixel`].
    Nearest,
    /// `resize_nearest.wgsl` mode 1, half-pixel nearest, the tap whose centre
    /// is nearest the output pixel's centre,
    /// `src = floor((2*dst + 1) * in / (2*out))` clamped to the source
    /// ([`crate::letterbox::nearest_tap`], the same rule on the host). The
    /// letterbox's resampler. [`AlignCorners`] does not apply and is ignored.
    NearestHalfPixel,
    /// `resize_bilinear.wgsl`. The default; under [`AlignCorners::HalfPixel`]
    /// it computes the formula of the one host resampler ([`crate::host`]),
    /// within 1e-5 of it (`device_ops.rs`).
    #[default]
    Bilinear,
    /// `resize_bicubic.wgsl` — PyTorch's **non-antialiased** cubic convolution,
    /// `a = -0.75`, fixed 4x4 support, clamp-to-edge taps.
    ///
    /// NOT [`crate::host::resize_bicubic_pil`] (PIL fixed-point, antialiased,
    /// `a = -0.5`, bit-exact against a PIL golden) and NOT
    /// [`crate::host::resize_aa_planar`] (torch's antialiased resampler, f64
    /// accumulate).
    /// Those are different mathematical functions, not other implementations of
    /// this one, and antialiased downsampling still has no kernel. Pointing
    /// mirror at this variant would break `t1_pil_bicubic_exact`.
    Bicubic,
}

/// The source-coordinate convention. The two differ by half a pixel, both look
/// plausible, and no gradient check can tell them apart — only a numeric parity
/// test against the reference can. So it is always spelled out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AlignCorners {
    /// `src = (dst + 0.5) * in/out - 0.5`. PyTorch's default; ONNX
    /// `coordinate_transformation_mode = "half_pixel"`. **The default here.**
    #[default]
    HalfPixel,
    /// `src = dst * (in-1)/(out-1)`. Corner samples land on corner pixels; ONNX
    /// `"align_corners"`. `worldmirror2::dpt`'s upsampler and ZipDepth's final
    /// upsample back to source resolution use this one.
    Corners,
}

impl AlignCorners {
    /// The `align_corners` uniform word the resize kernels take.
    fn word(self) -> u32 {
        match self {
            AlignCorners::HalfPixel => 0,
            AlignCorners::Corners => 1,
        }
    }
}

/// Asymmetric border amounts in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Border {
    pub left: u32,
    pub right: u32,
    pub top: u32,
    pub bottom: u32,
}

impl Border {
    pub fn uniform(n: u32) -> Border {
        Border { left: n, right: n, top: n, bottom: n }
    }
    /// Centre an `inner` extent inside `outer`, extra pixel to the right/bottom.
    /// The letterbox geometry, expressed as a border.
    pub fn centre(inner_w: u32, inner_h: u32, outer_w: u32, outer_h: u32) -> Border {
        assert!(inner_w <= outer_w && inner_h <= outer_h, "centre: inner must fit inside outer");
        let (dw, dh) = (outer_w - inner_w, outer_h - inner_h);
        Border { left: dw / 2, right: dw - dw / 2, top: dh / 2, bottom: dh - dh / 2 }
    }
}

/// What a pad writes into the border.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fill {
    /// Every border pixel is this value (`pad2d.wgsl` mode 0).
    Constant(f32),
    /// Every border pixel replicates the nearest edge pixel (`pad2d.wgsl`
    /// mode 1).
    Edge,
}

/// An interleaved RGB image as a letterbox takes it: `f32` in `[0, 1]`, or the
/// decoded photograph's own bytes, which upload at a quarter of the size and
/// are widened (`byte / 255`) on the device.
#[derive(Clone, Copy, Debug)]
pub enum Pixels<'a> {
    F32(&'a [f32]),
    Rgb8(&'a [u8]),
}

/// The device buffers of one decode-to-input letterbox pass, kept between frames of the same geometry.
#[derive(Default)]
pub struct LetterboxScratch {
    held: Option<((u32, u32, u32), LetterboxBuffers)>,
}

struct LetterboxBuffers {
    interleaved: DeviceBuffer,
    chw: DeviceBuffer,
    content: DeviceBuffer,
    boxed: DeviceBuffer,
}

impl LetterboxScratch {
    /// The buffers for a `w0 x h0` frame letterboxed to `size`, allocated when the geometry differs from the last.
    fn buffers_for(&mut self, ctx: &Ctx, key: (u32, u32, u32)) -> &LetterboxBuffers {
        if self.held.as_ref().is_none_or(|(k, _)| *k != key) {
            let (w0, h0, size) = key;
            let lb = Letterbox::compute(w0, h0, size);
            let bufs = LetterboxBuffers {
                interleaved: ctx.buf(3 * w0 * h0),
                chw: ctx.buf(3 * w0 * h0),
                content: ctx.buf(3 * lb.new_w * lb.new_h),
                boxed: ctx.buf(3 * size * size),
            };
            self.held = Some((key, bufs));
        }
        &self.held.as_ref().expect("held above").1
    }
}

/// The device-side image context: a `&Gpu` plus the resolved kernel indices.
///
/// Cheap to construct (one name lookup per kernel) but not free — hold one per
/// pipeline rather than building one per frame.
pub struct Ctx<'g> {
    pub gpu: &'g Gpu,
    pub ids: ImagingKernelIds,
}

impl<'g> Ctx<'g> {
    /// Resolve this crate's kernels against `gpu`'s registered pipelines.
    pub fn new(gpu: &'g Gpu) -> Ctx<'g> {
        Ctx { gpu, ids: ImagingKernelIds::resolve_on(gpu) }
    }

    /// A fresh device buffer of `n` f32 elements.
    pub fn buf(&self, n: u32) -> DeviceBuffer {
        self.gpu.storage(n as u64)
    }

    /// Upload host f32 as a device buffer.
    pub fn upload(&self, name: &str, data: &[f32]) -> DeviceBuffer {
        self.gpu.storage_init(name, data)
    }

    /// Read `n` f32 back.
    pub fn download(&self, buf: &DeviceBuffer, n: u32) -> Vec<f32> {
        self.gpu.read(buf, n as usize)
    }

    /// Resample `x` (NCHW) to `ho x wo`.
    ///
    /// `resize_{nearest,bilinear,bicubic}` Params — bilinear and bicubic:
    /// `[N, C, H, W, Ho, Wo, align_corners]`; nearest:
    /// `[N, C, H, W, Ho, Wo, mode]` with `mode` 0 for [`Filter::Nearest`] and 1
    /// for [`Filter::NearestHalfPixel`]. One thread per OUTPUT element.
    pub fn resize(
        &self,
        x: &DeviceBuffer,
        s: Shape,
        ho: u32,
        wo: u32,
        filter: Filter,
        align: AlignCorners,
    ) -> (DeviceBuffer, Shape) {
        let out_shape = Shape::new(s.n, s.c, ho, wo);
        let out = self.buf(out_shape.numel());
        self.resize_into(x, s, &out, ho, wo, filter, align);
        (out, out_shape)
    }

    /// [`Ctx::resize`] into `out`, a buffer of at least `N*C*ho*wo` elements.
    #[allow(clippy::too_many_arguments)]
    pub fn resize_into(&self, x: &DeviceBuffer, s: Shape, out: &DeviceBuffer, ho: u32, wo: u32, filter: Filter, align: AlignCorners) {
        assert!(ho > 0 && wo > 0, "resize: target must be non-empty");
        let threads = s.n * s.c * ho * wo;
        let step = match filter {
            Filter::Nearest | Filter::NearestHalfPixel => self.gpu.step(
                self.ids.need(self.ids.resize_nearest, "resize_nearest"),
                &[x, out],
                &[s.n, s.c, s.h, s.w, ho, wo, u32::from(filter == Filter::NearestHalfPixel)],
                threads,
            ),
            Filter::Bilinear => self.gpu.step(
                self.ids.need(self.ids.resize_bilinear, "resize_bilinear"),
                &[x, out],
                &[s.n, s.c, s.h, s.w, ho, wo, align.word()],
                threads,
            ),
            Filter::Bicubic => self.gpu.step(
                self.ids.need(self.ids.resize_bicubic, "resize_bicubic"),
                &[x, out],
                &[s.n, s.c, s.h, s.w, ho, wo, align.word()],
                threads,
            ),
        };
        self.gpu.submit(&[], &[step]);
    }

    /// Pad `x` by `b`, filling the border per `fill`.
    ///
    /// `pad2d` Params `[total, h, w, l, r, t, b, mode, value]` where `h`/`w`
    /// are the **unpadded** dims and `total` counts the **padded** output
    /// (`N*C*(h+t+b)*(w+l+r)`). N and C are folded into one image index by the
    /// kernel, so this works for any batch/channel count. `mode` is 0 for
    /// [`Fill::Constant`] (with `value` its f32 bits) and 1 for [`Fill::Edge`].
    pub fn pad(&self, x: &DeviceBuffer, s: Shape, b: Border, fill: Fill) -> (DeviceBuffer, Shape) {
        let out_shape = Shape::new(s.n, s.c, s.h + b.top + b.bottom, s.w + b.left + b.right);
        let out = self.buf(out_shape.numel());
        self.pad_into(x, s, &out, b, fill);
        (out, out_shape)
    }

    /// [`Ctx::pad`] into `out`, a buffer of at least the padded tensor's elements.
    pub fn pad_into(&self, x: &DeviceBuffer, s: Shape, out: &DeviceBuffer, b: Border, fill: Fill) {
        let total = s.n * s.c * (s.h + b.top + b.bottom) * (s.w + b.left + b.right);
        let (mode, value) = match fill {
            Fill::Constant(v) => (0, v.to_bits()),
            Fill::Edge => (1, 0),
        };
        let step = self.gpu.step(
            self.ids.need(self.ids.pad2d, "pad2d"),
            &[x, out],
            &[total, s.h, s.w, b.left, b.right, b.top, b.bottom, mode, value],
            total,
        );
        self.gpu.submit(&[], &[step]);
    }

    /// Letterbox `x` (NCHW, any batch and channel count) onto a `size x size`
    /// square: one half-pixel-nearest [`Ctx::resize`] to the content size, then
    /// one [`Ctx::pad`] with `fill` at [`Border::centre`]. Returns the padded
    /// buffer and the [`Letterbox`] mapping boxes between the two frames.
    ///
    /// The host twin is [`crate::letterbox::letterbox_rgb`], bitwise equal.
    pub fn letterbox(&self, x: &DeviceBuffer, s: Shape, size: u32, fill: f32) -> (DeviceBuffer, Letterbox) {
        let lb = Letterbox::compute(s.w, s.h, size);
        let (content, cs) = self.resize(x, s, lb.new_h, lb.new_w, Filter::NearestHalfPixel, AlignCorners::HalfPixel);
        let border = Border::centre(lb.new_w, lb.new_h, size, size);
        debug_assert_eq!((border.left as f32, border.top as f32), (lb.pad_x, lb.pad_y));
        let (padded, _) = self.pad(&content, cs, border, Fill::Constant(fill));
        (padded, lb)
    }

    /// Decode-to-input in one device pass: upload the interleaved-HWC image
    /// `hwc` (`w0 x h0 x 3`), [`Ctx::to_chw`], [`Ctx::letterbox`] it to `size`,
    /// and write the result into slot `slot` of `dst`, a batch buffer of
    /// `slots` stacked `[3, size, size]` images (a model's input buffer).
    /// Bitwise equal to the host [`crate::letterbox::letterbox_rgb`] followed by
    /// a host upload, without the host-side resize and pad.
    ///
    /// # Panics
    /// If `slot >= slots`, or `chan_place`, `resize_nearest`, `pad2d` or
    /// `nlc_nchw` is not registered on this handle.
    pub fn letterbox_hwc_into(&self, hwc: &[f32], w0: u32, h0: u32, size: u32, fill: f32, dst: &DeviceBuffer, slots: u32, slot: u32) -> Letterbox {
        self.letterbox_hwc_reusing(&mut LetterboxScratch::default(), hwc, w0, h0, size, fill, dst, slots, slot)
    }

    /// [`Ctx::letterbox_hwc_into`] on the device buffers `scratch` holds for the frame's geometry, which a stream of
    /// same-sized frames allocates once: a driver allocation costs about as much as the kernels it feeds.
    #[allow(clippy::too_many_arguments)]
    pub fn letterbox_hwc_reusing(
        &self,
        scratch: &mut LetterboxScratch,
        hwc: &[f32],
        w0: u32,
        h0: u32,
        size: u32,
        fill: f32,
        dst: &DeviceBuffer,
        slots: u32,
        slot: u32,
    ) -> Letterbox {
        self.letterbox_pixels_reusing(scratch, Pixels::F32(hwc), w0, h0, size, fill, dst, slots, slot)
    }

    /// [`Ctx::letterbox_hwc_reusing`] of either pixel form: an 8-bit image is uploaded as its bytes and widened on
    /// the device, bitwise equal to letterboxing its `byte / 255` floats.
    #[allow(clippy::too_many_arguments)]
    pub fn letterbox_pixels_reusing(
        &self,
        scratch: &mut LetterboxScratch,
        pixels: Pixels<'_>,
        w0: u32,
        h0: u32,
        size: u32,
        fill: f32,
        dst: &DeviceBuffer,
        slots: u32,
        slot: u32,
    ) -> Letterbox {
        assert!(slot < slots, "slot {slot} out of the {slots} slots of the destination batch");
        let n = 3 * (w0 as usize) * (h0 as usize);
        let s = Shape::new(1, 3, h0, w0);
        let lb = Letterbox::compute(w0, h0, size);
        let bufs = scratch.buffers_for(self, (w0, h0, size));
        match pixels {
            Pixels::F32(hwc) => {
                assert_eq!(hwc.len(), n, "image is not {w0}x{h0}x3");
                self.gpu.write_f32(&bufs.interleaved, hwc);
                self.to_chw_into(&bufs.interleaved, s, &bufs.chw);
            }
            Pixels::Rgb8(bytes) => {
                assert_eq!(bytes.len(), n, "image is not {w0}x{h0}x3 bytes");
                // Whole words straight from the image; a last partial word zero-padded.
                let whole = n / 4 * 4;
                self.gpu.write_bytes_at(&bufs.interleaved, 0, &bytes[..whole]);
                if whole < n {
                    let mut tail = [0u8; 4];
                    tail[..n - whole].copy_from_slice(&bytes[whole..]);
                    self.gpu.write_bytes_at(&bufs.interleaved, (whole / 4) as u64, &tail);
                }
                let total = s.numel();
                let step = self.gpu.step(self.ids.need(self.ids.u8_nlc_nchw, "u8_nlc_nchw"), &[&bufs.interleaved, &bufs.chw], &[total, s.c, s.h * s.w], total);
                self.gpu.submit(&[], &[step]);
            }
        }
        let content = Shape::new(1, 3, lb.new_h, lb.new_w);
        self.resize_into(&bufs.chw, s, &bufs.content, lb.new_h, lb.new_w, Filter::NearestHalfPixel, AlignCorners::HalfPixel);
        let border = Border::centre(lb.new_w, lb.new_h, size, size);
        debug_assert_eq!((border.left as f32, border.top as f32), (lb.pad_x, lb.pad_y));
        self.pad_into(&bufs.content, content, &bufs.boxed, border, Fill::Constant(fill));
        // `chan_place` over the batch viewed as one `[1, slots*3, size, size]`
        // tensor: slot `i` is the channel range `3i..3i+3`.
        let step = self.gpu.step(
            self.ids.need(self.ids.chan_place, "chan_place"),
            &[&bufs.boxed, dst],
            &[1, slots * 3, 3, slot * 3, size, size],
            3 * size * size,
        );
        self.gpu.submit(&[], &[step]);
        lb
    }

    /// Crop `rect` out of `x`.
    ///
    /// `crop2d` Params `[total, h, w, l, r, t, b]` — **`h`/`w` are the CROPPED
    /// (output) dims** and `total` counts the output (`N*C*h*w`); the input is
    /// the larger `[NC, h+t+b, w+l+r]` tensor. Identical field list to `pad2d`
    /// with the opposite meaning of `h`/`w`, which is exactly the kind of
    /// mismatch that is silently wrong rather than a crash — hence the
    /// rect-shaped signature here, so no caller computes those words by hand.
    pub fn crop(&self, x: &DeviceBuffer, s: Shape, rect: Rect) -> (DeviceBuffer, Shape) {
        assert!(
            rect.right() <= s.w && rect.bottom() <= s.h && rect.w > 0 && rect.h > 0,
            "crop: {rect:?} does not fit inside {}x{}",
            s.w,
            s.h
        );
        let out_shape = Shape::new(s.n, s.c, rect.h, rect.w);
        let out = self.buf(out_shape.numel());
        let total = out_shape.numel();
        let step = self.gpu.step(
            self.ids.need(self.ids.crop2d, "crop2d"),
            &[x, &out],
            &[
                total,
                rect.h,
                rect.w,
                rect.x,
                s.w - rect.right(),
                rect.y,
                s.h - rect.bottom(),
            ],
            total,
        );
        self.gpu.submit(&[], &[step]);
        (out, out_shape)
    }

    /// Add `src` into `dst` at `at`, in place. `src` must be `at.w x at.h`.
    ///
    /// Two dispatches: `pad2d` grows `src` to the canvas size (zero elsewhere),
    /// then `add_inplace` (`Params [total]`) accumulates it. Exact when the
    /// destination region is zero or the regions are disjoint — which is the
    /// contract [`crate::tiling`] provides.
    pub fn add_region(&self, dst: &DeviceBuffer, dst_shape: Shape, src: &DeviceBuffer, at: Rect) {
        assert!(
            at.right() <= dst_shape.w && at.bottom() <= dst_shape.h,
            "add_region: {at:?} does not fit inside {}x{}",
            dst_shape.w,
            dst_shape.h
        );
        let src_shape = Shape::new(dst_shape.n, dst_shape.c, at.h, at.w);
        let border = Border {
            left: at.x,
            right: dst_shape.w - at.right(),
            top: at.y,
            bottom: dst_shape.h - at.bottom(),
        };
        let (grown, grown_shape) = self.pad(src, src_shape, border, Fill::Constant(0.0));
        debug_assert_eq!(grown_shape.numel(), dst_shape.numel());
        let total = dst_shape.numel();
        let step = self.gpu.step(
            self.ids.need(self.ids.add_inplace, "add_inplace"),
            &[dst, &grown],
            &[total],
            total,
        );
        self.gpu.submit(&[], &[step]);
    }

    /// Weighted-accumulate `src` into `acc` at `at`, in place: `acc[c,h,w] +=
    /// src[c,h,w] * weight[h,w]` over the region `at`, `weight` broadcast
    /// across every channel. What `crate::tiling::BlendPlan`'s overlapping
    /// tiles need instead of [`Ctx::add_region`]'s disjoint-region contract -
    /// their cores are not exclusive by design, so a plain add would double
    /// the seam rather than blend it.
    ///
    /// `weight` is `at.w * at.h` values, one per pixel of `src`. Three
    /// dispatches, mirroring [`Ctx::add_region`]'s own two-kernel shape with
    /// one more in front: `blend_accumulate` multiplies `src` by `weight`
    /// into a zeroed same-size scratch (its own `+=` onto a freshly-cleared
    /// buffer is exactly an assign), `pad2d` grows that to the canvas size,
    /// `add_inplace` folds it in.
    ///
    /// Reused a second way by a caller normalising the finished canvas: pass
    /// the whole image as `at`, the canvas as `src`, and
    /// [`crate::tiling::BlendPlan::recip_weight`] as `weight` against a fresh
    /// zeroed `acc` - the same kernel divides by multiplying the reciprocal.
    pub fn blend_accumulate(&self, acc: &DeviceBuffer, acc_shape: Shape, src: &DeviceBuffer, weight: &DeviceBuffer, at: Rect) {
        assert!(
            at.right() <= acc_shape.w && at.bottom() <= acc_shape.h,
            "blend_accumulate: {at:?} does not fit inside {}x{}",
            acc_shape.w,
            acc_shape.h
        );
        let src_shape = Shape::new(acc_shape.n, acc_shape.c, at.h, at.w);
        let hw = at.w * at.h;
        let weighted = self.buf(src_shape.numel());
        let total = src_shape.numel();
        let step = self.gpu.step(
            self.ids.need(self.ids.blend_accumulate, "blend_accumulate"),
            &[src, weight, &weighted],
            &[total, hw],
            total,
        );
        // `weighted` must start at zero - `blend_accumulate` accumulates, and
        // this is its first (and only) write here.
        self.gpu.submit(&[&weighted], &[step]);

        let border =
            Border { left: at.x, right: acc_shape.w - at.right(), top: at.y, bottom: acc_shape.h - at.bottom() };
        let (grown, grown_shape) = self.pad(&weighted, src_shape, border, Fill::Constant(0.0));
        debug_assert_eq!(grown_shape.numel(), acc_shape.numel());
        let total2 = acc_shape.numel();
        let step2 = self.gpu.step(
            self.ids.need(self.ids.add_inplace, "add_inplace"),
            &[acc, &grown],
            &[total2],
            total2,
        );
        self.gpu.submit(&[], &[step2]);
    }

    /// NCHW -> interleaved HWC (`nchw_nlc`, since NLC with `L = H*W` **is** the
    /// interleaved layout). Params `[total, c, hw]`, one thread per element.
    ///
    /// The device twin of [`crate::pixels::chw_to_hwc`]. Use this one whenever a
    /// device buffer is in scope; the host function is for bytes that never
    /// reach the device.
    pub fn to_hwc(&self, x: &DeviceBuffer, s: Shape) -> DeviceBuffer {
        let total = s.numel();
        let out = self.buf(total);
        let step = self.gpu.step(
            self.ids.need(self.ids.nchw_nlc, "nchw_nlc"),
            &[x, &out],
            &[total, s.c, s.h * s.w],
            total,
        );
        self.gpu.submit(&[], &[step]);
        out
    }

    /// Interleaved HWC -> NCHW (`nlc_nchw`), the exact inverse of
    /// [`Ctx::to_hwc`]. Params `[total, c, hw]`. `s` describes the NCHW form.
    pub fn to_chw(&self, x: &DeviceBuffer, s: Shape) -> DeviceBuffer {
        let out = self.buf(s.numel());
        self.to_chw_into(x, s, &out);
        out
    }

    /// [`Ctx::to_chw`] into `out`, a buffer of at least `s.numel()` elements.
    pub fn to_chw_into(&self, x: &DeviceBuffer, s: Shape, out: &DeviceBuffer) {
        let total = s.numel();
        let step = self.gpu.step(
            self.ids.need(self.ids.nlc_nchw, "nlc_nchw"),
            &[x, out],
            &[total, s.c, s.h * s.w],
            total,
        );
        self.gpu.submit(&[], &[step]);
    }

    /// Per-channel affine `y = x * scale[c] + shift[c]`.
    ///
    /// `film_chan` Params `[N, C, H, W]`, one thread per element, computing
    /// `y = x * (1 + s) + b` from a **single** `sb` buffer laid out `[N, 2C]`:
    /// row `n` is `[s_0..s_{C-1}, b_0..b_{C-1}]`. The `-1` on the scale is
    /// applied here, in the one place that knows the kernel's convention.
    ///
    /// This one kernel covers normalisation, denormalisation, negation,
    /// `1 - mask`, and every `[0,1] <-> [-1,1]` remap in the workspace.
    pub fn affine(&self, x: &DeviceBuffer, s: Shape, scale: &[f32], shift: &[f32]) -> DeviceBuffer {
        assert_eq!(scale.len(), s.c as usize, "affine: one scale per channel");
        assert_eq!(shift.len(), s.c as usize, "affine: one shift per channel");
        let c = s.c as usize;
        let mut sb = vec![0f32; s.n as usize * 2 * c];
        for n in 0..s.n as usize {
            for ch in 0..c {
                sb[n * 2 * c + ch] = scale[ch] - 1.0;
                sb[n * 2 * c + c + ch] = shift[ch];
            }
        }
        let sb = self.upload("imaging.affine.sb", &sb);
        let total = s.numel();
        let out = self.buf(total);
        let step = self.gpu.step(
            self.ids.need(self.ids.film_chan, "film_chan"),
            &[x, &sb, &out],
            &[s.n, s.c, s.h, s.w],
            total,
        );
        self.gpu.submit(&[], &[step]);
        out
    }

    /// `(x - mean) / std` per channel. Requires `s.c == 3`.
    pub fn normalize(&self, x: &DeviceBuffer, s: Shape, n: &Normalization) -> DeviceBuffer {
        assert_eq!(s.c, 3, "normalize: Normalization carries three channels");
        let (scale, shift) = n.scale_shift();
        self.affine(x, s, &scale, &shift)
    }

    /// `x * std + mean` per channel — the inverse of [`Ctx::normalize`].
    pub fn denormalize(&self, x: &DeviceBuffer, s: Shape, n: &Normalization) -> DeviceBuffer {
        assert_eq!(s.c, 3, "denormalize: Normalization carries three channels");
        let (scale, shift) = n.inverse_scale_shift();
        self.affine(x, s, &scale, &shift)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_resolve_by_name_not_position() {
        let a: &[(&str, &str)] = &[("pad2d", ""), ("crop2d", ""), ("mul", "")];
        let b: &[(&str, &str)] = &[("mul", ""), ("pad2d", ""), ("crop2d", "")];
        let ia = ImagingKernelIds::resolve(a);
        let ib = ImagingKernelIds::resolve(b);
        assert_eq!((ia.pad2d, ia.crop2d, ia.mul), (0, 1, 2));
        assert_eq!((ib.pad2d, ib.crop2d, ib.mul), (1, 2, 0));
        assert_eq!(a[ia.pad2d].0, "pad2d");
        assert_eq!(b[ib.pad2d].0, "pad2d");
    }

    #[test]
    fn unregistered_kernels_resolve_to_none() {
        let ids = ImagingKernelIds::resolve(&[("mul", "")]);
        assert_eq!(ids.resize_bicubic, NONE);
        assert_eq!(ids.need(ids.mul, "mul"), 0);
    }

    #[test]
    #[should_panic(expected = "kernel `resize_bicubic` is not registered")]
    fn need_panics_with_the_kernel_name() {
        let ids = ImagingKernelIds::resolve(&[("mul", "")]);
        ids.need(ids.resize_bicubic, "resize_bicubic");
    }

    /// Every name in `PIPELINES` must exist in the kernel registry, and the
    /// whole set must resolve. A typo here would otherwise surface as a
    /// `need()` panic at some caller's first frame.
    #[test]
    fn pipelines_names_are_all_real_kernels() {
        for (name, src) in PIPELINES {
            assert_eq!(kernels::src(name), *src, "PIPELINES entry `{name}` is not that kernel");
        }
        let ids = ImagingKernelIds::resolve(PIPELINES);
        for (i, (name, _)) in PIPELINES.iter().enumerate() {
            let got = match *name {
                "resize_nearest" => ids.resize_nearest,
                "resize_bilinear" => ids.resize_bilinear,
                "resize_bicubic" => ids.resize_bicubic,
                "pad2d" => ids.pad2d,
                "crop2d" => ids.crop2d,
                "nchw_nlc" => ids.nchw_nlc,
                "nlc_nchw" => ids.nlc_nchw,
                "u8_nlc_nchw" => ids.u8_nlc_nchw,
                "film_chan" => ids.film_chan,
                "mul" => ids.mul,
                "add2" => ids.add2,
                "add_inplace" => ids.add_inplace,
                "axpy" => ids.axpy,
                "maxpool2d" => ids.maxpool2d,
                "avgpool2d" => ids.avgpool2d,
                "conv2d_gd" => ids.conv2d_gd,
                "bsq_quantize" => ids.bsq_quantize,
                "blend_accumulate" => ids.blend_accumulate,
                "chan_place" => ids.chan_place,
                other => panic!("PIPELINES has `{other}` but ImagingKernelIds has no field for it"),
            };
            assert_eq!(got, i, "`{name}` resolved to the wrong slot");
        }
    }

    #[test]
    fn align_corners_words_match_the_kernel_header() {
        assert_eq!(AlignCorners::HalfPixel.word(), 0);
        assert_eq!(AlignCorners::Corners.word(), 1);
        assert_eq!(AlignCorners::default(), AlignCorners::HalfPixel);
        assert_eq!(Filter::default(), Filter::Bilinear);
    }

    #[test]
    fn centre_border_puts_the_extra_pixel_right_and_bottom() {
        // 479 content in a 640 square: 80 above, 81 below — the odd-pad case.
        let b = Border::centre(640, 479, 640, 640);
        assert_eq!((b.top, b.bottom, b.left, b.right), (80, 81, 0, 0));
        let u = Border::uniform(3);
        assert_eq!((u.left, u.right, u.top, u.bottom), (3, 3, 3, 3));
    }
}
