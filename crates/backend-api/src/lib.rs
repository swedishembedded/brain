// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Backend abstraction API - the seam every brain compute backend plugs into.
//!
//! The one contract here is [`Backend`] - the *eager, per-step* compute
//! device (wgpu, native CPU JIT, native Vulkan). It mirrors the historical
//! `gpu_core::Gpu` method surface: allocate buffers, record dispatches
//! (`step*`), and run them (`submit`) with blocking read-back.
//! `brain-gpu-core` is a thin facade over a `Box<dyn Backend>`.
//!
//! (A second, whole-graph compile-then-run contract scoped to one
//! accelerator's runtime lived here briefly but was deleted: it was never
//! object-safe, had exactly one implementation and one call site, and its
//! fixed 4-D float shape could not express named multi-tensor I/O anyway.
//! The accelerator's own crate covers that ground directly now, with no
//! trait indirection through this crate.)
//!
//! The neutral handle types [`DeviceBuffer`] and [`Step`] are opaque: each
//! backend stores its native buffer / dispatch record inside and downcasts on
//! use, so the trait methods are object-safe (`dyn Backend`) and adding a backend
//! never touches the dispatch core.
//!
//! A backend is registered by name (see [`register_backend`]); the facade
//! constructs one via [`create_backend`]. That is what makes "add a backend" a
//! new crate that depends only on this one - no edits to `brain-gpu-core`.

use std::any::Any;
use std::sync::Arc;

/// The architecture descriptor: what a device's arithmetic actually is, per
/// `DType` tier - replaces `NumericSupport`'s flattened bools as the seam a
/// selector reads; `NumericSupport` itself stays as the backward-compatible
/// derived view (see [`arch::ArchDesc::numeric_view`]).
pub mod arch;

/// Kernel selection: which implementation of an op runs, given shape + device.
pub mod select;

/// Which implementation FAMILY answered a dispatch (portable reference,
/// generated, tuned) - the tier a performance policy is stated in.
pub mod impl_source;

/// Shared device-contention and wedge-containment primitives: the one
/// cross-thread AND cross-process lock around device create/destroy, and the
/// one bound on driver calls that cannot be cancelled. Every backend uses
/// these instead of inventing (or omitting) its own.
pub mod hardware;

/// A device's memory limits as separate answers: allocation, binding,
/// workspace and working set.
pub mod memory;

/// What a caught panic was, whatever its payload, and where a thread's last one was raised.
pub mod panic_payload;

/// Process-wide runtime options a backend honours when it opens a device (graph capture, the stream-ordered pool,
/// the freed-block retention cap), set by the application from its flags.
pub mod runtime;
pub use memory::{AllocPolicy, DeviceOutOfMemory, MemAdvice, MemoryLimits, MemoryTally, MemoryUsage, PlacementFacts, PrefetchTarget};

// The neutral handles and the `Backend` trait are `Send + Sync` on native (the
// CPU backend hands disjoint buffer sub-ranges to rayon workers, and models cross
// threads), but NOT on wasm: WebGPU's `wgpu::Buffer`/`Device` are `Rc`-based and
// single-threaded, so requiring `Send + Sync` there would be unsatisfiable. The
// cfg alias below carries that difference in one place.

/// The erased-handle inner type: `Send + Sync` on native, bare on wasm.
#[cfg(not(target_arch = "wasm32"))]
type Erased = dyn Any + Send + Sync;
#[cfg(target_arch = "wasm32")]
type Erased = dyn Any;

/// `Send + Sync` on native, empty on wasm - the bound a value must meet to be
/// wrapped in a neutral handle. (A blanket impl makes it automatic.)
#[cfg(not(target_arch = "wasm32"))]
pub trait ThreadSafe: Send + Sync {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + Sync + ?Sized> ThreadSafe for T {}
#[cfg(target_arch = "wasm32")]
pub trait ThreadSafe {}
#[cfg(target_arch = "wasm32")]
impl<T: ?Sized> ThreadSafe for T {}

/// Max workgroups per grid dimension (downlevel/Vulkan guarantee). Every backend
/// reproduces the same tiling so the kernels' index math is identical.
pub const MAX_GROUPS_PER_DIM: u32 = 65535;

/// The finest byte offset at which a storage buffer may be bound as a sub-range (`Backend::step_sliced`):
/// the strictest `min_storage_buffer_offset_alignment` of any supported device (wgpu on Intel and AMD).
/// Every backend enforces it through [`check_binding_offsets`], so a misaligned slice fails on the CPU
/// backend the same way it fails on that device. A caller that needs a finer start passes the offset as a
/// kernel param and binds the whole buffer.
pub const STORAGE_BINDING_OFFSET_ALIGN_BYTES: u64 = 256;

/// Panic unless every `(word_offset, _)` in `offsets` honours [`STORAGE_BINDING_OFFSET_ALIGN_BYTES`]; the
/// message names the kernel, the binding (0-based, in `bufs` order) and the offset.
pub fn check_binding_offsets(kernel: &str, offsets: &[(u64, u64)]) {
    for (binding, &(off_words, _)) in offsets.iter().enumerate() {
        let bytes = off_words * 4;
        assert!(
            bytes % STORAGE_BINDING_OFFSET_ALIGN_BYTES == 0,
            "step_sliced: kernel `{kernel}` binding {binding} offset {bytes} bytes ({off_words} words) is not a multiple of \
             {STORAGE_BINDING_OFFSET_ALIGN_BYTES} bytes (min_storage_buffer_offset_alignment); pass the offset as a kernel \
             param and bind the whole buffer"
        );
    }
}

/// The workgroup size a kernel gets when its source declares none - and the
/// size all but the register-tiled GEMMs use.
pub const DEFAULT_WORKGROUP_SIZE: u32 = 64;

/// Workgroup grid for `threads` invocations at `@workgroup_size(64)`: 1D until the
/// count exceeds the per-dimension limit, then tiled into Y. Shared by every
/// backend so the kernels' `gid.y*(nwg.x*64)+gid.x` reconstruction is identical.
pub fn grid(threads: u32) -> (u32, u32) {
    grid_ws(threads, DEFAULT_WORKGROUP_SIZE)
}

/// [`grid`] for a kernel whose `@workgroup_size` is `wg` rather than 64.
///
/// A kernel is free to declare a different workgroup size - a register-tiled
/// GEMM wants 256 invocations per tile so it can hold a 128×128 output block —
/// but then *every* backend must lay out the grid with that same `wg`, and the
/// kernel must reconstruct its flat id as `gid.y*(nwg.x*WG)+gid.x` using its own
/// `WG`. [`workgroup_size_of`] is how the backends learn it, so the WGSL source
/// stays the single place the number is written down.
pub fn grid_ws(threads: u32, wg: u32) -> (u32, u32) {
    let wg = wg.max(1);
    let groups = threads.div_ceil(wg).max(1);
    if groups <= MAX_GROUPS_PER_DIM {
        (groups, 1)
    } else {
        (MAX_GROUPS_PER_DIM, groups.div_ceil(MAX_GROUPS_PER_DIM))
    }
}

/// The `x` extent of a WGSL kernel's `@workgroup_size(...)` attribute, or
/// [`DEFAULT_WORKGROUP_SIZE`] if the source has none.
///
/// A deliberately dumb scan rather than a naga parse: every backend needs this
/// number at registration time (the CPU backend has no naga module at that
/// point, and the wgpu backend would have to re-parse), the attribute is a
/// literal in every in-repo kernel, and a wrong answer here would show up
/// immediately as a wrong dispatch size in the cross-backend parity tests.
/// Only decimal literals are recognised - `@workgroup_size(WG)` with a `const`
/// would silently fall back to 64, so kernels spell the number out.
pub fn workgroup_size_of(src: &str) -> u32 {
    // Scan the CODE, not the comments. This used to take the first
    // `@workgroup_size` anywhere in the source, and ten in-repo kernels mention
    // the attribute in their header prose ("`@workgroup_size(256)`.") - which
    // sits ABOVE the declaration, so the parse read the comment. Every one of
    // them happens to state the right number, so nothing was broken; a single
    // stale or aspirational comment would have laid out every backend's
    // dispatch grid with the wrong size, and this function's own doc comment
    // was relying on the parity tests to notice.
    for line in src.lines() {
        let code = line.split("//").next().unwrap_or("");
        let Some(at) = code.find("@workgroup_size") else { continue };
        let rest = &code[at + "@workgroup_size".len()..];
        let Some(open) = rest.find('(') else { continue };
        let digits: String = rest[open + 1..]
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if let Ok(n) = digits.parse() {
            return n;
        }
    }
    DEFAULT_WORKGROUP_SIZE
}

/// Per-kernel workgroup sizes for a `(name, wgsl)` registration list, in the
/// same order - what a backend stores alongside its compiled pipelines.
pub fn workgroup_sizes(kernels: &[(&str, &str)]) -> Vec<u32> {
    kernels.iter().map(|(_, src)| workgroup_size_of(src)).collect()
}

/// Pack an f32 into the u32 uniform stream (kernels read it back with bitcast).
pub fn f(x: f32) -> u32 {
    x.to_bits()
}

// ---- device capability model ------------------------------------------------
//
// What the device can actually do - the inputs a kernel selector needs to pick
// a variant, and what `brain perf` records so a result is machine-comparable.
// One struct, plain data, filled by each backend at construction and cached;
// where a value is unknowable it is `None`, and a consumer must cope - an
// unknown capability is never assumed present.

/// Broad device class - the coarsest input a kernel selector keys on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DeviceClass {
    /// Host CPU execution - the Cranelift JIT backend, or a software
    /// rasteriser behind a GPU API (llvmpipe/lavapipe): the work runs on cores
    /// either way, and tiles sized for thousands of GPU lanes thrash both.
    Cpu,
    IntegratedGpu,
    DiscreteGpu,
    /// Whole-graph compiled accelerator (the Intel NPU). Not an eager
    /// [`Backend`]; the class exists so caps recorded from that path share the
    /// same vocabulary.
    Npu,
    /// WebGPU in a browser - the portability floor: no subgroups, no f16,
    /// no native queries beyond the WebGPU limits.
    Browser,
}

/// Numeric paths a device supports beyond the always-present fp32 baseline.
///
/// Semantics are "brain's kernels for this tier execute on this device", as
/// established by the backend at construction - never assumed from the device's
/// marketing. Speed *within* a supported tier is the autotuner's question, not
/// this struct's: a device may expose f16 at 1/64 rate (Pascal), which is why
/// `f16` here means *fast* f16 and stays `false` until measured.
///
/// `f16`/`bf16` mean *fast compute*; `f16_storage`/`bf16_storage` mean only
/// "can hold bytes of this width, dequantizing to fp32 to compute" -- the
/// distinction [`DType::promote`] needs. A card can store bf16 without a fast
/// bf16 compute path (e.g. a Pascal card widens on load and computes fp32);
/// storage-only support is never sufficient to skip that promotion.
///
/// **M8.1: this is now a DERIVED view, never constructed by a backend
/// directly.** [`crate::arch::ArchDesc`] is the real seam a backend fills in
/// from device queries; [`crate::arch::ArchDesc::numeric_view`] is the one
/// function that turns that into a value of this type, so this struct's
/// fields can never independently drift from `ArchDesc`'s. See that module's
/// doc comment for the exact conflation this replaces (`int8_dot` used to
/// mean two different things depending on which backend set it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NumericSupport {
    /// Always true - the portable baseline and the numerical reference every
    /// other tier is parity-gated against.
    pub f32: bool,
    /// The packed-int8 dot kernels (`matmul_i8*`, WGSL `dot4I8Packed`)
    /// execute. Hardware DP4A where the driver has it; the four-fold
    /// weight-byte saving holds regardless.
    pub int8_dot: bool,
    /// *Fast* f16 arithmetic. Deliberately not "f16 is exposed": Pascal
    /// exposes f16 at 1/64 rate, so availability without a measured rate is
    /// exactly the trap. Stays false until the autotuner (S5) measures it.
    pub f16: bool,
    /// *Fast* bf16 arithmetic, same "measured, not marketed" rule as `f16`.
    pub bf16: bool,
    /// The device can hold f16 bytes at all (even without a fast compute
    /// path for them) -- "exists" as opposed to `f16`'s "fast".
    pub f16_storage: bool,
    /// The device can hold bf16 bytes at all -- "exists" as opposed to
    /// `bf16`'s "fast".
    pub bf16_storage: bool,
    /// The device can hold portable FP8 (E4M3/E5M2) bytes and decode them to
    /// f32 with plain integer/bitcast WGSL (`kernels::template::
    /// f8e4m3_decode_expr`/`f8e5m2_decode_expr`, M8.6) -- "exists" as opposed
    /// to a *native* FP8 tensor-core compute path, which is a DIFFERENT,
    /// not-yet-built tier (out of scope for M8.6 - needs Hopper+/Blackwell
    /// hardware this repo's own boxes do not have) and would need its own
    /// flag the same way `f16`/`bf16` are separate from `f16_storage`/
    /// `bf16_storage`.
    pub fp8_storage: bool,
    /// Cooperative-matrix / tensor-core matmul (the optional
    /// `VK_KHR_cooperative_matrix` path).
    pub coop_matrix: bool,
}

impl NumericSupport {
    /// The portable floor: fp32 only.
    pub const BASELINE: NumericSupport = NumericSupport {
        f32: true,
        int8_dot: false,
        f16: false,
        bf16: false,
        f16_storage: false,
        bf16_storage: false,
        fp8_storage: false,
        coop_matrix: false,
    };
}

/// The ONE numeric-tier enum for the engine: a checkpoint's on-disk element
/// width (the input to [`DType::promote`]'s placement-budgeting decision),
/// the kernel-selection key ([`select::OpShape::dtype`]), and - where the
/// surrounding logic permits folding without a restructure - every other
/// per-model precision tag. Deliberately extensible: a future FP8/NF4 tier
/// is one more arm, nothing structural. No `Ord`: F16 and BF16 are the same
/// width with no natural ordering between them, so "widens" is checked via
/// [`DType::bytes`], not variant order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    /// Packed int8 (weights quantised per `qwen3::q8` / `matmul_i8`).
    I8,
    /// Packed int4 weights, int8 activations (W4A8 - see `model::int4`'s
    /// module doc: there is no int4 accelerator instruction in this engine,
    /// so activations stay on the existing int8 dynamic-quant path and only
    /// weights narrow further). Shares `I8`'s capability requirement for
    /// exactly that reason.
    Q4,
    /// GGUF Q4_K: affine 4-bit K-quant codes, int8 activations. Reconstructs
    /// per weight-scale group as `ds*code - dm` (unsigned code, two scale
    /// factors) rather than `I8`/`Q4`'s single-scale `ds*code` - see
    /// `model::kquant`'s module doc for the device layout and
    /// `matmul_kq_dyn.wgsl`/`matmul_kq_gemv.wgsl` for the kernels this tier
    /// binds to. Activations stay int8-quantized exactly like `I8`/`Q4` (the
    /// affine correction consumes the SAME packed `xq` plus a group-sum
    /// prepass, never a separate activation format), so this shares `I8`'s
    /// `int8_dot` capability requirement for the same reason `Q4` does.
    Q4K,
    /// GGUF Q5_K: affine 5-bit K-quant codes, stored one code per 8-bit slot
    /// (the code's own value never exceeds 31, so the slot's top three bits
    /// are always zero). Otherwise identical to `Q4K` - same affine
    /// reconstruction, same kernel pair at `CODE_BITS=8`, same `int8_dot`
    /// requirement. Named `Q8K` (not `Q5K`) because this tag is a DEVICE
    /// slot-width key (`bits()` returns 8, matching the physical `wq` byte
    /// layout), not a GGUF format name - `checkpoint::quantize::Tier::Q5K`
    /// is the on-disk/host-side name for the same format, spelled
    /// differently because it names a different thing (block geometry, not
    /// device packing).
    Q8K,
    /// bitsandbytes NF4: the identical physical layout as `Q4` (4-bit codes,
    /// 8 per `u32`, one per-32-element-group `f32` scale) but a NON-UNIFORM
    /// 16-entry codebook instead of `Q4`'s uniform `scale*code`:
    /// `scale * NF4_LUT[code]`, `code` read
    /// UNSIGNED (0..15, no sign-extension - the codebook itself is signed,
    /// the nibble is a plain index into it). See `model::lut4::NF4_LUT` for
    /// the actual quantile values and `model::lut4`'s module doc for why a
    /// non-uniform codebook reconstructs real weight distributions (which
    /// cluster near zero, roughly Gaussian) more accurately than `Q4`'s
    /// evenly-spaced levels at the identical 4-bit budget. As a
    /// `model::ops::Weight` it is a FLOAT-read frozen-weight tier (dequantised
    /// per load against f32 activations, QLoRA), needing no device capability.
    NF4,
    /// OCP Microscaling FP4 (E2M1): same physical layout as `NF4` (4-bit
    /// codes, 8/`u32`, per-32-group `f32` scale, W4A8), a DIFFERENT fixed
    /// 16-entry codebook - 1 sign bit, 2 exponent bits, 1 mantissa bit,
    /// magnitudes `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` - see
    /// `model::lut4::F4E2M1_LUT`.
    F4E2M1,
    /// Portable FP8 E4M3 (OCP/PyTorch `float8_e4m3fn`) - M8.6, a STORAGE tier
    /// like `BF16`/`F16` (decode-to-fp32-inline, activations stay plain
    /// fp32), NOT W4A8 like `Q4`/`NF4`/`F4E2M1` above. 8 bits, 4/`u32`, but
    /// UNLIKE every other storage/quant tier here the scale is BLOCKWISE
    /// (one `f32` per `128x128` block of the weight, `model::fp8::
    /// scale_shape`'s shape - `checkpoint::safetensors`'s existing HOST-side
    /// import-time decoder, `e4m3fn_to_f32`, is this format's byte-decode
    /// oracle). Ported to a WGSL decode expression as
    /// `kernels::template::f8e4m3_decode_expr` - see that function's own doc
    /// for the exact bit derivation (no infinities; only `0x7F`/`0xFF` are
    /// NaN).
    F8E4M3,
    /// Portable FP8 E5M2 (OCP FP8, has real infinities - unlike `F8E4M3`),
    /// M8.6's other fixed 8-bit storage tier. Same blockwise-scale contract
    /// as `F8E4M3`; decode is `kernels::template::f8e5m2_decode_expr`,
    /// structurally `F16`'s own decode narrowed to a 2-bit mantissa (same
    /// 5-bit exponent width/bias).
    F8E5M2,
    /// Rotated-codebook weights with 2-bit indices (`model::cq`): a Lloyd-Max codebook per tensor class, one fp16
    /// norm per 128 input lanes, the group rotated by an orthonormal Walsh transform. A FLOAT-read tier: the
    /// activations are rotated per group once and multiplied against the stored codebook levels in f32, so no device
    /// capability is needed.
    Cq2,
    /// [`DType::Cq2`] with 3-bit indices (not word-aligned per lane: 32 lanes occupy exactly three words).
    Cq3,
    /// [`DType::Cq2`] with 4-bit indices.
    Cq4,
}

impl DType {
    /// Every variant, in declaration order: the one list per-dtype tables are
    /// sized and iterated from. [`Self::index`] is an exhaustive match, so a
    /// new variant fails to compile until it has an index, and
    /// `tests::all_lists_every_dtype_at_its_own_index` fails until it is here.
    pub const ALL: [DType; 14] = [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::I8,
        DType::Q4,
        DType::Q4K,
        DType::Q8K,
        DType::NF4,
        DType::F4E2M1,
        DType::F8E4M3,
        DType::F8E5M2,
        DType::Cq2,
        DType::Cq3,
        DType::Cq4,
    ];

    /// This dtype's position in [`Self::ALL`].
    pub const fn index(self) -> usize {
        match self {
            DType::F32 => 0,
            DType::F16 => 1,
            DType::BF16 => 2,
            DType::I8 => 3,
            DType::Q4 => 4,
            DType::Q4K => 5,
            DType::Q8K => 6,
            DType::NF4 => 7,
            DType::F4E2M1 => 8,
            DType::F8E4M3 => 9,
            DType::F8E5M2 => 10,
            DType::Cq2 => 11,
            DType::Cq3 => 12,
            DType::Cq4 => 13,
        }
    }
}

/// Opaque handle to a kernel registered via [`Backend::register_native`] -
/// see that method's doc comment for the whole point of this seam (Phase 8,
/// `kernel-performance.md` M8.3). Backend-assigned; a caller never constructs
/// one, only stores what [`Backend::register_native`] returned.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct NativeId(pub u32);

/// How a native kernel binds one storage buffer, in bind order - what
/// [`Backend::register_native`] needs to build a pipeline layout without this
/// crate naming any specific graphics API's binding type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BindKind {
    StorageRead,
    StorageReadWrite,
    Uniform,
}

/// What a native CUDA kernel declares about the architecture-specific
/// instruction set (`sm_90a`: warpgroup MMA, `setmaxnreg`, TMA multicast).
///
/// Arch-specific code runs on exactly one compute capability and none other,
/// so it is a property a kernel DECLARES and a device either has or lacks.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ArchFeatures {
    /// Valid on every target from its floor upward; compiled for the plain
    /// `sm_XY`. What the generated tier and most native kernels are.
    #[default]
    Portable,
    /// Has an arch-specific fast path guarded by the feature macros
    /// (`__CUDA_ARCH_FEAT_SM90_ALL`) and a portable body for the rest: the
    /// suffix is used where it exists and the plain target elsewhere.
    Preferred,
    /// Valid only with the suffix. A device or toolchain that cannot provide
    /// it declines the kernel rather than failing inside the compiler.
    Required,
}

/// The type of one scalar argument a native kernel takes BY VALUE, after its
/// buffer pointers. The values of a step arrive as 32-bit `params` words (the
/// same slice a kernel with a uniform block gets); a scalar of 64 bits spans
/// two consecutive words, low word first.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScalarKind {
    U32,
    I32,
    F32,
    U64,
    I64,
    F64,
}

impl ScalarKind {
    /// How many `params` words one value of this type occupies.
    pub const fn words(self) -> usize {
        match self {
            ScalarKind::U32 | ScalarKind::I32 | ScalarKind::F32 => 1,
            ScalarKind::U64 | ScalarKind::I64 | ScalarKind::F64 => 2,
        }
    }
}

/// How a native CUDA kernel is launched, beyond its source: the part of a
/// kernel's contract that `cuLaunchKernel` with static shared memory and one
/// uniform block cannot express. [`CudaLaunch::NONE`] is the plain launch every
/// kernel registered before this existed uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CudaLaunch {
    /// Dynamic shared memory per block in bytes (`extern __shared__`), on top
    /// of [`NativeSpec::Cuda::shared_bytes`]. Fixed for the registration: a
    /// kernel whose size varies per call registers once per size.
    pub dynamic_shared_bytes: u32,
    /// Opt in to more shared memory per block than the 48 KiB every device
    /// grants by default (`cuFuncSetAttribute`,
    /// `MAX_DYNAMIC_SHARED_SIZE_BYTES`). Without it a registration whose total
    /// shared memory exceeds that is declined; with it, the device's own
    /// queried opt-in limit is the ceiling.
    pub shared_opt_in: bool,
    /// Thread-block cluster dimensions in blocks (`cuLaunchKernelEx`'s cluster
    /// attribute). The block count a dispatch passes must be a multiple of the
    /// product, which is at most 8. Declined on a device that cannot launch
    /// clusters.
    pub cluster: Option<[u32; 3]>,
    /// By-value scalar arguments, in signature order, after the buffer
    /// pointers. Non-empty means the step's `params` words feed these scalars
    /// and NOT a uniform block, so it cannot be combined with
    /// [`BindKind::Uniform`]. Their values may change from one dispatch to the
    /// next (also inside a replayed CUDA graph).
    pub scalars: &'static [ScalarKind],
    /// Whether the source needs, can use or must not use the arch-specific
    /// target suffix.
    pub arch: ArchFeatures,
    /// Programmatic dependent launch: the kernel's blocks may become resident
    /// while the kernel before it in the stream is still running, and the
    /// kernel waits for that predecessor (`griddepcontrol.wait`) before it
    /// reads anything. Only for a kernel whose source does exactly that; a
    /// device or driver without the launch attribute launches it plainly,
    /// which is equally correct.
    pub programmatic: bool,
}

impl CudaLaunch {
    /// A plain launch: static shared memory only, no cluster, no scalar
    /// arguments, portable code.
    pub const NONE: CudaLaunch =
        CudaLaunch { dynamic_shared_bytes: 0, shared_opt_in: false, cluster: None, scalars: &[], arch: ArchFeatures::Portable, programmatic: false };

    /// How many `params` words [`Self::scalars`] consume.
    pub fn scalar_words(&self) -> usize {
        self.scalars.iter().map(|s| s.words()).sum()
    }
}

/// Element type of one operand of a [`LibraryGemm`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LibraryDtype {
    /// IEEE binary32.
    F32,
    /// bfloat16, two to a 32-bit word, low half first.
    Bf16,
}

/// One dense matrix product for a vendor GEMM library, in the library's own
/// column-major convention: `C[m, n] = alpha * op(A) * op(B) + beta * C`,
/// where `op(A)` is `m x k` and `op(B)` is `k x n`, and `lda`/`ldb`/`ldc` are
/// the column strides in elements. Products over row-major data are stated by
/// swapping the operands, so no operand is ever copied or transposed.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct LibraryGemm {
    /// Transpose `A`.
    pub trans_a: bool,
    /// Transpose `B`.
    pub trans_b: bool,
    /// Rows of `op(A)` and `C`.
    pub m: u32,
    /// Columns of `op(B)` and `C`.
    pub n: u32,
    /// Columns of `op(A)`, rows of `op(B)`.
    pub k: u32,
    /// Column stride of `A` in elements.
    pub lda: u32,
    /// Column stride of `B` in elements.
    pub ldb: u32,
    /// Column stride of `C` in elements.
    pub ldc: u32,
    /// Element type of `A`.
    pub a: LibraryDtype,
    /// Element type of `B`.
    pub b: LibraryDtype,
    /// Element type of `C` (accumulation is always binary32).
    pub c: LibraryDtype,
    /// Scale of the product.
    pub alpha: f32,
    /// Scale of the existing `C`: 0 overwrites, 1 accumulates.
    pub beta: f32,
    /// Products in the batch: 1 for a plain product, more for a strided batch
    /// whose entry `i` starts `i * stride_*` elements after the first.
    pub batch: u32,
    /// Elements between consecutive `A` matrices of a batch (0 shares one `A`).
    pub stride_a: i64,
    /// Elements between consecutive `B` matrices of a batch (0 shares one `B`).
    pub stride_b: i64,
    /// Elements between consecutive `C` matrices of a batch.
    pub stride_c: i64,
    /// Let binary32 operands multiply on tensor cores as TF32 (10-bit mantissa, binary32
    /// accumulation). `false` keeps binary32 products exact; ignored when an operand is bf16.
    pub tf32: bool,
}

impl LibraryGemm {
    /// The name a library product is timed and reported under: the shape and operand types, so a profile separates
    /// the large base products from the skinny LoRA ones instead of averaging them
    /// (`library_gemm 5120x8192x17408 bf16.bf16.f32 b1`).
    pub fn label(&self) -> &'static str {
        // A served step builds its products' steps every iteration, so the name is made once per distinct product and
        // kept: a product's shape set is the model's linears at the batch and chunk sizes it runs, bounded by the
        // serving geometry, and formatting it anew was host time on every product of every step.
        static NAMES: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<[u64; 8], &'static str>>> = std::sync::OnceLock::new();
        let key = self.identity();
        let mut names = NAMES.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
        names.entry(key).or_insert_with(|| Box::leak(self.describe().into_boxed_str()))
    }

    /// Every field of the product as exact bits: two products are the same product exactly when their identities are
    /// equal (a structure key, with no text made for it).
    pub fn identity(&self) -> [u64; 8] {
        let flags = self.trans_a as u64 | (self.trans_b as u64) << 1 | (self.tf32 as u64) << 2;
        let dtype = |d: LibraryDtype| d as u64;
        [
            flags | dtype(self.a) << 8 | dtype(self.b) << 16 | dtype(self.c) << 24 | (self.batch as u64) << 32,
            self.m as u64 | (self.n as u64) << 32,
            self.k as u64 | (self.lda as u64) << 32,
            self.ldb as u64 | (self.ldc as u64) << 32,
            self.alpha.to_bits() as u64 | (self.beta.to_bits() as u64) << 32,
            self.stride_a as u64,
            self.stride_b as u64,
            self.stride_c as u64,
        ]
    }

    fn describe(&self) -> String {
        format!(
            "library_gemm {}x{}x{} {:?}.{:?}.{:?}{}{}{} b{}",
            self.m,
            self.n,
            self.k,
            self.a,
            self.b,
            self.c,
            if self.trans_a { " tA" } else { "" },
            if self.trans_b { " tB" } else { "" },
            // A binary32 product is a CUDA-core product unless it is allowed to multiply as TF32.
            if self.tf32 { " tf32" } else { "" },
            self.batch
        )
    }
}

/// A provider's own compiled kernel, handed to [`Backend::register_native`] -
/// the wave-2 (native f16, cooperative-matrix, CPU ISA pack) counterpart of
/// the `(name, wgsl_source)` pair every WGSL kernel registers with today.
pub enum NativeSpec {
    /// Pre-compiled SPIR-V (a cooperative-matrix / native-f16 provider's own
    /// pipeline): entry point name and the storage-binding layout it expects,
    /// in bind order.
    SpirV { code: &'static [u8], entry: &'static str, bindings: &'static [BindKind] },
    /// CUDA C++ **source text** (`brain-kernels-cuda`'s registry): the
    /// backend that accepts it compiles it for the compute capability IT
    /// queried from its own device, which is why no architecture is named
    /// here and no pre-compiled image is carried. What a kernel needs of the
    /// architecture-specific target (`sm_90a`) is declared in
    /// [`CudaLaunch::arch`], and the backend resolves it against the device.
    ///
    /// `block_dim` is threads per block, a property of the kernel's own index
    /// arithmetic rather than a tuning knob the backend may change - the same
    /// role WGSL's `@workgroup_size` plays for a catalogue kernel, stated
    /// explicitly because CUDA C++ has no attribute a backend could read it
    /// off.
    Cuda {
        /// The name the kernel's launches are timed and reported under
        /// (`kernels_cuda::CudaKernel::reported` for a registry kernel), so a
        /// profile row and a dispatch record name it the same way.
        name: &'static str,
        src: &'static str,
        entry: &'static str,
        block_dim: u32,
        bindings: &'static [BindKind],
        /// Static `__shared__` bytes the kernel declares, so a backend can
        /// refuse a kernel its device cannot host BEFORE the driver does -
        /// the shared-memory limit is a queried device property, not a
        /// constant anywhere.
        shared_bytes: u32,
        /// The launch contract beyond the above: dynamic shared memory,
        /// cluster dimensions, by-value scalars, arch-specific code.
        launch: CudaLaunch,
    },
    /// A host-native compute path (a CPU ISA-pack provider's own function),
    /// named for diagnostics/profiling only - the backend that accepts this
    /// decides how it actually runs.
    HostFn(&'static str),
}

impl DType {
    /// Bits per element. The single source every other width query derives
    /// from, so a new tier only ever adds one match arm.
    pub const fn bits(self) -> u32 {
        match self {
            DType::F32 => 32,
            DType::F16 | DType::BF16 => 16,
            DType::I8 | DType::Q8K | DType::F8E4M3 | DType::F8E5M2 => 8,
            DType::Q4 | DType::Q4K | DType::NF4 | DType::F4E2M1 | DType::Cq4 => 4,
            DType::Cq3 => 3,
            DType::Cq2 => 2,
        }
    }

    /// Elements packed per 32-bit word - the inverse of [`Self::bits`],
    /// matching how the packed kernels (`matmul_i8*`/`matmul_q4*`) lay
    /// weights out in memory (4 int8 lanes or 8 int4 nibbles per `u32`).
    pub const fn per_word(self) -> u32 {
        32 / self.bits()
    }

    /// Bytes per element on disk/in host memory for this dtype. For `Q4`
    /// this is a rounded-up 1 byte/element: nothing in the engine allocates
    /// a sub-byte host buffer - the packed layout (8 nibbles/`u32`) is a
    /// property of [`Self::per_word`], not of this budgeting number, which
    /// exists for VRAM placement sizing, not physical packing.
    pub const fn bytes(self) -> u64 {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::I8 | DType::Q4 | DType::Q4K | DType::Q8K | DType::NF4 | DType::F4E2M1 | DType::F8E4M3 | DType::F8E5M2 | DType::Cq2 | DType::Cq3 | DType::Cq4 => 1,
        }
    }

    /// The dtype a checkpoint declared as `self` actually executes as on a
    /// device with `numeric` support -- **only ever widens**, never
    /// narrows: there is deliberately no `demote`, so "never auto-quantize
    /// down" is structural rather than a policy a caller could get wrong.
    /// fp32 is the guaranteed ceiling (every device supports it), so this
    /// always returns *some* dtype rather than an `Option`.
    ///
    /// A tier promotes to itself once the device can at least HOLD it
    /// (`f16`/`bf16` fast compute, or their `*_storage` counterpart -
    /// see [`NumericSupport`]'s doc for why storage-only is sufficient
    /// here: placement budgeting only needs "the bytes fit and can be
    /// read back", not a fast compute path) and to `F32` otherwise. `I8`
    /// and `Q4` promote on `int8_dot` (`Q4` is W4A8 - see `model::int4`'s
    /// module doc - so it rides the same int8 activation/dot capability).
    ///
    /// Today every real backend's `NumericSupport` reports every non-fp32
    /// flag `false` (see `crate::gguf`'s `deq_*` family and every model
    /// crate's `from_reader`, which all dequantize to fp32 on load), so
    /// this still returns `F32` for every input in practice - honestly
    /// reflecting that no execution path can compute anything else yet.
    /// The value here is the *placement budgeting* this makes correct now
    /// (a bf16 checkpoint promoted to fp32 costs twice its on-disk bytes); the value
    /// later is that a real f16/bf16/int8/q4 compute path landing cannot
    /// silently mis-budget or mis-execute on a card that lacks it.
    pub fn promote(self, numeric: &NumericSupport) -> DType {
        match self {
            DType::F32 => DType::F32,
            DType::BF16 => {
                if numeric.bf16 || numeric.bf16_storage {
                    DType::BF16
                } else {
                    DType::F32
                }
            }
            DType::F16 => {
                if numeric.f16 || numeric.f16_storage {
                    DType::F16
                } else {
                    DType::F32
                }
            }
            DType::I8 => {
                if numeric.int8_dot {
                    DType::I8
                } else {
                    DType::F32
                }
            }
            DType::Q4 => {
                if numeric.int8_dot {
                    DType::Q4
                } else {
                    DType::F32
                }
            }
            DType::Q4K => {
                if numeric.int8_dot {
                    DType::Q4K
                } else {
                    DType::F32
                }
            }
            DType::Q8K => {
                if numeric.int8_dot {
                    DType::Q8K
                } else {
                    DType::F32
                }
            }
            // NF4 is the float-read frozen-weight tier (QLoRA): the kernel
            // variants decode `NF4_LUT[code] * scale` in plain WGSL integer/
            // select arithmetic and multiply it with f32 activations, so it
            // needs no device capability at all (like the CPU JIT, it runs
            // everywhere). The W4A8 `matmul_q4_gemv_nf4` kernel is a separate,
            // int8-dot-gated path that no `Weight` reaches.
            DType::NF4 => DType::NF4,
            // `F4E2M1` is W4A8, exactly like `Q4` - only the codebook
            // differs, and the lookup happens in the GEMM kernel, not in
            // anything `NumericSupport` gates separately.
            DType::F4E2M1 => {
                if numeric.int8_dot {
                    DType::F4E2M1
                } else {
                    DType::F32
                }
            }
            // M8.6: a STORAGE tier, exactly like `BF16`/`F16` above - gated
            // on `fp8_storage`, never `int8_dot` (these bytes are not int8,
            // and no DP4A dot product is involved in decoding them).
            DType::F8E4M3 => {
                if numeric.fp8_storage {
                    DType::F8E4M3
                } else {
                    DType::F32
                }
            }
            DType::F8E5M2 => {
                if numeric.fp8_storage {
                    DType::F8E5M2
                } else {
                    DType::F32
                }
            }
            // The CQ tiers are float-read like NF4: portable integer decode and f32 arithmetic, no capability.
            DType::Cq2 | DType::Cq3 | DType::Cq4 => self,
        }
    }

    /// The lowercase name every parser/report in the engine already spells
    /// this tier as (`"f32"`, `"bf16"`, `"f16"`, `"i8"`, `"q4"`) - the
    /// canonical string form, so a per-model `--dtype`/env-var parser and a
    /// per-leaf tier policy report both read the same table instead of each
    /// re-inventing one (`wan::dev::WanDtype::parse`/`name` is the copy this
    /// replaces).
    pub const fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::I8 => "i8",
            DType::Q4 => "q4",
            DType::Q4K => "q4k",
            DType::Q8K => "q8k",
            DType::NF4 => "nf4",
            DType::F4E2M1 => "f4e2m1",
            DType::Cq2 => "cq2",
            DType::Cq3 => "cq3",
            DType::Cq4 => "cq4",
            DType::F8E4M3 => "f8e4m3",
            DType::F8E5M2 => "f8e5m2",
        }
    }

    /// [`Self::name`]'s inverse. `None` on anything else - never a silent
    /// default, since a caller mistyping a tier name wants a loud rejection,
    /// not a quiet fp32 fallback.
    pub fn from_name(s: &str) -> Option<DType> {
        match s {
            "f32" => Some(DType::F32),
            "f16" => Some(DType::F16),
            "bf16" => Some(DType::BF16),
            "i8" => Some(DType::I8),
            "q4" => Some(DType::Q4),
            "q4k" => Some(DType::Q4K),
            "q8k" => Some(DType::Q8K),
            "nf4" => Some(DType::NF4),
            "f4e2m1" => Some(DType::F4E2M1),
            "f8e4m3" => Some(DType::F8E4M3),
            "f8e5m2" => Some(DType::F8E5M2),
            "cq2" => Some(DType::Cq2),
            "cq3" => Some(DType::Cq3),
            "cq4" => Some(DType::Cq4),
            _ => None,
        }
    }
}

#[cfg(test)]
mod library_gemm_tests {
    use super::*;

    fn product() -> LibraryGemm {
        LibraryGemm { trans_a: true, trans_b: false, m: 1280, n: 32, k: 1280, lda: 1280, ldb: 1280, ldc: 1280, a: LibraryDtype::Bf16, b: LibraryDtype::Bf16, c: LibraryDtype::F32, alpha: 1.0, beta: 0.0, batch: 1, stride_a: 0, stride_b: 0, stride_c: 0, tf32: false }
    }

    /// A product's identity tells every field apart (a graph keyed on it never replays another product), and its name
    /// is the one text a profile reads, made once however often the product's step is built.
    #[test]
    fn a_products_identity_separates_every_field_and_its_name_is_made_once() {
        let p = product();
        let variants = [
            LibraryGemm { trans_b: true, ..p },
            LibraryGemm { tf32: true, ..p },
            LibraryGemm { m: 1281, ..p },
            LibraryGemm { n: 33, ..p },
            LibraryGemm { k: 1279, ..p },
            LibraryGemm { lda: 1, ..p },
            LibraryGemm { ldb: 1, ..p },
            LibraryGemm { ldc: 1, ..p },
            LibraryGemm { c: LibraryDtype::Bf16, ..p },
            LibraryGemm { alpha: 0.5, ..p },
            LibraryGemm { beta: 1.0, ..p },
            LibraryGemm { batch: 2, ..p },
            LibraryGemm { stride_a: 7, ..p },
            LibraryGemm { stride_b: 7, ..p },
            LibraryGemm { stride_c: 7, ..p },
        ];
        for v in &variants {
            assert_ne!(v.identity(), p.identity(), "{v:?}");
        }
        assert_eq!(p.label(), "library_gemm 1280x32x1280 Bf16.Bf16.F32 tA b1");
        assert!(std::ptr::eq(p.label(), product().label()), "the name is made once");
    }
}

#[cfg(test)]
mod dtype_tests {
    use super::*;

    #[test]
    fn promote_never_narrows_and_always_lands_at_or_above_the_input() {
        let none = NumericSupport::BASELINE;
        let full = NumericSupport {
            f16: true,
            bf16: true,
            f16_storage: true,
            bf16_storage: true,
            fp8_storage: true,
            int8_dot: true,
            ..NumericSupport::BASELINE
        };
        for numeric in [none, full] {
            for dtype in [
                DType::F32,
                DType::F16,
                DType::BF16,
                DType::I8,
                DType::Q4,
                DType::Q4K,
                DType::Q8K,
                DType::NF4,
                DType::F4E2M1,
                DType::F8E4M3,
                DType::F8E5M2,
                DType::Cq2,
                DType::Cq3,
                DType::Cq4,
            ] {
                let promoted = dtype.promote(&numeric);
                assert!(
                    promoted.bytes() >= dtype.bytes(),
                    "{dtype:?} ({} bytes) promoted to {promoted:?} ({} bytes) under {numeric:?} -- narrowed",
                    dtype.bytes(),
                    promoted.bytes()
                );
            }
        }
    }

    /// `promote` never invents a THIRD dtype: for every tier and every
    /// support combination the result is either the requested tier itself
    /// (support present) or `F32` (support absent, the guaranteed ceiling).
    /// This replaces the old `fp32_is_the_guaranteed_ceiling`, which pinned
    /// `promote` as a CONSTANT function (always F32, `numeric` ignored) --
    /// true of the pre-B1 stub, false the moment `promote` actually reads
    /// its argument. Going red here, immediately after `promote`'s body
    /// changed, is the visible moment the policy changes: capability now
    /// really gates the result instead of a doc-comment promising it will
    /// one day.
    #[test]
    fn promote_only_ever_returns_f32_or_the_requested_tier() {
        let full = NumericSupport {
            f16: true,
            bf16: true,
            f16_storage: true,
            bf16_storage: true,
            fp8_storage: true,
            int8_dot: true,
            ..NumericSupport::BASELINE
        };
        for dtype in [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::I8,
            DType::Q4,
            DType::Q4K,
            DType::Q8K,
            DType::NF4,
            DType::F4E2M1,
            DType::F8E4M3,
            DType::F8E5M2,
        ] {
            // Full support: promotes to itself.
            assert_eq!(dtype.promote(&full), dtype, "{dtype:?} with full support must promote to itself");
            // Zero support: promotes to F32 (F32 is already F32), except the
            // capability-free NF4 storage tier (decoded in plain WGSL).
            let want = if dtype == DType::NF4 { DType::NF4 } else { DType::F32 };
            assert_eq!(dtype.promote(&NumericSupport::BASELINE), want, "{dtype:?} with no support must promote to {want:?}");
        }
    }

    /// `NumericSupport::BASELINE` is the zero-support floor every device is
    /// still guaranteed to fall back to for whatever it does NOT report - so
    /// `promote` must always land on `F32` for it, regardless of which tiers
    /// a later phase activates elsewhere. This is no longer a claim about
    /// "every real backend" (see [`promote_reflects_backend_wgpus_real_bf16_storage_flag`]
    /// below for why: B4 is the first phase where that stopped being true) -
    /// it is a claim about the constant itself, which by construction never
    /// changes.
    #[test]
    fn promote_still_yields_f32_for_the_zero_support_baseline() {
        for dtype in [DType::F32, DType::F16, DType::BF16, DType::I8, DType::Q4, DType::Q4K, DType::Q8K] {
            assert_eq!(dtype.promote(&NumericSupport::BASELINE), DType::F32);
        }
    }

    /// B4 flips `backend-wgpu`'s real `NumericSupport.bf16_storage` to `true`
    /// (`kernels::template::dtype_variant`'s `#w=bf16` kernel variants decode
    /// packed bf16 with plain integer/bitcast WGSL - no device feature
    /// needed, so this is a genuine capability, not a marketing flag). Before
    /// this phase, EVERY real `NumericSupport` in the tree reported `bf16`/
    /// `bf16_storage: false`
    /// (`backend-cpu` was already the one exception for STORAGE, per its own
    /// "host RAM holds any byte layout" rationale - a pre-existing fact,
    /// unrelated to and predating this phase's own wgpu change), so
    /// `DType::BF16.promote(..)` returned `F32` for every real backend's caps
    /// in practice. This crate cannot depend on `brain-backend-wgpu` (the
    /// dependency runs the other way - a backend depends on this crate, never
    /// itself), so this test cannot construct the real `WgpuBackend::
    /// query_caps` struct directly; it mirrors that function's exact numeric
    /// literal instead (`int8_dot: true, bf16_storage: true`, everything else
    /// `NumericSupport::BASELINE`) and asserts the real, observable policy
    /// change that literal now causes - `BF16` genuinely promotes to itself
    /// on a real backend's caps, not just "the machinery could do this one
    /// day" (B1's framing, now true for real).
    #[test]
    fn promote_reflects_backend_wgpus_real_bf16_storage_flag() {
        let wgpu_like = NumericSupport { int8_dot: true, bf16_storage: true, ..NumericSupport::BASELINE };
        assert_eq!(
            DType::BF16.promote(&wgpu_like),
            DType::BF16,
            "a real backend with bf16_storage now promotes BF16 to itself, not F32 -- see B4"
        );
        // Untouched by B4: I8/Q4 still promote (int8_dot was already true
        // pre-B4); F16 still demotes to F32 (f16/f16_storage stay false on
        // this backend until B5).
        assert_eq!(DType::I8.promote(&wgpu_like), DType::I8);
        assert_eq!(DType::Q4.promote(&wgpu_like), DType::Q4);
        assert_eq!(
            DType::F16.promote(&wgpu_like),
            DType::F32,
            "f16 storage/compute is not flipped by B4 (that's B5) -- must not promote yet"
        );
    }

    /// M8.6's own version of the B4 test above: `fp8_storage` (NOT
    /// `int8_dot` - E4M3/E5M2 bytes are not int8, no DP4A dot product is
    /// involved) gates `F8E4M3`/`F8E5M2` promotion, and flipping it alone
    /// must not disturb any OTHER tier's promotion policy.
    #[test]
    fn promote_reflects_a_real_backends_fp8_storage_flag() {
        let fp8_capable = NumericSupport { int8_dot: true, fp8_storage: true, ..NumericSupport::BASELINE };
        assert_eq!(DType::F8E4M3.promote(&fp8_capable), DType::F8E4M3);
        assert_eq!(DType::F8E5M2.promote(&fp8_capable), DType::F8E5M2);
        // int8_dot alone (no fp8_storage) must NOT be enough - these are a
        // storage tier, not an int8-activation one.
        let int8_only = NumericSupport { int8_dot: true, ..NumericSupport::BASELINE };
        assert_eq!(
            DType::F8E4M3.promote(&int8_only),
            DType::F32,
            "int8_dot must not itself promote an FP8 storage tier -- that would conflate two unrelated capabilities"
        );
        assert_eq!(DType::F8E5M2.promote(&int8_only), DType::F32);
        // Untouched by fp8_storage: I8/Q4 still promote on int8_dot alone.
        assert_eq!(DType::I8.promote(&int8_only), DType::I8);
        assert_eq!(DType::Q4.promote(&int8_only), DType::Q4);
    }

    #[test]
    fn bytes_matches_element_width() {
        assert_eq!(DType::F32.bytes(), 4);
        assert_eq!(DType::F16.bytes(), 2);
        assert_eq!(DType::BF16.bytes(), 2);
        assert_eq!(DType::I8.bytes(), 1);
        assert_eq!(DType::Q4.bytes(), 1);
        assert_eq!(DType::NF4.bytes(), 1);
        assert_eq!(DType::F4E2M1.bytes(), 1);
        assert_eq!(DType::F8E4M3.bytes(), 1);
        assert_eq!(DType::F8E5M2.bytes(), 1);
    }

    #[test]
    fn bits_and_per_word_agree() {
        assert_eq!(DType::F32.bits(), 32);
        assert_eq!(DType::F32.per_word(), 1);
        assert_eq!(DType::F16.bits(), 16);
        assert_eq!(DType::F16.per_word(), 2);
        assert_eq!(DType::BF16.bits(), 16);
        assert_eq!(DType::BF16.per_word(), 2);
        assert_eq!(DType::I8.bits(), 8);
        assert_eq!(DType::I8.per_word(), 4);
        assert_eq!(DType::Q4.bits(), 4);
        assert_eq!(DType::Q4.per_word(), 8);
        assert_eq!(DType::NF4.bits(), 4);
        assert_eq!(DType::NF4.per_word(), 8);
        assert_eq!(DType::F4E2M1.bits(), 4);
        assert_eq!(DType::F4E2M1.per_word(), 8);
        assert_eq!(DType::F8E4M3.bits(), 8);
        assert_eq!(DType::F8E4M3.per_word(), 4);
        assert_eq!(DType::F8E5M2.bits(), 8);
        assert_eq!(DType::F8E5M2.per_word(), 4);
    }

    #[test]
    fn name_and_from_name_round_trip_every_variant() {
        for dt in [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::I8,
            DType::Q4,
            DType::Q4K,
            DType::Q8K,
            DType::NF4,
            DType::F4E2M1,
            DType::F8E4M3,
            DType::F8E5M2,
        ] {
            assert_eq!(DType::from_name(dt.name()), Some(dt), "{dt:?} did not round-trip through its own name");
        }
    }

    #[test]
    fn from_name_rejects_an_unknown_string_rather_than_defaulting() {
        assert_eq!(DType::from_name("fp32"), None, "must not silently accept a near-miss");
        assert_eq!(DType::from_name(""), None);
        assert_eq!(DType::from_name("Q4"), None, "case must match exactly, not fold");
    }
}

/// What the device can actually do. Filled once at backend construction,
/// cached on the backend, exposed via [`Backend::caps`].
#[derive(Clone, Debug)]
pub struct DeviceCaps {
    pub class: DeviceClass,
    /// SMs / CUs / cores. `None` where the API does not expose it (wgpu).
    pub compute_units: Option<u32>,
    /// Largest `@workgroup_size` a kernel may declare on this device.
    pub max_workgroup_size: u32,
    /// Workgroup (shared) memory per workgroup, bytes.
    pub workgroup_mem_bytes: u32,
    /// Workgroup memory one workgroup may use when its kernel opts in to more than [`Self::workgroup_mem_bytes`]
    /// (CUDA's dynamic shared memory opt-in), bytes; equal to it where there is no such opt-in.
    pub workgroup_mem_opt_in_bytes: u32,
    /// SIMD/subgroup width. `None` = not exposed (the WebGPU baseline).
    pub subgroup_size: Option<u32>,
    /// No host<->device copy cost (integrated GPUs, CPU).
    pub unified_memory: bool,
    /// Kernels that stage partial sums in workgroup memory behind a
    /// `workgroupBarrier()` execute *correctly* on this device. True on every
    /// real GPU path; false on the CPU JIT, whose split-at-barrier execution
    /// model mis-executes the decode-regime reduction kernels (its native
    /// fast paths own that regime instead). A selector must not choose a
    /// cooperative variant where this is false - that is a correctness gate,
    /// not a tuning preference.
    pub workgroup_reductions: bool,
    /// Peak memory bandwidth, GB/s. `None` = unknown.
    ///
    /// No graphics/compute API reports this, so it is filled by *measurement*
    /// (`gpu_core::roof`), not by a query - and it stays `None` until something
    /// measures it. It is the denominator every memory-bound kernel is judged
    /// against; reporting a memory-bound kernel as a FLOP rate is meaningless.
    pub peak_bandwidth_gbs: Option<f32>,
    /// Peak fp32 arithmetic rate, GFLOP/s. `None` = unknown.
    ///
    /// Same rule as [`Self::peak_bandwidth_gbs`]: measured, never queried and
    /// never derived from a marketing figure. Together the two are the roofline
    /// this engine's kernels are graded on, and having them here - rather than
    /// as a `PEAK_TFLOPS` literal in each bench - is what makes a "% of peak"
    /// claim a statement about *the device that ran*, on any hardware.
    pub peak_gflops: Option<f32>,
    /// The backward-compatible flattened view of [`Self::arch`] - see
    /// [`crate::arch::ArchDesc::numeric_view`]. A backend must never
    /// construct this by hand; it is always `arch.numeric_view()`.
    pub numeric: NumericSupport,
    /// What this device's arithmetic actually is, per [`DType`] tier - the
    /// seam a selector should read going forward. [`Self::numeric`] is
    /// derived from this, once, by [`crate::arch::ArchDesc::numeric_view`].
    pub arch: crate::arch::ArchDesc,
}

impl DeviceCaps {
    /// Where a kernel sits relative to the ridge point, given the work it did.
    ///
    /// The ridge is `peak_gflops / peak_bandwidth_gbs` FLOP/byte: below it a
    /// kernel cannot be compute-bound however it is tiled, above it bandwidth
    /// cannot be the limit. `None` when either roof is unmeasured - an
    /// unknown capability is never assumed present.
    pub fn ridge_flops_per_byte(&self) -> Option<f32> {
        match (self.peak_gflops, self.peak_bandwidth_gbs) {
            (Some(f), Some(b)) if b > 0.0 => Some(f / b),
            _ => None,
        }
    }
}

impl DeviceCaps {
    /// The WebGPU-guaranteed floor for `class`: conservative limits, fp32
    /// only, nothing assumed. What a consumer gets when a backend knows
    /// nothing better.
    pub fn portable_baseline(class: DeviceClass) -> DeviceCaps {
        DeviceCaps {
            class,
            compute_units: None,
            // The engine's own invariants: kernels declare at most
            // @workgroup_size(256) and stage at most 16 KiB (the downlevel
            // default) unless the adapter reports more.
            max_workgroup_size: 256,
            workgroup_mem_bytes: 16 * 1024,
            workgroup_mem_opt_in_bytes: 16 * 1024,
            subgroup_size: None,
            unified_memory: false,
            // WebGPU-conformant devices execute workgroup barriers correctly —
            // this is part of the floor, not an extension.
            workgroup_reductions: true,
            peak_bandwidth_gbs: None,
            peak_gflops: None,
            numeric: NumericSupport::BASELINE,
            arch: crate::arch::ArchDesc::default(),
        }
    }
}

/// Stable identity of one physical GPU, established by the canonical device
/// registry (`gpu_core::devices`) and consumed by backends to select the same
/// card by *identity*, never by enumeration position or a process-global env
/// var. Identity key priority: PCI bus id (stable across boots and shared with
/// NVML/nvidia-smi) → Vulkan `deviceUUID` (== the NVML GPU UUID on NVIDIA) →
/// `(vendor:device, ordinal)` where `ordinal` counts devices with the same
/// vendor:device pair in `vkEnumeratePhysicalDevices` order (the tiebreaker for
/// identical twins when neither PCI nor UUID is available).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuIdentity {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    /// `VkPhysicalDeviceIDProperties::deviceUUID` (Vulkan 1.1 core).
    pub uuid: Option<[u8; 16]>,
    /// `"domain:bus:device.function"` lowercase hex (`VK_EXT_pci_bus_info`).
    pub pci_bus: Option<String>,
    /// Ordinal within this identity's `(vendor_id, device_id)` pair, in the
    /// source enumeration order.
    pub ordinal: usize,
    /// Largest DEVICE_LOCAL heap, bytes (0 = unknown).
    pub vram_bytes: u64,
    pub class: DeviceClass,
}

impl GpuIdentity {
    /// Whether `other` names the same physical card, using the strongest key
    /// both sides carry: UUID, else PCI bus, else (vendor, device, ordinal).
    pub fn same_device(&self, other: &GpuIdentity) -> bool {
        if let (Some(a), Some(b)) = (self.uuid, other.uuid) {
            return a == b;
        }
        if let (Some(a), Some(b)) = (&self.pci_bus, &other.pci_bus) {
            return a == b;
        }
        self.vendor_id == other.vendor_id
            && self.device_id == other.device_id
            && self.ordinal == other.ordinal
    }
}

/// Backend-neutral buffer usage flags. Mirrors the subset of `wgpu::BufferUsages`
/// the kernels need; the wgpu backend maps it back to `wgpu::BufferUsages`, the
/// CPU backend ignores it (all allocations are plain host memory).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct BufUsage(pub u32);

impl BufUsage {
    pub const STORAGE: BufUsage = BufUsage(1);
    pub const COPY_DST: BufUsage = BufUsage(2);
    pub const COPY_SRC: BufUsage = BufUsage(4);
    pub const UNIFORM: BufUsage = BufUsage(8);
    pub fn contains(self, other: BufUsage) -> bool {
        self.0 & other.0 == other.0
    }
}

impl std::ops::BitOr for BufUsage {
    type Output = BufUsage;
    fn bitor(self, rhs: BufUsage) -> BufUsage {
        BufUsage(self.0 | rhs.0)
    }
}

/// An opaque device buffer on whichever backend created it. Model code holds
/// these and passes `&DeviceBuffer` to the dispatch methods without knowing the
/// backend; the backend downcasts back to its native buffer type. Cloning is
/// cheap (an `Arc` bump) and aliases the same underlying buffer - every backend's
/// native buffer is already reference-counted or a no-op-drop handle.
#[derive(Clone)]
pub struct DeviceBuffer(Arc<Erased>);

impl DeviceBuffer {
    /// Wrap a backend-native buffer.
    pub fn new<T: Any + ThreadSafe>(inner: T) -> DeviceBuffer {
        DeviceBuffer(Arc::new(inner))
    }
    /// Identity of the underlying allocation. Two `DeviceBuffer`s alias the
    /// same memory iff their ids are equal (clones share one `Arc`).
    pub fn alloc_id(&self) -> *const () {
        Arc::as_ptr(&self.0) as *const ()
    }
    /// True when this handle is the ONLY one that reaches the allocation.
    ///
    /// This is the check a scratch pool needs before it hands a buffer out a
    /// second time: clones alias (see [`Self::alloc_id`]), so this answers
    /// "does any caller still name this allocation".
    ///
    /// Read it narrowly - it is a statement about `DeviceBuffer` handles and
    /// nothing else. A recorded [`Step`] does NOT hold one (a backend's step
    /// keeps the native buffer alive by its own path), so this says nothing
    /// about whether a submitted dispatch is still reading the buffer; a pool
    /// still has to establish that by draining its queue. See
    /// `gpu_core::scratch` for the full argument that combination makes.
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(&self.0) == 1
    }
    /// Recover the native buffer. Panics on a backend mismatch (a buffer from one
    /// backend handed to another) - the same fail-fast the enum dispatch had.
    pub fn downcast_ref<T: Any>(&self) -> &T {
        self.0
            .downcast_ref::<T>()
            .expect("DeviceBuffer/backend mismatch")
    }
    /// [`Self::downcast_ref`] for a caller that handles a buffer from another backend: `None` instead of a panic.
    pub fn try_downcast_ref<T: Any>(&self) -> Option<&T> {
        self.0.downcast_ref::<T>()
    }
}

/// Backend-neutral record of WHAT a dispatch computes: the kernel slot it runs
/// and the uniform params it was recorded with. Attached by the `gpu_core`
/// facade at `step*` time, so cost accounting (offline `cost_of`, online
/// per-submit counters) never reaches into a backend's native dispatch record.
/// `params` is `None` for a `step_buf` dispatch whose caller did not supply a
/// shape hint - `step_buf`'s uniform lives in a caller-owned buffer whose
/// contents the facade cannot see on its own. `step_buf_shaped` callers get
/// `Some` here, the same as `step`/`step_sliced`.
#[derive(Clone, Debug)]
pub struct StepMeta {
    /// Index into the `(name, wgsl)` kernel set the device was built with.
    pub kernel: usize,
    /// The `params` slice as recorded, or `None` (`step_buf`).
    pub params: Option<Vec<u32>>,
    /// Dispatch thread count.
    pub threads: u32,
}

/// One dispatch of a portable (WGSL catalogue) kernel, named rather than
/// indexed: a kernel a provider replaces need not be registered on the handle
/// that runs the replacement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortableDispatch {
    /// The catalogue name of the kernel.
    pub kernel: std::borrow::Cow<'static, str>,
    /// Its uniform params, in the kernel's own `Params` layout.
    pub params: Vec<u32>,
    /// Its dispatch thread count.
    pub threads: u32,
}

/// Backend-neutral record of a step a provider built in place of portable work
/// (a native CUDA kernel, a vendor-library GEMM, a cooperative-matrix or CPU
/// ISA pack). Such a step runs no catalogue kernel, so it carries no
/// [`StepMeta`]; this record keeps the two facts apart that a portable step
/// holds in one: what physically runs, and what work it does.
#[derive(Clone, Debug)]
pub struct Lowering {
    /// The name the step's launches are timed and reported under.
    pub physical: std::borrow::Cow<'static, str>,
    /// The portable dispatches whose result this step computes: what it is
    /// priced as. Empty for a step that serves an operation priced on a sibling
    /// step, or that the portable path has no counterpart for (a cast, a
    /// quantize, a scale reduction): it costs nothing and is still accounted.
    /// `None` until the site that knows which portable work the step replaces
    /// says so ([`Step::priced_as`]): what ran is named, its cost is unknown.
    pub portable: Option<Vec<PortableDispatch>>,
}

impl Lowering {
    /// A step that runs `physical` and replaces the portable `work`.
    pub fn priced(physical: impl Into<std::borrow::Cow<'static, str>>, work: Vec<PortableDispatch>) -> Lowering {
        Lowering { physical: physical.into(), portable: Some(work) }
    }
    /// A step that runs `physical` in support of an operation priced on
    /// another step, or with no portable counterpart: zero cost, accounted.
    pub fn helper(physical: impl Into<std::borrow::Cow<'static, str>>) -> Lowering {
        Lowering::priced(physical, Vec::new())
    }
    /// A step that runs `physical`, its portable work not yet stated.
    pub fn unpriced(physical: impl Into<std::borrow::Cow<'static, str>>) -> Lowering {
        Lowering { physical: physical.into(), portable: None }
    }
}

/// An opaque recorded program: a run of submissions frozen at their current
/// parameters by [`Backend::freeze`] and launched with [`Backend::launch_program`]
/// for the price of one driver call. Tagged by the backend that built it, like
/// [`Step`]; it holds every device allocation it names alive.
#[derive(Clone)]
pub struct Program {
    inner: Arc<Erased>,
}

impl Program {
    /// Wrap a backend-native program.
    pub fn new<T: Any + ThreadSafe>(inner: T) -> Program {
        Program { inner: Arc::new(inner) }
    }
    /// Recover the native program. Panics on a backend mismatch.
    pub fn downcast_ref<T: Any>(&self) -> &T {
        self.inner.downcast_ref::<T>().expect("Program/backend mismatch")
    }
}

/// An opaque recorded dispatch, tagged by the backend that built it. Held by
/// callers between `step*` and `submit`; `submit` downcasts it back.
#[derive(Clone)]
pub struct Step {
    inner: Arc<Erased>,
    meta: Option<Arc<StepMeta>>,
    lowering: Option<Arc<Lowering>>,
}

impl Step {
    /// Wrap a backend-native dispatch record.
    pub fn new<T: Any + ThreadSafe>(inner: T) -> Step {
        Step { inner: Arc::new(inner), meta: None, lowering: None }
    }
    /// Attach the neutral dispatch record (facade `step*` does this; backends
    /// never need to).
    pub fn with_meta(mut self, meta: StepMeta) -> Step {
        self.meta = Some(Arc::new(meta));
        self
    }
    /// The neutral dispatch record, if the step came through the facade.
    pub fn meta(&self) -> Option<&StepMeta> {
        self.meta.as_deref()
    }
    /// Record what a provider-built step runs and what it computes (the site
    /// that replaced portable work does this; backends never need to).
    pub fn with_lowering(mut self, lowering: Lowering) -> Step {
        self.lowering = Some(Arc::new(lowering));
        self
    }
    /// The provider record, if one was attached.
    pub fn lowering(&self) -> Option<&Lowering> {
        self.lowering.as_deref()
    }
    /// State the portable work an unpriced provider step replaces, keeping the
    /// name of what runs. `None` when the step has no [`Lowering`] or is
    /// already priced: a cost is stated once, by the one site that knows it.
    pub fn priced_as(&self, work: Vec<PortableDispatch>) -> Option<Step> {
        let l = self.lowering().filter(|l| l.portable.is_none())?;
        Some(self.clone().with_lowering(Lowering::priced(l.physical.clone(), work)))
    }
    /// Recover the native dispatch record. Panics on a backend mismatch.
    pub fn downcast_ref<T: Any>(&self) -> &T {
        self.inner.downcast_ref::<T>().expect("Step/backend mismatch")
    }
}

/// The eager, per-step compute device. Implemented by wgpu, the native CPU JIT,
/// and native Vulkan. All methods take `&self` and use only neutral handle types,
/// so `dyn Backend` is object-safe and the facade is a trivial forwarder.
///
/// `read`/`poll_wait` are native-only: on wasm the browser drives the device via
/// its event loop (no blocking poll) and read-back is async, handled by the
/// wgpu backend's inherent `read_async` rather than a trait method. The trait is
/// `Send + Sync` on native (backends run across threads); on wasm it is not,
/// because WebGPU handles are single-threaded (see the `Erased`/`ThreadSafe`
/// note above).
#[cfg(not(target_arch = "wasm32"))]
pub trait Backend: Send + Sync {
    /// Allocate `n` f32 words of zeroed device storage.
    fn storage(&self, n: u64) -> DeviceBuffer;
    /// Allocate `n` f32 words of device storage with UNSPECIFIED contents, for a buffer whose every
    /// word a kernel writes before anything reads it. A backend that can skip the clear does (the CUDA
    /// backend, which otherwise enqueues a memset per allocation); the default is the zeroed
    /// [`Self::storage`], so a backend without the optimisation is simply correct.
    fn storage_uninit(&self, n: u64) -> DeviceBuffer {
        self.storage(n)
    }
    /// Allocate device storage initialised from host `data`.
    fn storage_init(&self, name: &str, data: &[f32]) -> DeviceBuffer;
    /// Allocate a buffer of `size` bytes with the given usage.
    fn buffer(&self, label: &str, size: u64, usage: BufUsage) -> DeviceBuffer;
    /// A writable uniform buffer sized for `len` u32s, updated later via `write`.
    fn uniform_dynamic(&self, len: usize) -> DeviceBuffer;
    /// Overwrite `buf`'s contents with host `data` (after prior compute completes).
    fn write(&self, buf: &DeviceBuffer, data: &[u32]);
    /// Overwrite `buf` starting at `offset_words` (u32 words from the buffer's
    /// start) with host `data`. Native-only, like `read`/`poll_wait` below: it
    /// exists so a large host upload (an importer streaming multi-GB weight
    /// tensors) can be split into bounded chunks instead of one `write` call
    /// sized to the whole tensor - on this engine's non-ReBAR discrete GPUs,
    /// wgpu's internal write-staging allocation is kept (not freed) for reuse
    /// and sized to the largest single write ever issued, so one giant `write`
    /// per tensor leaves a same-size staging buffer permanently resident
    /// (measured: exactly double the logical size, see
    /// `crates/gpu-core/tests/it/vram_overhead.rs`).
    /// Chunking through this method instead caps that resident staging cost at
    /// the chunk size, regardless of tensor count or size.
    fn write_at(&self, buf: &DeviceBuffer, offset_words: u64, data: &[u32]);
    /// Give this handle a bounded staging ring of `bytes` for [`Self::write_bytes_at`]: page-locked host memory
    /// the writes are copied through and uploaded from asynchronously, on this handle's own stream.
    ///
    /// Returns whether the backend stages writes at all (`Ok(false)`: [`Self::write_bytes_at`] stays a plain
    /// synchronous write, which is always correct) and an error when `bytes` cannot hold one slot. The ring is
    /// the ONLY host memory this adds, so the caller accounts `bytes` against its pinned budget.
    fn enable_staged_writes(&self, bytes: u64) -> Result<bool, String> {
        let _ = bytes;
        Ok(false)
    }
    /// [`Self::write_at`] for little-endian bytes (`data.len()` a multiple of 4). With staging enabled the call
    /// returns once `data` is copied into the ring - the upload itself overlaps whatever the caller does next,
    /// and other handles' kernels - and the written buffer must not be used by another handle before
    /// [`Self::flush_writes`] names it. Without staging it is a synchronous write.
    ///
    /// # Panics
    /// If `data.len()` is not a multiple of 4 or the range lies outside `buf`.
    fn write_bytes_at(&self, buf: &DeviceBuffer, offset_words: u64, data: &[u8]) {
        assert!(data.len().is_multiple_of(4), "write_bytes_at: {} bytes is not a whole number of words", data.len());
        // Bounded conversion scratch: a multi-gigabyte write must not allocate a multi-gigabyte `Vec<u32>`.
        const CHUNK_WORDS: usize = 1 << 18;
        for (i, chunk) in data.chunks(CHUNK_WORDS * 4).enumerate() {
            let words: Vec<u32> = chunk.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            self.write_at(buf, offset_words + (i * CHUNK_WORDS) as u64, &words);
        }
    }
    /// Order every [`Self::write_bytes_at`] to `bufs` so far before any other handle's later use of them. A
    /// no-op where the writes were synchronous.
    fn flush_writes(&self, bufs: &[&DeviceBuffer]) {
        let _ = bufs;
    }
    /// A second handle on this device, like [`Self::share`], whose work the device runs AHEAD of other
    /// handles' whenever both have work ready: the lane a latency-bound loop (a decode step) uses while a
    /// throughput-bound one (a prefill) keeps the device busy. `None` where the backend cannot prioritise.
    fn share_urgent(&self) -> Option<Box<dyn Backend>> {
        None
    }
    /// Whether everything submitted on this handle has finished, without waiting where the backend can tell.
    /// A backend that cannot ask waits, and answers `true`.
    fn is_idle(&self) -> bool {
        self.poll_wait();
        true
    }
    /// Declare that the handles using `buf` from now on touch DISJOINT parts of it - a KV pool or a
    /// recurrent-state pool whose rows belong to different sequences, written by a decode stream and a prefill
    /// stream at once - so no use of it is ordered against another handle's. Everything already pending on it
    /// completes first. The caller owns the disjointness: two handles touching the same rows race. A no-op where
    /// handles cannot overlap.
    fn share_rows(&self, buf: &DeviceBuffer) {
        let _ = buf;
    }
    /// Compile every registered kernel now. Registering a kernel set compiles nothing (each kernel is compiled on its
    /// first dispatch, once); this is the warm-up a caller runs when no dispatch may compile - a server loading a
    /// model it is about to serve, a gate that every kernel compiles. `Err` names each kernel that does not.
    fn compile_all(&self) -> Result<(), String>;
    /// Record a dispatch with a fresh single-use uniform buffer.
    fn step(&self, kind: usize, bufs: &[&DeviceBuffer], params: &[u32], threads: u32) -> Step;
    /// Record a dispatch where each buffer binds the sub-range `offsets[i]`.
    fn step_sliced(
        &self,
        kind: usize,
        bufs: &[&DeviceBuffer],
        offsets: &[(u64, u64)],
        params: &[u32],
        threads: u32,
    ) -> Step;
    /// Record a dispatch around an already-allocated uniform buffer.
    fn step_buf(&self, kind: usize, ubuf: &DeviceBuffer, bufs: &[&DeviceBuffer], threads: u32) -> Step;
    /// Clear the given buffers, then run all recorded steps.
    fn submit(&self, clears: &[&DeviceBuffer], steps: &[Step]);
    /// Block, copy `buf` back to the host, and return it as f32.
    fn read(&self, buf: &DeviceBuffer, n: usize) -> Vec<f32>;
    /// Block and copy words `[offset_words, offset_words + out.len())` of `buf` into `out`: the form a caller that
    /// walks a large buffer in tiles uses, into one warm host buffer instead of a fresh allocation per tile. The
    /// default reads the prefix up to the range; a backend that can copy a sub-range directly overrides it.
    fn read_into(&self, buf: &DeviceBuffer, offset_words: u64, out: &mut [f32]) {
        let start = offset_words as usize;
        out.copy_from_slice(&self.read(buf, start + out.len())[start..]);
    }
    /// Whether [`Self::read_into`] copies only the range asked for. A caller that reads a large buffer tile by tile
    /// then pays for each tile once; where this is `false` (the default) each tile read costs the buffer's prefix, and
    /// the caller reads the buffer whole instead.
    fn reads_ranges(&self) -> bool {
        false
    }
    /// Block until all submitted device work has completed.
    fn poll_wait(&self);
    /// Wait for all submitted device work to complete, but give up after
    /// `timeout` rather than blocking forever. Returns `true` if everything
    /// completed within the budget, `false` on timeout.
    ///
    /// Exists because `poll_wait` has no way to bound a stall: a device that
    /// stops responding mid-dispatch (observed on an Intel Arc iGPU under
    /// severe, unpredictable thermal/power throttling - the same code produced
    /// a clean pass and a stall two orders of magnitude longer back to back)
    /// hangs the
    /// calling thread indefinitely with no recourse. A self-calibrating loop like
    /// `gpu_core::roof`'s can use this to abandon a stalled measurement and
    /// report "unmeasurable" instead of hanging the whole process.
    ///
    /// **On `false` (timeout), the backend's completion state for the timed-
    /// out work is UNKNOWN - it may finish later, on its own schedule.** A
    /// caller MUST NOT reuse buffers, descriptor sets, or any other resource
    /// that timed-out work might still be writing to; treat the whole
    /// device/backend handle as unsafe to continue timing precisely and
    /// either drop it or fall back to the unbounded `poll_wait` before doing
    /// anything else with it. This is why the default implementation below
    /// (inherited by any backend that does not override it) simply calls the
    /// normal blocking `poll_wait` and always returns `true` - that is
    /// exactly as safe as today's behaviour, at the cost of not actually
    /// bounding anything. Only override this where the backend's own API can
    /// honestly report "timed out, nothing was disturbed" (see
    /// `backend-wgpu`, which uses `wgpu::PollType::Wait`'s native timeout).
    /// `backend-vulkan` does NOT override this: its resource recycling is
    /// only sound once a fence wait OR a confirmed timeline-semaphore value
    /// has *actually* proven the work idle (`crates/backend-vulkan/src/lib.rs`'s
    /// `retire_batch` doc), and a timed-out `vkWaitForFences`/`vkWaitSemaphores`
    /// leaves that unproven - threading a bound through it safely needs a
    /// real design pass, filed as a follow-up rather than risked here.
    fn poll_wait_timeout(&self, _timeout: std::time::Duration) -> bool {
        self.poll_wait();
        true
    }
    /// Send recorded-but-unsubmitted work to the device WITHOUT waiting for
    /// completion - the frame-pipelining hook: start the device on frame n,
    /// overlap the host's preprocessing of frame n+1, synchronise at the next
    /// `read`. Backends that execute eagerly at `submit` (CPU) have nothing
    /// pending, so the default no-op is correct for them.
    fn flush(&self) {}
    /// Open a **pass**: a bracketed run of submissions that repeats, shape for
    /// shape, from one iteration of a loop to the next - a decode step is the
    /// case this exists for.
    ///
    /// A backend that benefits may hold the submissions made until the pass
    /// ends and issue them as ONE, so that a pass built of many small,
    /// pairwise-different submissions can still be recorded whole and replayed.
    /// Program order is the contract: anything that observes or changes device
    /// state (`read`, `write`, `poll_wait`, a submission with `clears`) acts
    /// as if every earlier submission had already run. A backend that gains
    /// nothing from the grouping keeps this default no-op. Passes nest by
    /// counting; only the outermost [`Self::end_pass`] issues the work.
    fn begin_pass(&self) {}
    /// Close the pass opened by [`Self::begin_pass`], issuing anything the
    /// backend held for it. Does not wait for the device.
    fn end_pass(&self) {}
    /// Bytes currently buried (dropped by their Rust owner, not yet actually
    /// freed on-device) by a backend whose reclaim is deferred - 0 for every
    /// backend that reclaims eagerly at drop (the default is correct there,
    /// not just a placeholder). Test-observability for the deferred-reclaim
    /// accounting `flush`'s doc describes: a caller that isn't calling it
    /// often enough leaves this growing unboundedly instead of staying
    /// bounded, which is straightforward to assert on but invisible from the
    /// public alloc/free API alone.
    fn buried_bytes(&self) -> u64 {
        0
    }
    /// Total queue submissions (each a blocking submit + fence wait) since
    /// construction - 0 for every backend that doesn't count (the default is
    /// correct there too: an eager/CPU backend has no separate "submit"
    /// step). Test-observability for batching contracts: a caller that
    /// forces a submit far more (or less) often than intended shows up here
    /// without needing to measure wall-clock time.
    fn queue_submits(&self) -> u64 {
        0
    }
    /// Count of actual deferred-reclaim events (a batch of buried buffers
    /// genuinely freed) since construction - 0 on every backend that
    /// reclaims eagerly. Unlike `queue_submits`, NOT inflated by one-off
    /// staging submits, so it isolates deferred-reclaim activity
    /// specifically - see `vulkan::context::VkContext::reclaim_event_count`'s
    /// doc for why that distinction matters.
    fn reclaim_event_count(&self) -> u64 {
        0
    }
    /// The largest a single storage-buffer binding may be on this device, in
    /// bytes - the hardware limit a kernel's biggest buffer must fit under.
    /// Card-dependent (wgpu reports the adapter's value); the default is the
    /// common ~2 GiB so callers that never query a real device stay conservative.
    /// A second handle onto the **same** device: same queue and compiled
    /// pipelines, its own command stream. `None` when the backend cannot share
    /// (the caller then builds a fresh device, which is correct, just not free).
    ///
    /// Exists because building a device is expensive and several concurrent
    /// devices on one physical card are hostile to the driver, so a process
    /// running many models wants one device and many handles.
    /// Which execution backend this is: `"wgpu" | "cpu" | "vulkan"`. Kernel
    /// selection needs it - e.g. the decode-regime workgroup kernels help every
    /// GPU but are mis-executed by the CPU JIT's barrier-split model (and the
    /// CPU backend has its own native fast paths), so they are gated off there.
    fn kind(&self) -> &'static str;

    fn share(&self) -> Option<Box<dyn Backend>> {
        None
    }

    /// A weak handle onto this backend's shared device state, for pools and
    /// fixtures that must NOT keep the device alive: a device should die with
    /// its last real handle (an orderly, in-process `vkDestroyDevice`), never
    /// at process exit - a device torn down during exit crashes the NVIDIA
    /// driver's worker threads. `None` when the backend has no shared state.
    fn downgrade(&self) -> Option<Box<dyn WeakBackend>> {
        None
    }

    /// A backend for a **different kernel set** on the **same device** - the
    /// multi-model form of [`Backend::share`]. One process serving N models
    /// wants one device carrying N pipeline sets, not N devices: many
    /// concurrent devices on one card is both slow (a full device init each)
    /// and hazardous (it deadlocked the test suite). `None` when the backend
    /// has no shareable device; the caller then builds a fresh backend.
    fn new_like(&self, _kernels: &[(&str, &str)]) -> Option<Box<dyn Backend>> {
        None
    }

    fn max_storage_binding_bytes(&self) -> u64 {
        2 * 1024 * 1024 * 1024 - 1
    }

    /// The largest binding, in bytes, of an array whose elements are 4 bytes
    /// (`array<f32>`, `array<u32>`): what a kernel indexing by `u32` ELEMENT
    /// reaches. [`Self::max_storage_binding_bytes`] must hold for any element
    /// type, down to one byte, so it can be a quarter of this; a backend that
    /// addresses in 64 bits overrides this with the larger figure. Buffers of
    /// words (gradient records, sort keys, scan scratch) size against this
    /// one.
    fn max_word_binding_bytes(&self) -> u64 {
        self.max_storage_binding_bytes()
    }

    /// Whether binding a buffer past [`Self::max_word_binding_bytes`] whole is refused by the device: a driver that
    /// validates every bind group (wgpu, Vulkan) faults the device on one. A backend that hands its kernels raw
    /// pointers and validates no binding answers `false`; its declared limits then size tiles, not what a kernel may
    /// bind. The default is the validating answer.
    fn enforces_binding_limit(&self) -> bool {
        true
    }

    /// The largest SINGLE allocation this device will accept, in bytes - a
    /// different ceiling from [`Self::max_storage_binding_bytes`] and usually
    /// the larger of the two: a buffer may legally be bigger than any one
    /// binding into it (a caller then binds sub-ranges, see
    /// [`Self::step_sliced`]).
    ///
    /// Both are properties of the driver/API and must be READ, never assumed:
    /// on a Vulkan/wgpu backend the buffer ceiling comes from the driver's own
    /// `maxMemoryAllocationSize` while the binding ceiling is wgpu's `i32`
    /// clamp on `maxStorageBufferRange`, and the two differ by 2x on the same
    /// card. The default is "no ceiling this API can express" - correct for a
    /// host backend, whose only limit is the allocator's.
    fn max_buffer_bytes(&self) -> u64 {
        u64::MAX
    }

    /// The device's memory limits as four separate answers - see
    /// [`MemoryLimits`]. The default derives all four from
    /// [`Self::max_storage_binding_bytes`] and [`Self::max_buffer_bytes`], which
    /// is what every backend that does not tell them apart meant by them, so a
    /// backend only overrides this when it can answer the questions separately.
    fn memory_limits(&self) -> MemoryLimits {
        MemoryLimits::uniform(self.max_storage_binding_bytes(), self.max_buffer_bytes())
    }

    /// What the driver says about sharing memory between host and device - see
    /// [`PlacementFacts`]. Asked once at construction. The default is "nothing
    /// is shared", which is what a backend that does not ask means.
    fn placement_facts(&self) -> PlacementFacts {
        PlacementFacts::NONE
    }

    /// A zero-filled buffer of `size` bytes under an explicit placement
    /// [`AllocPolicy`]. [`AllocPolicy::Device`] is [`Self::buffer`]; the others
    /// are opt-in and never chosen by the engine for weights or hot buffers. A
    /// policy the backend cannot honour is an `Err`, never a silent device
    /// allocation.
    fn alloc_placed(&self, label: &str, size: u64, policy: AllocPolicy) -> Result<DeviceBuffer, String> {
        match policy {
            AllocPolicy::Device => Ok(self.buffer(label, size, BufUsage(BufUsage::STORAGE.0 | BufUsage::COPY_SRC.0 | BufUsage::COPY_DST.0))),
            other => Err(format!("{} backend does not support {other:?} allocations", self.kind())),
        }
    }

    /// The granule of this backend's sparse buffers ([`Self::alloc_sparse`]): backing memory is attached and taken
    /// back in whole granules. `None` where the backend has no sparse buffers.
    fn sparse_granule(&self) -> Option<u64> {
        None
    }

    /// A buffer of `bytes` (rounded up to the granule) whose address range is reserved but backed by no memory:
    /// [`Self::back_sparse`] attaches memory to granules of it and [`Self::unback_sparse`] takes it back. A kernel
    /// that touches an unbacked granule faults, so the caller backs every granule a dispatch can reach first.
    /// Backing memory comes from the device when it is attached and returns to it when it is taken back, so
    /// sparse buffers that are never all backed at once share the memory between them. A newly backed granule
    /// reads as zero. The address of a granule never changes, so a recorded program naming the buffer stays valid.
    /// An `Err` where the backend has none.
    fn alloc_sparse(&self, label: &str, bytes: u64) -> Result<DeviceBuffer, String> {
        let _ = bytes;
        Err(format!("{} backend does not support sparse buffers ({label})", self.kind()))
    }

    /// Attach memory to the granules `first .. first + count` of a sparse buffer; granules already backed are left
    /// alone. Returns how many were newly backed.
    fn back_sparse(&self, buf: &DeviceBuffer, first: u64, count: u64) -> Result<u64, String> {
        let _ = (buf, first, count);
        Err(format!("{} backend does not support sparse buffers", self.kind()))
    }

    /// Take the memory back from granules `first .. first + count` of a sparse buffer once the work queued on it has
    /// finished; granules not backed are left alone. Returns how many were newly unbacked.
    fn unback_sparse(&self, buf: &DeviceBuffer, first: u64, count: u64) -> Result<u64, String> {
        let _ = (buf, first, count);
        Err(format!("{} backend does not support sparse buffers", self.kind()))
    }

    /// Move `[offset_bytes, offset_bytes + bytes)` of a managed or system
    /// buffer toward `target`, ordered on the backend's stream. An `Err` where
    /// the backend has no such operation or the buffer is not placed memory.
    fn prefetch(&self, _buf: &DeviceBuffer, _offset_bytes: u64, _bytes: u64, _target: PrefetchTarget) -> Result<(), String> {
        Err(format!("{} backend does not support prefetch", self.kind()))
    }

    /// Advise the driver about a managed or system buffer - see [`MemAdvice`].
    fn advise(&self, _buf: &DeviceBuffer, _advice: MemAdvice) -> Result<(), String> {
        Err(format!("{} backend does not support memory advice", self.kind()))
    }

    /// Bytes of device memory whose last host handle has been DROPPED but
    /// which the driver has not been told it may reclaim yet - i.e. what a
    /// [`Self::poll_wait`] would hand back right now.
    ///
    /// Non-zero only on backends that defer reclaim to a completed poll
    /// (`backend-wgpu`); the default `0` is the honest answer for a backend
    /// that frees on drop, and a caller must read it as "nothing is waiting",
    /// never as "this backend does not count".
    ///
    /// Exists so the accumulation this engine keeps re-introducing - a loop
    /// that builds a fresh set of per-layer device buffers every iteration
    /// and never polls - is OBSERVABLE in a test at kilobyte scale, instead
    /// of only being detectable by the multi-gigabyte assertion that fires on
    /// real checkpoints. See `gpu_core::Transient`.
    fn pending_reclaim_bytes(&self) -> u64 {
        0
    }

    /// Whether work submitted through ONE handle executes in submission order, so a dispatch recorded later
    /// never starts before an earlier one on the same handle has finished with its buffers. A repeated pass
    /// that recycles buffers across iterations (the prefill round's scratch arena) then owes no host-side
    /// drain between iterations: stream order already keeps a writer behind the readers of the slot it
    /// reuses. The default is `false` (a backend that may reorder or batch submissions keeps the drain).
    fn submissions_ordered(&self) -> bool {
        false
    }

    /// Ask the backend to keep freed device blocks for reuse (`true`) or to
    /// return them and go back to freeing immediately (`false`).
    ///
    /// A repeated pass that frees and re-allocates the same sizes every
    /// iteration (a prefill round's per-layer temporaries) can ask for this
    /// for the duration of the pass; outside it a free is a free, so a handle
    /// that is merely idle holds nothing back. The default is a no-op: a
    /// backend whose frees are already cheap has nothing to hold.
    fn hold_freed_blocks(&self, _on: bool) {}

    /// Raise the most freed device memory the backend keeps for reuse to `bytes` (clamped to the device's memory).
    ///
    /// The default bound is a small fraction of the card, sized for a serving loop whose temporaries are a few
    /// hundred megabytes. A loop whose working set is larger and repeats (a training step cycles tens of gigabytes
    /// of activations) otherwise gives its freed memory back to the driver at every synchronisation and takes it
    /// again, a driver allocation of many milliseconds in front of the next kernel. Retained memory is returned
    /// whenever an allocation would otherwise fail, so a larger bound never runs the card out. The default is a
    /// no-op.
    fn retain_freed_blocks(&self, _bytes: u64) {}

    /// The device memory this handle's allocations hold, by the backend's own accounting ([`MemoryUsage`], which
    /// says which handles share one tally); `None` for a backend that does not account for its allocations.
    fn memory_usage(&self) -> Option<MemoryUsage> {
        None
    }

    /// Start a new [`MemoryUsage::peak_live`] from the current live bytes. A no-op where nothing is accounted.
    fn reset_memory_peak(&self) {}

    /// What this device can actually do - see [`DeviceCaps`]. Filled at
    /// construction; querying is a cached read, never a device round-trip.
    fn caps(&self) -> DeviceCaps;

    /// Stable identity of the PHYSICAL card this handle runs on - see
    /// [`GpuIdentity`]. `None` where the backend has not (yet) been wired to
    /// expose one - today that is every backend except `backend-wgpu` - in
    /// which case a caller keying a per-device cache on this falls back to
    /// treating every handle on that backend as the same device (the
    /// process-wide, first-device-wins behaviour every backend had before
    /// `backend-wgpu` grew real identity plumbing). A cached read, never a
    /// device round-trip.
    fn identity(&self) -> Option<GpuIdentity> {
        None
    }

    /// Device-op accounting for THIS handle since its creation, if the backend
    /// counts (relaxed atomics, negligible next to a dispatch). `None` = not
    /// counted - a consumer must report null, never zero.
    fn stats(&self) -> Option<DeviceStats> {
        None
    }

    /// The host-side call totals ([`CallTotals`]) of this handle and of every handle shared from it (`share`,
    /// `share_urgent`), since the first of them was opened. `None` where the backend does not count them.
    fn call_totals(&self) -> Option<CallTotals> {
        None
    }

    /// The driver objects ([`LiveResources`]) that this handle and every handle shared from it (`share`,
    /// `share_urgent`) hold, as a reader that stays valid after all of them are gone: what a model built on this handle
    /// still holds, whatever other handles of the process hold meanwhile. `None` where the backend does not count them.
    fn live_tally(&self) -> Option<LiveTally> {
        None
    }

    /// How this device reaches `peer`'s memory directly. The default has no such path, for the stated reason.
    fn peer_link(&self, _peer: &GpuIdentity) -> PeerLink {
        PeerLink::none(format!("the {} backend has no device-to-device path", self.kind()))
    }

    /// Copy `bytes` of `src` starting at `src_offset` into `dst` at `dst_offset` (a buffer of ANOTHER handle,
    /// possibly on another device), over the direct link and without waiting for either device: the copy is
    /// ordered after every use of the two ranges submitted so far on any handle, and later uses wait for it.
    /// `Err` with the reason when there is no direct path for this pair (nothing was copied); the caller then
    /// stages through the host.
    fn copy_to_peer(&self, _src: &DeviceBuffer, _src_offset: u64, _dst: &DeviceBuffer, _dst_offset: u64, _bytes: u64) -> Result<(), String> {
        Err(format!("the {} backend has no device-to-device copy", self.kind()))
    }

    /// A communicator over `members` (distinct devices of this backend, rank = position): device collectives with
    /// no host copy of the payload. `Err` with the reason when the backend has none or the library that provides
    /// them is absent; the caller then reduces through the host.
    fn open_collective(&self, _members: &[GpuIdentity]) -> Result<Box<dyn DeviceCollective>, String> {
        Err(format!("the {} backend has no device collectives", self.kind()))
    }

    /// Whether this handle could join a communicator whose ranks are separate processes, without creating one;
    /// `Err` with the reason when it could not.
    fn rank_collective_support(&self) -> Result<(), String> {
        Err(format!("the {} backend has no cross-process device collectives", self.kind()))
    }

    /// A fresh rendezvous id for a communicator whose ranks are separate processes (one card each): the rank that
    /// creates it hands it to every other rank over a channel the job trusts, and each passes it to
    /// [`Backend::join_collective`]. `Err` with the reason when this backend has no such communicator.
    fn collective_id(&self) -> Result<CollectiveId, String> {
        Err(format!("the {} backend has no cross-process device collectives", self.kind()))
    }

    /// Join the communicator `id` names as `rank` of `world`, on this handle's device. Blocks until every rank has
    /// joined, or fails (leaving nothing behind) once `timeout` passes, so a rank that never arrives is an error
    /// rather than a hang.
    fn join_collective(&self, _id: &CollectiveId, _world: usize, _rank: usize, _timeout: std::time::Duration) -> Result<Box<dyn RankCollective>, String> {
        Err(format!("the {} backend has no cross-process device collectives", self.kind()))
    }

    /// Issue whatever this handle still holds back in an open pass, so work on other handles that is ordered
    /// against this handle's buffers sees all of it. A no-op where nothing is held.
    fn release_held(&self) {}

    /// Turn per-kernel DEVICE timing on or off for this device, returning
    /// whether it is now on. `false` means the backend cannot time kernels.
    ///
    /// This exists because host wall-clock around a drained slice is not a
    /// measurement of a kernel - it measures launch + execute + fence, whose
    /// floor is roughly constant and therefore inflates small kernels in inverse
    /// proportion to their size (by more than an order of magnitude, measured).
    /// A profiler that attributes time between kernels must use device time.
    fn set_kernel_timing(&self, _on: bool) -> bool {
        false
    }

    /// Per-kernel accumulated DEVICE time since the last [`Self::reset_kernel_times`],
    /// as `(kernel name, milliseconds, calls)`. `None` where the backend cannot
    /// time kernels - a consumer must then say so, never substitute host time
    /// silently.
    fn kernel_times(&self) -> Option<Vec<(String, f64, u64)>> {
        None
    }

    /// Zero the per-kernel accumulators.
    fn reset_kernel_times(&self) {}

    /// Print the per-kernel `--kernel-profile` timing table NOW (stderr). The
    /// dump otherwise fires only at drop - which a RESIDENT model held in a
    /// static never reaches, so its profile was unreadable by construction.
    /// No-op when profiling is off or the backend does not time kernels.
    fn dump_profile(&self) {}

    /// Register a provider's own compiled kernel (SPIR-V or a host-native
    /// function) on this backend, returning a handle to dispatch it with
    /// [`Backend::step_native`]. `None` when the backend has no native
    /// compilation path for `spec` - true of every backend today (WGSL is the
    /// only kernel source this trait's other methods know how to run); a
    /// provider that gets `None` back must fall back to WGSL or decline the
    /// request outright.
    ///
    /// **Why this pair of methods exists, and what breaks if a provider
    /// bypasses them** (`kernel-performance.md` Phase 8, M8.3). A provider
    /// that compiles and dispatches its own kernel OUTSIDE `Backend` - calling
    /// into `wgpu`/`ash` directly, say - loses everything `Gpu::step` gives a
    /// WGSL dispatch for free: asynchronous submission (the dispatch is
    /// invisible to the backend's own submit/fence bookkeeping, so it either
    /// blocks the whole pipeline or races it), tape capture/replay (M6.3's
    /// decode-tape-per-bsz-bucket mechanism has nothing to replay if the
    /// provider ran eagerly instead of pushing a [`Step`]), the per-dispatch
    /// cost accounting (`gpu_core::cost`), and the profiler
    /// (`--kernel-profile`'s per-kernel table). Routing through
    /// `register_native`/`step_native` instead makes a non-WGSL kernel a
    /// [`Step`] like any other - pushed onto the caller's tape by
    /// `gpu_core::provider::LowerCtx`, submitted and timed by the same
    /// machinery every WGSL dispatch already uses, never executed out of
    /// band. These are the trait methods a non-WGSL provider (native f16,
    /// cooperative-matrix, a CPU ISA pack, a native CUDA kernel) needs
    /// to exist before it can be written at all.
    fn register_native(&self, _spec: &NativeSpec) -> Option<NativeId> {
        None
    }

    /// Record a dispatch of a kernel registered via
    /// [`Backend::register_native`] - the native-pipeline analogue of
    /// [`Backend::step`]. `None` when this backend does not recognise `id`
    /// (every backend that cannot produce one); see
    /// [`Backend::register_native`]'s doc comment for why a provider must
    /// route through this rather than dispatching `id` itself.
    ///
    /// `threads` here is the WORK-GROUP (block) COUNT directly, not a
    /// per-invocation count a backend divides by a reflected work-group
    /// size: a native kernel's launch geometry is its own, and there is no
    /// `@workgroup_size` attribute in its source for a backend to read.
    fn step_native(&self, _id: NativeId, _bufs: &[&DeviceBuffer], _params: &[u32], _threads: u32) -> Option<Step> {
        None
    }

    /// Freeze a run of submissions - each a `(buffers to zero first, dispatches)`
    /// pair, in order - into a [`Program`] whose every dispatch parameter is
    /// what it is NOW, or `None` if this backend cannot (the default).
    ///
    /// The point is the launch: a program is launched without re-resolving,
    /// re-matching or re-staging anything the way a repeated submission still
    /// is, because nothing in it can have changed - what varies between
    /// launches must reach the kernels through buffers. The program holds the
    /// allocations it names, so none can be freed or recycled behind it.
    /// Freezing records and executes nothing.
    fn freeze(&self, _segments: &[(Vec<&DeviceBuffer>, &[Step])]) -> Option<Program> {
        None
    }

    /// Per-kernel DEVICE time of `segments` run as one program `reps` times:
    /// `(kernel, milliseconds per run, dispatches per run)`, slowest first, or
    /// `None` if this backend cannot time a program (the default).
    ///
    /// The run is the program's own - the dispatches launch back to back as they
    /// would in a replay - so a kernel's figure is the span from the previous
    /// dispatch finishing to its own finishing: its duration plus whatever the
    /// device spent getting to it, with none of the host's launch latency a
    /// per-dispatch timing of eager launches carries. Each dispatch's span is
    /// the MINIMUM over the `reps` runs, summed per kernel: another context
    /// sharing the device only ever lengthens a span, so the minimum is the
    /// figure that does not depend on the neighbour. Executes the segments.
    fn profile_program(&self, _segments: &[(Vec<&DeviceBuffer>, &[Step])], _reps: u32) -> Option<Vec<(String, f64, u64)>> {
        None
    }

    /// Launch a program [`Backend::freeze`] returned on this backend. `false`
    /// means "not launched" (a backend state in which it cannot - kernel
    /// timing armed, say) and the caller submits the original steps instead.
    fn launch_program(&self, _program: &Program) -> bool {
        false
    }

    /// [`Backend::step_native`] binding a sub-RANGE of each buffer - the
    /// native analogue of [`Backend::step_sliced`], with the identical
    /// `(offset_words, len_words)` convention.
    ///
    /// A provider needs this because slicing is the normal case, not an
    /// exotic one: a model's activations live at a row offset inside one
    /// buffer and its outputs at a column offset inside another, so a native
    /// provider restricted to whole buffers could only ever serve a
    /// synthetic call site.
    ///
    /// The default implementation is deliberately narrow rather than
    /// "ignore the offsets": it forwards to [`Backend::step_native`] when
    /// every offset is zero (where the two calls mean exactly the same
    /// thing) and answers `None` otherwise. A backend that has not
    /// implemented native slicing therefore DECLINES a sliced request and
    /// the provider falls back to the portable path - it never silently
    /// reads from the head of the buffer instead of the range it was
    /// handed, which would be a wrong answer rather than a missing feature.
    fn step_native_sliced(
        &self,
        id: NativeId,
        bufs: &[&DeviceBuffer],
        offsets: &[(u64, u64)],
        params: &[u32],
        threads: u32,
    ) -> Option<Step> {
        if offsets.iter().any(|(off, _)| *off != 0) {
            return None;
        }
        self.step_native(id, bufs, params, threads)
    }

    /// Record one dense matrix product served by a vendor GEMM library
    /// (`C = alpha * op(A) * op(B) + beta * C`, column-major, as such libraries
    /// state it), ordered with the kernel steps on the same stream. `bufs` is
    /// `[A, B, C]`, `offsets` the `(word offset, word length)` of each, as in
    /// [`Backend::step_native_sliced`].
    ///
    /// `None` is a decline, never a failure: the backend has no such library,
    /// the library did not load, the device cannot run the operand types, or
    /// the shape is out of the library's range. The caller then runs the
    /// kernels it would have run without the library.
    fn step_library_gemm(&self, _gemm: &LibraryGemm, _bufs: &[&DeviceBuffer], _offsets: &[(u64, u64)]) -> Option<Step> {
        None
    }

    /// Why [`Backend::step_library_gemm`] would decline every request on this
    /// device (library absent, compute capability too low, ...), or `None`
    /// when it can serve them. Answered once per device by the caller, who
    /// reports the chosen path.
    fn library_gemm_unavailable(&self) -> Option<String> {
        Some("this backend has no vendor GEMM library".to_string())
    }

    /// How many blocks of a registered native kernel one multiprocessor can
    /// keep resident, as the driver computes it for the kernel's own register
    /// and shared-memory use at its declared block size and dynamic shared
    /// memory (`cuOccupancyMaxActiveBlocksPerMultiprocessor`). `None` when this
    /// backend cannot say or does not know `id`. Multiply by the device's
    /// multiprocessor count for the grid that fills it.
    fn native_max_active_blocks(&self, _id: NativeId) -> Option<u32> {
        None
    }

    /// Whether THIS device was granted the WGSL `enable f16;` native-compute
    /// extension (`wgpu::Features::SHADER_F16`, or a backend-local
    /// equivalent) - availability only, never a speed claim (`caps().numeric
    /// .f16`/`arch.is_fast(F16)` answer that question instead, see
    /// `backend_api::arch`'s own doc comment on why the two must never
    /// conflate). `false` by default: attempting to compile `enable f16;`
    /// source on a backend that never asked for this feature is a hard
    /// device-fault panic on every backend this engine has (wgpu's own
    /// uncaptured-error handler, per `backend-wgpu::from_adapter`'s own doc),
    /// not a graceful `Result` - so `M8.7`'s `gpu_core::provider::native_f16
    /// ::NativeF16Provider` MUST check this before ever attempting that
    /// compile, the same way `crates/backend-wgpu/tests/it/native_f16.rs`'s own
    /// tests already check `WgpuBackend::supports_shader_f16()` first. Only
    /// `backend-wgpu` overrides it today - deliberately wgpu-only, matching
    /// `kernels::template::native_f16_variant`'s own scope (`backend-vulkan`'s
    /// equivalent feature request is a real, separate follow-up, same as B11
    /// left it).
    fn supports_native_f16(&self) -> bool {
        false
    }
}

/// Whether profiling output is asked for ([`set_profile`]) - the ONE answer, for every backend and model crate.
///
/// They each used to carry their own parse of an environment variable and had drifted (one turned profiling ON for the
/// value that meant OFF everywhere else). One switch, one meaning.
#[cfg(not(target_arch = "wasm32"))]
pub fn profile_enabled() -> bool {
    PROFILE.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(target_arch = "wasm32"))]
static PROFILE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Ask every backend and model crate for profiling output: per-kernel dispatch timing printed at exit and the host-side
/// stage timings (the CLI's `--kernel-profile`). A backend takes it when it is built, so the application sets it first.
/// Never read from the environment.
#[cfg(not(target_arch = "wasm32"))]
pub fn set_profile(on: bool) {
    PROFILE.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(not(target_arch = "wasm32"))]
static CHECKED_KERNELS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Ask the backends that can for range-checked kernels: every storage load and store compared with the length of its
/// binding, a fault reported as an error that names the kernel and the binding instead of an out-of-bounds access. A
/// backend takes it when it is built, so the application sets it first. The CPU backend also turns it on by itself in
/// debug builds; the wgpu and Vulkan backends compile bounds-checked shaders. Never read from the environment.
#[cfg(not(target_arch = "wasm32"))]
pub fn set_checked_kernels(on: bool) {
    CHECKED_KERNELS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether range-checked kernels were asked for ([`set_checked_kernels`]).
#[cfg(not(target_arch = "wasm32"))]
pub fn checked_kernels() -> bool {
    CHECKED_KERNELS.load(std::sync::atomic::Ordering::Relaxed)
}

/// How much of the graphics API's own validation a GPU backend turns on when it creates its instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GpuValidation {
    /// No validation layers: the same instance in debug and release builds.
    #[default]
    Off,
    /// The validation layers, with synchronisation (hazard) checks on the native Vulkan backend.
    Layers,
    /// [`Self::Layers`] with GPU-assisted checks of shader accesses and descriptors (native Vulkan backend only; the
    /// wgpu backend treats it as [`Self::Layers`]).
    GpuAssisted,
}

static GPU_VALIDATION: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Choose the validation the GPU backends create their instance with (the CLI's `--gpu-validation off|on|gpu`). Validation
/// is off by default: on a software ICD it faults in the loader, and it costs real time. An instance is created once per
/// process, so the application sets it before the first device is built. Never read from the environment.
pub fn set_gpu_validation(level: GpuValidation) {
    GPU_VALIDATION.store(level as u8, std::sync::atomic::Ordering::Relaxed);
}

/// The validation the GPU backends were asked for ([`set_gpu_validation`]).
pub fn gpu_validation() -> GpuValidation {
    match GPU_VALIDATION.load(std::sync::atomic::Ordering::Relaxed) {
        1 => GpuValidation::Layers,
        2 => GpuValidation::GpuAssisted,
        _ => GpuValidation::Off,
    }
}

#[cfg(not(target_arch = "wasm32"))]
static CPU_FAST_PATHS_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the CPU backend may route a kernel to its native SIMD implementation (`true`, the default) or keeps every
/// kernel on the one-invocation-per-element WGSL JIT (`false`; the CLI's `--no-cpu-fast-paths`). The JIT's arithmetic
/// does not depend on the shape of a dispatch, so it is the reference a bit-exact comparison needs; the fast paths
/// reassociate sums per shape. A backend takes it when it is built, so the application sets it first. Never read from
/// the environment.
#[cfg(not(target_arch = "wasm32"))]
pub fn set_cpu_fast_paths(on: bool) {
    CPU_FAST_PATHS_OFF.store(!on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether CPU fast paths are allowed ([`set_cpu_fast_paths`]).
#[cfg(not(target_arch = "wasm32"))]
pub fn cpu_fast_paths() -> bool {
    !CPU_FAST_PATHS_OFF.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(target_arch = "wasm32"))]
static CACHE_DIR: std::sync::RwLock<Option<std::path::PathBuf>> = std::sync::RwLock::new(None);

/// Name the directory derived data persists in (`None` restores the platform's cache location); the CLI's `--cache-dir`.
/// Set before devices are built: pipeline blobs, autotune records and kernel images are found there. Never read from the
/// environment.
#[cfg(not(target_arch = "wasm32"))]
pub fn set_cache_dir(dir: Option<std::path::PathBuf>) {
    *CACHE_DIR.write().unwrap_or_else(std::sync::PoisonError::into_inner) = dir;
}

/// Where derived, re-creatable data is persisted between runs -
/// [`set_cache_dir`]'s directory, else `XDG_CACHE_HOME/brain`, else
/// `~/.cache/brain` (the platform's cache locations). `None` means there is nowhere to persist, which is always
/// survivable: everything under it can be recomputed.
///
/// It lives here, in the crate a backend depends on and nothing else, because
/// a compiled-shader cache is a thing EVERY backend needs a directory for -
/// pipeline blobs, autotune records, cubins - and a second copy of this ladder
/// is a second answer to "where is the cache", which shows up as a cache that
/// silently stops being read after an environment change.
///
/// The directory is answered only once it exists (it is created on first ask). One that cannot be created - a link
/// into a wiped data drive, a read-only home - is reported once on stderr and answered as `None`, so the stores under
/// it are skipped by name instead of each failing in silence while every start recompiles and re-tunes.
#[cfg(not(target_arch = "wasm32"))]
pub fn cache_dir() -> Option<std::path::PathBuf> {
    let dir = configured_cache_dir()?;
    usable_cache_dir(dir)
}

#[cfg(not(target_arch = "wasm32"))]
fn configured_cache_dir() -> Option<std::path::PathBuf> {
    if let Some(d) = CACHE_DIR.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone() {
        return Some(d);
    }
    if let Ok(d) = std::env::var("XDG_CACHE_HOME") {
        return Some(std::path::Path::new(&d).join("brain"));
    }
    std::env::var("HOME").ok().map(|h| std::path::Path::new(&h).join(".cache/brain"))
}

/// The last directory checked and whether it could hold files: a cache lookup happens per compiled kernel, the
/// filesystem check once per directory.
#[cfg(not(target_arch = "wasm32"))]
static CHECKED_CACHE_DIR: std::sync::Mutex<Option<(std::path::PathBuf, bool)>> = std::sync::Mutex::new(None);

#[cfg(not(target_arch = "wasm32"))]
fn usable_cache_dir(dir: std::path::PathBuf) -> Option<std::path::PathBuf> {
    let mut checked = CHECKED_CACHE_DIR.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((seen, usable)) = checked.as_ref() {
        if *seen == dir && (!*usable || dir.is_dir()) {
            return usable.then_some(dir);
        }
    }
    let usable = match std::fs::create_dir_all(&dir) {
        Ok(()) => true,
        Err(e) => {
            eprintln!(
                "brain: warning: the cache directory {} cannot be created ({e}); compiled kernels, tuned kernel choices and measured rooflines are not kept and are redone on every start (fix the path or pass --cache-dir)",
                dir.display()
            );
            false
        }
    };
    *checked = Some((dir.clone(), usable));
    usable.then_some(dir)
}

/// How one device reaches another device's memory directly, as the driver reports it. A topology fact only:
/// what the link sustains is measured (`gpu_core::link`), never read from here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerLink {
    /// The device can read and write the other's memory without the host in between.
    pub direct: bool,
    /// The driver's performance rank for the pair, lower is faster; comparable only between pairs of one machine.
    pub performance_rank: Option<i32>,
    /// Atomics on the other device's memory are native.
    pub native_atomics: bool,
    /// Why there is no direct path (`direct == false`); `None` when there is one.
    pub reason: Option<String>,
}

impl PeerLink {
    /// No direct path, for `reason`.
    pub fn none(reason: impl Into<String>) -> PeerLink {
        PeerLink { direct: false, performance_rank: None, native_atomics: false, reason: Some(reason.into()) }
    }
}

/// A communicator over several devices of one backend: collectives that run on the devices, stream-ordered, with
/// no host copy of the payload. Buffers are given in RANK order (the order of the members the communicator was
/// opened with), one per rank, each on its rank's device. f32 payloads only, sum as the reduction.
pub trait DeviceCollective: Send + Sync {
    /// The library that moves the bytes, for reporting.
    fn provider(&self) -> &'static str;
    /// Every rank's `bufs[i]` (its first `words` f32 words) becomes the element-wise sum over ranks.
    fn all_reduce_sum(&self, bufs: &[&DeviceBuffer], words: u64) -> Result<(), String>;
    /// Every rank's `recv[j]` (`ranks * words` f32 words) becomes the concatenation, in rank order, of every rank's
    /// first `words` words of `send`.
    fn all_gather(&self, send: &[&DeviceBuffer], recv: &[&DeviceBuffer], words: u64) -> Result<(), String>;
}

/// The bytes a cross-process communicator's ranks meet by ([`Backend::collective_id`]). Whoever holds them can join
/// the communicator, so they travel only over a channel the job authenticates.
#[derive(Clone, PartialEq, Eq)]
pub struct CollectiveId(pub [u8; CollectiveId::BYTES]);

impl CollectiveId {
    /// The id's length (NCCL's `NCCL_UNIQUE_ID_BYTES`).
    pub const BYTES: usize = 128;
}

impl std::fmt::Debug for CollectiveId {
    /// Never the bytes: they are a membership credential.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CollectiveId(..)")
    }
}

/// The element type a [`RankCollective`] moves and sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CollectiveDtype {
    F32,
    /// bfloat16, two elements to a 32-bit word of the buffer.
    Bf16,
}

impl CollectiveDtype {
    /// Bytes one element occupies.
    pub fn bytes(self) -> u64 {
        match self {
            CollectiveDtype::F32 => 4,
            CollectiveDtype::Bf16 => 2,
        }
    }
}

/// One rank of a communicator whose ranks are separate processes, each driving one card
/// ([`Backend::join_collective`]). Every operation is called by every rank of the communicator in the same order;
/// it is enqueued behind the work already submitted on the buffers it touches and completes on the device, so the
/// call returns before the bytes have moved. [`RankCollective::wait`] is where a dead or stalled peer surfaces: it
/// returns once everything enqueued has completed, or an error (and the communicator aborted) when a peer failed
/// or the deadline passed. After an error the communicator refuses every further operation.
///
/// Counts are elements of `dtype` from the start of each buffer; sums are element-wise.
pub trait RankCollective: Send + Sync {
    /// The library that moves the bytes, for reporting.
    fn provider(&self) -> &'static str;
    /// The version of that library, for reporting; `None` when it does not say.
    fn library_version(&self) -> Option<String> {
        None
    }
    /// Run `enqueue` (operations on this communicator) and wait for it as [`RankCollective::wait`] does, returning
    /// the time it took on the device when the backend can measure that (device timing events), else `None`.
    fn timed(&self, enqueue: &mut dyn FnMut() -> Result<(), String>, timeout: std::time::Duration) -> Result<Option<std::time::Duration>, String> {
        enqueue()?;
        self.wait(timeout).map(|()| None)
    }
    /// How many ranks the communicator has.
    fn world(&self) -> usize;
    /// This process's rank in it.
    fn rank(&self) -> usize;
    /// In place, for every `(buf, count)`: the first `count` elements become the sum over the ranks of
    /// `scale * x` (each rank's own `scale`; `1.0` for a plain sum). The buffers are reduced as one group.
    fn all_reduce_sum(&self, bufs: &[(&DeviceBuffer, u64)], dtype: CollectiveDtype, scale: f32) -> Result<(), String>;
    /// `recv` (`world * count` elements) becomes every rank's first `count` elements of `send`, in rank order.
    fn all_gather(&self, send: &DeviceBuffer, recv: &DeviceBuffer, count: u64, dtype: CollectiveDtype) -> Result<(), String>;
    /// `recv` (`count` elements) becomes this rank's slice `[rank * count, (rank + 1) * count)` of the element-wise
    /// sum over the ranks of `scale * send` (`world * count` elements; each rank's own `scale`, `1.0` for a plain sum).
    fn reduce_scatter(&self, send: &DeviceBuffer, recv: &DeviceBuffer, count: u64, dtype: CollectiveDtype, scale: f32) -> Result<(), String>;
    /// `buf`'s first `count` elements become `root`'s.
    fn broadcast(&self, buf: &DeviceBuffer, count: u64, dtype: CollectiveDtype, root: usize) -> Result<(), String>;
    /// Every rank sends a slice of `send` to every rank (itself included) and receives one from each into `recv`:
    /// `send_splits[j] = (offset, count)` elements of `send` go to rank `j`, and rank `j`'s slice lands at
    /// `recv_splits[j] = (offset, count)` of `recv`. One entry per rank on both sides; a zero count moves nothing.
    /// The counts are the callers' agreement: rank `i`'s count to `j` is rank `j`'s count from `i` (a disagreement is
    /// a peer that never completes, bounded like any other). The exchange behind expert parallelism, and with one
    /// non-zero pair a point-to-point transfer.
    fn all_to_all_v(&self, send: &DeviceBuffer, send_splits: &[(u64, u64)], recv: &DeviceBuffer, recv_splits: &[(u64, u64)], dtype: CollectiveDtype) -> Result<(), String> {
        let _ = (send, send_splits, recv, recv_splits, dtype);
        Err(format!("{} communicators do not exchange all-to-all", self.provider()))
    }
    /// Split into sub-communicators: the ranks that pass the same `color` form one, ordered by `key` (then by rank);
    /// `None` takes part in none and gets `None` back. Every rank of this communicator calls it. Bounded by
    /// `timeout` like [`Backend::join_collective`].
    fn split(&self, color: Option<u32>, key: u32, timeout: std::time::Duration) -> Result<Option<Box<dyn RankCollective>>, String>;
    /// Wait until everything enqueued on this communicator has completed. A peer's failure, or `timeout` passing
    /// first, aborts the communicator and is the `Err`.
    fn wait(&self, timeout: std::time::Duration) -> Result<(), String>;
    /// Bound every operation enqueued from now on by `limit` on the device, whether or not anyone waits for it: one
    /// not done `limit` after it was enqueued and every earlier one was done (a peer that is gone or stalled) aborts the communicator, which ends
    /// the operation, so a host thread blocked on the card behind it (a read of its result, a full stream) goes on,
    /// and every later call on the communicator fails with the reason. Without it only [`RankCollective::wait`]
    /// bounds an operation. `Err` with the reason when this communicator cannot be bounded so.
    fn bound_in_flight(&self, limit: std::time::Duration) -> Result<(), String> {
        let _ = limit;
        Err(format!("{} communicators bound an operation only when it is waited for", self.provider()))
    }
    /// A handle that aborts this communicator from any thread, whatever another thread is doing with it (blocked in
    /// an operation, in [`RankCollective::wait`], or on the card behind one): the operations end, peers see the
    /// failure, and every later call fails with the reason given. For ranks that share a process, so one that fails
    /// ends its peers' waits at once instead of at their deadline. `None` when this communicator cannot be aborted
    /// from outside.
    fn aborter(&self) -> Option<CommAborter> {
        None
    }
}

/// Aborts one communicator with a reason ([`RankCollective::aborter`]); calling it again, or after the communicator
/// ended, does nothing.
pub type CommAborter = std::sync::Arc<dyn Fn(&str) + Send + Sync>;

/// Per-handle device-op counters - the queryable form of what
/// `--kernel-profile` used to print only to stderr. What a benchmark records so
/// "how many submits/readbacks did this run cost" is machine-readable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceStats {
    pub submits: u64,
    pub dispatches: u64,
    pub readbacks: u64,
    pub bind_groups: u64,
    pub uniform_allocs: u64,
    /// `write`/`write_at` calls - the host->device upload count a hot loop
    /// pays per iteration. Added for M6.4 (`kernel-performance.md`): the
    /// multi-tensor optimizer's whole point is collapsing this from O(P)
    /// (one write per tensor per step) to O(1).
    pub writes: u64,
}

/// Monotonic totals of the host calls whose per-step repetition is a performance defect: a steady-state decode token
/// that allocates from the driver, launches kernels one at a time or fails to replay shows by differencing two readings
/// around it; none of these ever decreases.
///
/// Scoped like the device-memory tally behind [`Backend::memory_usage`]: one handle opened on its own and the handles
/// shared from it count together, and nothing another handle does moves them, so a test or a benchmark reads its own
/// model's figure while other models run on the same card in the same process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CallTotals {
    /// Allocations requested from the driver (`cuMemAlloc` on CUDA), whether or not freed since.
    pub device_alloc_calls: u64,
    /// Individual kernel launch calls the host made into the driver (a graph capture counts the launches it records).
    pub host_launches: u64,
    /// Captured graphs replayed.
    pub graph_replays: u64,
    /// Blocks taken from a stream-ordered pool, whether or not freed since: the pooled counterpart of
    /// [`Self::device_alloc_calls`].
    pub pool_alloc_calls: u64,
    /// Nanoseconds the host spent recording, resolving and issuing submissions: everything inside `submit`, `flush`
    /// and the end of a pass, never the time spent waiting for the device.
    pub submit_nanos: u64,
    /// Nanoseconds the host spent blocked in `poll_wait` for the device to drain. A step's wall time minus this is
    /// the time the host was busy; a step whose busy time is close to its wall time is host-bound.
    pub wait_nanos: u64,
    /// Times the host blocked for the device to drain (each `poll_wait`, and the one every read-back starts with): a
    /// loop that should leave the device running shows a wait per iteration here, whatever each wait cost.
    pub host_waits: u64,
    /// Clears of a fresh allocation or a graph clear, and the bytes they cleared: device work no kernel table shows.
    pub zero_calls: u64,
    pub zeroed_bytes: u64,
    /// Allocations handed out without a clear ([`Backend::storage_uninit`]), and their bytes: the clears the caller's
    /// full-overwrite promise saved.
    pub uninit_calls: u64,
    pub uninit_bytes: u64,
}

/// The totals of two handle families together: what a model spread over several cards cost the host.
impl std::ops::Add for CallTotals {
    type Output = CallTotals;
    fn add(self, o: CallTotals) -> CallTotals {
        CallTotals {
            device_alloc_calls: self.device_alloc_calls + o.device_alloc_calls,
            host_launches: self.host_launches + o.host_launches,
            graph_replays: self.graph_replays + o.graph_replays,
            pool_alloc_calls: self.pool_alloc_calls + o.pool_alloc_calls,
            submit_nanos: self.submit_nanos + o.submit_nanos,
            wait_nanos: self.wait_nanos + o.wait_nanos,
            host_waits: self.host_waits + o.host_waits,
            zero_calls: self.zero_calls + o.zero_calls,
            zeroed_bytes: self.zeroed_bytes + o.zeroed_bytes,
            uninit_calls: self.uninit_calls + o.uninit_calls,
            uninit_bytes: self.uninit_bytes + o.uninit_bytes,
        }
    }
}

/// How many driver objects of each kind are outstanding: a reading that is back where it started, exactly and by kind,
/// once a workload has returned everything it took. Each count goes up when the driver confirms a create and down when
/// it confirms the matching free; a free the driver refuses is not counted down, because the object is still live.
///
/// Read through [`Backend::live_tally`] it is scoped like the device-memory tally behind [`Backend::memory_usage`]:
/// one handle opened on its own and the handles shared from it count together, and an object is counted down from the
/// tally it was counted into, whichever handle drops it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiveResources {
    /// Outstanding device allocations from the driver (`cuMemAlloc` on CUDA), including freed blocks a cache holds.
    pub device_allocs: u64,
    /// Bytes in those blocks, as requested (a zero-byte request counts as 1).
    pub device_bytes: u64,
    /// Outstanding page-locked host blocks from the driver (`cuMemAllocHost`).
    pub pinned_allocs: u64,
    /// Bytes in those blocks, as requested.
    pub pinned_bytes: u64,
    /// Outstanding events.
    pub events: u64,
    /// Outstanding streams.
    pub streams: u64,
    /// Outstanding recorded (not instantiated) graphs.
    pub graphs: u64,
    /// Outstanding instantiated graphs.
    pub graph_execs: u64,
    /// Outstanding loaded modules.
    pub modules: u64,
    /// Outstanding retains of the device's primary context, one per open handle.
    pub primary_retains: u64,
    /// Outstanding stream-ordered allocation pools.
    pub mem_pools: u64,
    /// Outstanding blocks handed out from a pool and not yet freed. A freed block stays in its pool, bounded by the
    /// pool's release threshold, and goes back to the driver when the pool is trimmed or destroyed.
    pub pool_allocs: u64,
    /// Bytes in those blocks, as requested (a zero-byte request counts as 1).
    pub pool_bytes: u64,
    /// Outstanding managed (migrating) blocks.
    pub managed_allocs: u64,
    /// Bytes in those blocks, as requested.
    pub managed_bytes: u64,
    /// Outstanding system-memory blocks: host allocations made for a kernel to use directly (an explicit placement
    /// policy).
    pub system_allocs: u64,
    /// Bytes in those blocks, as requested.
    pub system_bytes: u64,
    /// Outstanding sparse buffers: reserved address ranges whose parts are backed on demand.
    pub sparse_allocs: u64,
    /// Bytes of physical memory currently mapped into those ranges.
    pub sparse_backed_bytes: u64,
}

/// A reader of one handle family's [`LiveResources`] ([`Backend::live_tally`]). It keeps the tally alive, not the
/// handles, so a leak check reads it after the model and its device handle are dropped: everything they took has been
/// returned exactly when it reads [`LiveResources::default`].
#[derive(Clone)]
pub struct LiveTally(Arc<dyn Fn() -> LiveResources + Send + Sync>);

impl LiveTally {
    /// A reader over `read`, which returns the tally's current figure.
    pub fn new(read: impl Fn() -> LiveResources + Send + Sync + 'static) -> LiveTally {
        LiveTally(Arc::new(read))
    }

    /// The objects the handle family holds now.
    pub fn read(&self) -> LiveResources {
        (self.0)()
    }
}

impl std::fmt::Debug for LiveTally {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("LiveTally").field(&self.read()).finish()
    }
}

/// wasm variant: no `Send + Sync` (WebGPU is single-threaded) and no blocking
/// `read`/`poll_wait` (read-back is async via the wgpu backend's `read_async`).
#[cfg(target_arch = "wasm32")]
pub trait Backend {
    /// Allocate `n` f32 words of zeroed device storage.
    fn storage(&self, n: u64) -> DeviceBuffer;
    /// Allocate `n` f32 words of device storage with UNSPECIFIED contents, for a buffer whose every
    /// word a kernel writes before anything reads it. A backend that can skip the clear does (the CUDA
    /// backend, which otherwise enqueues a memset per allocation); the default is the zeroed
    /// [`Self::storage`], so a backend without the optimisation is simply correct.
    fn storage_uninit(&self, n: u64) -> DeviceBuffer {
        self.storage(n)
    }
    /// Allocate device storage initialised from host `data`.
    fn storage_init(&self, name: &str, data: &[f32]) -> DeviceBuffer;
    /// Allocate a buffer of `size` bytes with the given usage.
    fn buffer(&self, label: &str, size: u64, usage: BufUsage) -> DeviceBuffer;
    /// A writable uniform buffer sized for `len` u32s, updated later via `write`.
    fn uniform_dynamic(&self, len: usize) -> DeviceBuffer;
    /// Overwrite `buf`'s contents with host `data` (after prior compute completes).
    fn write(&self, buf: &DeviceBuffer, data: &[u32]);
    /// Compile every registered kernel now. Registering a kernel set compiles nothing (each kernel is compiled on its
    /// first dispatch, once); this is the warm-up a caller runs when no dispatch may compile - a server loading a
    /// model it is about to serve, a gate that every kernel compiles. `Err` names each kernel that does not.
    fn compile_all(&self) -> Result<(), String>;
    /// Record a dispatch with a fresh single-use uniform buffer.
    fn step(&self, kind: usize, bufs: &[&DeviceBuffer], params: &[u32], threads: u32) -> Step;
    /// Record a dispatch where each buffer binds the sub-range `offsets[i]`.
    fn step_sliced(
        &self,
        kind: usize,
        bufs: &[&DeviceBuffer],
        offsets: &[(u64, u64)],
        params: &[u32],
        threads: u32,
    ) -> Step;
    /// Record a dispatch around an already-allocated uniform buffer.
    fn step_buf(&self, kind: usize, ubuf: &DeviceBuffer, bufs: &[&DeviceBuffer], threads: u32) -> Step;
    /// Clear the given buffers, then run all recorded steps.
    fn submit(&self, clears: &[&DeviceBuffer], steps: &[Step]);
    /// What this device can actually do - see [`DeviceCaps`]. The default is
    /// the browser floor, which is exactly what wasm is.
    fn caps(&self) -> DeviceCaps {
        DeviceCaps::portable_baseline(DeviceClass::Browser)
    }
}

/// A weak reference to a backend's shared device state - see [`Backend::downgrade`].
pub trait WeakBackend: ThreadSafe {
    /// A fresh strong handle, if the device is still alive.
    fn upgrade(&self) -> Option<Box<dyn Backend>>;
}

// ---- backend registry -------------------------------------------------------
//
// A backend registers a factory under a name; the facade constructs one by name.
// This is what lets a new backend be a standalone crate - implement `Backend`,
// call `register_backend`, and the dispatch core never changes. Native-only: the
// wasm build has exactly one backend (wgpu) and the facade holds it concretely.

#[cfg(not(target_arch = "wasm32"))]
mod registry {
    use super::Backend;
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    /// Builds a backend for the given `(name, wgsl_source)` kernel set, or returns
    /// an error (e.g. no device present) so the caller can fall back.
    pub type Factory = fn(&[(&str, &str)]) -> Result<Box<dyn Backend>, String>;

    static REGISTRY: OnceLock<Mutex<HashMap<&'static str, Factory>>> = OnceLock::new();

    fn registry() -> &'static Mutex<HashMap<&'static str, Factory>> {
        REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
    }

    /// Register `factory` under `name` (idempotent; last write wins). A backend
    /// crate calls this so the facade can build it by name without naming its type.
    pub fn register_backend(name: &'static str, factory: Factory) {
        registry().lock().unwrap().insert(name, factory);
    }

    /// True iff a backend is registered under `name`.
    pub fn backend_registered(name: &str) -> bool {
        registry().lock().unwrap().contains_key(name)
    }

    /// Construct the backend registered under `name`, compiling `kernels`.
    pub fn create_backend(name: &str, kernels: &[(&str, &str)]) -> Result<Box<dyn Backend>, String> {
        let factory = registry().lock().unwrap().get(name).copied();
        match factory {
            Some(factory) => factory(kernels),
            None => Err(format!("no backend registered under '{name}'")),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use registry::{backend_registered, create_backend, register_backend, Factory};

pub use impl_source::ImplSource;

#[cfg(test)]
mod tests {
    use super::DType;

    /// Per-dtype tables are indexed by `DType::index` and sized by
    /// `DType::ALL`; the two must agree for every variant, or the table
    /// indexes out of bounds for the variants that were added later (the
    /// ArchDesc tier array once had seven slots for eleven dtypes).
    #[test]
    fn all_lists_every_dtype_at_its_own_index() {
        for (i, dt) in DType::ALL.iter().enumerate() {
            assert_eq!(dt.index(), i, "{dt:?} is not at its own index in DType::ALL");
        }
    }

    /// A comment mentioning the attribute must not win over the declaration.
    ///
    /// Ten in-repo kernels document their own `@workgroup_size` in the header
    /// prose, which sits ABOVE the code - so a first-occurrence scan read the
    /// comment. All ten happen to agree with their code, so this was latent;
    /// the failure it prevents is silent and total (every backend lays out the
    /// dispatch grid with the wrong size, and the kernel reconstructs its flat
    /// invocation id from a different one).
    #[test]
    fn workgroup_size_ignores_comments() {
        let src = "\
// This kernel uses @workgroup_size(256) for its register tile.\n\
@compute @workgroup_size(64)\n\
fn main() {}\n";
        assert_eq!(super::workgroup_size_of(src), 64);

        // Trailing comment on the declaration line, and the real value after it.
        assert_eq!(super::workgroup_size_of("@workgroup_size(128) // not @workgroup_size(8)"), 128);
        // A comment-only mention yields the DEFAULT, never the commented number.
        assert_eq!(
            super::workgroup_size_of("// @workgroup_size(256)\nfn main() {}"),
            super::DEFAULT_WORKGROUP_SIZE
        );
        // Every real kernel still parses to what its code declares.
        for (name, src) in kernels_probe() {
            let code_only: String = src
                .lines()
                .map(|l| l.split("//").next().unwrap_or(""))
                .collect::<Vec<_>>()
                .join("\n");
            assert_eq!(
                super::workgroup_size_of(src),
                super::workgroup_size_of(&code_only),
                "{name}: comment-stripped parse disagrees"
            );
        }
    }

    /// The kernel sources are not a dependency of this crate, so the check
    /// above runs over a representative sample written inline.
    fn kernels_probe() -> Vec<(&'static str, &'static str)> {
        vec![
            ("doc-above", "// see @workgroup_size(256)\n@compute @workgroup_size(64)\nfn main(){}"),
            ("plain", "@compute @workgroup_size(64)\nfn main(){}"),
            ("wg256", "@compute @workgroup_size(256)\nfn main(){}"),
        ]
    }

    use super::*;

    #[test]
    fn parses_workgroup_size_forms() {
        assert_eq!(workgroup_size_of("@compute @workgroup_size(64)\nfn main() {}"), 64);
        assert_eq!(workgroup_size_of("@workgroup_size(256)"), 256);
        assert_eq!(workgroup_size_of("@workgroup_size( 128 , 1, 1 )"), 128);
        // no attribute, or a non-literal extent => the engine default
        assert_eq!(workgroup_size_of("fn main() {}"), DEFAULT_WORKGROUP_SIZE);
        assert_eq!(workgroup_size_of("@workgroup_size(WG)"), DEFAULT_WORKGROUP_SIZE);
    }

    #[test]
    fn grid_ws_matches_grid_at_64() {
        for t in [1u32, 63, 64, 65, 4096, 4_194_240, 4_194_241] {
            assert_eq!(grid(t), grid_ws(t, 64), "threads={t}");
        }
    }

    #[test]
    fn grid_ws_covers_every_thread() {
        for wg in [64u32, 128, 256] {
            for t in [1u32, wg - 1, wg, wg + 1, 100_000] {
                let (gx, gy) = grid_ws(t, wg);
                assert!((gx as u64) * (gy as u64) * (wg as u64) >= t as u64, "wg={wg} threads={t}");
                assert!(gx <= MAX_GROUPS_PER_DIM && gy >= 1);
            }
        }
    }

    /// Past the 65535-group limit the grid tiles into Y - the case every
    /// kernel's `gid.y*(nwg.x*WG)+gid.x` reconstruction depends on.
    #[test]
    fn grid_ws_tiles_into_y_past_the_limit() {
        let (gx, gy) = grid_ws(MAX_GROUPS_PER_DIM * 256 + 256, 256);
        assert_eq!((gx, gy), (MAX_GROUPS_PER_DIM, 2));
    }
}

/// Structural gate: `backend-api` is the eager, per-step `Backend` contract
/// only - it must never again carry a whole-graph compile-then-run concept
/// scoped to one accelerator vendor's runtime or serialized-graph format.
/// That concept was tried once, proved not object-safe, had exactly one
/// implementation and one call site, and was deleted. This test scans the
/// crate's own `src/` so it cannot silently creep back in without a
/// reviewer noticing the failure.
#[cfg(test)]
mod no_graph_concept {
    #[test]
    fn backend_api_names_no_graph_concept() {
        // Cargo runs a crate's tests from its package root.
        let src_dir = std::env::current_dir().expect("the working directory").join("src");
        // Split so this array's own source text never spells a banned word
        // contiguously - otherwise the scan below would flag this very file.
        let banned = [concat!("on", "nx"), concat!("open", "vino"), concat!("graph", "back", "end")];
        for entry in std::fs::read_dir(src_dir).expect("read src dir") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("read source file");
            let lower = text.to_lowercase();
            for term in banned {
                assert!(
                    !lower.contains(term),
                    "{}: contains banned term {term:?} - backend-api must stay \
                     the eager per-step `Backend` contract only, with no \
                     whole-graph, single-vendor-runtime concept",
                    path.display()
                );
            }
        }
    }
}
