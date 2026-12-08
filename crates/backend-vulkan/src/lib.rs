// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Native **Vulkan compute** eager [`Backend`] — selected at runtime
//! (`--device vulkan` / `BRAIN_DEVICE=vulkan`), with graceful fallback to wgpu
//! when no Vulkan device/ICD is present.
//!
//! WGSL stays the single source of truth: each kernel is compiled WGSL -> SPIR-V
//! by naga when its kernel set is registered ([`vulkan::shader::wgsl_to_spirv`]), reflected for its
//! `@group(0)` bindings ([`vulkan::shader::wgsl_bindings`]) to build a matching
//! descriptor-set layout (uniform at binding 0, storage at 1..), and compiled to a
//! compute pipeline on its first dispatch. It honours the same engine invariants as the other
//! backends — one bind group, `@workgroup_size(64)`, the >65535-group 2D-grid
//! tiling ([`backend_api::grid`]) — so every existing model runs unmodified.
//!
//! Execution model mirrors the wgpu backend: `submit` lazily accumulates
//! dispatches; the batch is flushed (recorded, with a minimal per-buffer
//! `VkBufferMemoryBarrier` before each dispatch that actually depends on an
//! earlier one's write in the same batch, then submitted) on the next
//! `read`/`write`/`poll_wait`/`Backend::flush`. Since M6.2, the fast path is
//! genuinely asynchronous: a flush is recorded into a reused slot of a
//! persistent command-buffer ring and submitted signalling a shared timeline
//! semaphore, with **no host wait** unless the caller actually needs the
//! result (`read`/`write`/`poll_wait` call `drain`) - up to `RING_SIZE`
//! submissions can be outstanding on the device at once per handle. The
//! Intel-ANV sliced-binding workaround and `--kernel-profile` device timing
//! still fence-wait synchronously (see `flush`'s own doc for why). Transient
//! per-dispatch uniform buffers and descriptor sets are reclaimed once no
//! step names them any more - the caller has dropped every clone AND the
//! batches that ran it are confirmed complete, not merely submitted - so a
//! kept step (a recorded tape) can be resubmitted indefinitely; model storage buffers
//! are host-visible and live until the process exits (a one-shot CLI never
//! frees them mid-run - see the note on `VkOwnedBuffer`).
//!
//! Buffers are host-visible+coherent (no DEVICE_LOCAL/staging split yet), which is
//! correct and simple; a perf pass can add a staged device-local path later.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use vulkan::context::{VkBuffer, VkContext};
use vulkan::shader;

use backend_api::{Backend, BufUsage, DeviceBuffer, NativeId, NativeSpec, Step};

/// M8.9: the cooperative-matrix pipeline (creation from raw SPIR-V, and the
/// `Backend::register_native`/`step_native` implementation) - moved here
/// (from `crates/vulkan`, a separate device) so it shares this backend's OWN
/// `VkContext`. See that module's doc comment for the whole argument.
pub mod coopmat;

/// Ceiling for one `wait_for_fences` call, nanoseconds. Generous — a legitimate
/// prefill dispatch is slow — but finite: `u64::MAX` (the previous value) made a
/// wedged queue block the process forever rather than error, which is why past
/// hangs (`omni_bench encode-vision`, `gpu_core::roofline`) presented as unkillable
/// instead of as a reported failure. Override with `--gpu-wait-s`.
///
/// One shared parse, in [`backend_api::hardware`]: this used to be a private
/// transcription of the same ladder `backend-wgpu` also kept privately, and a
/// per-crate copy is how a new call site ends up with no bound at all.
fn gpu_wait_timeout_ns() -> u64 {
    backend_api::hardware::wait_timeout_ns()
}

/// One storage-buffer binding's identity and access mode on a recorded
/// dispatch, captured at `record` time from the kernel's reflected WGSL
/// bindings (`shader::WgslBinding::is_write`). Feeds `flush_chunk`'s
/// per-buffer hazard analysis - see [`VkStep::accesses`].
#[derive(Clone, Copy)]
struct VkAccess {
    buffer: vk::Buffer,
    write: bool,
}

/// Fixed capacity for [`VkStep::accesses`] - the engine-wide invariant caps a
/// kernel at 8 storage buffers (`AGENTS.md`'s WebGPU-guarantee bullet: "single
/// bind group, <=8 storage buffers/kernel"), so a fixed array holds every
/// real kernel's binding set with no allocation and keeps `VkStep` `Copy`.
const MAX_STORAGE_BINDINGS: usize = 8;

/// A recorded dispatch: (pipeline index, descriptor set, grid_x, grid_y), plus
/// its storage-buffer read/write set for hazard analysis. `Clone` like the
/// wgpu backend's; every clone shares one [`StepLease`].
#[derive(Clone)]
pub struct VkStep {
    kind: usize,
    set: vk::DescriptorSet,
    gx: u32,
    gy: u32,
    /// True when a storage buffer is bound at a non-zero (sub-range) offset.
    /// Intel ANV mis-handles a compute-compute pipeline barrier across such
    /// bindings (flaky stale reads); a submit+fence boundary is honoured, so a
    /// batch containing a sliced step is serialized in `flush`.
    sliced: bool,
    /// The backend-owned uniform and descriptor set of a step built by
    /// `step`/`step_sliced`, returned to this handle's pools when the last
    /// clone of the step drops - the caller's, and the ones a pending or
    /// in-flight batch holds until it retires. So a step a caller keeps (a
    /// model's recorded tape) keeps its bindings for as long as it is kept,
    /// and is resubmittable any number of times, as on wgpu, where a step owns
    /// its bind group. `None` for `step_buf` steps, whose uniform is the
    /// caller's and whose set is never recycled.
    lease: Option<Arc<StepLease>>,
    /// This dispatch's storage-buffer bindings (uniforms excluded - they are
    /// shader-read-only and any host rewrite already flushes first, so they
    /// carry no cross-dispatch hazard). Only `accesses[..n_access]` is valid;
    /// the rest is filler. `flush_chunk` reads this to emit a
    /// `VkBufferMemoryBarrier` only for a buffer a later dispatch in the same
    /// batch actually depends on, replacing the blanket `VkMemoryBarrier` this
    /// backend used to insert unconditionally between every consecutive
    /// dispatch.
    accesses: [VkAccess; MAX_STORAGE_BINDINGS],
    n_access: u8,
}

/// A transient step's backend-owned resources, recycled into [`Recycler`]
/// when the last [`VkStep`] naming them drops. Dropping happens only after
/// the device is done with them: every batch holds clones of its steps until
/// it retires.
struct StepLease {
    kind: usize,
    set: vk::DescriptorSet,
    uniform: VkBuffer,
    recycler: Arc<Recycler>,
}

impl Drop for StepLease {
    fn drop(&mut self) {
        // Idle and about to be rewritten before any reuse, so it stops
        // pinning the buffers it named (`VkContext::reclaim_dead`).
        self.recycler.ctx.set_released(self.set);
        self.recycler.free_sets.lock().unwrap_or_else(|e| e.into_inner()).entry(self.kind).or_default().push(self.set);
        let u = VkBuffer { ..self.uniform };
        self.recycler.free_uniforms.lock().unwrap_or_else(|e| e.into_inner()).entry(u.size).or_default().push(u);
    }
}

/// One handle's idle transient uniforms and descriptor sets, ready for reuse.
/// Shared with every [`StepLease`] the handle issued, so a step that outlives
/// its handle still has somewhere to return to; the uniforms are destroyed
/// when the last of them is gone.
struct Recycler {
    ctx: Arc<VkContext>,
    /// Idle transient uniform buffers, keyed by byte size. A steady-state
    /// frame allocates ZERO uniforms (and performs zero queue submits building
    /// its steps - the uniforms are host-visible, written by direct map).
    free_uniforms: Mutex<std::collections::HashMap<u64, Vec<VkBuffer>>>,
    /// Idle descriptor sets, keyed by pipeline index (sets are
    /// layout-specific). Rewriting an idle set via `update_descriptor_sets` is
    /// legal; a set is only here once no recorded step names it.
    free_sets: Mutex<std::collections::HashMap<usize, Vec<vk::DescriptorSet>>>,
    /// Transient uniforms in existence: leased plus idle.
    uniforms_alive: AtomicU64,
}

impl Drop for Recycler {
    fn drop(&mut self) {
        for (_, us) in std::mem::take(&mut *self.free_uniforms.lock().unwrap_or_else(|e| e.into_inner())) {
            for u in us {
                self.ctx.destroy_buffer(u);
            }
        }
    }
}

/// Submissions in flight per handle's asynchronous ring (M6.2) - see
/// [`CmdSlot`]. A `flush()` only ever waits for the slot it is about to
/// REUSE, so this many flushes can be outstanding, unwaited, at once before
/// the `(N+1)`th wraps around and blocks on the 1st.
const RING_SIZE: usize = 3;

/// One completed-but-not-yet-retired asynchronous submission's bookkeeping:
/// everything [`VulkanBackend::retire_batch`] needs once the device has
/// actually reached `value` on the shared timeline semaphore. Kept separate
/// from [`CmdSlot`] itself so a fresh slot (never submitted) can be told
/// apart from one whose submission simply has not been retired yet.
struct Outstanding {
    /// The timeline value this submission signals on completion.
    value: u64,
    /// The dispatches this submission ran - needed to decrement
    /// `ctx.pending_steps`, and held so their leases cannot recycle a
    /// uniform or set a live dispatch may still be reading.
    steps: Vec<VkStep>,
}

/// One persistent, reused command buffer in [`VulkanBackend::ring`]. Reset
/// and re-recorded in place (`vkResetCommandBuffer`) rather than allocated
/// and freed per flush - the "persistent/reused command buffers" half of
/// M6.2, replacing the allocate-then-free-per-submit pattern
/// [`VulkanBackend::flush_chunk`] still uses for the serial/timed fallback
/// paths (via `begin_cmd`/`end_and_wait`).
struct CmdSlot {
    cmd: vk::CommandBuffer,
    /// `None` for a slot never submitted, or one already retired. A slot
    /// must never be reset/re-recorded while this is `Some` and its `value`
    /// has not yet been reached on the device - see [`VulkanBackend::flush_async`].
    outstanding: Option<Outstanding>,
}

/// A device buffer handle. Memory is freed when the owning [`VulkanBackend`] is
/// dropped (or the process exits); individual drops are no-ops, matching how model
/// code holds its buffers for the whole run.
pub struct VkOwnedBuffer {
    inner: VkBuffer,
    /// The handle family's allocation tally this buffer's bytes are counted into at creation and out of at drop
    /// ([`backend_api::MemoryUsage`]).
    tally: Arc<backend_api::MemoryTally>,
    /// The device this buffer belongs to, so dropping it can hand the handles
    /// back (`VkContext::bury`). Keeping the `Arc` alive also makes the
    /// buffer-outlives-device ordering impossible to get wrong.
    ctx: Arc<VkContext>,
}

impl VkOwnedBuffer {
    fn bytes(&self) -> u64 {
        self.inner.size
    }
}

/// **Dropping a device buffer used to free nothing on this backend**: there was
/// no `Drop` at all, so every buffer any model ever allocated stayed on the card
/// until the whole `VkContext` was destroyed. A resident model never noticed
/// (its weights are meant to live forever), but two real paths did:
///
/// * `omni`'s bf16 Thinker streams the decoder layers that do not fit, dropping
///   each layer's ~2.4 GiB of expert weights before loading the next. On wgpu
///   (where `Drop` frees) its live set is one layer; here it was every layer, so
///   a single request walked a 24 GB card to `ERROR_OUT_OF_DEVICE_MEMORY` - the
///   exact failure `paramstore::upload::Uploader::drain` exists to prevent,
///   silently un-prevented by the backend underneath it.
/// * Every per-token transient (residual stream, RoPE tables, logits) on ANY
///   resident model leaked for the life of the process, so a server's VRAM use
///   grew with the number of requests served instead of staying flat.
///
/// Freeing on the spot would be a use-after-free - [`VulkanBackend::step`]
/// records dispatches into a pending list naming raw `vk::Buffer` handles that
/// are submitted later - so the handles are buried and destroyed at the next
/// point the device is provably done with them (see [`VulkanBackend::flush`]).
impl Drop for VkOwnedBuffer {
    fn drop(&mut self) {
        // Handed over field by field rather than by making `VkBuffer` `Copy`:
        // the handles must have exactly ONE owner responsible for destroying
        // them, and a `Copy` `VkBuffer` would make an accidental double-free a
        // silent one-character mistake.
        let VkBuffer { buffer, memory, size, host_visible } = self.inner;
        self.tally.sub(size);
        self.ctx.bury(VkBuffer { buffer, memory, size, host_visible });
    }
}

/// A compiled kernel: its SPIR-V module, descriptor-set/pipeline layout, the
/// compute pipeline, and the reflected binding list (binding index, uniform
/// vs. storage, and - for storage - whether the shader writes it; see
/// [`shader::WgslBinding`]).
struct KernelPipeline {
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    bindings: Vec<shader::WgslBinding>,
}

/// What [`VulkanBackend::record`] and the two dispatch sites need to run one
/// `kind`, regardless of which space it came from - see
/// [`VulkanBackend::resolve_kernel`]. An owned (cloned) view rather than a
/// borrow: a native kernel's [`coopmat::NativeEntry`] lives behind
/// [`VulkanBackend::native`]'s `Mutex`, so a borrow could not outlive the
/// lock guard the way a catalogue kernel's borrow of `Arc<VkPipelineSet>`
/// can. `bindings` is at most 8 entries (the engine-wide storage-binding
/// cap), so cloning it is cheap - the exact cost `KernelPipeline::bindings`
/// itself already pays every time `record` reads it today.
struct ResolvedKernel {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    bindings: Vec<shader::WgslBinding>,
    wgsize: u32,
}

/// One kernel set's compiled pipelines, plus the `Arc<VkContext>` that keeps
/// their owning device/instance alive for at least as long as they do.
///
/// This is the unit [`VulkanBackend::share`]/[`VulkanBackend::new_like`] pass
/// around: `share()` clones the `Arc` (same pipelines, same device — a second
/// handle with its own command stream); `new_like()` compiles a FRESH set
/// against the SAME `ctx` (new pipelines, same device). Before this type
/// existed, `VulkanBackend` had no way to hand out a second handle onto its
/// device at all, so `Backend::share`/`Backend::new_like` fell through to the
/// trait's `None` default and every caller asking this backend to share
/// (`gpu_core::testgpu::dev`, `gpu_core::roof::measure`'s internal probe
/// device) silently built a WHOLE NEW Vulkan device instead — the exact
/// "many concurrent devices on one card" shape `device_sharing.rs` documents
/// as deadlocking the NVIDIA driver roughly half the time.
struct VkPipelineSet {
    ctx: Arc<VkContext>,
    /// One slot per registered kernel, compiled on its first use ([`Self::get`]): registering a kernel set costs
    /// nothing per kernel, so a handle that registers a shared catalogue (the op façade's) beside its own kernels pays
    /// only for the ones it dispatches - the contract every backend keeps.
    pipelines: Vec<std::sync::OnceLock<KernelPipeline>>,
    /// Each kernel's SPIR-V and reflected bindings (parallel to `pipelines`), translated and validated when the set is
    /// registered, so an untranslatable kernel fails the construction (which falls back to wgpu) rather than a
    /// dispatch; only the driver objects wait for first use.
    shaders: Vec<(Vec<u32>, Vec<shader::WgslBinding>)>,
    /// The error of each kernel whose driver objects could not be created (parallel to `pipelines`).
    compile_errors: Vec<std::sync::OnceLock<String>>,
    /// Pipelines created, each kernel's at most once.
    compiles: std::sync::atomic::AtomicUsize,
    wgsizes: Vec<u32>,
    /// Kernel names, parallel to `pipelines`/`wgsizes` — carried alongside the
    /// compiled pipelines so a `share()`'d handle (which has no `kernels` list
    /// of its own) can still report per-kernel names via `kernel_times()`.
    names: Vec<String>,
}

impl VkPipelineSet {
    /// Kernel `kind`'s pipeline, created the first time any handle on this set asks for it; the error of a kernel
    /// whose driver objects could not be created (kept, so every later use reports it again).
    ///
    /// Created under the process's device lifecycle lock (`backend_api::hardware::device_init_lock`), which device
    /// creation and every `VkContext` teardown take: this NVIDIA driver's pipeline thread faults against a concurrent
    /// device destroy. The re-check under the lock makes concurrent first uses create the pipeline once.
    fn try_get(&self, kind: usize) -> Result<&KernelPipeline, &str> {
        if let Some(kp) = self.pipelines[kind].get() {
            return Ok(kp);
        }
        let _lifecycle = backend_api::hardware::device_init_lock();
        if let Some(kp) = self.pipelines[kind].get() {
            return Ok(kp);
        }
        if let Some(e) = self.compile_errors[kind].get() {
            return Err(e);
        }
        self.compiles.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (spirv, bindings) = &self.shaders[kind];
        match VulkanBackend::create_pipeline(&self.ctx, &self.names[kind], spirv, bindings) {
            Ok(kp) => {
                let _ = self.pipelines[kind].set(kp);
                Ok(self.pipelines[kind].get().expect("set just above"))
            }
            Err(e) => {
                let _ = self.compile_errors[kind].set(e);
                Err(self.compile_errors[kind].get().expect("set just above"))
            }
        }
    }

    /// [`Self::try_get`] for a dispatch: a kernel the driver rejects panics naming it.
    fn get(&self, kind: usize) -> &KernelPipeline {
        self.try_get(kind).unwrap_or_else(|e| panic!("vulkan: {e}"))
    }
}

impl Drop for VkPipelineSet {
    fn drop(&mut self) {
        let dev = &self.ctx.device;
        unsafe {
            for kp in self.pipelines.iter().filter_map(std::sync::OnceLock::get) {
                dev.destroy_pipeline(kp.pipeline, None);
                dev.destroy_pipeline_layout(kp.layout, None);
                dev.destroy_descriptor_set_layout(kp.set_layout, None);
                dev.destroy_shader_module(kp.module, None);
            }
        }
    }
}

/// The Vulkan compute device.
/// Relaxed device-op counters, mirroring what the wgpu backend records so the
/// two are directly comparable.
#[derive(Default)]
struct OpCounters {
    submits: AtomicU64,
    dispatches: AtomicU64,
    readbacks: AtomicU64,
    bind_groups: AtomicU64,
    uniform_allocs: AtomicU64,
    writes: AtomicU64,
    /// Individual `VkBufferMemoryBarrier`s emitted by `flush_chunk`'s
    /// per-buffer hazard analysis (one per buffer a dispatch actually depends
    /// on from an earlier, not-yet-synchronised write in the same batch) -
    /// perf observability for `tests/perf_contract.rs`, mirroring
    /// `queue_submits()`'s existing contract.
    barriers: AtomicU64,
}

/// The largest sub-batch `flush` will bracket with ONE timestamp query pool.
/// Timestamps bracket every dispatch (`n+1` marks per sub-batch), so this is
/// the query-pool size. There is no Vulkan device limit on timestamp query
/// count (`VkPhysicalDeviceLimits` has no such field - the cost is host/device
/// memory only), so this is purely an implementation choice, not a hardware
/// ceiling: a flush larger than this is split into `ceil(n /
/// MAX_TIMED_DISPATCHES)` sub-batches (see [`VulkanBackend::flush_chunk`]),
/// each its own submit+fence-bounded timestamp bracket, folded into the same
/// per-kernel accumulator - rather than the query pool simply not being used
/// (and every kernel kind in the batch going unattributed) for any batch at
/// or above this size. Real model forwards are dozens to low hundreds of
/// dispatches, far under this; the split path exists for MoE-scale batches
/// (a 48-layer/128-expert forward routinely emits tens of thousands of
/// dispatches), which is exactly what used to get zero attribution.
const MAX_TIMED_DISPATCHES: usize = 8192;

/// A ceiling on the total workgroup count (`sum of gx*gy`) [`VulkanBackend::
/// submit`] lets accumulate in [`VulkanBackend::pending`] before forcing a
/// flush + host wait, regardless of how many `read`/`poll_wait`/`flush` calls
/// the caller makes on its own (M6.9).
///
/// Root cause this guards against: `flush`'s fast path (no `--kernel-profile`,
/// no Intel-ANV sliced workaround) records EVERY step a caller has `submit`ted
/// since the last flush into ONE command buffer and submits it asynchronously
/// (`flush_async`) with no host wait - by design (M6.2's whole point is that
/// `step`/`submit` never touch the queue). A caller that never calls `read`/
/// `poll_wait`/`Backend::flush` between `submit`s (this crate's own hazard
/// tracking has no opinion on that - it is a valid, even encouraged, calling
/// pattern for a frame's worth of small dispatches; see `tests/
/// perf_contract.rs`'s `frame_loop_submits_are_bounded_per_frame`, which
/// explicitly wants 32 dispatches to cost ONE flush) can therefore build an
/// UNBOUNDED single command buffer. That is harmless for the catalogue's
/// normal (`@opt` 3-5) kernels, which are small per-dispatch even at hundreds
/// of them. It is NOT harmless for a slow (`@opt` 1-2), unblocked kernel at a
/// large real shape: `crates/kernels/wgsl/matmul.wgsl` (`@opt 2`, one thread
/// per output element, serial K-loop, no tiling) measured ~3.3 SECONDS for
/// ONE dispatch at `Qwen35Config::qwen38_27b()`'s q_proj shape
/// (M=128,K=5120,N=12288) on this workspace's Intel Arc (Meteor Lake) iGPU -
/// a caller that accumulates a HANDFUL of these with no host sync in between
/// (exactly what `qwen35_bench gqa 128 3`'s own `report()` wall-clock loop
/// does - `Gpu::submit` never auto-flushes, so `reps` full GQA layers, each
/// issuing several such matmuls, all land in ONE un-synchronised command
/// buffer) submits ONE continuous unit of GPU work that runs long enough to
/// trip this driver's own hang-detection reset (`ERROR_DEVICE_LOST`),
/// independent of `record_dispatches`'s buffer-hazard correctness (proven
/// unrelated during this investigation: a standalone repro built directly
/// against this backend reproduced the identical crash from a sequence of
/// ONLY independent, zero-real-hazard `matmul` dispatches - no GQA attention
/// pattern involved at all, and the real GQA sequence's own `barrier_count()`
/// already matched a full hand trace with zero gaps - see M6.9's ledger
/// entry for the isolation detail).
///
/// The threshold: `q_full`'s own dispatch alone is `128*12288/64 = 24576`
/// workgroups; three-to-four such dispatches (the exact multiplicity that
/// crashed) sum to ~150-200K. An initial `65536` (2^16) - roughly 1.3
/// isolated-`matmul`-only reps, comfortably under the smallest accumulation
/// this investigation measured surviving (at 153600 workgroups) and the next
/// step up that lost the device (at 204800 workgroups) - measurably helped (2 of 3
/// repeated full-binary repro runs went from crashing to clean) but did NOT
/// fully close it: a 3rd repeated run still lost the device even with that
/// ceiling in place. This box is measured, repeatedly, elsewhere in this same
/// workspace, to be thermally/contention-noisy (a shared box: an idle-to-
/// fully-ramped integrated GPU has been measured here with a large clock
/// swing, and a co-resident CPU load has been measured costing a large factor
/// on its own) - so a ceiling calibrated against one clean measurement session
/// is not safe against a noisier one. `4096` gives a much larger margin: it sits
/// UNDER even attention's own single largest dispatch (`gqa_scores`/
/// `gqa_apply` at `nh*t*t/64 = 6144` workgroups at this shape), so in
/// practice every dispatch at or above roughly attention-sized is its own
/// synchronised unit, while staying far above what the "hundreds of small
/// dispatches, one flush" contract (`frame_loop_submits_are_bounded_
/// per_frame`: 32 dispatches at `gx*gy=1` each) will ever accumulate - a
/// realistic frame's small kernels do not individually run long enough for
/// their COUNT to matter here, only a size/duration outlier does. This is a
/// heuristic proxy for "elapsed device time", not a measurement of it (this
/// backend does not profile ahead of a dispatch) - it bounds the known
/// failure with a wide margin, not a mathematical guarantee against every
/// theoretically possible one (an even slower kernel, or enough of them
/// under this ceiling, or a noisier moment still, could in principle
/// accumulate past a hang-detection window). `VulkanBackend::set_serialized_dispatch` remains the
/// maximally conservative escape hatch (a host wait after EVERY dispatch) for
/// a shape this heuristic does not cover.
/// Hoisted to [`backend_api::hardware::max_unsynced_workgroups`] so this
/// crate and `backend-wgpu` share ONE definition: the identical bug was
/// found independently in the wgpu backend (an unbounded qwen3 prefill
/// resetting the same iGPU), and two separately-tuned ceilings for one
/// hardware property is how they drift apart. The derivation above is the
/// authoritative one and is reproduced at the shared definition; this stays
/// as the name this crate's own code and doc comments already refer to.
fn max_unsynced_workgroups() -> u64 {
    backend_api::hardware::max_unsynced_workgroups()
}

/// A sanity ceiling on a single dispatch's device time, used by
/// [`VulkanBackend::record_timing`] to detect a corrupted or query-mechanism-
/// perturbed timestamp readback rather than fold it into the accumulator as
/// a real (and wildly wrong) number.
///
/// Root-caused on this workspace's Intel Arc (Meteor Lake, Xe-LPG) iGPU via
/// `qwen35_bench gqa 128 3` (on the Vulkan backend with serialized dispatch): the
/// native `matmul` (cooperative-matrix) kernel's per-dispatch device-
/// timestamp delta reported up to ~9219 ms for a single dispatch, though
/// `end_and_wait`'s own host-side fence-wait timer (added temporarily to
/// root-cause this, not part of the fix) agreed with the device number to
/// within a few percent every time - so unlike `backend-wgpu`'s sibling
/// defect (M6.6, a literal garbled readback), this is a real, driver-
/// reproducible slowdown of the dispatch itself, triggered by combining a
/// `vkCmdWriteTimestamp` pair with `backend-vulkan`'s Intel-ANV serialized
/// (submit+fence-per-dispatch) path on this specific cooperative-matrix
/// pipeline. A quantitative check against the SAME kernel confirms it is not
/// simply "coopmat is slow on this iGPU": a synthetic dispatch with many times the
/// real GQA matmul's FLOP count (128x4096x49152 vs. what a
/// real T=128 GQA layer actually issues) measured a consistent, repeatable
/// sustained throughput - so a REAL GQA-sized
/// dispatch finishing in multiple SECONDS is hundreds of times slower than this same
/// pipeline's own directly-measured achievable throughput, not a plausible
/// real number. Whatever the exact driver mechanism, the effect on the
/// report is identical to M6.6's: an implausible number must never be folded
/// into the per-kernel total as if it were real. This constant's value (matching `backend-
/// wgpu`'s own `IMPLAUSIBLE_DISPATCH_MS`) is deliberately generous - it must
/// never reject a real slow dispatch, only the multi-order-of-magnitude
/// anomaly this constant exists to catch (M6.8).
pub const IMPLAUSIBLE_DISPATCH_MS: f64 = 2000.0;

/// Per-kernel-kind device timing, mirroring `backend-wgpu`'s `GpuProfile`
/// shape so `gpu_core::profile` gets the same `(name, ms, calls)` contract
/// from either backend. `None`/`false` everywhere when this device's
/// compute queue cannot write timestamps at all (`timestamp_valid_bits ==
/// 0`) — never a substituted host time.
struct VkProfile {
    enabled: std::sync::atomic::AtomicBool,
    /// Per pipeline index: (accumulated ms, calls).
    acc: Mutex<Vec<(f64, u64)>>,
    pool: Mutex<Option<vk::QueryPool>>,
    /// Dispatches [`VulkanBackend::record_timing`] discarded because a
    /// timestamp pair was unwritten or implausible (M6.8) - surfaced only as
    /// a loud `eprintln!` at the discard site today (mirroring
    /// `backend-wgpu`'s `unavailable_ticks`), kept here so a corrupted pass
    /// reads as "N samples missing" in future diagnostics, never as a
    /// silently wrong total.
    discarded: std::sync::atomic::AtomicU64,
}

impl VkProfile {
    fn new(n_kernels: usize) -> VkProfile {
        VkProfile {
            enabled: std::sync::atomic::AtomicBool::new(backend_api::profile_enabled()),
            acc: Mutex::new(vec![(0.0, 0); n_kernels]),
            pool: Mutex::new(None),
            discarded: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

pub struct VulkanBackend {
    /// The device/instance/queue. `Arc`-shared: `share()` clones this handle,
    /// `new_like()` clones it too (same device, fresh pipelines) — the device
    /// is destroyed exactly once, when the last `VulkanBackend`/`WeakVulkan`
    /// referencing it drops.
    ctx: Arc<VkContext>,
    /// What this device can do — queried once at construction from the
    /// physical device (see `backend_api::DeviceCaps`).
    caps: backend_api::DeviceCaps,
    /// The device's real `maxStorageBufferRange`. Overrides the trait's fixed
    /// ~2 GiB default, which over-reports on devices with a smaller range
    /// (an oversized binding fails at dispatch, not allocation).
    max_storage_binding: u64,
    /// This handle's compiled kernel set. `Arc`-shared with every `share()`
    /// sibling; a fresh `Arc` (refcount 1) for every `new_like()` result, so
    /// each kernel set's pipelines are destroyed independently of the others'
    /// lifetime — see [`VkPipelineSet`].
    pipelines: Arc<VkPipelineSet>,
    /// Device-op counters, always maintained (relaxed atomics are negligible
    /// next to a dispatch) — the same contract `backend-wgpu` and
    /// `backend-cpu` implement. Without them `Backend::stats()` fell through to
    /// the trait's `None` default and every caller counting device ops was
    /// blind on this backend, which is how a `.unwrap_or(0)` at a call site
    /// silently turned "not counted" into "zero".
    stats: OpCounters,
    /// Descriptor pools, grown on demand. A descriptor set's lifetime is tied to
    /// its `VkStep` (which a caller may hold and re-submit, e.g. the
    /// `uniform_dynamic` + `step_buf` reuse pattern), so sets are NEVER reset
    /// mid-run — that would invalidate a reused set, exactly as the wgpu backend
    /// keeps its `BindGroup` alive per-Step. When the active pool is exhausted a
    /// new one is appended; all pools are freed when the backend drops. (A
    /// one-shot CLI is bounded; an unbounded training loop should reuse Steps,
    /// which keeps the set count flat.)
    pools: Mutex<Vec<vk::DescriptorPool>>,
    /// Accumulated dispatches, flushed as one command submission.
    pending: Mutex<Vec<VkStep>>,
    /// Held by a flush from taking `pending` until its batch is submitted (and, asynchronously, registered in `ring`),
    /// and by `drain`. Threads sharing this handle record into one `pending`, so a flush may carry another thread's
    /// steps: without this, that thread's `drain` could return before the batch holding its steps reached the queue,
    /// and its next flush could reach the queue before the earlier batch did.
    flushing: Mutex<()>,
    /// Running `sum(gx*gy)` of everything currently in `pending` - compared
    /// against [`max_unsynced_workgroups`] on every `submit` to force a flush
    /// before an unbounded, un-synchronised accumulation of dispatches (M6.9).
    /// Reset to 0 wherever `pending` is drained (`flush`).
    pending_workgroups: AtomicU64,
    /// Idle transient uniforms and descriptor sets, refilled as the steps
    /// leasing them drop (see [`VkStep::lease`]).
    recycler: Arc<Recycler>,
    /// Per-kernel-kind device timestamp timing (`--kernel-profile`). See
    /// `VkProfile`'s doc — degrades to "unavailable" on a device/queue that
    /// cannot write timestamps, never substitutes host time.
    profile: VkProfile,
    /// Serialise every batch (a submit and fence per dispatch) on any vendor: see
    /// [`VulkanBackend::set_serialized_dispatch`]. The Intel-ANV workaround turns the same path on by itself.
    serialize_all: std::sync::atomic::AtomicBool,
    /// Kernel names, parallel to `pipelines`/`wgsizes` — `kernel_times()`
    /// reports by name, matching the wgpu backend's contract.
    names: Vec<String>,
    /// This handle's persistent command-buffer ring for asynchronous
    /// submission (M6.2) - see [`CmdSlot`]/[`RING_SIZE`]. Allocated once in
    /// [`VulkanBackend::from_shared`]; never shared with a `share()`/
    /// `new_like()` sibling, matching `pending`/`recycler` above.
    ring: Mutex<Vec<CmdSlot>>,
    /// Round-robin cursor into `ring`, advanced once per asynchronous flush.
    ring_cursor: AtomicU64,
    /// Kernels registered at runtime via [`Backend::register_native`] (M8.9) -
    /// indexed by `kind - self.native_base()`, see [`Self::resolve_kernel`].
    /// Per-HANDLE, like `pending`/`recycler` above (never
    /// `Arc`-shared the way the WGSL catalogue's `pipelines` is with a
    /// `share()` sibling): a kernel registered on one handle is not visible
    /// on another, which matches every other piece of handle-local command-
    /// stream state this struct already keeps separate per `from_shared` call.
    native: Mutex<Vec<coopmat::NativeEntry>>,
    /// The bytes this handle's buffers hold ([`Backend::memory_usage`]). A `share()` sibling counts into its parent's;
    /// a handle built on its own, `new_like` included, starts its own.
    tally: Arc<backend_api::MemoryTally>,
}

// ash handles are Send+Sync; all interior mutation goes through the Mutexes above.
unsafe impl Send for VulkanBackend {}
unsafe impl Sync for VulkanBackend {}

const POOL_MAX_SETS: u32 = 16384;

// ---- physical-GPU identity (the canonical registry's enumeration) -----------

/// Map a Vulkan device type onto the backend-neutral class vocabulary.
fn class_of(t: vk::PhysicalDeviceType) -> backend_api::DeviceClass {
    use backend_api::DeviceClass;
    match t {
        vk::PhysicalDeviceType::DISCRETE_GPU => DeviceClass::DiscreteGpu,
        vk::PhysicalDeviceType::CPU => DeviceClass::Cpu,
        _ => DeviceClass::IntegratedGpu,
    }
}

/// Identity of one enumerated physical device. `ordinal` is this device's
/// position among devices sharing its (vendor, device) pair, in
/// `vkEnumeratePhysicalDevices` order — the tiebreaker for identical twins
/// when UUID and PCI are both unavailable.
///
/// # Safety
/// `instance` must be valid and `pd` one of its enumerated physical devices.
unsafe fn pd_identity(instance: &ash::Instance, pd: vk::PhysicalDevice, ordinal: usize) -> backend_api::GpuIdentity {
    let props = instance.get_physical_device_properties(pd);
    let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();

    // deviceUUID (Vulkan 1.1 core; == the NVML GPU UUID on NVIDIA).
    let mut idp = vk::PhysicalDeviceIDProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut idp);
    instance.get_physical_device_properties2(pd, &mut p2);
    let uuid = (idp.device_uuid != [0u8; 16]).then_some(idp.device_uuid);

    // PCI bus id via VK_EXT_pci_bus_info — only queried where the device
    // advertises the extension (chaining an unsupported struct is UB per spec).
    let has_pci = instance
        .enumerate_device_extension_properties(pd)
        .map(|exts| {
            exts.iter().any(|e| {
                std::ffi::CStr::from_ptr(e.extension_name.as_ptr())
                    == ash::ext::pci_bus_info::NAME
            })
        })
        .unwrap_or(false);
    let pci_bus = has_pci.then(|| {
        let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut pci);
        instance.get_physical_device_properties2(pd, &mut p2);
        format!(
            "{:04x}:{:02x}:{:02x}.{:x}",
            pci.pci_domain, pci.pci_bus, pci.pci_device, pci.pci_function
        )
    });

    let mem = instance.get_physical_device_memory_properties(pd);
    let vram_bytes = mem.memory_heaps[..mem.memory_heap_count as usize]
        .iter()
        .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|h| h.size)
        .max()
        .unwrap_or(0);

    backend_api::GpuIdentity {
        name,
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        uuid,
        pci_bus,
        ordinal,
        vram_bytes,
        class: class_of(props.device_type),
    }
}

/// The process's ONE enumeration instance, created on first use and never
/// destroyed - the same rule, and for the same reason, as
/// `brain_vulkan::context`'s `shared_instance`: destroying a Vulkan instance
/// makes the loader unload every ICD it opened, and an ICD that has been
/// unloaded and reloaded a handful of times stops resolving `vkCreateInstance`
/// altogether, leaving the process blind to hardware that is still physically
/// present.
///
/// Deliberately separate from the compute context's instance rather than
/// shared with it: this one asks for nothing beyond Vulkan 1.1 (enough for
/// `VkPhysicalDeviceIDProperties` / `properties2`), so the registry can still
/// enumerate cards on a driver that would refuse the compute instance's higher
/// API version and cooperative-matrix extension. Two long-lived instances cost
/// a handful of driver handles; instance CHURN is what does damage.
fn enumeration_instance() -> Result<&'static (ash::Entry, ash::Instance), String> {
    static SHARED: std::sync::OnceLock<Result<(ash::Entry, ash::Instance), String>> =
        std::sync::OnceLock::new();
    SHARED
        .get_or_init(|| unsafe {
            // Same in-process lock every other device-touching path in this
            // workspace takes: `vkCreateInstance` `dlopen`s every installed
            // ICD, which is not safe to enter concurrently from another
            // thread of this same process doing the same thing.
            let _init = backend_api::hardware::device_init_lock();
            let entry = ash::Entry::load().map_err(|e| format!("failed to load Vulkan loader: {e}"))?;
            // 1.1 for VkPhysicalDeviceIDProperties / properties2.
            let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
            let info = vk::InstanceCreateInfo::default().application_info(&app_info);
            let instance =
                entry.create_instance(&info, None).map_err(|e| format!("vkCreateInstance failed: {e}"))?;
            Ok((entry, instance))
        })
        .as_ref()
        .map_err(|e| e.clone())
}

/// Enumerate every Vulkan physical device with stable identity — the canonical
/// enumeration `gpu_core::devices` builds the process-wide registry from. Uses
/// the shared [`enumeration_instance`]; no logical device, no pipelines. `Err`
/// when no loader/ICD is present (the registry then falls back to the wgpu
/// enumeration).
pub fn enumerate_physical_gpus() -> Result<Vec<backend_api::GpuIdentity>, String> {
    let (_entry, instance) = enumeration_instance()?;
    unsafe {
        let pds = instance
            .enumerate_physical_devices()
            .map_err(|e| format!("enumerate_physical_devices failed: {e}"))?;
        let mut ordinals: std::collections::HashMap<(u32, u32), usize> = std::collections::HashMap::new();
        let ids = pds
            .iter()
            .map(|&pd| {
                let props = instance.get_physical_device_properties(pd);
                let ord = ordinals.entry((props.vendor_id, props.device_id)).or_insert(0);
                let id = pd_identity(instance, pd, *ord);
                *ord += 1;
                id
            })
            .collect();
        Ok(ids)
    }
}

impl VulkanBackend {
    /// Serialise every batch on this backend (a submit and fence per dispatch) whatever the vendor, the maximally
    /// conservative submission for a shape the unsynchronised-workgroup ceiling does not cover. Off by default: only
    /// an Intel adapter running a sliced dispatch takes that path on its own.
    pub fn set_serialized_dispatch(&self, on: bool) {
        self.serialize_all.store(on, Ordering::Relaxed);
    }

    /// How many pipelines this backend's kernel set has created - the observable form of "compilation is lazy, once
    /// per kernel": a set nothing has dispatched from reports 0 however many kernels it registered.
    pub fn compiled_kernel_count(&self) -> usize {
        self.pipelines.compiles.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Try to build the Vulkan backend, translating every kernel to SPIR-V (each pipeline is created on its first
    /// dispatch). Returns `Err` (so the caller can fall back to wgpu) if no Vulkan device is available or a kernel
    /// fails to translate.
    pub fn try_new(kernels: &[(&str, &str)]) -> Result<VulkanBackend, String> {
        let r = Self::bounded_new(kernels, None);
        if let Err(e) = &r {
            tracing::warn!(error = %e, "native Vulkan backend unavailable; caller falls back to wgpu");
        }
        r
    }

    /// [`VulkanBackend::try_new`] on the specific physical card `target`,
    /// selected by identity (UUID → PCI → (vendor:device, ordinal)) — the
    /// registry-resolved placement path.
    pub fn try_new_on(kernels: &[(&str, &str)], target: &backend_api::GpuIdentity) -> Result<VulkanBackend, String> {
        tracing::trace!(name = %target.name, pci = ?target.pci_bus, "opening device (native Vulkan)");
        let r = Self::bounded_new(kernels, Some(target));
        if let Err(e) = &r {
            tracing::warn!(name = %target.name, pci = ?target.pci_bus, error = %e, "native Vulkan backend unavailable for the requested card; caller falls back to wgpu");
        }
        r
    }

    /// [`VulkanBackend::try_new_impl`] under the shared wall-clock bound.
    ///
    /// `vkCreateDevice` is a synchronous FFI call into the loader and
    /// ultimately an `ioctl` into a proprietary kernel module, with no
    /// cooperative cancellation anywhere in the path - the exact operation
    /// that wedged a thread at 100% CPU forever from the wgpu backend. It
    /// had no bound at all here.
    ///
    /// Reported as `Err`, not a panic: every caller of this backend already
    /// falls back to wgpu on failure, so a wedged Vulkan driver should
    /// degrade the run rather than abort the process. The lock itself is
    /// taken inside `VkContext`, i.e. on the worker thread, so waiting for a
    /// foreign process to release it is bounded too.
    fn bounded_new(
        kernels: &[(&str, &str)],
        target: Option<&backend_api::GpuIdentity>,
    ) -> Result<VulkanBackend, String> {
        let owned = backend_api::hardware::own_kernels(kernels);
        let target = target.cloned();
        let what = "VulkanBackend::try_new (vkCreateDevice + shader translation)";
        backend_api::hardware::try_bounded(what, move || {
            Self::try_new_impl(&backend_api::hardware::borrow_kernels(&owned), target.as_ref())
        })
        .unwrap_or_else(|wedged| Err(wedged.to_string()))
    }

    fn try_new_impl(kernels: &[(&str, &str)], target: Option<&backend_api::GpuIdentity>) -> Result<VulkanBackend, String> {
        let ctx = match target {
            None => VkContext::new()?,
            Some(t) => VkContext::new_select(&|instance, pds| {
                let mut ordinals: std::collections::HashMap<(u32, u32), usize> = std::collections::HashMap::new();
                for (i, &pd) in pds.iter().enumerate() {
                    // SAFETY: instance/pd come from VkContext's own enumeration.
                    let id = unsafe {
                        let props = instance.get_physical_device_properties(pd);
                        let ord = ordinals.entry((props.vendor_id, props.device_id)).or_insert(0);
                        let id = pd_identity(instance, pd, *ord);
                        *ord += 1;
                        id
                    };
                    if t.same_device(&id) {
                        return Ok(i);
                    }
                }
                Err(format!("physical GPU {:?} (pci {:?}) not found by the Vulkan ICD", t.name, t.pci_bus))
            })?,
        };
        log_adapter(&ctx.adapter_name);
        let ctx = Arc::new(ctx);
        let pipelines = Self::compile_pipeline_set(ctx.clone(), kernels)?;
        let caps = Self::query_caps(&ctx);
        let max_storage_binding = unsafe {
            ctx.instance.get_physical_device_properties(ctx.physical_device)
        }
        .limits
        .max_storage_buffer_range as u64;
        Self::from_shared(ctx, Arc::new(pipelines), caps, max_storage_binding, Arc::default())
    }

    /// Register `kernels` as a [`VkPipelineSet`] against an already-built `ctx` - the shared core of both initial
    /// construction and [`VulkanBackend::new_like`] (a fresh pipeline set on an EXISTING device, never a new
    /// `VkContext`). Every kernel is translated to SPIR-V and reflected here, so an untranslatable one is this call's
    /// error; the driver's shader modules and pipelines are created on each kernel's first use
    /// ([`VkPipelineSet::try_get`]).
    fn compile_pipeline_set(ctx: Arc<VkContext>, kernels: &[(&str, &str)]) -> Result<VkPipelineSet, String> {
        let shaders = kernels
            .iter()
            .map(|(name, src)| {
                let spirv = shader::wgsl_to_spirv(src).map_err(|e| format!("{name}: {e}"))?;
                let bindings = shader::wgsl_bindings(src).map_err(|e| format!("{name}: {e}"))?;
                Ok((spirv, bindings))
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(VkPipelineSet {
            ctx,
            pipelines: kernels.iter().map(|_| std::sync::OnceLock::new()).collect(),
            shaders,
            compile_errors: kernels.iter().map(|_| std::sync::OnceLock::new()).collect(),
            compiles: std::sync::atomic::AtomicUsize::new(0),
            wgsizes: backend_api::workgroup_sizes(kernels),
            names: kernels.iter().map(|(n, _)| n.to_string()).collect(),
        })
    }

    /// Create one kernel's shader module, descriptor-set layout, pipeline layout and pipeline on `ctx`'s device from
    /// its SPIR-V. On an error, whatever was created before it is destroyed.
    fn create_pipeline(ctx: &VkContext, name: &str, spirv: &[u32], bindings: &[shader::WgslBinding]) -> Result<KernelPipeline, String> {
        let dev = &ctx.device;
        unsafe {
            let module = shader::make_shader_module(dev, spirv).map_err(|e| format!("{name}: {e}"))?;
            let layout_bindings: Vec<vk::DescriptorSetLayoutBinding> = bindings
                .iter()
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b.binding)
                        .descriptor_type(if b.is_uniform { vk::DescriptorType::UNIFORM_BUFFER } else { vk::DescriptorType::STORAGE_BUFFER })
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = match dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings), None) {
                Ok(l) => l,
                Err(e) => {
                    dev.destroy_shader_module(module, None);
                    return Err(format!("{name}: set layout: {e}"));
                }
            };
            let set_layouts = [set_layout];
            let layout = match dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts), None) {
                Ok(l) => l,
                Err(e) => {
                    dev.destroy_descriptor_set_layout(set_layout, None);
                    dev.destroy_shader_module(module, None);
                    return Err(format!("{name}: pipeline layout: {e}"));
                }
            };
            let entry = std::ffi::CString::new("main").expect("no interior NUL");
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(&entry);
            match dev.create_compute_pipelines(ctx.pipeline_cache(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None) {
                Ok(p) => Ok(KernelPipeline { module, set_layout, layout, pipeline: p[0], bindings: bindings.to_vec() }),
                Err((_, e)) => {
                    dev.destroy_pipeline_layout(layout, None);
                    dev.destroy_descriptor_set_layout(set_layout, None);
                    dev.destroy_shader_module(module, None);
                    Err(format!("{name}: compute pipeline: {e}"))
                }
            }
        }
    }

    /// Build a `VulkanBackend` handle around an existing `ctx`/`pipelines` —
    /// the common tail of fresh construction, [`VulkanBackend::share`] and
    /// [`VulkanBackend::new_like`]. Every handle gets its OWN descriptor pool
    /// and command-stream state (`pending`/`recycler`/`ring`/...): those
    /// must never be shared, or two handles' batches would interleave.
    fn from_shared(
        ctx: Arc<VkContext>,
        pipelines: Arc<VkPipelineSet>,
        caps: backend_api::DeviceCaps,
        max_storage_binding: u64,
        tally: Arc<backend_api::MemoryTally>,
    ) -> Result<VulkanBackend, String> {
        let pool = unsafe { new_pool(&ctx.device)? };
        let profile = VkProfile::new(pipelines.pipelines.len());
        let names = pipelines.names.clone();
        // Persistent command buffers for this handle's own async ring -
        // allocated once, reset and re-recorded per flush from here on
        // (never freed until this handle drops). Allocation touches the
        // shared `command_pool`, so it needs the same external
        // synchronisation every other pool touch in this file takes.
        let ring: Vec<CmdSlot> = unsafe {
            let _guard = ctx.queue_guard();
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(ctx.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(RING_SIZE as u32);
            ctx.device
                .allocate_command_buffers(&alloc)
                .map_err(|e| format!("allocate async command-buffer ring: {e}"))?
                .into_iter()
                .map(|cmd| CmdSlot { cmd, outstanding: None })
                .collect()
        };
        let recycler = Arc::new(Recycler {
            ctx: ctx.clone(),
            free_uniforms: Mutex::new(std::collections::HashMap::new()),
            free_sets: Mutex::new(std::collections::HashMap::new()),
            uniforms_alive: AtomicU64::new(0),
        });
        Ok(VulkanBackend {
            ctx,
            caps,
            max_storage_binding,
            pipelines,
            stats: OpCounters::default(),
            pools: Mutex::new(vec![pool]),
            pending: Mutex::new(Vec::new()),
            flushing: Mutex::new(()),
            pending_workgroups: AtomicU64::new(0),
            recycler,
            profile,
            serialize_all: std::sync::atomic::AtomicBool::new(false),
            names,
            ring: Mutex::new(ring),
            ring_cursor: AtomicU64::new(0),
            native: Mutex::new(Vec::new()),
            tally,
        })
    }

    /// Vulkan's [`ComponentTypeKHR`](vk::ComponentTypeKHR) restricted to the
    /// component types [`backend_api::DType`] can actually express - `None`
    /// for anything else (`SINT32` int8-accumulator shapes among them: this
    /// engine's `DType` has no int32 accumulator tier). A cooperative-matrix
    /// shape this cannot fully map (any of `a`/`b`/`accum` returning `None`)
    /// is dropped rather than represented lossily - see
    /// [`Self::query_caps`]'s matrix-shape loop.
    fn coopmat_component_to_dtype(t: vk::ComponentTypeKHR) -> Option<backend_api::DType> {
        match t {
            vk::ComponentTypeKHR::FLOAT16 => Some(backend_api::DType::F16),
            vk::ComponentTypeKHR::FLOAT32 => Some(backend_api::DType::F32),
            vk::ComponentTypeKHR::SINT8 => Some(backend_api::DType::I8),
            _ => None,
        }
    }

    /// Fill [`backend_api::DeviceCaps`] from the physical device. Everything
    /// here is queried, never assumed: `I8`'s tier comes from the measured
    /// DP4A property the context established at device creation (`Native`
    /// when present, `Emulated` - the kernel still runs, just not on
    /// dedicated hardware - when absent, never `Absent`: `dot4I8Packed` is
    /// core WGSL and this backend compiles it through the same naga path
    /// `backend-wgpu` does), `F16`'s tier comes from the measured
    /// `shaderFloat16` bit, and neither is a speed claim - Pascal reports
    /// real, queried `Native` f16 at 1/64 rate; whether that is ever WORTH
    /// using is a measured `is_fast` question, not this query's.
    fn query_caps(ctx: &VkContext) -> backend_api::DeviceCaps {
        use backend_api::arch::{ArchDesc, MatShape, MatrixEngine, MatrixKind, TierLevel, TierSupport};
        use backend_api::{DType, DeviceCaps, DeviceClass};
        let props = unsafe { ctx.instance.get_physical_device_properties(ctx.physical_device) };
        let class = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => DeviceClass::DiscreteGpu,
            vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceClass::IntegratedGpu,
            // A software rasteriser executes on host cores.
            vk::PhysicalDeviceType::CPU => DeviceClass::Cpu,
            // Unknown/virtual: conservative middle; unified memory is decided
            // separately so this assumes no zero-copy.
            _ => DeviceClass::IntegratedGpu,
        };
        // Subgroup width (Vulkan 1.1 core; the context already requires 1.1+).
        let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub);
        unsafe { ctx.instance.get_physical_device_properties2(ctx.physical_device, &mut p2) };

        let mut arch = ArchDesc::default();
        arch.set_tier(
            DType::I8,
            TierSupport {
                level: if ctx.prec.dp4a { TierLevel::Native } else { TierLevel::Emulated },
                ..Default::default()
            },
        );
        // Storage-tier bf16/f16, as on `backend-wgpu`: the `#w=bf16`/`#w=f16` kernel variants decode packed words to
        // f32 with core WGSL integer/bitcast arithmetic, which this backend compiles to SPIR-V like every other kernel,
        // so they need no device feature. Reporting them absent made `Ops::lands` widen every bf16 weight to f32 here
        // (twice the bytes, and not the tier a test or a model asked for) while the same kernels ran on wgpu.
        arch.set_tier(DType::BF16, TierSupport { level: TierLevel::Storage, ..Default::default() });
        arch.set_tier(
            DType::F16,
            TierSupport {
                level: if ctx.prec.f16 { TierLevel::Native } else { TierLevel::Storage },
                ..Default::default()
            },
        );
        if ctx.caps.feature_supported && !ctx.caps.shapes.is_empty() {
            let shapes = ctx
                .caps
                .shapes
                .iter()
                .filter_map(|s| {
                    Some(MatShape {
                        m: s.m,
                        n: s.n,
                        k: s.k,
                        a: Self::coopmat_component_to_dtype(s.a_type)?,
                        b: Self::coopmat_component_to_dtype(s.b_type)?,
                        accum: Self::coopmat_component_to_dtype(s.c_type)?,
                        scope_width: None,
                    })
                })
                .collect();
            arch.matrix = Some(MatrixEngine { kind: MatrixKind::CoopMatrix, shapes });
        }

        DeviceCaps {
            class,
            compute_units: None, // core Vulkan exposes no SM/CU count
            max_workgroup_size: props.limits.max_compute_work_group_invocations,
            workgroup_mem_bytes: props.limits.max_compute_shared_memory_size,
            workgroup_mem_opt_in_bytes: props.limits.max_compute_shared_memory_size,
            subgroup_size: (sub.subgroup_size > 0).then_some(sub.subgroup_size),
            unified_memory: matches!(
                props.device_type,
                vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::CPU
            ),
            workgroup_reductions: true, // real barrier semantics (SPIR-V)
            // Measured by `gpu_core::roof`, never reported by Vulkan.
            peak_bandwidth_gbs: None,
            peak_gflops: None,
            numeric: arch.numeric_view(),
            arch,
        }
    }

    /// The first `kind` value that refers to a runtime-[`Self::register_native`]d
    /// kernel rather than this handle's fixed WGSL catalogue
    /// (`self.pipelines.pipelines`, sized once at construction and never
    /// grown). A native kind can never collide with a catalogue one: the
    /// catalogue's length is fixed before any `register_native` call could
    /// possibly run, so `kind >= native_base()` is a stable, exact test - not
    /// an arbitrary reserved sentinel that could theoretically collide with a
    /// future larger kernel catalogue.
    fn native_base(&self) -> usize {
        self.pipelines.pipelines.len()
    }

    /// Resolve `kind` (from either space - see [`Self::native_base`]) to what
    /// [`Self::record`] and the two dispatch sites ([`Self::flush`]'s serial
    /// branch, [`Self::record_dispatches`]) need, so both spaces share the
    /// EXACT SAME recording/dispatch/hazard-analysis/profiling code with no
    /// per-call-site branch on which space `kind` came from.
    fn resolve_kernel(&self, kind: usize) -> ResolvedKernel {
        let base = self.native_base();
        if kind < base {
            let kp = self.pipelines.get(kind);
            ResolvedKernel {
                set_layout: kp.set_layout,
                layout: kp.layout,
                pipeline: kp.pipeline,
                bindings: kp.bindings.clone(),
                wgsize: self.pipelines.wgsizes[kind],
            }
        } else {
            let native = self.native.lock().unwrap_or_else(|e| e.into_inner());
            let e = native.get(kind - base).unwrap_or_else(|| panic!("VulkanBackend: kind {kind} names no registered kernel (native_base={base}, {} native kernels registered)", native.len()));
            ResolvedKernel {
                set_layout: e.set_layout,
                layout: e.layout,
                pipeline: e.pipeline,
                bindings: e.bindings.clone(),
                wgsize: e.wgsize,
            }
        }
    }

    /// [`Backend::register_native`]: build a real compute pipeline from `spec`
    /// against THIS handle's own `ctx` (never a second device - see
    /// `coopmat`'s module doc) and hand back a [`NativeId`] that
    /// [`Self::step_native`] can dispatch. `None` when this device declines
    /// `spec` - a real, expected outcome (e.g. cooperative-matrix SPIR-V on a
    /// device that never enabled the feature), never a panic; see
    /// [`coopmat::build_pipeline`]'s own doc for why a decline here is
    /// correct, not a bug.
    ///
    /// Registered kernels are per-HANDLE (see [`Self::native`]'s doc) - a
    /// `share()`/`new_like()` sibling does not see a kernel registered on a
    /// different handle onto the same device.
    pub fn register_native(&self, spec: &NativeSpec) -> Option<NativeId> {
        let entry = match coopmat::build_pipeline(&self.ctx, spec) {
            Ok(e) => e,
            Err(msg) => {
                tracing::info!(reason = %msg, "register_native: this device declined the kernel");
                return None;
            }
        };
        let base = self.native_base();
        let mut native = self.native.lock().unwrap_or_else(|e| e.into_inner());
        native.push(entry);
        Some(NativeId((base + native.len() - 1) as u32))
    }

    /// [`Backend::step_native`]: record a dispatch of `id` exactly like
    /// [`Self::step`] would for a catalogue kernel - same transient uniform,
    /// same descriptor-set recycling, same per-buffer hazard analysis at
    /// flush time, same profiling. `None` when `id` was not issued by THIS
    /// handle's [`Self::register_native`] (a stale id from a dropped handle,
    /// or one from a different backend entirely).
    ///
    /// `threads` for a native kernel means the WORKGROUP COUNT directly, not
    /// a per-invocation thread count divided by a reflected `@workgroup_size`.
    /// See [`coopmat::NativeEntry::wgsize`]'s doc for why a `NativeSpec`
    /// kernel needs its own convention here.
    pub fn step_native(&self, id: NativeId, bufs: &[&VkOwnedBuffer], params: &[u32], threads: u32) -> Option<VkStep> {
        let kind = id.0 as usize;
        let base = self.native_base();
        let in_range = kind >= base && (kind - base) < self.native.lock().unwrap_or_else(|e| e.into_inner()).len();
        if !in_range {
            return None;
        }
        Some(self.step(kind, bufs, params, threads))
    }

    /// Allocate one descriptor set with `set_layout`, growing the pool list when
    /// the active pool is exhausted (never resets — see [`VulkanBackend::pools`]).
    fn alloc_set(&self, set_layout: vk::DescriptorSetLayout) -> vk::DescriptorSet {
        self.stats.bind_groups.fetch_add(1, Ordering::Relaxed);
        let dev = &self.ctx.device;
        let set_layouts = [set_layout];
        let mut pools = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(*pools.last().unwrap())
            .set_layouts(&set_layouts);
        unsafe {
            match dev.allocate_descriptor_sets(&info) {
                Ok(s) => s[0],
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY) | Err(vk::Result::ERROR_FRAGMENTED_POOL) => {
                    let pool = new_pool(dev).expect("grow descriptor pool");
                    pools.push(pool);
                    let info = vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&set_layouts);
                    dev.allocate_descriptor_sets(&info).expect("allocate from fresh pool")[0]
                }
                Err(e) => panic!("allocate_descriptor_sets: {e}"),
            }
        }
    }

    // ---- buffers ----

    /// Hand a fresh device buffer to its owner, counting its bytes into this handle family's tally.
    fn own(&self, inner: VkBuffer) -> VkOwnedBuffer {
        self.tally.add(inner.size);
        VkOwnedBuffer { inner, tally: self.tally.clone(), ctx: self.ctx.clone() }
    }

    pub fn storage(&self, n: u64) -> VkOwnedBuffer {
        let b = self.ctx.storage(n * 4, vk::BufferUsageFlags::empty());
        self.ctx.zero(&b); // zero-init like wgpu/CPU storage
        self.own(b)
    }

    pub fn storage_init(&self, _name: &str, data: &[f32]) -> VkOwnedBuffer {
        let b = self.ctx.storage((data.len() * 4).max(4) as u64, vk::BufferUsageFlags::empty());
        if data.is_empty() {
            self.ctx.zero(&b);
        } else {
            self.ctx.upload(&b, bytemuck::cast_slice(data)); // fully covers the buffer
        }
        self.own(b)
    }

    pub fn buffer(&self, _label: &str, size: u64, usage: BufUsage) -> VkOwnedBuffer {
        let extra = if usage.contains(BufUsage::UNIFORM) {
            vk::BufferUsageFlags::UNIFORM_BUFFER
        } else {
            vk::BufferUsageFlags::empty()
        };
        let b = self.ctx.storage(size.max(4), extra);
        self.ctx.zero(&b);
        self.own(b)
    }

    pub fn uniform_dynamic(&self, len: usize) -> VkOwnedBuffer {
        // Host-visible: `write` then updates it by direct map (no staging
        // submit), matching its purpose — a caller-owned uniform rewritten
        // every iteration of a hot loop.
        let size = ((len * 4).div_ceil(16) * 16).max(16) as u64;
        let b = self.ctx.storage_host(size, vk::BufferUsageFlags::UNIFORM_BUFFER);
        self.ctx.zero(&b);
        self.own(b)
    }

    pub fn write(&self, buf: &VkOwnedBuffer, data: &[u32]) {
        // Ensure prior recorded compute ACTUALLY completes (not merely
        // reaches the device) before a host write: `flush()` alone only
        // guarantees the latter on the asynchronous path (M6.2) - a direct
        // host map into a buffer a still-executing dispatch might read or
        // write is a real data race, not just a missed optimisation. `drain`
        // is the "data is actually needed" case `flush`'s own doc names.
        self.flush();
        self.drain();
        self.ctx.upload(&buf.inner, bytemuck::cast_slice(data));
        self.stats.writes.fetch_add(1, Ordering::Relaxed);
    }

    /// [`Self::write`] at a word offset — see `Backend::write_at`.
    pub fn write_at(&self, buf: &VkOwnedBuffer, offset_words: u64, data: &[u32]) {
        self.flush();
        self.drain();
        self.ctx.upload_at(&buf.inner, bytemuck::cast_slice(data), offset_words * 4);
        self.stats.writes.fetch_add(1, Ordering::Relaxed);
    }

    pub fn read(&self, buf: &VkOwnedBuffer, n: usize) -> Vec<f32> {
        self.stats.readbacks.fetch_add(1, Ordering::Relaxed);
        self.flush();
        self.drain();
        let bytes = self.ctx.download(&buf.inner, n * 4);
        bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
    }

    pub fn poll_wait(&self) {
        self.flush();
        self.drain();
    }

    // ---- dispatch ----

    /// Build a dispatch around a backend-owned uniform holding `params`,
    /// leased to the returned step (see [`VkStep::lease`]).
    pub fn step(&self, kind: usize, bufs: &[&VkOwnedBuffer], params: &[u32], threads: u32) -> VkStep {
        self.step_sliced(kind, bufs, &[], params, threads)
    }

    /// Build a dispatch around a caller-owned uniform buffer (reused across runs).
    pub fn step_buf(&self, kind: usize, ubuf: &VkOwnedBuffer, bufs: &[&VkOwnedBuffer], threads: u32) -> VkStep {
        let set = self.alloc_set(self.resolve_kernel(kind).set_layout);
        self.record(kind, set, &ubuf.inner, bufs, &[], threads)
    }

    /// Build a dispatch where each storage buffer binds the sub-range
    /// `offsets[i] = (word_offset, word_len)` (`word_len == 0` => to end).
    pub fn step_sliced(
        &self,
        kind: usize,
        bufs: &[&VkOwnedBuffer],
        offsets: &[(u64, u64)],
        params: &[u32],
        threads: u32,
    ) -> VkStep {
        let uniform = self.make_uniform(params);
        let recycled = self.recycler.free_sets.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&kind).and_then(Vec::pop);
        let set = recycled.unwrap_or_else(|| self.alloc_set(self.resolve_kernel(kind).set_layout));
        let mut step = self.record(kind, set, &uniform, bufs, offsets, threads);
        step.lease = Some(Arc::new(StepLease { kind, set, uniform, recycler: self.recycler.clone() }));
        step
    }

    /// Total `vkQueueSubmit` calls since construction. Perf observability for
    /// `tests/perf_contract.rs`. Since M6.2, a submit counted here is NOT
    /// necessarily a blocking submit+fence wait: the fast path
    /// (`flush_async`) submits signalling a timeline semaphore and returns
    /// immediately - see [`Self::async_inflight_count`] for how many of
    /// this handle's own counted submits are still outstanding right now.
    pub fn queue_submits(&self) -> u64 {
        self.ctx.submits.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// How many of this handle's own asynchronous (M6.2) submissions are
    /// currently outstanding - recorded and submitted to the device, but not
    /// yet confirmed complete (no `drain`/`read`/`poll_wait` has retired
    /// them). Bounded by `RING_SIZE`: a caller that keeps flushing without
    /// ever reading back cannot grow this past the ring's own size, because
    /// the `(RING_SIZE + 1)`th flush must wait for and retire the oldest slot
    /// before it can reuse it. Test observability for
    /// `tests/async_submit.rs`; always `0` on a device without a timeline
    /// semaphore (the ring is allocated but never used on that fallback).
    pub fn async_inflight_count(&self) -> usize {
        self.ring.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|s| s.outstanding.is_some()).count()
    }

    /// The async ring's fixed capacity ([`RING_SIZE`]). Test observability
    /// for `tests/async_submit.rs`, so its "N submissions in flight"
    /// assertions read the real constant instead of a copy that could drift.
    pub fn async_ring_capacity(&self) -> usize {
        RING_SIZE
    }

    /// Whether this device is using the asynchronous submission path at all
    /// (`self.ctx.timeline_supported()`) - false only on the defensive
    /// fallback for a device without a timeline semaphore, which no driver
    /// this workspace has run on actually hits. Test observability so
    /// `tests/async_submit.rs` can skip its pipelining-specific assertions
    /// (loudly) rather than fail on such a device.
    pub fn async_capable(&self) -> bool {
        self.ctx.timeline_supported()
    }

    /// Total `VkBufferMemoryBarrier`s emitted by `flush_chunk`'s per-buffer
    /// hazard analysis since construction - one per buffer a dispatch actually
    /// depended on from an earlier not-yet-synchronised write in the same
    /// batch. Perf observability for `tests/perf_contract.rs`: a batch of `n`
    /// dispatches that share no buffers at all costs 0, not the `n-1` the
    /// blanket `VkMemoryBarrier` this replaced always paid.
    pub fn barrier_count(&self) -> u64 {
        self.stats.barriers.load(Ordering::Relaxed)
    }

    /// Transient uniform buffers currently alive (leased to a live step, or
    /// idle for reuse). Bounded by the steps alive at once, not by how many
    /// were ever built.
    pub fn transient_uniform_count(&self) -> usize {
        self.recycler.uniforms_alive.load(Ordering::Relaxed) as usize
    }

    /// A transient per-dispatch uniform: recycled from `free_uniforms` when one
    /// of the right size is idle, else a fresh HOST-VISIBLE allocation. Both the
    /// zero (pad bytes) and the params write go through a direct map — building
    /// a dispatch performs NO queue submits. (The old DEVICE_LOCAL version cost
    /// a fill submit + a staged-copy submit — two blocking GPU round trips — per
    /// dispatch per frame, which serialized inference by orders of magnitude.)
    fn make_uniform(&self, params: &[u32]) -> VkBuffer {
        self.stats.uniform_allocs.fetch_add(1, Ordering::Relaxed);
        let size = ((params.len() * 4).div_ceil(16) * 16).max(16) as u64;
        let idle = self.recycler.free_uniforms.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&size).and_then(Vec::pop);
        let b = idle.unwrap_or_else(|| {
            self.recycler.uniforms_alive.fetch_add(1, Ordering::Relaxed);
            self.ctx.storage_host(size, vk::BufferUsageFlags::UNIFORM_BUFFER)
        });
        self.ctx.zero(&b); // pad bytes beyond `params` must be 0 (mapped memset)
        if !params.is_empty() {
            self.ctx.upload(&b, bytemuck::cast_slice(params)); // mapped memcpy
        }
        b
    }

    /// Wire `set` (for `kind`'s layout, and named by no live step) with the
    /// uniform (binding 0) and the storage buffers (bindings 1..) - optionally
    /// sub-ranged - and return the step, without a lease.
    fn record(
        &self,
        kind: usize,
        set: vk::DescriptorSet,
        ubuf: &VkBuffer,
        bufs: &[&VkOwnedBuffer],
        offsets: &[(u64, u64)],
        threads: u32,
    ) -> VkStep {
        let rk = self.resolve_kernel(kind);
        let dev = &self.ctx.device;

        // Build the binding metadata first (binding 0 = uniform; the storage
        // bindings consume `bufs` in order), then materialise the buffer-info
        // slices in a fixed Vec so the `WriteDescriptorSet`s can borrow stable
        // addresses (no further pushes after this point).
        let mut meta: Vec<(u32, vk::DescriptorType, vk::DescriptorBufferInfo)> =
            Vec::with_capacity(rk.bindings.len());
        let mut accesses = [VkAccess { buffer: vk::Buffer::null(), write: false }; MAX_STORAGE_BINDINGS];
        let mut n_access = 0usize;
        let mut storage_i = 0usize;
        for b in &rk.bindings {
            let (vkbuf, off_b, range_b, ty) = if b.is_uniform {
                (ubuf.buffer, 0u64, ubuf.size, vk::DescriptorType::UNIFORM_BUFFER)
            } else {
                let buf = bufs[storage_i];
                let (off_w, len_w) = offsets.get(storage_i).copied().unwrap_or((0, 0));
                let off = off_w * 4;
                let range = if len_w == 0 { buf.bytes() - off } else { len_w * 4 };
                storage_i += 1;
                accesses[n_access] = VkAccess { buffer: buf.inner.buffer, write: b.is_write };
                n_access += 1;
                (buf.inner.buffer, off, range, vk::DescriptorType::STORAGE_BUFFER)
            };
            meta.push((
                b.binding,
                ty,
                vk::DescriptorBufferInfo::default().buffer(vkbuf).offset(off_b).range(range_b),
            ));
        }
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = meta.iter().map(|&(_, _, bi)| [bi]).collect();
        let writes: Vec<vk::WriteDescriptorSet> = meta
            .iter()
            .zip(infos.iter())
            .map(|(&(binding, ty, _), info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding)
                    .descriptor_type(ty)
                    .buffer_info(info)
            })
            .collect();
        unsafe { dev.update_descriptor_sets(&writes, &[]) };
        // The set now names these raw handles, and will keep naming them until
        // its lease drops (`StepLease::drop`) or, for a caller-held
        // `step_buf` set, for as long as this backend lives. Registering HERE
        // rather than at `submit` is the whole point: a buffer dropped between
        // building a step and submitting it must not be destroyed - see
        // `VkContext::reclaim_dead`. The uniform is included because
        // `uniform_dynamic` hands the caller an ownable buffer that can be
        // dropped just like a storage one.
        let named: Vec<vk::Buffer> =
            std::iter::once(ubuf.buffer).chain(bufs.iter().map(|b| b.inner.buffer)).collect();
        self.ctx.set_names(set, &named);
        let (gx, gy) = backend_api::grid_ws(threads, rk.wgsize);
        let sliced = offsets.iter().any(|&(off, _)| off > 0);
        VkStep { kind, set, gx, gy, sliced, lease: None, accesses, n_access: n_access as u8 }
    }

    pub fn submit(&self, clears: &[&VkOwnedBuffer], steps: &[VkStep]) {
        self.stats.submits.fetch_add(1, Ordering::Relaxed);
        self.stats.dispatches.fetch_add(steps.len() as u64, Ordering::Relaxed);
        if !clears.is_empty() {
            // Match wgpu: complete prior work, then zero the buffers, before the
            // new steps (which may read them) are queued. `drain` (not just
            // `flush`) because `run_clears` submits through its own
            // fence-based, timeline-independent path (`begin_cmd`/
            // `end_and_wait`) - its fence proves nothing about an earlier
            // asynchronous (M6.2) batch this handle has outstanding, so that
            // batch must be confirmed complete first, not merely submitted.
            self.flush();
            self.drain();
            self.run_clears(clears);
        }
        // Recorded but not yet submitted: until these run, the buffers they
        // name must not be destroyed even if their Rust owners drop (see
        // `VkContext::reclaim_dead`).
        self.ctx.steps_recorded(steps.len() as u64);
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(steps);

        // M6.9 safety valve (see `max_unsynced_workgroups`'s doc): a caller
        // that never calls `read`/`poll_wait`/`Backend::flush` between
        // `submit`s can otherwise grow `pending` into one unbounded command
        // buffer. Force a real host-synchronised flush once accumulated
        // dispatch SIZE (not count - see the doc for why) crosses the
        // ceiling, so no single submission can run long enough to trip this
        // driver's own hang-detection reset regardless of how the caller
        // batches its own `submit`/`flush` calls.
        let added: u64 = steps.iter().map(|s| s.gx as u64 * s.gy as u64).sum();
        if self.pending_workgroups.fetch_add(added, Ordering::Relaxed) + added >= max_unsynced_workgroups() {
            self.flush();
            self.drain();
        }
    }

    fn run_clears(&self, clears: &[&VkOwnedBuffer]) {
        let dev = &self.ctx.device;
        unsafe {
            let (cmd, guard) = self.begin_cmd();
            for c in clears {
                dev.cmd_fill_buffer(cmd, c.inner.buffer, 0, c.inner.size, 0);
            }
            self.end_and_wait(cmd, guard);
        }
    }

    /// Send every pending dispatch to the device. On the fast path (no Intel-
    /// ANV workaround, no `--kernel-profile` timing) this is asynchronous, per
    /// `Backend::flush`'s own contract ("WITHOUT waiting for completion"):
    /// the batch is recorded into a reused ring slot ([`CmdSlot`]) and
    /// submitted signalling the shared timeline semaphore, with NO host wait
    /// here - see [`Self::flush_async`]. A caller that actually needs the
    /// result calls [`Self::drain`] (via `read`/`poll_wait`/`write`), which is
    /// the "no host wait unless data is actually needed" half of M6.2.
    ///
    /// The Intel-ANV serialize workaround and `--kernel-profile` device-timing
    /// paths are unchanged from before M6.2: both already need a host wait
    /// for reasons unrelated to pipelining (a real driver barrier bug; timestamp
    /// query results must be read back before they can be recorded), so
    /// making them asynchronous would buy nothing while adding risk to two
    /// paths a real driver-hazard hunt on this exact hardware has already
    /// shown are where GPU synchronisation bugs hide. Both call
    /// [`Self::drain`] first, so an asynchronous batch this
    /// handle already has outstanding is confirmed complete before either
    /// runs - required because their own fence proves nothing about a
    /// DIFFERENT, timeline-signalled submission.
    fn flush(&self) {
        let _flushing = self.flushing.lock().unwrap_or_else(|e| e.into_inner());
        let steps: Vec<VkStep> = std::mem::take(&mut *self.pending.lock().unwrap_or_else(|e| e.into_inner()));
        // `pending` is now empty - keep `pending_workgroups` (M6.9) in sync
        // regardless of who triggered this flush (an explicit caller call, or
        // `submit`'s own safety-valve check).
        self.pending_workgroups.store(0, Ordering::Relaxed);
        if steps.is_empty() {
            // This handle has nothing recorded; `reclaim_dead` still checks the
            // DEVICE-wide count before freeing. It is the only reclaim point a
            // caller that allocates and drops without ever dispatching reaches.
            self.ctx.reclaim_dead();
            return;
        }
        let dev = &self.ctx.device;
        // Serialize (submit+fence per dispatch) when the batch contains a sliced
        // (sub-range) binding: **Intel ANV's** compute-compute pipeline barrier
        // does not reliably make a prior dispatch's writes visible across a
        // non-zero descriptor offset, but a queue-submit/fence boundary does. This
        // is an Intel driver bug — on other vendors the standard memory barrier is
        // correct, and serializing there is pure waste (a per-frame model with a
        // vocab-tiled embedding does ~one submit+fence per *dispatch* instead of
        // one per *frame*: on an NVIDIA P40 the TTS Talker forward measured slower,
        // not faster).
        // Gate the workaround to Intel (vendor 0x8086); `set_serialized_dispatch` forces it everywhere.
        const VENDOR_INTEL: u32 = 0x8086;
        let force_serial = self.serialize_all.load(Ordering::Relaxed);
        let vendor_needs_serial = self.ctx.vendor_id == VENDOR_INTEL;
        if force_serial || (vendor_needs_serial && steps.iter().any(|s| s.sliced)) {
            self.drain_locked();
            let time_this = self.timing_active();
            unsafe {
                for s in &steps {
                    let (cmd, guard) = self.begin_cmd();
                    let qp = time_this.then(|| self.timestamp_pool());
                    if let Some(qp) = qp {
                        dev.cmd_reset_query_pool(cmd, qp, 0, 2);
                        dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                    }
                    let rk = self.resolve_kernel(s.kind);
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, rk.pipeline);
                    dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, rk.layout, 0, &[s.set], &[]);
                    dev.cmd_dispatch(cmd, s.gx, s.gy, 1);
                    if let Some(qp) = qp {
                        dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 1);
                    }
                    self.end_and_wait(cmd, guard);
                    // Each dispatch here already pays its own submit+fence, so
                    // timing it individually (unlike the batched branch below)
                    // costs nothing extra and distorts nothing — the isolation
                    // this branch exists for is already the unit being timed.
                    if let Some(qp) = qp {
                        let ts = self.read_timestamps(qp, 2);
                        self.record_timing(&[s.kind], &ts);
                    }
                }
            }
            self.retire_batch(steps);
            return;
        }
        let time_this = self.timing_active();
        if time_this {
            // Time every dispatch in the batch, even one bigger than a single
            // query pool's capacity: split into bounded sub-batches of at most
            // `MAX_TIMED_DISPATCHES` steps, each recorded, submitted and
            // fence-waited independently (`flush_chunk`), with every
            // sub-batch's timestamps folded into the same per-kernel
            // accumulator. Reading a timestamp query's results requires the
            // submission that wrote them to have already completed, so this
            // path needs its own host wait regardless of the async path
            // below - there is nothing to pipeline here.
            self.drain_locked();
            unsafe {
                for chunk in steps.chunks(MAX_TIMED_DISPATCHES) {
                    self.flush_chunk(chunk, true);
                }
            }
            self.retire_batch(steps);
            return;
        }
        // The fast path: no Intel workaround, no profiling. Asynchronous when
        // the device has a timeline semaphore (every driver this workspace
        // has run on); a fence-based single submission otherwise, matching
        // this backend's behaviour before M6.2 exactly.
        if self.ctx.timeline_supported() {
            unsafe { self.flush_async(steps) };
        } else {
            unsafe { self.flush_chunk(&steps, false) };
            self.retire_batch(steps);
        }
    }

    /// Record `steps` into the next slot of this handle's persistent command-
    /// buffer ring and submit it signalling the shared timeline semaphore -
    /// **no host wait**. A slot is only ever waited on when the ring wraps
    /// back around to REUSE it (`RING_SIZE` submissions later), which is the
    /// actual "N submissions in flight" this milestone asks for: up to
    /// `RING_SIZE - 1` prior batches may still be executing on the device
    /// when this one is submitted.
    ///
    /// # Safety
    /// Requires `self.ctx.timeline_supported()` and a live device/queue.
    unsafe fn flush_async(&self, steps: Vec<VkStep>) {
        let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let n = ring.len();
        let idx = (self.ring_cursor.fetch_add(1, Ordering::Relaxed) as usize) % n;
        // This slot's command buffer must not be reset/re-recorded while its
        // previous submission might still be executing on the device
        // (`vkResetCommandBuffer` on a buffer in the pending state is
        // invalid). Waiting HERE - not at submit time - is what bounds the
        // number of submissions in flight to `RING_SIZE` without ever
        // waiting on every flush.
        if let Some(prev) = ring[idx].outstanding.take() {
            self.ctx.timeline_wait(prev.value);
            self.retire_batch(prev.steps);
        }
        let cmd = ring[idx].cmd;
        let dev = &self.ctx.device;
        let value;
        {
            let _guard = self.ctx.queue_guard();
            // Taken under the queue lock: a timeline signal must exceed the semaphore's value when it executes, so
            // values reach the queue in the order they are drawn. Drawn before the lock, a handle could submit 40
            // while another still held 39, which is invalid and loses the device.
            value = self.ctx.timeline_next();
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .expect("reset async ring command buffer");
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .expect("begin async ring command buffer");
            self.record_dispatches(cmd, &steps, |_| {});
            dev.end_command_buffer(cmd).expect("end async ring command buffer");
            let signal_sems = [self.ctx.timeline_semaphore().expect("flush_async requires a timeline semaphore")];
            let signal_values = [value];
            let mut tinfo = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signal_values);
            let cmds = [cmd];
            let submit = vk::SubmitInfo::default()
                .command_buffers(&cmds)
                .signal_semaphores(&signal_sems)
                .push_next(&mut tinfo);
            dev.queue_submit(self.ctx.queue, &[submit], vk::Fence::null()).expect("queue_submit (async)");
            self.ctx.submits.fetch_add(1, Ordering::Relaxed);
        }
        ring[idx].outstanding = Some(Outstanding { value, steps });
    }

    /// Wait for every one of THIS handle's own outstanding asynchronous
    /// submissions to actually complete, and retire each one (release its
    /// descriptor sets/uniforms, decrement `ctx.pending_steps`). The "data is
    /// actually needed" synchronisation point M6.2's contract calls for -
    /// `read`/`poll_wait`/`write` call this after `flush()`; a caller that
    /// only ever `submit()`s and `flush()`es never pays a host wait at all.
    ///
    /// A no-op (cheap) when nothing is outstanding, so calling it
    /// unconditionally is always safe, including on a device with no
    /// timeline semaphore (the ring then never has an outstanding entry).
    fn drain(&self) {
        let _flushing = self.flushing.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_locked();
    }

    /// [`Self::drain`] for a caller already holding `flushing` (a flush that must complete what is outstanding first).
    fn drain_locked(&self) {
        let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        // Timeline values are strictly increasing on this ONE semaphore, so
        // waiting once for the highest value any slot is holding implies
        // every earlier value already passed too - one `vkWaitSemaphores`
        // call retires the whole ring, not `RING_SIZE` of them.
        let target = ring.iter().filter_map(|s| s.outstanding.as_ref().map(|o| o.value)).max();
        if let Some(value) = target {
            unsafe { self.ctx.timeline_wait(value) };
        }
        for slot in ring.iter_mut() {
            if let Some(o) = slot.outstanding.take() {
                self.retire_batch(o.steps);
            }
        }
    }

    /// Record, submit and fence-wait ONE bounded sub-batch of `flush`'s
    /// pending steps into its own command buffer - the unit `flush` splits an
    /// oversized batch into so every sub-batch still fits the timestamp query
    /// pool (see [`MAX_TIMED_DISPATCHES`]'s doc). `chunk.len()` must be `<=
    /// MAX_TIMED_DISPATCHES` when `time_this` is set, so `chunk.len() + 1`
    /// timestamp marks always fit the pool's `MAX_TIMED_DISPATCHES + 1`
    /// capacity - `flush` guarantees this via its `chunk_size`.
    ///
    /// # Safety
    /// Same preconditions as the other `unsafe fn`s on this type: a live
    /// device/queue and `chunk`'s descriptor sets/pipelines valid for it.
    unsafe fn flush_chunk(&self, chunk: &[VkStep], time_this: bool) {
        let dev = &self.ctx.device;
        let query_pool = time_this.then(|| self.timestamp_pool());
        let (cmd, guard) = self.begin_cmd();
        if let Some(qp) = query_pool {
            dev.cmd_reset_query_pool(cmd, qp, 0, (chunk.len() + 1) as u32);
            dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
        }
        self.record_dispatches(cmd, chunk, |i| {
            if let Some(qp) = query_pool {
                dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, (i + 1) as u32);
            }
        });
        self.end_and_wait(cmd, guard);
        if let Some(qp) = query_pool {
            let ts = self.read_timestamps(qp, (chunk.len() + 1) as u32);
            let kinds: Vec<usize> = chunk.iter().map(|s| s.kind).collect();
            self.record_timing(&kinds, &ts);
        }
    }

    /// Emit the per-buffer hazard analysis (see [`Self::flush_chunk`]'s doc,
    /// unchanged by M6.2) plus the bind+dispatch pair for every step in
    /// `chunk`, into an already-begun `cmd`. Shared by the synchronous
    /// (`flush_chunk`: serial-workaround and `--kernel-profile` timing paths)
    /// and asynchronous (`flush_async`, M6.2) recording paths so this hazard
    /// analysis has exactly one implementation rather than two copies that
    /// could drift. `on_dispatch(i)` runs immediately after dispatch `i` is
    /// recorded, letting a caller interleave a timestamp write without this
    /// function knowing anything about profiling.
    ///
    /// # Safety
    /// Same preconditions as [`Self::flush_chunk`]: a live device/queue and
    /// `chunk`'s descriptor sets/pipelines valid for it, `cmd` already begun.
    unsafe fn record_dispatches(&self, cmd: vk::CommandBuffer, chunk: &[VkStep], mut on_dispatch: impl FnMut(usize)) {
        let dev = &self.ctx.device;
        // `dirty_write`: buffers written by an earlier dispatch, not yet
        // barriered - any later touch (read OR write) needs a barrier
        // (read-after-write, write-after-write).
        //
        // `dirty_read`: buffers READ (not written) by an earlier dispatch,
        // not yet barriered - only a later WRITE needs a barrier against
        // these (write-after-read). Two concurrent reads never race, so a
        // later read against a `dirty_read` buffer needs nothing.
        //
        // Missing `dirty_read` entirely was a real gap (M6.7): a dispatch
        // that only reads buffer `x` never marked it dirty, so a LATER
        // dispatch overwriting `x` got no barrier at all - the write could
        // start before the earlier read had consumed the old value. Root-
        // caused via a real Qwen3.5 GQA-layer forward on this workspace's
        // Intel Arc (Meteor Lake) iGPU, where this exact gap produced an
        // outright `ERROR_DEVICE_LOST`, not merely a wrong answer - see
        // `tests/perf_contract.rs`'s `a_write_after_read_hazard_is_not_yet_
        // detected` for the minimal reproduction (`barrier_count()` was 0
        // for a real write-after-read dependency before this fix).
        let mut dirty_write: std::collections::HashSet<vk::Buffer> = std::collections::HashSet::new();
        let mut dirty_read: std::collections::HashSet<vk::Buffer> = std::collections::HashSet::new();
        let mut needed: Vec<vk::Buffer> = Vec::new();
        for (i, s) in chunk.iter().enumerate() {
            let accesses = &s.accesses[..s.n_access as usize];
            if i > 0 {
                needed.clear();
                for acc in accesses {
                    // Both `.remove()` calls run unconditionally (not
                    // short-circuited) so a buffer that is - invariantly -
                    // in at most one of the two sets still gets cleared from
                    // whichever one it is actually in.
                    let was_dirty_write = dirty_write.remove(&acc.buffer);
                    let was_dirty_read = acc.write && dirty_read.remove(&acc.buffer);
                    if was_dirty_write || was_dirty_read {
                        needed.push(acc.buffer);
                    }
                }
                if !needed.is_empty() {
                    let barriers: Vec<vk::BufferMemoryBarrier> = needed
                        .iter()
                        .map(|&buffer| {
                            vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                                .buffer(buffer)
                                .offset(0)
                                .size(vk::WHOLE_SIZE)
                        })
                        .collect();
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &barriers,
                        &[],
                    );
                    self.stats.barriers.fetch_add(barriers.len() as u64, Ordering::Relaxed);
                }
            }
            let rk = self.resolve_kernel(s.kind);
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, rk.pipeline);
            dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, rk.layout, 0, &[s.set], &[]);
            dev.cmd_dispatch(cmd, s.gx, s.gy, 1);
            on_dispatch(i);
            // Writes first, and only THEN reads that no write in this same
            // dispatch already claimed - an in-place read+write of one
            // buffer (bound twice, or the same handle at two bindings) must
            // land in `dirty_write` only, never straggle into `dirty_read`
            // too (which would be redundant, not wrong, but breaks the "at
            // most one set" invariant `needed`'s dedup above relies on).
            for acc in accesses {
                if acc.write {
                    dirty_write.insert(acc.buffer);
                    dirty_read.remove(&acc.buffer);
                }
            }
            for acc in accesses {
                if !acc.write && !dirty_write.contains(&acc.buffer) {
                    dirty_read.insert(acc.buffer);
                }
            }
        }
    }

    /// Bytes currently buried (dropped, not yet `vkFreeMemory`'d) on this
    /// device - see [`VkContext::buried_bytes`]'s doc.
    pub fn buried_bytes(&self) -> u64 {
        self.ctx.buried_bytes()
    }

    /// Count of actual reclaim events on this device - see
    /// [`VkContext::reclaim_event_count`]'s doc.
    pub fn reclaim_event_count(&self) -> u64 {
        self.ctx.reclaim_event_count()
    }

    /// Retire a completed batch - the caller has already proven it idle,
    /// either by a real fence wait (`end_and_wait`, the serial/timed paths) or
    /// by a confirmed timeline value (`flush_async`/`drain`, the
    /// asynchronous path). Dropping the batch's step clones here is what lets
    /// a transient step's lease recycle its uniform and descriptor set - once
    /// the caller's own clones are gone too (see [`VkStep::lease`]).
    fn retire_batch(&self, steps: Vec<VkStep>) {
        // This batch has now run to completion, so it no longer names
        // anything. The count is dropped HERE rather than when the batch
        // left the pending list, so it never reads zero while this batch's
        // buffers are in use.
        self.ctx.steps_submitted(steps.len() as u64);
        drop(steps);
        // Buffers dropped while this batch was recorded: with nothing left
        // recorded anywhere and this batch's unheld sets released just above, this is
        // where they are actually destroyed (see `impl Drop for
        // VkOwnedBuffer`). Strictly after the release, or every buffer this
        // batch touched would still read as referenced and stay buried an
        // extra flush.
        self.ctx.reclaim_dead();
    }

    /// Whether this flush should record per-dispatch timestamps: profiling is
    /// on AND this queue family can actually write them.
    fn timing_active(&self) -> bool {
        self.profile.enabled.load(std::sync::atomic::Ordering::Relaxed) && self.ctx.timestamp_valid_bits != 0
    }

    /// The reusable timestamp query pool, created on first use, sized for
    /// `MAX_TIMED_DISPATCHES + 1` marks (enough to bracket the largest
    /// SUB-BATCH `flush_chunk` will ever be handed in one call - `flush`
    /// never hands it more than `MAX_TIMED_DISPATCHES` steps at a time, no
    /// matter how large the overall batch is).
    unsafe fn timestamp_pool(&self) -> vk::QueryPool {
        let mut slot = self.profile.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = *slot {
            return p;
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count((MAX_TIMED_DISPATCHES + 1) as u32);
        let pool = self.ctx.device.create_query_pool(&info, None).expect("create_query_pool");
        *slot = Some(pool);
        pool
    }

    /// Block for and read back `count` timestamps. Only called after
    /// `end_and_wait` has already fence-waited the command buffer that wrote
    /// them, so `WAIT` here is a formality, not an extra stall.
    unsafe fn read_timestamps(&self, pool: vk::QueryPool, count: u32) -> Vec<u64> {
        let mut buf = vec![0u64; count as usize];
        self.ctx
            .device
            .get_query_pool_results(pool, 0, &mut buf, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
            .expect("get_query_pool_results");
        buf
    }

    /// Fold `n+1` bracketing timestamps for `n` dispatches (`kinds[i]` ran
    /// between `ts[i]` and `ts[i+1]`) into the per-kernel-kind accumulator -
    /// the catalogue-sized `profile.acc` for `kind < native_base()`, or the
    /// registered [`coopmat::NativeEntry`] itself otherwise (see
    /// [`Self::native`]'s doc for why a native kernel's timing lives THERE
    /// rather than growing `profile.acc` in lockstep with a separate lock).
    ///
    /// Whole-BATCH, not per-entry (M6.8, mirroring `backend-wgpu`'s
    /// `fold_ticks`, M6.6): the first pair that is unwritten (either side
    /// reads exactly 0 - never a real GPU timestamp) or implausible (more
    /// than [`IMPLAUSIBLE_DISPATCH_MS`] for one dispatch) discards every
    /// pair in THIS call, not only the bad one - a neighbour that happens to
    /// read a small number is not proof it is correct, only proof it did not
    /// trip this particular ceiling, on the same driver, same submission
    /// that just proved it cannot be trusted.
    fn record_timing(&self, kinds: &[usize], ts: &[u64]) {
        let period_ns = self.ctx.timestamp_period_ns;
        let base = self.native_base();
        let mut deltas: Vec<(usize, f64)> = Vec::with_capacity(kinds.len());
        for (i, &kind) in kinds.iter().enumerate() {
            let (a, b) = (ts[i], ts[i + 1]);
            if a == 0 || b == 0 {
                self.profile.discarded.fetch_add(kinds.len() as u64, Ordering::Relaxed);
                eprintln!(
                    "brain: backend-vulkan timestamp query unavailable (unwritten) for dispatch {i} of {} - discarding this batch's {} pair(s) rather than folding a corrupted delta (M6.8)",
                    kinds.len(),
                    kinds.len()
                );
                return;
            }
            let dt_ms = b.saturating_sub(a) as f64 * period_ns / 1e6;
            if dt_ms > IMPLAUSIBLE_DISPATCH_MS {
                self.profile.discarded.fetch_add(kinds.len() as u64, Ordering::Relaxed);
                eprintln!(
                    "brain: backend-vulkan implausible device time {dt_ms:.1} ms for one dispatch (kind index {kind}) - discarding this whole {}-dispatch batch's timing as a corrupted timestamp-query readback, not a real number (M6.8)",
                    kinds.len()
                );
                return;
            }
            deltas.push((kind, dt_ms));
        }
        let mut acc = self.profile.acc.lock().unwrap_or_else(|e| e.into_inner());
        let mut native = self.native.lock().unwrap_or_else(|e| e.into_inner());
        for (kind, dt_ms) in deltas {
            if kind < base {
                let entry = &mut acc[kind];
                entry.0 += dt_ms;
                entry.1 += 1;
            } else if let Some(e) = native.get_mut(kind - base) {
                e.ms += dt_ms;
                e.calls += 1;
            }
        }
    }

    /// Begins recording and returns the lock guarding `ctx.queue`/
    /// `ctx.command_pool` for the whole record-submit-wait-free sequence —
    /// held from here until [`VulkanBackend::end_and_wait`] drops it. Both
    /// are shared, non-thread-safe Vulkan objects once `share()`/`new_like()`
    /// hand out a second live handle onto the same `ctx` (see
    /// `VkContext::queue_lock`'s doc comment).
    unsafe fn begin_cmd(&self) -> (vk::CommandBuffer, std::sync::MutexGuard<'_, ()>) {
        let guard = self.ctx.queue_guard();
        let dev = &self.ctx.device;
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.ctx.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = dev.allocate_command_buffers(&alloc).expect("alloc cmd")[0];
        dev.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .expect("begin cmd");
        (cmd, guard)
    }

    unsafe fn end_and_wait(&self, cmd: vk::CommandBuffer, _guard: std::sync::MutexGuard<'_, ()>) {
        self.ctx.submits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dev = &self.ctx.device;
        dev.end_command_buffer(cmd).expect("end cmd");
        let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
        let cmds = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        dev.queue_submit(self.ctx.queue, &[submit], fence).expect("queue_submit");
        let timeout_ns = gpu_wait_timeout_ns();
        match dev.wait_for_fences(&[fence], true, timeout_ns) {
            Ok(()) => {}
            // Do NOT silently retry -- report which submit wedged rather than
            // masking it with another indefinite wait.
            Err(vk::Result::TIMEOUT) => panic!(
                "GPU submit did not complete within {:.1}s (--gpu-wait-s) -- \
                 device likely wedged",
                timeout_ns as f64 / 1e9
            ),
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                panic!("GPU device lost while waiting for a submit to complete")
            }
            Err(e) => panic!("wait_for_fences: {e:?}"),
        }
        dev.destroy_fence(fence, None);
        dev.free_command_buffers(self.ctx.command_pool, &cmds);
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        // Wait for this handle's own outstanding asynchronous batches (and retire them), not for the whole device:
        // `vkDeviceWaitIdle` requires every queue of the device to be externally synchronised, so on a device other
        // handles keep submitting to from other threads it raced their `vkQueueSubmit`s, and it stalled them all.
        // Every other path of this handle is synchronous, so nothing else it recorded can still be executing.
        self.drain();
        // Recorded and never submitted: nothing runs them now, but they were counted as recorded on the device, and
        // until the count drops no dropped buffer anywhere on it is reclaimed.
        let unsent = std::mem::take(&mut *self.pending.lock().unwrap_or_else(|e| e.into_inner()));
        if !unsent.is_empty() {
            self.retire_batch(unsent);
        }
        let dev = &self.ctx.device;
        unsafe {
            // The ring's command buffers are freed here: they were allocated once in `from_shared` and reused in place
            // ever since, unlike the serial/timed paths' per-flush allocate/free via `begin_cmd`/`end_and_wait`. Idle
            // uniforms are destroyed with the `Recycler`, once no step still leases one.
            let ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
            let cmds: Vec<vk::CommandBuffer> = ring.iter().map(|s| s.cmd).collect();
            drop(ring);
            if !cmds.is_empty() {
                let _guard = self.ctx.queue_guard();
                dev.free_command_buffers(self.ctx.command_pool, &cmds);
            }
            for &pool in self.pools.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                dev.destroy_descriptor_pool(pool, None);
            }
            // Pipelines are NOT destroyed here: `self.pipelines` is an
            // `Arc<VkPipelineSet>`, possibly shared with a `share()` sibling
            // still alive. `VkPipelineSet::drop` destroys them exactly once,
            // when the last handle referencing this kernel set drops.
            //
            // `self.native` (M8.9) IS destroyed here, unconditionally: unlike
            // `pipelines`, native registrations are per-handle, never
            // `Arc`-shared with a `share()` sibling - see `Self::native`'s
            // own doc comment.
            for e in std::mem::take(&mut *self.native.lock().unwrap_or_else(|e| e.into_inner())) {
                e.destroy(dev);
            }
            if let Some(qp) = self.profile.pool.lock().unwrap_or_else(|e| e.into_inner()).take() {
                dev.destroy_query_pool(qp, None);
            }
        }
        // Model storage buffers (host-visible) are reclaimed by the OS on process
        // exit; a one-shot CLI never frees them mid-run.
    }
}

/// Create a fresh descriptor pool sized for `POOL_MAX_SETS` sets (uniform + up to
/// 8 storage buffers each). Pools are grown, never reset (see
/// [`VulkanBackend::pools`]).
unsafe fn new_pool(dev: &ash::Device) -> Result<vk::DescriptorPool, String> {
    let sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(POOL_MAX_SETS),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(POOL_MAX_SETS * 8),
    ];
    dev.create_descriptor_pool(
        &vk::DescriptorPoolCreateInfo::default().max_sets(POOL_MAX_SETS).pool_sizes(&sizes),
        None,
    )
    .map_err(|e| format!("descriptor pool: {e}"))
}

fn log_adapter(name: &str) {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| eprintln!("adapter: {name} (Vulkan compute, ash + naga WGSL->SPIR-V)"));
}

/// A weak handle onto a Vulkan device's shared state (`ctx` via the kernel
/// set's own `Arc`, plus the kernel set itself): keeps neither alive.
/// `upgrade()` reconstructs a real, fully-functional handle sharing both, iff
/// something else still holds them live — the same "the device dies with its
/// last real handle, never at process exit" contract `WeakWgpu` implements
/// for the wgpu backend, so `gpu_core::testgpu::dev`'s pool can track a
/// Vulkan device without itself keeping it alive.
struct WeakVulkan {
    pipelines: std::sync::Weak<VkPipelineSet>,
    caps: backend_api::DeviceCaps,
    max_storage_binding: u64,
}

// SAFETY: mirrors `VulkanBackend`'s own `unsafe impl Send/Sync` just below —
// the ash handles reachable through `Weak<VkPipelineSet>` are themselves
// Send+Sync (thin wrappers over a function-pointer table + handle), and this
// type holds no interior-mutable state of its own to race on.
unsafe impl Send for WeakVulkan {}
unsafe impl Sync for WeakVulkan {}

impl backend_api::WeakBackend for WeakVulkan {
    fn upgrade(&self) -> Option<Box<dyn Backend>> {
        let pipelines = self.pipelines.upgrade()?;
        let ctx = pipelines.ctx.clone();
        let backend = VulkanBackend::from_shared(ctx, pipelines, self.caps.clone(), self.max_storage_binding, Arc::default())
            .unwrap_or_else(|e| panic!("vulkan: upgrading a shared device handle: {e}"));
        Some(Box::new(backend))
    }
}

/// Neutral-handle bridge: downcast the opaque [`DeviceBuffer`]/[`Step`] back to
/// `VkOwnedBuffer`/[`VkStep`] and delegate to the inherent methods.
impl Backend for VulkanBackend {
    fn compile_all(&self) -> Result<(), String> {
        let failed: Vec<String> = (0..self.pipelines.pipelines.len()).filter_map(|k| self.pipelines.try_get(k).err().map(str::to_string)).collect();
        if failed.is_empty() {
            Ok(())
        } else {
            Err(failed.join("; "))
        }
    }
    fn kind(&self) -> &'static str {
        "vulkan"
    }
    /// A second handle onto the SAME device (instance/device/queue) and the
    /// SAME compiled pipelines, with its own command stream — the Vulkan
    /// sibling of `WgpuBackend::share_device`. Before this existed, this
    /// method fell through to the trait's `None` default and every caller of
    /// `Gpu::share`/`gpu_core::testgpu::dev` on the Vulkan backend silently
    /// built a whole new device instead of truly sharing one (see
    /// [`VkPipelineSet`]'s doc comment).
    fn share(&self) -> Option<Box<dyn Backend>> {
        let backend = Self::from_shared(self.ctx.clone(), self.pipelines.clone(), self.caps.clone(), self.max_storage_binding, self.tally.clone())
            .unwrap_or_else(|e| panic!("vulkan share: {e}"));
        Some(Box::new(backend))
    }
    /// A handle for a DIFFERENT kernel set on the SAME device — compiles
    /// fresh pipelines against the existing `ctx` rather than building a new
    /// `VkContext` (new instance + device + queue). This is the fix for the
    /// "many concurrent Vulkan devices deadlock the driver" class: before
    /// this existed, `new_like` fell through to the trait's `None` default,
    /// and `Gpu::new_like` (the caller's contract on that `None`) built an
    /// entirely separate device as a "fallback" that was actually the
    /// dangerous path, not a safe one.
    fn new_like(&self, kernels: &[(&str, &str)]) -> Option<Box<dyn Backend>> {
        let pipelines = Self::compile_pipeline_set(self.ctx.clone(), kernels).unwrap_or_else(|e| panic!("vulkan new_like: {e}"));
        let backend = Self::from_shared(self.ctx.clone(), Arc::new(pipelines), self.caps.clone(), self.max_storage_binding, Arc::default())
            .unwrap_or_else(|e| panic!("vulkan new_like: {e}"));
        Some(Box::new(backend))
    }
    fn downgrade(&self) -> Option<Box<dyn backend_api::WeakBackend>> {
        Some(Box::new(WeakVulkan {
            pipelines: Arc::downgrade(&self.pipelines),
            caps: self.caps.clone(),
            max_storage_binding: self.max_storage_binding,
        }))
    }
    /// Device-op accounting — the same counters the other two backends report,
    /// so "how many submits/readbacks did this run cost" has a real answer on
    /// every backend rather than `None` on this one.
    fn stats(&self) -> Option<backend_api::DeviceStats> {
        Some(backend_api::DeviceStats {
            submits: self.stats.submits.load(Ordering::Relaxed),
            dispatches: self.stats.dispatches.load(Ordering::Relaxed),
            readbacks: self.stats.readbacks.load(Ordering::Relaxed),
            bind_groups: self.stats.bind_groups.load(Ordering::Relaxed),
            uniform_allocs: self.stats.uniform_allocs.load(Ordering::Relaxed),
            writes: self.stats.writes.load(Ordering::Relaxed),
        })
    }

    /// Per-kernel-kind device timing via `vkCmdWriteTimestamp`, mirroring
    /// `backend-wgpu`'s contract. Returns `false` (timing NOT enabled) when
    /// this device's compute queue cannot write timestamps at all — the
    /// caller then knows to expect `kernel_times() == None`, never a
    /// silently-substituted host time.
    fn set_kernel_timing(&self, on: bool) -> bool {
        if self.ctx.timestamp_valid_bits == 0 {
            return false;
        }
        self.profile.enabled.store(on, Ordering::Relaxed);
        true
    }

    fn kernel_times(&self) -> Option<Vec<(String, f64, u64)>> {
        if self.ctx.timestamp_valid_bits == 0 {
            return None;
        }
        let acc = self.profile.acc.lock().unwrap_or_else(|e| e.into_inner());
        let native = self.native.lock().unwrap_or_else(|e| e.into_inner());
        Some(
            self.names
                .iter()
                .zip(acc.iter())
                .filter(|(_, (_, calls))| *calls > 0)
                .map(|(name, (ms, calls))| (name.clone(), *ms, *calls))
                .chain(native.iter().filter(|e| e.calls > 0).map(|e| (e.name.clone(), e.ms, e.calls)))
                .collect(),
        )
    }

    fn reset_kernel_times(&self) {
        for e in self.profile.acc.lock().unwrap_or_else(|e| e.into_inner()).iter_mut() {
            *e = (0.0, 0);
        }
        for e in self.native.lock().unwrap_or_else(|e| e.into_inner()).iter_mut() {
            e.ms = 0.0;
            e.calls = 0;
        }
        self.profile.discarded.store(0, Ordering::Relaxed);
    }

    fn dump_profile(&self) {
        let Some(mut rows) = self.kernel_times() else {
            eprintln!("=== GPU kernel time (--kernel-profile, vulkan) === unavailable: this queue cannot write timestamps");
            return;
        };
        let total: f64 = rows.iter().map(|(_, ms, _)| ms).sum();
        rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        eprintln!("=== GPU kernel time (--kernel-profile, timestamp queries, total {total:.1} ms) ===");
        for (name, ms, calls) in &rows {
            let pct = if total > 0.0 { 100.0 * ms / total } else { 0.0 };
            eprintln!("  {name:<28} {ms:8.1} ms  {calls:6} calls  ({pct:4.1}%)");
        }
    }

    /// The bytes this handle family's buffers hold; a dropped buffer's device memory is only destroyed once the device
    /// is done with it ([`VkContext::bury`]), and those bytes are `reserved` beyond `live` until then.
    fn memory_usage(&self) -> Option<backend_api::MemoryUsage> {
        Some(self.tally.usage(self.ctx.buried_bytes()))
    }
    fn reset_memory_peak(&self) {
        self.tally.reset_peak();
    }
    fn caps(&self) -> backend_api::DeviceCaps {
        self.caps.clone()
    }
    fn max_storage_binding_bytes(&self) -> u64 {
        self.max_storage_binding
    }
    fn storage(&self, n: u64) -> DeviceBuffer {
        DeviceBuffer::new(VulkanBackend::storage(self, n))
    }
    fn storage_init(&self, name: &str, data: &[f32]) -> DeviceBuffer {
        DeviceBuffer::new(VulkanBackend::storage_init(self, name, data))
    }
    fn buffer(&self, label: &str, size: u64, usage: BufUsage) -> DeviceBuffer {
        DeviceBuffer::new(VulkanBackend::buffer(self, label, size, usage))
    }
    fn uniform_dynamic(&self, len: usize) -> DeviceBuffer {
        DeviceBuffer::new(VulkanBackend::uniform_dynamic(self, len))
    }
    fn write(&self, buf: &DeviceBuffer, data: &[u32]) {
        VulkanBackend::write(self, buf.downcast_ref::<VkOwnedBuffer>(), data)
    }
    fn write_at(&self, buf: &DeviceBuffer, offset_words: u64, data: &[u32]) {
        VulkanBackend::write_at(self, buf.downcast_ref::<VkOwnedBuffer>(), offset_words, data)
    }
    fn step(&self, kind: usize, bufs: &[&DeviceBuffer], params: &[u32], threads: u32) -> Step {
        let bs: Vec<&VkOwnedBuffer> = bufs.iter().map(|b| b.downcast_ref::<VkOwnedBuffer>()).collect();
        Step::new(VulkanBackend::step(self, kind, &bs, params, threads))
    }
    fn step_sliced(&self, kind: usize, bufs: &[&DeviceBuffer], offsets: &[(u64, u64)], params: &[u32], threads: u32) -> Step {
        let bs: Vec<&VkOwnedBuffer> = bufs.iter().map(|b| b.downcast_ref::<VkOwnedBuffer>()).collect();
        Step::new(VulkanBackend::step_sliced(self, kind, &bs, offsets, params, threads))
    }
    fn step_buf(&self, kind: usize, ubuf: &DeviceBuffer, bufs: &[&DeviceBuffer], threads: u32) -> Step {
        let bs: Vec<&VkOwnedBuffer> = bufs.iter().map(|b| b.downcast_ref::<VkOwnedBuffer>()).collect();
        Step::new(VulkanBackend::step_buf(self, kind, ubuf.downcast_ref::<VkOwnedBuffer>(), &bs, threads))
    }
    fn submit(&self, clears: &[&DeviceBuffer], steps: &[Step]) {
        let cs: Vec<&VkOwnedBuffer> = clears.iter().map(|b| b.downcast_ref::<VkOwnedBuffer>()).collect();
        let ss: Vec<VkStep> = steps.iter().map(|s| s.downcast_ref::<VkStep>().clone()).collect();
        VulkanBackend::submit(self, &cs, &ss);
    }
    fn read(&self, buf: &DeviceBuffer, n: usize) -> Vec<f32> {
        VulkanBackend::read(self, buf.downcast_ref::<VkOwnedBuffer>(), n)
    }
    fn poll_wait(&self) {
        VulkanBackend::poll_wait(self)
    }
    fn flush(&self) {
        // Since M6.2 this genuinely overlaps: the fast path submits
        // signalling a timeline semaphore and returns without waiting - see
        // `VulkanBackend::flush`'s own doc. The trait's "WITHOUT waiting for
        // completion" contract is now actually true on this backend, not
        // just semantically claimed.
        VulkanBackend::flush(self);
    }
    fn buried_bytes(&self) -> u64 {
        VulkanBackend::buried_bytes(self)
    }
    fn queue_submits(&self) -> u64 {
        VulkanBackend::queue_submits(self)
    }
    fn reclaim_event_count(&self) -> u64 {
        VulkanBackend::reclaim_event_count(self)
    }
    fn register_native(&self, spec: &NativeSpec) -> Option<NativeId> {
        VulkanBackend::register_native(self, spec)
    }
    fn step_native(&self, id: NativeId, bufs: &[&DeviceBuffer], params: &[u32], threads: u32) -> Option<Step> {
        let bs: Vec<&VkOwnedBuffer> = bufs.iter().map(|b| b.downcast_ref::<VkOwnedBuffer>()).collect();
        VulkanBackend::step_native(self, id, &bs, params, threads).map(Step::new)
    }
}

/// Register this backend under `"vulkan"`. The factory returns `Err` when no
/// Vulkan device/ICD is present, so the facade can fall back to wgpu.
pub fn register() {
    backend_api::register_backend("vulkan", |kernels| {
        VulkanBackend::try_new(kernels).map(|g| Box::new(g) as Box<dyn Backend>)
    });
}
