// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! [`backend_api::Backend`] on the CUDA Driver API: buffers, host transfers,
//! lazily compiled dispatches and a capability report built from real device
//! queries.
//!
//! Swedish Embedded AB implements compute backends for its clients - the
//! allocation, transfer, compilation and launch layer a model runs on. If your
//! team needs expertise in bringing up an accelerator backend behind an
//! existing engine's kernel contract, you can procure our services by sending
//! an email to info@swedishembedded.com.
//!
//! # The kernel a `kind` names
//!
//! `Backend::step(kind, ..)` indexes the `(name, wgsl)` list the handle was
//! built with, so this backend's job is to turn WGSL index `kind` into a
//! launchable CUDA entry point. It does that through [`wgsl_cuda`] (naga IR ->
//! CUDA C++) and NVRTC, and it does it **the first time that `kind` is
//! actually dispatched** - never for the catalogue at construction. The
//! difference is not a micro-optimisation: a model registers hundreds of
//! kernels and dispatches a few dozen of them, and compiling the whole list up
//! front would put minutes of NVRTC in front of the first token. (This is the
//! one place this backend deliberately diverges from `backend-vulkan`, which
//! builds every pipeline at `Factory` time.)
//!
//! A kernel outside the generator's supported subset is a **panic naming the
//! kernel and the construct that was refused**, at the dispatch that needed
//! it. It is not a fallback to another device and not an approximation: an
//! explicitly requested backend is a hard contract, and a silently diverted
//! dispatch is the exact failure this whole effort exists to make impossible.
//!
//! # Ordering
//!
//! Every launch and every clear goes on one stream, which serialises them
//! against each other, so a dispatch sees the writes of every dispatch
//! recorded before it - the same guarantee the wgpu backend gets from the
//! barriers it inserts between passes. `submit` returns without waiting for
//! the device; `read`/`poll_wait` are where the host actually synchronises.
//!
//! That stream is created rather than being the legacy default one, because
//! the legacy stream cannot be captured into a graph. It is created
//! *blocking*, so the synchronous host transfers that still use the legacy
//! stream (`write_at`, `read`, `storage_init`) stay ordered against it exactly
//! as they were when everything shared one stream.
//!
//! # Batched submission
//!
//! A submission whose shape repeats is recorded into a CUDA graph and
//! thereafter replayed with a single driver call - see [`crate::graph`], which
//! states what "the same shape" means and what a replay is allowed to change.
//! It changes nothing about what the device computes; `tests/cuda_graphs.rs`
//! is what holds it to that.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use backend_api::arch::{ArchDesc, TierLevel, TierSupport};
use backend_api::{
    grid_ws, NumericSupport, workgroup_size_of, BufUsage, DType, DeviceBuffer, DeviceCaps, DeviceClass, DeviceStats,
    GpuIdentity, Step,
};

use crate::driver::{CuDevicePtr, CuFunction};
use crate::exec;
use crate::graph::{Frozen, GraphCache, GraphCounters, NodeSig, Plan, Profiled, Resolved, SubmitSig, STAGING_ALIGN_WORDS};

/// One device allocation, behind an `Arc` so a [`DeviceBuffer`] clone and a
/// recorded [`Step`] both keep it alive - `DeviceBuffer` aliasing is by design
/// in this engine, and a step must outlive the handle the caller dropped.
#[derive(Clone)]
pub struct CudaBuf {
    mem: Arc<exec::DeviceMem>,
}

impl CudaBuf {
    fn wrap(mem: exec::DeviceMem) -> DeviceBuffer {
        DeviceBuffer::new(CudaBuf { mem: Arc::new(mem) })
    }
    fn of(b: &DeviceBuffer) -> &CudaBuf {
        b.downcast_ref::<CudaBuf>()
    }
}

/// A recorded dispatch. Holds strong references to every allocation it names,
/// so the dispatch is still launchable after the caller drops its handles.
/// The kernel a library product is recorded under: it is never launched, it
/// gives the step its three storage bindings.
const LIBRARY_GEMM_PLACEHOLDER: &str = r#"extern "C" __global__ void brain_library_gemm_placeholder(const float*, const float*, float*) {}"#;

pub struct CudaStep {
    kind: usize,
    threads: u32,
    /// The uniform block the CALLER supplied (`step_buf`); `None` for a step that carries its `params`, whose block
    /// is chosen when it is issued (the eager batch's parameter block) or captured (the graph's own), so recording a
    /// step allocates nothing on the device.
    uniform: Option<Arc<exec::DeviceMem>>,
    /// This step's own parameter words, carried rather than uploaded at record
    /// time. Empty when the caller supplied the uniform buffer itself
    /// (`step_buf`), in which case this backend has nothing to copy into it.
    params: Vec<u32>,
    /// `(allocation, byte offset)` per storage binding, in binding order. The
    /// offset is how a sliced step expresses its sub-range: a kernel argument
    /// is a bare pointer, so the slice IS the address.
    bufs: Vec<(Arc<exec::DeviceMem>, u64)>,
    /// Length in 32-bit words of the range each storage binding exposes, in
    /// binding order: the sub-range for a sliced step, otherwise everything
    /// from the offset to the end of the allocation. A generated kernel is
    /// passed these after its pointers and clamps every array access to
    /// them, as WGSL requires; a native kernel is not passed them.
    lens: Vec<u64>,
    /// A vendor-library product this step stands for, if any - see
    /// `Resolved::library`.
    library: Option<backend_api::LibraryGemm>,
}

/// Words of `mem` that a binding at `off_bytes` exposes: `len_words` of them,
/// or - when that is 0, the "to the end" spelling of a sliced step - all that
/// follow the offset. Never more than the allocation holds, because a length
/// that outruns it would let the kernel's clamp admit an out-of-bounds access.
fn bound_words(mem: &exec::DeviceMem, off_bytes: u64, len_words: u64) -> u64 {
    let avail = (mem.len() as u64).saturating_sub(off_bytes) / 4;
    if len_words == 0 { avail } else { len_words.min(avail) }
}

/// What launching graph `at` of a frozen program failing with `error` means. The first graph failing leaves nothing
/// queued: the program's steps are submitted one by one instead (`false`). A later graph failing cannot be recovered
/// from, since the earlier ones are already queued and the program cannot be submitted again from its start; a full card
/// then unwinds with a [`backend_api::DeviceOutOfMemory`] payload, the typed refusal an allocation's failure raises, so
/// the scheduler that owns the step backs off and recomputes the sequences it carried instead of failing them and
/// condemning the model. Any other failure at that point is a bug and panics.
fn refuse_after_launch_failure(at: usize, error: &str) -> bool {
    if at == 0 {
        return false;
    }
    if error.contains("out of memory") {
        // The driver does not say how many bytes the launch wanted.
        backend_api::DeviceOutOfMemory { bytes: 0, what: format!("the launch of graph {at} of a frozen program"), detail: error.to_string() }.raise();
    }
    panic!("backend-cuda: launching graph {at} of a frozen program failed after the first was queued: {error}")
}

/// The 64-bit argument slots for a native kernel's by-value scalars, from the
/// step's parameter words. A 32-bit scalar is its value zero-extended - the
/// kernel reads the low four bytes of its slot - and a 64-bit one is its two
/// words, low first. `register`/`step_native` guarantee `words` holds exactly
/// the words the kinds consume.
fn encode_scalars(kinds: &[backend_api::ScalarKind], words: &[u32]) -> Vec<u64> {
    let mut at = 0;
    kinds
        .iter()
        .map(|k| {
            let v = if k.words() == 1 { u64::from(words[at]) } else { u64::from(words[at]) | (u64::from(words[at + 1]) << 32) };
            at += k.words();
            v
        })
        .collect()
}

/// One compiled kernel, cached under its `kind`.
pub(crate) struct Compiled {
    /// The entry point, resolved once when the module was loaded rather than
    /// at every dispatch. `cuModuleGetFunction` is a driver call, and a
    /// submission of a few thousand steps was paying one per step for an
    /// answer that cannot change while the module is loaded - which this
    /// struct guarantees, because it owns the module.
    pub(crate) func: CuFunction,
    /// Owned, never read: `func` is a handle INTO this module and is valid
    /// only while it stays loaded, so the module's lifetime is the whole
    /// reason it is here.
    _module: exec::Module,
    /// Threads per block. For a catalogue kernel this is the WGSL
    /// `@workgroup_size` and for a native one the block size the source's own
    /// index arithmetic is written against - never a tuning knob either way.
    pub(crate) block_dim: u32,
    n_bindings: usize,
    /// Per storage binding, in order: whether the kernel may write it. What
    /// orders a use against other streams' work (see [`exec::Fences`]).
    pub(crate) writes: Vec<bool>,
    pub(crate) takes_uniform: bool,
    /// Whether the entry point takes the bound range lengths after its
    /// pointers: true for a generated kernel (see `wgsl_cuda::Kernel`), false
    /// for a native one, whose signature is the provider's own.
    takes_lengths: bool,
    /// Dynamic shared memory and cluster dimensions this kernel is launched
    /// with - fixed at registration, and carried into every captured node.
    pub(crate) shape: exec::Shape,
    /// By-value scalar arguments after the pointers; empty for a kernel that
    /// takes a uniform block (or nothing).
    pub(crate) scalars: &'static [backend_api::ScalarKind],
    /// Diagnostic name, so a launch failure says which kernel failed whether
    /// it came from the WGSL catalogue or from a provider's own registry.
    pub(crate) name: String,
    /// For a native kernel, what it was registered from - so registering the
    /// same spec again finds this module instead of loading another. `None`
    /// for a catalogue kernel.
    native_key: Option<NativeKey>,
}

/// The identity of a registered native kernel: everything
/// [`backend_api::NativeSpec::Cuda`] says about it. Two registrations with
/// equal keys are the same kernel and share one loaded module.
#[derive(Clone, Copy, PartialEq, Eq)]
struct NativeKey {
    src: &'static str,
    entry: &'static str,
    block_dim: u32,
    bindings: &'static [backend_api::BindKind],
    shared_bytes: u32,
    launch: backend_api::CudaLaunch,
}

/// Page-locked host memory the unbatched path stages its parameters through.
///
/// It exists because the obvious alternative is a trap. A *synchronous*
/// host-to-device copy runs on the legacy default stream, and the legacy
/// stream is ordered against every blocking stream in the context - so one
/// synchronous uniform upload per dispatch does not merely cost a driver call,
/// it drains the device between every pair of dispatches. That was measured:
/// eight back-to-back dispatches of one kernel took an order of magnitude
/// longer that way than as eight launches with the uploads already done.
///
/// So the upload is enqueued on the dispatch stream instead, which requires
/// page-locked source memory that stays untouched until the copy runs.
///
/// # Bounded by construction
///
/// A step's parameters are a handful of words, so the pool is a few
/// [`STAGING_SLAB_WORDS`] slabs handed out by bump allocation rather than one
/// driver allocation per step: `cuMemAllocHost` is a driver call with its own
/// bookkeeping, and a decode token is thousands of steps. Regions stay valid
/// until the device has drained (`read`/`poll_wait`, which a decode step
/// performs every token), at which point the whole pool is reused from the
/// start. The pool never holds more than [`STAGING_MAX_WORDS`]; a caller that
/// never synchronises hits that bound and pays one synchronise to reuse it -
/// slow, never wrong, and never unbounded pinned memory. Everything is freed
/// when the handle drops.
#[derive(Default)]
struct StagingPool {
    slabs: Vec<exec::PinnedMem>,
    /// The slab regions are currently being carved from, and how many of its
    /// words are taken.
    cursor: usize,
    used: usize,
    /// Words held across all slabs, against [`STAGING_MAX_WORDS`].
    total_words: usize,
}

/// Words per staging slab (256 KiB).
const STAGING_SLAB_WORDS: usize = 1 << 16;
/// Most page-locked words a handle's staging may hold (4 MiB).
const STAGING_MAX_WORDS: usize = 1 << 20;

impl StagingPool {
    /// A region of `words` that no other call is handed until [`Self::reset`],
    /// as `(slab, word offset)`. `Ok(None)` when [`STAGING_MAX_WORDS`] is
    /// reached: the caller must drain the device and reset.
    fn reserve(&mut self, ctx: &exec::Context, words: usize) -> Result<Option<(usize, usize)>, String> {
        let take = words.next_multiple_of(STAGING_ALIGN_WORDS).max(STAGING_ALIGN_WORDS);
        loop {
            match self.slabs.get(self.cursor) {
                Some(slab) if slab.words() - self.used >= take => {
                    let at = (self.cursor, self.used);
                    self.used += take;
                    return Ok(Some(at));
                }
                Some(_) => {
                    self.cursor += 1;
                    self.used = 0;
                }
                None => {
                    let cap = take.max(STAGING_SLAB_WORDS);
                    if self.total_words + cap > STAGING_MAX_WORDS {
                        return Ok(None);
                    }
                    self.slabs.push(ctx.pinned(cap)?);
                    self.total_words += cap;
                }
            }
        }
    }

    /// The device has drained, so every region handed out has been read.
    fn reset(&mut self) {
        self.cursor = 0;
        self.used = 0;
    }
}

/// Words of the device block an eager batch's parameters are copied into (64 KiB).
const PARAM_BLOCK_WORDS: usize = 1 << 14;

/// The device block the parameters of a batch of eagerly issued dispatches are uploaded into with ONE copy.
///
/// A parameter copy in front of every kernel is a stream operation: the kernel before it must finish, the copy engine runs it, and only then may the next kernel
/// start. Measured on the 27B mixed iteration with nsys: the card idled for a visible share of the iteration, a gap per kernel. A batch that is
/// issued eagerly instead packs its steps' parameters into one image, copies it into this block once, and points
/// each kernel's uniform argument at its slice.
///
/// One block is safe to reuse for every batch because the stream orders the copy of the next batch after every
/// kernel of the previous one, and the lock around [`CudaBackend::issue_eager`] keeps two threads sharing the
/// handle from interleaving a copy with another batch's launches.
struct ParamBlock {
    mem: exec::DeviceMem,
    /// The image being packed, reused so a batch allocates nothing.
    image: Vec<u32>,
}

/// What the handle knows about one registered kernel before anything compiles
/// it.
struct KernelSrc {
    name: String,
    wgsl: String,
    /// `@workgroup_size(x)`, read the way every other backend reads it, so all
    /// four lay out the same dispatch grid for the same `threads`.
    wg: u32,
}

/// Device-side kernel timing: events recorded around each launch while timing
/// is on, resolved into per-kernel totals once the device has drained.
#[derive(Default)]
struct KernelTimes {
    /// kernel name -> (accumulated milliseconds, calls).
    totals: HashMap<String, (f64, u64)>,
    /// Launches whose events have been recorded but not yet read.
    pending: Vec<(String, exec::Event, exec::Event)>,
    /// Events ready for reuse, so profiling a long run does not create and
    /// destroy two driver objects per launch.
    pool: Vec<exec::Event>,
}

/// Events kept for reuse; the rest are destroyed.
const EVENT_POOL_CAP: usize = 256;

#[derive(Default)]
struct Counters {
    submits: AtomicU64,
    dispatches: AtomicU64,
    readbacks: AtomicU64,
    uniform_allocs: AtomicU64,
    writes: AtomicU64,
    host_launches: AtomicU64,
    host_nanos: AtomicU64,
    graph: GraphCounters,
}

/// What submitting cost the **host**, as distinct from what the host asked the
/// device to do.
///
/// [`DeviceStats`] answers the second question only: `dispatches` counts
/// recorded steps, which is a property of the model's graph and does not move
/// however the backend chooses to issue them. The quantity this engine's CUDA
/// work is actually chasing is the first one - per-launch driver cost, which on
/// a decode step of a few thousand dispatches is a large fraction of the step -
/// and no counter in this tree measured it.
///
/// Two fields therefore exist that [`DeviceStats`] has no room for:
///
/// - `host_launches` - how many individual launch calls the host made into the
///   driver. It equals `dispatches` when every step is issued one at a time,
///   and is the number that must *stop growing* for a batched submission
///   mechanism to be doing anything at all.
/// - `host_nanos` - wall-clock spent inside
///   [`backend_api::Backend::submit`], which is host time by construction:
///   `submit` is asynchronous, so it returns without waiting for the device.
///
/// Both are cumulative over the handle's life, so a caller measures an interval
/// by differencing two reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaunchStats {
    /// `submit` calls.
    pub submits: u64,
    /// Recorded steps launched - the same quantity [`DeviceStats::dispatches`]
    /// reports.
    pub dispatches: u64,
    /// Individual launch calls made into the driver.
    pub host_launches: u64,
    /// Cumulative wall-clock nanoseconds spent inside `submit`.
    pub host_nanos: u64,
    /// Submissions recorded into a CUDA graph. One per distinct repeated
    /// shape; a number that keeps climbing says the shape is not actually
    /// repeating, or that something keeps invalidating it.
    pub graph_captures: u64,
    /// Submissions answered by replaying an already captured graph. This is
    /// the count `host_launches` stops growing in exchange for.
    pub graph_replays: u64,
    /// Kernel nodes re-pointed at a new grid inside an already instantiated
    /// graph - a sequence length advancing, in the loop this exists for.
    pub grid_updates: u64,
    /// Kernel nodes given new by-value scalar arguments inside an already
    /// instantiated graph - a native kernel whose scalars (a position, a
    /// scale) change between replays.
    pub graph_scalar_updates: u64,
    /// Replays that had to wait for their own graph's previous launch before
    /// overwriting its parameter staging. Zero whenever that launch has run by
    /// the time the graph is replayed, however much other work is queued.
    pub staging_waits: u64,
    /// Host-to-device parameter copies recorded into captured graphs - nodes
    /// the device runs on every replay. A captured submission carries one for
    /// all of its steps together, however many there are.
    pub graph_param_copies: u64,
}

/// What [`backend_api::Backend::begin_pass`] has collected so far.
///
/// A pass exists because a decode step submits per layer and every layer's
/// submissions name different weights: sixty-four different submissions per
/// token, each too small to be worth a graph of its own and none repeating until
/// the next token (one capture in a whole run, measured, while the trigger
/// still wanted a shape twice in a row). Holding them until the pass ends makes
/// the step ONE submission, which does repeat from token to token.
///
/// The held steps are already [`Resolved`]: each keeps its buffers alive, so a
/// temporary the caller drops mid-pass is not freed (and its address not
/// recycled into a later step of the same pass) before the work has been
/// issued.
#[derive(Default)]
struct PassState {
    /// Nesting depth; the outermost `end_pass` issues.
    depth: u32,
    held: Vec<Resolved>,
    /// Whether a chunk of the open pass has been issued yet - see
    /// [`PASS_FIRST_FLUSH_STEPS`].
    issued: bool,
}

/// A brain compute device driven by the CUDA Driver API.
pub struct CudaBackend {
    /// Shared by every handle made with [`backend_api::Backend::share`]: the
    /// catalogue is immutable after construction.
    kernels: Arc<Vec<KernelSrc>>,
    /// `kind` -> compiled kernel, populated on first dispatch. The lock is
    /// held across the NVRTC compile: a duplicate compile of the same kernel
    /// is pure waste, and first dispatch of a given `kind` happens once.
    ///
    /// Shared with every sibling handle: a module belongs to the primary
    /// context all of them retain, so one compile serves them all.
    compiled: Arc<Mutex<HashMap<usize, Arc<Compiled>>>>,
    /// Kernels a provider registered with
    /// [`backend_api::Backend::register_native`]: its OWN source, not a
    /// translation of anything in the WGSL catalogue.
    ///
    /// They occupy `kind` values from [`Self::native_base`] upward, which is
    /// past the end of `kernels` and therefore can never collide with a
    /// catalogue index (the catalogue's length is fixed at construction, long
    /// before a provider can register anything).
    ///
    /// Unlike the catalogue these compile EAGERLY, inside `register_native`:
    /// a provider registers exactly the kernel it is about to dispatch, and
    /// a compile failure has to be answerable with `None` - "this device
    /// declined it, use the portable path" - rather than surfacing as a
    /// panic three dispatches later, by which time the provider has already
    /// promised to serve the request.
    native: Arc<Mutex<Vec<Arc<Compiled>>>>,
    /// Page-locked staging for the unbatched path - see [`StagingPool`].
    staging: Mutex<StagingPool>,
    /// The device block an eagerly issued batch's parameters are uploaded into, one copy for the batch - see
    /// [`ParamBlock`].
    param_block: Mutex<Option<ParamBlock>>,
    /// The pinned ring [`backend_api::Backend::write_bytes_at`] stages through, once
    /// [`backend_api::Backend::enable_staged_writes`] has built it.
    upload_ring: std::sync::OnceLock<crate::upload_ring::UploadRing>,
    /// The capture state machine. `None` when this handle will never capture:
    /// either the caller turned it off, or this driver has no graph entry
    /// points, which costs launch batching and nothing else.
    graph: Option<Mutex<GraphCache>>,
    /// Set only while a stream capture is open. `read`/`poll_wait` refuse
    /// while it is: a synchronising call from a capturing thread aborts the
    /// capture, and a capture is open for a few microseconds inside one
    /// `submit`, so anything that sees this flag is on another thread and is
    /// about to corrupt a graph rather than read a buffer.
    capturing: AtomicBool,
    /// The open pass, if any - see [`PassState`].
    pass: Mutex<PassState>,
    caps: DeviceCaps,
    identity: GpuIdentity,
    /// The CUDA ordinal this handle opened, so [`Backend::share`] can open the
    /// same device again.
    ordinal: u32,
    counters: Counters,
    /// Whether launches are bracketed with events (see [`KernelTimes`]). While
    /// it is on, submissions are issued one launch at a time, because a
    /// replayed graph reports one duration for the whole graph.
    timing: AtomicBool,
    kernel_times: Mutex<KernelTimes>,
    /// Ordering events this handle has created, reused once no buffer's fence names them any more - see
    /// [`Self::ordering_event`].
    fence_events: Mutex<Vec<Arc<exec::Event>>>,
    /// Records made so far with [`Self::ordering_event`], the stamp of [`exec::Fence::seq`].
    fence_seq: AtomicU64,
    /// For each other stream, the latest record of it this handle's stream has waited for ([`Self::fence_in`]).
    waited: Mutex<HashMap<u64, u64>>,
    /// [`Self::fence_out`] calls this handle made, against [`FENCE_OUTS`] (all handles): their difference is the
    /// fences other streams have published, which a frozen program checks before it scans its buffers again.
    own_fence_outs: AtomicU64,
    /// **Last field on purpose.** Rust drops a struct's fields in declaration
    /// order, and every other field above either holds device memory, a loaded
    /// module or an instantiated graph - all of which are resources OF this
    /// context and must be released before it is. With the context first, its
    /// release ran while those were still live, and tearing down a context out
    /// from under its own resources faults inside the driver rather than
    /// returning an error anything could report.
    ctx: exec::Context,
}

/// Steps an open pass holds before a [`backend_api::Backend::flush`] issues them
/// to the card.
///
/// A pass is one submission, issued when it ends - which left the card idle for
/// the whole host-side build of a decode token (about 2.5 ms of a 16 ms step).
/// A `flush` inside the pass hands what is held to the card without waiting, so
/// the host builds the rest while the first part runs; but each chunk is a graph
/// of its own, and a launch costs the host and the card something, so only once
/// this many steps are held. The cut depends on nothing but how many steps have
/// been held when `flush` is called, so a repeating pass is cut at the same
/// steps every iteration and each chunk repeats and replays.
pub const PASS_FLUSH_STEPS: usize = 256;

/// [`CudaBackend::fence_out`] calls made by all handles of the process.
static FENCE_OUTS: AtomicU64 = AtomicU64::new(0);

/// The same threshold for the FIRST chunk of a pass: the host time spent before
/// the card has anything to do is the part of the build that is not hidden
/// behind device work, so it is the one worth keeping short.
pub const PASS_FIRST_FLUSH_STEPS: usize = 64;

impl CudaBackend {
    /// Open CUDA ordinal `ordinal` and register `kernels`.
    ///
    /// Nothing is compiled here - see the module doc. What this DOES do is
    /// read every kernel's `@workgroup_size` and query the device, so a
    /// capability report exists before the first dispatch.
    pub fn try_new_on_ordinal(kernels: &[(&str, &str)], ordinal: u32) -> Result<CudaBackend, String> {
        let ctx = exec::Context::open(ordinal)?;
        let caps = query_caps(&ctx)?;
        let identity = ctx.device_info().identity();
        let graph = match ctx.graphs() {
            Ok(_) if !backend_api::runtime::graph_capture() => {
                tracing::info!("backend-cuda: graph capture is switched off (backend_api::runtime::set_graph_capture); every dispatch will be launched on its own");
                None
            }
            Ok(_) => Some(Mutex::new(GraphCache::default())),
            Err(e) => {
                tracing::info!(reason = %e, "backend-cuda: this driver cannot capture graphs; every dispatch will be launched on its own");
                None
            }
        };
        let catalogue = kernels
            .iter()
            .map(|(name, src)| KernelSrc {
                name: (*name).to_string(),
                wgsl: (*src).to_string(),
                wg: workgroup_size_of(src),
            })
            .collect();
        Ok(CudaBackend::assemble(ctx, ordinal, caps, identity, graph, Arc::new(catalogue), Arc::default(), Arc::default()))
    }

    /// Everything a handle is made of. A fresh handle gets its own stream,
    /// uniform pool, staging and graph cache; a [`share`](backend_api::Backend::share)d
    /// one passes the parent's catalogue and compiled-kernel caches instead of
    /// new ones.
    #[allow(clippy::too_many_arguments)]
    fn assemble(
        ctx: exec::Context,
        ordinal: u32,
        caps: DeviceCaps,
        identity: GpuIdentity,
        graph: Option<Mutex<GraphCache>>,
        kernels: Arc<Vec<KernelSrc>>,
        compiled: Arc<Mutex<HashMap<usize, Arc<Compiled>>>>,
        native: Arc<Mutex<Vec<Arc<Compiled>>>>,
    ) -> CudaBackend {
        CudaBackend {
            kernels,
            ctx,
            compiled,
            native,
            staging: Mutex::new(StagingPool::default()),
            param_block: Mutex::new(None),
            upload_ring: std::sync::OnceLock::new(),
            graph,
            capturing: AtomicBool::new(false),
            pass: Mutex::new(PassState::default()),
            caps,
            identity,
            ordinal,
            counters: Counters::default(),
            timing: AtomicBool::new(false),
            kernel_times: Mutex::new(KernelTimes::default()),
            fence_events: Mutex::new(Vec::new()),
            fence_seq: AtomicU64::new(0),
            waited: Mutex::new(HashMap::new()),
            own_fence_outs: AtomicU64::new(0),
        }
    }

    /// The stream this handle issues on, for a library enqueuing its own work behind this handle's.
    pub(crate) fn stream(&self) -> crate::driver::CuStream {
        self.ctx.stream()
    }

    /// Device time of the work `enqueue` puts on this handle's stream: a timing event recorded before and after it,
    /// read once `done` has seen the stream finish. The time the work took on the device, not the host's wait for it.
    pub(crate) fn device_time(&self, enqueue: &mut dyn FnMut() -> Result<(), String>, done: &mut dyn FnMut() -> Result<(), String>) -> Result<std::time::Duration, String> {
        let (start, end) = (self.ctx.event()?, self.ctx.event()?);
        self.ctx.record(&start)?;
        enqueue()?;
        self.ctx.record(&end)?;
        done()?;
        end.synchronize()?;
        let ms = self.ctx.elapsed_ms(&start, &end)?;
        Ok(std::time::Duration::from_secs_f64(f64::from(ms) / 1e3))
    }

    /// The CUDA ordinal of this handle's device.
    pub(crate) fn ordinal(&self) -> u32 {
        self.ordinal
    }

    /// Make this handle's context current on the calling thread, for a library that takes the device from it.
    pub(crate) fn bind_context(&self) -> Result<(), String> {
        self.ctx.make_current()
    }

    /// One page-locked word of host memory, which this handle's stream can write ([`Self::mark_progress`]) and any host
    /// thread can read without a driver call.
    pub(crate) fn progress_word(&self) -> Result<crate::exec::PinnedMem, String> {
        let word = self.ctx.pinned(1)?;
        word.fill(&[0]);
        Ok(word)
    }

    /// Write `value` into `word` once the work enqueued on this handle's stream before it has run. `Ok(false)` when
    /// the driver cannot (no stream memory operations).
    pub(crate) fn mark_progress(&self, word: &crate::exec::PinnedMem, value: u32) -> Result<bool, String> {
        self.ctx.write_value(word, value)
    }

    /// Whether everything enqueued on this handle's stream has run, without waiting for it.
    pub(crate) fn stream_idle(&self) -> Result<bool, String> {
        self.ctx.stream_idle()
    }

    /// The device address and length in bytes of `buf`, which must be one of this backend's.
    pub(crate) fn address_of(buf: &DeviceBuffer) -> Result<(CuDevicePtr, u64), String> {
        let b = buf.try_downcast_ref::<CudaBuf>().ok_or("the buffer is not a CUDA buffer")?;
        Ok((b.mem.device_ptr(), b.mem.len() as u64))
    }

    /// Order this handle's stream after every other handle's work on `bufs` (a use that reads and writes them),
    /// then, with [`Self::fence_collective_out`] after the library has enqueued, order later users after it.
    pub(crate) fn fence_collective_in(&self, bufs: &[&DeviceBuffer]) -> Result<(), String> {
        self.issue_held();
        self.refuse_during_capture("a collective");
        let mems = bufs.iter().map(|b| b.try_downcast_ref::<CudaBuf>().map(|c| &c.mem).ok_or("the buffer is not a CUDA buffer")).collect::<Result<Vec<_>, _>>()?;
        self.fence_in(mems.iter().map(|m| (*m, true)));
        Ok(())
    }

    pub(crate) fn fence_collective_out(&self, bufs: &[&DeviceBuffer]) {
        self.fence_out(bufs.iter().filter_map(|b| b.try_downcast_ref::<CudaBuf>()).map(|c| (&c.mem, true)));
    }

    /// Turn submission capture off (or back on) for this handle.
    ///
    /// On by default where the driver supports it. The knob exists because the
    /// two paths must be comparable: the claim "replaying costs the host less"
    /// is only measurable against the same handle type doing the same work
    /// without it, and a mechanism whose benefit cannot be measured cannot be
    /// shown to have regressed either.
    pub fn with_graph_capture(mut self, on: bool) -> CudaBackend {
        // Turning it off discards whatever was captured, which is why the
        // teardown wait belongs here as well as in `Drop`: a captured graph's
        // pinned staging must not be freed while the device might still be
        // reading it.
        if !on && self.graph.is_some() {
            let _ = self.ctx.sync();
        }
        if on {
            if self.graph.is_none() && self.ctx.graphs().is_ok() {
                self.graph = Some(Mutex::new(GraphCache::default()));
            }
        } else {
            self.graph = None;
        }
        self
    }

    /// Open the first CUDA device this driver exposes.
    pub fn try_new(kernels: &[(&str, &str)]) -> Result<CudaBackend, String> {
        CudaBackend::try_new_on_ordinal(kernels, 0)
    }

    /// Open the physical card `want` names, resolved by identity rather than
    /// by either enumeration's position - `CUDA_VISIBLE_DEVICES` renumbers
    /// CUDA's ordinals per process, so a canonical index is not a CUDA
    /// ordinal.
    pub fn try_new_on(kernels: &[(&str, &str)], want: &GpuIdentity) -> Result<CudaBackend, String> {
        let d = crate::driver::driver().map_err(str::to_string)?;
        let ordinal = d
            .devices()?
            .iter()
            .find(|dev| dev.identity().same_device(want))
            .map(|dev| dev.ordinal)
            .ok_or_else(|| format!("no CUDA device matches {} ({:?})", want.name, want.uuid))?;
        CudaBackend::try_new_on_ordinal(kernels, ordinal)
    }

    /// The compute capability this handle's device reported. Queried, never
    /// written down - every compilation and every tier decision keys on it.
    pub fn compute_capability(&self) -> (u32, u32) {
        self.ctx.compute_capability()
    }

    /// How many distinct kernels have actually been compiled so far - the
    /// observable form of "compilation is lazy". A handle that has dispatched
    /// nothing reports 0 however many kernels it registered.
    pub fn compiled_kernel_count(&self) -> usize {
        self.compiled.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    fn kernel(&self, kind: usize) -> &KernelSrc {
        self.kernels.get(kind).unwrap_or_else(|| {
            panic!("backend-cuda: kernel index {kind} is out of range ({} registered)", self.kernels.len())
        })
    }

    /// How many native kernels are loaded on this device - shared by every
    /// sibling handle, so it counts distinct kernels, not registrations.
    pub fn native_kernel_count(&self) -> usize {
        self.native.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// The registered native kernel `id` names on THIS handle, if any.
    fn native_kernel_of(&self, id: backend_api::NativeId) -> Option<Arc<Compiled>> {
        let idx = (id.0 as usize).checked_sub(self.native_base())?;
        self.native.lock().unwrap_or_else(|e| e.into_inner()).get(idx).cloned()
    }

    /// The first `kind` value that names a [`backend_api::Backend::register_native`]d
    /// kernel rather than a WGSL catalogue entry.
    fn native_base(&self) -> usize {
        self.kernels.len()
    }

    /// The compiled form of `kind`, compiling it on first use.
    fn compiled_for(&self, kind: usize) -> Arc<Compiled> {
        if kind >= self.native_base() {
            let native = self.native.lock().unwrap_or_else(|e| e.into_inner());
            return native
                .get(kind - self.native_base())
                .unwrap_or_else(|| {
                    panic!(
                        "backend-cuda: native kernel index {kind} is out of range ({} registered on this handle)",
                        native.len()
                    )
                })
                .clone();
        }
        let mut cache = self.compiled.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = cache.get(&kind) {
            return c.clone();
        }
        let k = self.kernel(kind);
        let gen = wgsl_cuda::generate(&k.name, &k.wgsl).unwrap_or_else(|e| {
            panic!(
                "backend-cuda: kernel '{}' has no generated CUDA form: {e}. The CUDA backend \
                 refuses a kernel it cannot translate rather than approximating it or running \
                 it somewhere else.",
                k.name
            )
        });
        // The dispatch grid is laid out from `workgroup_size_of`, the same
        // dumb scan every other backend uses; the launch uses naga's answer.
        // They describe the same attribute, so a disagreement means one of the
        // two parses is wrong and the grid would silently cover the wrong
        // number of invocations.
        assert_eq!(
            gen.block_dim, k.wg,
            "backend-cuda: kernel '{}' has @workgroup_size {} by naga and {} by the text scan \
             every backend lays its grid out with",
            k.name, gen.block_dim, k.wg
        );
        assert!(
            gen.block_dim <= self.caps.max_workgroup_size,
            "backend-cuda: kernel '{}' declares @workgroup_size({}) but {} accepts at most {} \
             threads per block",
            k.name,
            gen.block_dim,
            self.ctx.name(),
            self.caps.max_workgroup_size
        );
        let module = self.ctx.compile(&gen.source, &gen.entry).unwrap_or_else(|e| {
            panic!("backend-cuda: NVRTC rejected the generated source for kernel '{}': {e}", k.name)
        });
        let func = module.function(&gen.entry).unwrap_or_else(|e| {
            panic!("backend-cuda: generated kernel '{}' has no entry point '{}': {e}", k.name, gen.entry)
        });
        let c = Arc::new(Compiled {
            func: func.raw(),
            block_dim: gen.block_dim,
            n_bindings: gen.bindings.len(),
            writes: gen.writable.clone(),
            takes_uniform: gen.uniform_bytes > 0,
            takes_lengths: true,
            shape: exec::Shape::default(),
            scalars: &[],
            name: k.name.clone(),
            native_key: None,
            _module: module,
        });
        tracing::debug!(kernel = %k.name, block_dim = c.block_dim, "backend-cuda compiled a kernel");
        cache.insert(kind, c.clone());
        c
    }

    fn alloc(&self, bytes: u64, what: &str) -> exec::DeviceMem {
        self.ctx
            .alloc(bytes as usize)
            .unwrap_or_else(|e| {
                let detail = e.to_string();
                // A full card is not a bug: unwind with a payload the scheduler can tell apart (see `DeviceOutOfMemory`).
                if detail.contains("out of memory") {
                    backend_api::DeviceOutOfMemory { bytes, what: what.to_string(), detail }.raise();
                }
                panic!("backend-cuda: allocating {bytes} bytes for {what} failed: {detail}")
            })
    }

    fn record(
        &self,
        kind: usize,
        bufs: &[&DeviceBuffer],
        offsets: Option<&[(u64, u64)]>,
        params: &[u32],
        threads: u32,
    ) -> Step {
        self.record_as(kind, bufs, offsets, params, threads, None)
    }

    /// [`Self::record`], optionally standing for a vendor-library product.
    fn record_as(
        &self,
        kind: usize,
        bufs: &[&DeviceBuffer],
        offsets: Option<&[(u64, u64)]>,
        params: &[u32],
        threads: u32,
        library: Option<backend_api::LibraryGemm>,
    ) -> Step {
        let mut lens = Vec::with_capacity(bufs.len());
        let bufs: Vec<_> = bufs
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let (off_words, len_words) = offsets.map_or((0, 0), |o| o[i]);
                let mem = CudaBuf::of(b).mem.clone();
                lens.push(bound_words(&mem, off_words * 4, len_words));
                (mem, off_words * 4)
            })
            .collect();
        // The parameters travel with the step: where a kernel reads them from is decided when the step is issued (the
        // eager batch's parameter block) or captured (the graph's), never by a per-shape device allocation.
        if !params.is_empty() {
            self.counters.uniform_allocs.fetch_add(1, Ordering::Relaxed);
        }
        Step::new(CudaStep { kind, threads, uniform: None, params: params.to_vec(), bufs, lens, library })
    }

    /// Everything a dispatch needs, resolved before anything is issued.
    ///
    /// Compilation and entry-point lookup happen HERE rather than at launch,
    /// because both may run NVRTC and load a module, and neither is a stream
    /// operation - performing either inside an open capture is the class of
    /// call a capture rejects.
    fn resolve(&self, st: &CudaStep) -> Resolved {
        let c = self.compiled_for(st.kind);
        let name = &c.name;
        assert_eq!(
            c.n_bindings,
            st.bufs.len(),
            "backend-cuda: kernel '{name}' declares {} storage bindings, the dispatch supplies {}",
            c.n_bindings,
            st.bufs.len()
        );
        let mut args: Vec<CuDevicePtr> = Vec::with_capacity(2 * st.bufs.len() + 1);
        // A step that carries parameters gets its block address when it is issued or captured; until then the slot is 0.
        let uniform = if c.takes_uniform {
            match (st.uniform.as_ref(), st.params.is_empty()) {
                (Some(u), _) => {
                    args.push(u.device_ptr());
                    Some(u.clone())
                }
                (None, false) => {
                    args.push(0);
                    None
                }
                (None, true) => panic!("backend-cuda: kernel '{name}' declares a uniform block but the dispatch bound none"),
            }
        } else {
            None
        };
        for (binding, (mem, off)) in st.bufs.iter().enumerate() {
            let at = mem.device_ptr() + off;
            // The generated tier reads an aligned storage vector in one 16-byte access, and the native kernels load
            // 16 bytes at a time: a binding off that boundary would fault the context instead of failing here.
            assert!(at % 16 == 0, "backend-cuda: kernel '{name}' binding {binding} is at {at:#x}, not on a 16-byte boundary");
            args.push(at);
        }
        if c.takes_lengths {
            // The kernel reads the low 64 bits as `unsigned long long`.
            args.extend(st.lens.iter().copied());
        }
        let scalar_at = args.len();
        args.extend(encode_scalars(c.scalars, &st.params));
        let func = c.func;
        // A catalogue dispatch counts INVOCATIONS and the grid is laid out by
        // dividing them across the kernel's declared work-group size; a
        // native dispatch counts BLOCKS directly (see
        // `backend_api::Backend::step_native`'s own contract - there is no
        // `@workgroup_size` in CUDA C++ for a caller to have divided by).
        // Dividing a block count by `block_dim` a second time would launch
        // `block_dim` times too few blocks and silently leave most of the
        // output unwritten.
        let per_block = if st.kind >= self.native_base() { 1 } else { c.block_dim };
        Resolved {
            func,
            args,
            scalar_at,
            per_block,
            threads: st.threads,
            params: st.params.clone(),
            uniform,
            bufs: st.bufs.clone(),
            lens: st.lens.clone(),
            library: st.library,
            compiled: c,
        }
    }

    /// Enqueue a copy of `words` into `dst` on the dispatch stream, staged
    /// through the pinned pool.
    ///
    /// Reserving, filling and enqueuing happen under the pool's lock, and
    /// [`Self::drain_staging`] resets under the same lock around its
    /// synchronise. That pairing is what makes reuse safe when two threads
    /// share a handle: a reset can never recycle a region whose copy was
    /// enqueued after the synchronise that was supposed to cover it.
    fn stage_upload(&self, dst: &exec::DeviceMem, words: &[u32]) {
        let mut pool = self.staging.lock().unwrap_or_else(|e| e.into_inner());
        let mut at = pool
            .reserve(&self.ctx, words.len())
            .unwrap_or_else(|e| panic!("backend-cuda: page-locked staging of {} words: {e}", words.len()));
        if at.is_none() {
            self.ctx.sync().unwrap_or_else(|e| panic!("backend-cuda: device synchronise failed: {e}"));
            pool.reset();
            at = pool
                .reserve(&self.ctx, words.len())
                .unwrap_or_else(|e| panic!("backend-cuda: page-locked staging of {} words: {e}", words.len()));
        }
        let (slab, offset) = at.unwrap_or_else(|| {
            panic!(
                "backend-cuda: a step's {} parameter words exceed the {STAGING_MAX_WORDS}-word staging bound",
                words.len()
            )
        });
        let block = &pool.slabs[slab];
        block.fill_at(offset, words);
        self.ctx
            .upload_async_range(dst, block, offset, words.len())
            .unwrap_or_else(|e| panic!("backend-cuda: uploading a step's uniform failed: {e}"));
    }

    /// Wait for the device, then make the whole staging pool reusable. See
    /// [`Self::stage_upload`] for why the wait is inside the lock.
    fn drain_staging(&self) {
        let mut pool = self.staging.lock().unwrap_or_else(|e| e.into_inner());
        self.ctx.sync().unwrap_or_else(|e| panic!("backend-cuda: device synchronise failed: {e}"));
        pool.reset();
    }

    /// Issue a batch of resolved dispatches in order, without a capture.
    ///
    /// The parameters of the steps that carry some are packed into one image per [`PARAM_BLOCK_WORDS`] and copied
    /// into [`ParamBlock`] once, instead of one copy per step (see there for the measured cost). A timed run keeps
    /// the per-step upload: it waits for each copy so the clock does not bill the copy engine's idle compute.
    fn issue_eager(&self, resolved: &[Resolved]) {
        if self.timing.load(Ordering::Acquire) {
            resolved.iter().for_each(|r| self.issue(r));
            return;
        }
        let mut guard = self.param_block.lock().unwrap_or_else(|e| e.into_inner());
        let block = self.param_block_of(&mut guard);
        let carries = |r: &Resolved| r.owns_params();
        let mut from = 0;
        while from < resolved.len() {
            block.image.clear();
            let mut to = from;
            while to < resolved.len() {
                let r = &resolved[to];
                if carries(r) {
                    let take = r.params.len().next_multiple_of(STAGING_ALIGN_WORDS);
                    assert!(take <= PARAM_BLOCK_WORDS, "backend-cuda: a step's {} parameter words exceed the {PARAM_BLOCK_WORDS}-word block", r.params.len());
                    if block.image.len() + take > PARAM_BLOCK_WORDS {
                        break;
                    }
                    block.image.extend_from_slice(&r.params);
                    block.image.resize(block.image.len() + take - r.params.len(), 0);
                }
                to += 1;
            }
            if !block.image.is_empty() {
                self.stage_upload(&block.mem, &block.image);
            }
            let mut at = 0usize;
            for r in &resolved[from..to] {
                if carries(r) {
                    self.launch(r, Some(block.mem.device_ptr() + (at * 4) as CuDevicePtr));
                    at += r.params.len().next_multiple_of(STAGING_ALIGN_WORDS);
                } else {
                    self.launch(r, None);
                }
            }
            from = to;
        }
    }

    /// Issue one resolved dispatch on its own - the timed path: its parameters are copied into the parameter block
    /// and the device is waited for, so the clock does not bill the copy engine's idle compute to the kernel
    /// (while the copy engine runs, the compute engine is idle and a device shared with another context may switch to
    /// it; knowledge #212). See [`Self::issue_eager`] for the batched form.
    fn issue(&self, r: &Resolved) {
        if !r.owns_params() {
            self.launch(r, None);
            return;
        }
        let mut guard = self.param_block.lock().unwrap_or_else(|e| e.into_inner());
        let block = self.param_block_of(&mut guard);
        self.stage_upload(&block.mem, &r.params);
        self.ctx.sync().unwrap_or_else(|e| panic!("backend-cuda: device synchronise failed: {e}"));
        self.launch(r, Some(block.mem.device_ptr()));
    }

    /// The parameter block, allocated on first use.
    fn param_block_of<'a>(&self, slot: &'a mut Option<ParamBlock>) -> &'a mut ParamBlock {
        slot.get_or_insert_with(|| ParamBlock {
            mem: self.alloc((PARAM_BLOCK_WORDS * 4) as u64, "the eager parameter block"),
            image: Vec::with_capacity(PARAM_BLOCK_WORDS),
        })
    }

    /// Enqueue `r`'s kernel (or library product) on this handle's stream; its parameters are already in place.
    /// `uniform` names where the parameters are when that is not the step's own uniform allocation.
    fn launch(&self, r: &Resolved, uniform: Option<CuDevicePtr>) {
        if let Some(gemm) = &r.library {
            self.issue_library_gemm(gemm, r);
            return;
        }
        let timed = self.timing.load(Ordering::Acquire);
        let (gx, gy) = grid_ws(r.threads, r.per_block);
        let start = timed.then(|| self.stamp()).flatten();
        // SAFETY: `r.func` was resolved from `r.compiled`'s module, which `r`
        // holds an `Arc` to, and `r.args` is that entry point's argument list.
        let launched = match uniform {
            None => unsafe { self.ctx.launch_shaped(r.func, (gx, gy, 1), (r.compiled.block_dim, 1, 1), &r.compiled.shape, &r.args) },
            Some(at) => {
                let mut args = r.args.clone();
                args[0] = at;
                unsafe { self.ctx.launch_shaped(r.func, (gx, gy, 1), (r.compiled.block_dim, 1, 1), &r.compiled.shape, &args) }
            }
        };
        launched.unwrap_or_else(|e| panic!("backend-cuda: launching kernel '{}' failed: {e}", r.compiled.name));
        self.counters.host_launches.fetch_add(1, Ordering::Relaxed);
        self.ctx.calls().host_launched(1);
        if let Some(start) = start {
            if let Some(end) = self.stamp() {
                self.kernel_times.lock().unwrap_or_else(|e| e.into_inner()).pending.push((r.compiled.name.clone(), start, end));
            }
        }
    }

    /// Enqueue a vendor-library product on this handle's stream. A failure
    /// here is a bug in the request the provider vetted, not a missing
    /// library (that was declined when the step was recorded).
    fn issue_library_gemm(&self, gemm: &backend_api::LibraryGemm, r: &Resolved) {
        let timed = self.timing.load(Ordering::Acquire);
        let start = timed.then(|| self.stamp()).flatten();
        self.ctx
            .library_gemm(gemm, r.args[0], r.args[1], r.args[2])
            .unwrap_or_else(|e| panic!("backend-cuda: the library GEMM {}x{}x{} failed: {e}", gemm.m, gemm.n, gemm.k));
        self.counters.host_launches.fetch_add(1, Ordering::Relaxed);
        self.ctx.calls().host_launched(1);
        if let Some(start) = start {
            if let Some(end) = self.stamp() {
                self.kernel_times.lock().unwrap_or_else(|e| e.into_inner()).pending.push((gemm.label().to_string(), start, end));
            }
        }
    }

    /// Make this handle's stream wait for any OTHER handle's pending work on
    /// `bufs`. Two handles run on two streams and a GPU runs two streams
    /// concurrently, so a buffer one handle is still writing may be read by the
    /// other early unless it is ordered here. Free while only one handle is
    /// open: a stream orders its own work.
    fn fence_in<'a>(&self, uses: impl IntoIterator<Item = (&'a Arc<exec::DeviceMem>, bool)>) {
        if !exec::several_contexts_open() {
            return;
        }
        let mut waited = self.waited.lock().unwrap_or_else(|e| e.into_inner());
        for (m, write) in uses {
            if m.rows_shared.load(Ordering::Acquire) {
                continue;
            }
            let guard = m.fence.lock().unwrap_or_else(|e| e.into_inner());
            for f in guard.conflicting(write) {
                // A stream orders its own work, and waiting for a record of another stream covers every earlier record
                // of it: a buffer last written (say, a weight at load) long before is not waited for again.
                if f.stream_id == self.ctx.stream_id() || waited.get(&f.stream_id).is_some_and(|&seen| seen >= f.seq) {
                    continue;
                }
                match self.ctx.wait_event(&f.event) {
                    Ok(()) => {
                        waited.insert(f.stream_id, f.seq);
                    }
                    Err(e) => tracing::warn!(reason = %e, "backend-cuda: cannot order this stream after another handle's work"),
                }
            }
        }
    }

    /// Fences other handles have published since this handle last looked, as a counter: unchanged means no buffer has
    /// a new fence from another stream.
    fn foreign_fences(&self) -> u64 {
        FENCE_OUTS.load(Ordering::Acquire).wrapping_sub(self.own_fence_outs.load(Ordering::Acquire))
    }

    /// Wrap a freshly allocated and zeroed allocation as a buffer, fenced so
    /// that another handle using it waits for the zeroing, which is queued on
    /// this handle's stream and otherwise lands after that handle's own writes.
    fn wrap_initialised(&self, mem: exec::DeviceMem) -> DeviceBuffer {
        let buf = CudaBuf::wrap(mem);
        self.fence_out([(&CudaBuf::of(&buf).mem, true)]);
        buf
    }

    /// An ordering event stamped on this handle's stream now. One no buffer's fence references any more is
    /// re-recorded instead of a new one created and destroyed per submission (3000 create/destroy pairs a mixed
    /// iteration): a stream that already waited on it waited on the earlier record, which re-recording leaves alone.
    fn ordering_event(&self) -> Result<(Arc<exec::Event>, u64), String> {
        /// Events kept for reuse; past it a fresh one is created and dropped as before.
        const FENCE_EVENT_CAP: usize = 4096;
        let mut pool = self.fence_events.lock().unwrap_or_else(|e| e.into_inner());
        let event = match pool.iter().find(|e| Arc::strong_count(e) == 1) {
            Some(e) => e.clone(),
            None => {
                let e = Arc::new(self.ctx.ordering_event()?);
                if pool.len() < FENCE_EVENT_CAP {
                    pool.push(e.clone());
                }
                e
            }
        };
        self.ctx.record(&event)?;
        // Stamped under the pool's lock, with the record: along this stream the stamps rise with the records.
        let seq = self.fence_seq.fetch_add(1, Ordering::AcqRel) + 1;
        Ok((event, seq))
    }

    /// Record that this handle's stream has just done work on `bufs`, so any
    /// other handle that uses one of them first waits for it. See
    /// [`Self::fence_in`].
    fn fence_out<'a>(&self, uses: impl IntoIterator<Item = (&'a Arc<exec::DeviceMem>, bool)>) {
        if !exec::several_contexts_open() {
            return;
        }
        let (event, seq) = match self.ordering_event() {
            Ok(e) => e,
            Err(e) => {
                tracing::warn!(reason = %e, "backend-cuda: cannot record an ordering event");
                return;
            }
        };
        for (m, write) in uses {
            if m.rows_shared.load(Ordering::Acquire) {
                continue;
            }
            m.fence.lock().unwrap_or_else(|e| e.into_inner()).record(exec::Fence { stream_id: self.ctx.stream_id(), event: Arc::clone(&event), seq }, write);
        }
        self.own_fence_outs.fetch_add(1, Ordering::AcqRel);
        FENCE_OUTS.fetch_add(1, Ordering::AcqRel);
    }

    /// An event recorded on this handle's stream now, from the pool when one is
    /// free. `None` (and a log line) if the driver refuses: timing is a
    /// diagnostic and must never fail a dispatch.
    fn stamp(&self) -> Option<exec::Event> {
        let reused = self.kernel_times.lock().unwrap_or_else(|e| e.into_inner()).pool.pop();
        let ev = match reused {
            Some(e) => e,
            None => self.ctx.event().map_err(|e| tracing::warn!(reason = %e, "backend-cuda: cannot create a timing event")).ok()?,
        };
        self.ctx.record(&ev).map_err(|e| tracing::warn!(reason = %e, "backend-cuda: cannot record a timing event")).ok()?;
        Some(ev)
    }

    /// Fold every recorded launch into the per-kernel totals. The device must
    /// have drained (every caller has just synchronised), so every event is
    /// complete and reading it does not wait.
    fn collect_timings(&self) {
        let mut kt = self.kernel_times.lock().unwrap_or_else(|e| e.into_inner());
        for (name, start, end) in std::mem::take(&mut kt.pending) {
            match self.ctx.elapsed_ms(&start, &end) {
                Ok(ms) => {
                    let entry = kt.totals.entry(name).or_insert((0.0, 0));
                    entry.0 += ms as f64;
                    entry.1 += 1;
                }
                Err(e) => tracing::warn!(reason = %e, "backend-cuda: a kernel timing could not be read"),
            }
            for ev in [start, end] {
                if kt.pool.len() < EVENT_POOL_CAP {
                    kt.pool.push(ev);
                }
            }
        }
    }

    /// The structure of a submission, as [`SubmitSig`] defines it.
    fn signature(&self, clears: &[Arc<exec::DeviceMem>], steps: &[Resolved]) -> SubmitSig {
        SubmitSig {
            clears: clears.iter().map(|m| Arc::as_ptr(m) as usize).collect(),
            nodes: steps
                .iter()
                .map(|r| NodeSig {
                    kernel: Arc::as_ptr(&r.compiled) as usize,
                    uniform: r.uniform.as_ref().map(|u| Arc::as_ptr(u) as usize).unwrap_or(0), // a caller-supplied block only
                    words: r.params.len(),
                    bufs: r.bufs.iter().map(|(m, off)| (Arc::as_ptr(m) as usize, *off)).collect(),
                    lens: r.lens.clone(),
                    library: r.library.as_ref().map(|g| g.identity()),
                })
                .collect(),
        }
    }

    /// Add `nanos` of host time spent inside a submission to this handle's
    /// total and to the call totals it counts into ([`crate::live::CallTotals`]).
    fn bill_host(&self, nanos: u64) {
        self.counters.host_nanos.fetch_add(nanos, Ordering::Relaxed);
        self.ctx.calls().host_submitted(nanos);
    }

    /// What this handle's submissions have cost the host so far - see
    /// [`LaunchStats`].
    pub fn launch_stats(&self) -> LaunchStats {
        let g = &self.counters.graph;
        LaunchStats {
            submits: self.counters.submits.load(Ordering::Relaxed),
            dispatches: self.counters.dispatches.load(Ordering::Relaxed),
            host_launches: self.counters.host_launches.load(Ordering::Relaxed),
            host_nanos: self.counters.host_nanos.load(Ordering::Relaxed),
            graph_captures: g.captures.load(Ordering::Relaxed),
            graph_replays: g.replays.load(Ordering::Relaxed),
            grid_updates: g.grid_updates.load(Ordering::Relaxed),
            graph_scalar_updates: g.scalar_updates.load(Ordering::Relaxed),
            staging_waits: g.staging_waits.load(Ordering::Relaxed),
            graph_param_copies: g.param_copies.load(Ordering::Relaxed),
        }
    }

    /// Issue whatever an open pass is holding, as one submission, in the order
    /// it was submitted. A no-op outside a pass or when nothing is held.
    fn issue_held(&self) {
        let held = {
            let mut pass = self.pass.lock().unwrap_or_else(|e| e.into_inner());
            let held = std::mem::take(&mut pass.held);
            pass.issued |= !held.is_empty();
            held
        };
        if !held.is_empty() {
            self.issue_all(Vec::new(), held, true);
        }
    }

    /// Issue one whole submission: replay it from a captured graph, capture it
    /// first when its shape has just repeated, or launch each step on its own.
    /// `chunk` is whether it is a piece of a pass (see
    /// [`crate::graph::GraphCache::plan`]).
    fn issue_all(&self, clears: Vec<Arc<exec::DeviceMem>>, resolved: Vec<Resolved>, chunk: bool) {
        // Order this submission after other handles' work on the buffers it
        // names. Before the plan, so a capture does not record a wait on an
        // event from outside it, which a capture cannot represent.
        // The uniform blocks too: a step recorded on another handle brings its
        // zeroed uniform, and the parameters this submission uploads into it
        // must not overtake that handle's kernel still reading the old ones.
        let touched = || {
            clears.iter().map(|c| (c, true)).chain(resolved.iter().flat_map(|r| r.uses()))
        };
        self.fence_in(touched());

        let mut handled = false;
        let mut give_up = false;
        let timing = self.timing.load(Ordering::Acquire);
        // A library product is captured into the graph like a kernel, with its descriptor in the submission's
        // signature; a replay leaves its nodes untouched (nothing about them can change under the same signature).
        if let (Some(cache), false) = (&self.graph, timing) {
            let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
            let sig = self.signature(&clears, &resolved);
            // Read AFTER the signature is built: every allocation the
            // signature names is held by a `Resolved`, so nothing it describes
            // can be freed between the two.
            let epoch = self.ctx.graph_epoch();
            let plan = cache.plan(&self.ctx, &sig, epoch, chunk);
            let outcome = match plan {
                Plan::Eager => Ok(false),
                Plan::Replay(at) => cache.replay(&self.ctx, at, &resolved, &self.counters.graph).map(|()| true),
                Plan::Capture => {
                    self.capturing.store(true, Ordering::Release);
                    let mut r = cache.capture(
                        &self.ctx,
                        &sig,
                        epoch,
                        &clears,
                        &resolved,
                        &self.counters.graph,
                    );
                    self.capturing.store(false, Ordering::Release);
                    if r.is_ok() {
                        // Recording a launch IS a launch call into the driver;
                        // it just does not execute. Counting it keeps
                        // `host_launches` the honest total of what the host
                        // paid, so a capture reads as a one-off cost rather
                        // than as free.
                        self.counters.host_launches.fetch_add(resolved.len() as u64, Ordering::Relaxed);
                        self.ctx.calls().host_launched(resolved.len() as u64);
                        // Index 0 is the capture that just happened - a
                        // capture records the work but does not run it, so the
                        // submission is still owed its execution.
                        r = cache.replay(&self.ctx, 0, &resolved, &self.counters.graph);
                    }
                    r.map(|()| true)
                }
            };
            match outcome {
                Ok(done) => handled = done,
                Err(e) => {
                    // Capture is an optimisation and nothing else, so a
                    // failure costs batching rather than the submission: the
                    // recorded work was swallowed by the capture rather than
                    // executed, so falling through re-issues all of it.
                    tracing::warn!(reason = %e, "backend-cuda: submission capture failed; launching each dispatch");
                    give_up = cache.forget(&self.ctx);
                }
            }
        }

        if give_up {
            tracing::warn!(
                "backend-cuda: submission capture has failed repeatedly on this handle and will not be \
                 attempted again; every dispatch will be launched on its own"
            );
        }
        if !handled {
            for c in &clears {
                self.ctx
                    .zero(c)
                    .unwrap_or_else(|e| panic!("backend-cuda: clearing a buffer failed: {e}"));
            }
            self.issue_eager(&resolved);
        }
        self.fence_out(touched());
    }

    /// Refuse a synchronising call that arrived while a capture is open.
    ///
    /// A capture is open for a few microseconds inside one `submit`, so an
    /// in-thread violation is structurally impossible - which is exactly why
    /// this check earns its place: what it catches is another thread reaching
    /// the same handle, where the consequence is not a slow read but a capture
    /// aborted mid-recording and a graph that silently never forms.
    fn refuse_during_capture(&self, what: &str) {
        assert!(
            !self.capturing.load(Ordering::Acquire),
            "backend-cuda: {what} was called while this handle was capturing a submission. A \
             synchronising call from inside a capture invalidates it; capture is confined to one \
             `submit`, so this came from another thread sharing the handle."
        );
    }

}

// `Compiled` owns a loaded module and the entry-point handle resolved out of
// it. Both are opaque driver handles that are used under `cuCtxSetCurrent`,
// and the struct is immutable once built.
unsafe impl Send for Compiled {}
unsafe impl Sync for Compiled {}

impl Drop for CudaBackend {
    /// Wait for the device before anything this handle owns is released.
    ///
    /// `submit` does not wait, so a handle can be dropped with work still
    /// running, and among the things dropped are page-locked staging blocks a
    /// captured graph's copy nodes may not have read yet. Freeing host memory
    /// that a transfer is reading is a fault or a corruption, not an error
    /// code - and unlike an instantiated graph (which the driver holds until
    /// its pending launches finish) nothing defers it.
    fn drop(&mut self) {
        if let Err(e) = self.ctx.sync() {
            tracing::warn!(reason = %e, "backend-cuda: synchronising before tearing a handle down failed");
        }
    }
}

/// `params` as bytes. Native endianness on both sides of the copy - host and
/// device are the same byte order on every platform this driver runs on, and
/// a swap here would corrupt every uniform.
fn bytemuck_words(params: &[u32]) -> &[u8] {
    // SAFETY: `u32` has no padding and no invalid bit patterns, so any `[u32]`
    // is a valid `[u8]` of four times the length; the lifetime is tied to the
    // input and the result is read-only.
    unsafe { std::slice::from_raw_parts(params.as_ptr() as *const u8, params.len() * 4) }
}

/// The most a single binding can name, in bytes: what a `u32` element index
/// reaches over one-byte elements. Every generated kernel indexes by `u32`
/// (WGSL has no wider index), and the generator does the address arithmetic in
/// `size_t`, so a binding up to this size is addressed without a wrap whatever
/// the element type. A buffer LARGER than this is still allocatable and is
/// reached through sub-range bindings (`step_sliced`).
const BINDABLE_BYTES_MAX: u64 = u32::MAX as u64;

/// The most a single binding of 4-byte elements (`array<f32>`, `array<u32>`)
/// can name: a `u32` element index reaches 2^32 of them, and the generator
/// computes the address in `size_t`.
const WORD_BINDABLE_BYTES_MAX: u64 = (u32::MAX as u64 + 1) * 4;

/// [`WORD_BINDABLE_BYTES_MAX`] bounded by the card's memory.
pub(crate) fn word_binding_bytes_for(total_bytes: u64) -> u64 {
    total_bytes.min(WORD_BINDABLE_BYTES_MAX)
}

/// The floor of the working set: the portable binding figure, which is what
/// tile budgets were sized against before the limits were split. A card is never
/// given a smaller slab than this.
const WORKING_SET_FLOOR_BYTES: u64 = 2 * 1024 * 1024 * 1024 - 1;

/// This device's memory limits, from its total memory and the allocation
/// ceiling `free_bytes` (the card's free memory when asked).
///
/// * **Allocation** is the free memory: an allocation larger than that fails.
/// * **Binding** is `min(total, u32::MAX)`: see [`BINDABLE_BYTES_MAX`].
/// * **Working set** is a sixteenth of the card, between the portable floor and
///   the binding. A card of 32 GiB or less keeps the slab it always had; a larger
///   one tiles with a larger slab (the Qwen3-8B vocabulary head, 2.49 GB at fp32,
///   becomes one tile instead of two). It is NOT the binding: a tile is one
///   binding, but a pipeline also holds its logits, activations and the model.
/// * **Workspace** is a sixty-fourth of the card, between 64 MiB and 1 GiB, and
///   never above the working set.
pub(crate) fn memory_limits_for(total_bytes: u64, free_bytes: u64) -> backend_api::MemoryLimits {
    let binding = total_bytes.min(BINDABLE_BYTES_MAX);
    let working_set = (total_bytes / 16).clamp(WORKING_SET_FLOOR_BYTES, BINDABLE_BYTES_MAX).min(binding);
    let workspace = (total_bytes / 64).clamp(64 << 20, 1 << 30).min(working_set);
    backend_api::MemoryLimits {
        max_allocation_bytes: free_bytes,
        max_binding_bytes: binding,
        workspace_bytes: workspace,
        working_set_bytes: working_set,
    }
}

/// Build this device's capability report from what the driver answered.
///
/// Nothing here is a constant about a card. Memory limits are not part of this
/// report; see [`memory_limits_for`].
fn query_caps(ctx: &exec::Context) -> Result<DeviceCaps, String> {
    let i = ctx.device_info();
    let mut arch = ArchDesc::default();
    // fp32 is what this device's ALUs are; there is no emulation involved.
    arch.set_tier(DType::F32, TierSupport { level: TierLevel::Native, ..TierSupport::default() });
    // Packed int8 EXECUTES - `wgsl-cuda` emits a written-out four-lane
    // multiply-accumulate for `dot4I8Packed`, valid on every capability -
    // but it is a polyfill, not the card's DP4A instruction, so the honest
    // level is `Emulated`. Reporting `Native` here would tell a selector this
    // backend has dedicated int8 hardware behind that kernel when what it
    // actually has is a loop, which is precisely the conflation `TierLevel`
    // exists to prevent. A native tuned kernel that really does issue
    // the instruction is what raises this, on the capability that was queried.
    for dt in [DType::I8, DType::Q4, DType::Q4K, DType::Q8K] {
        arch.set_tier(dt, TierSupport { level: TierLevel::Emulated, ..TierSupport::default() });
    }
    // bf16 and f16 are STORAGE tiers: the `#w=bf16`/`#w=f16` kernel variants
    // decode packed words to f32 with integer and bitcast arithmetic, which
    // the generator translates, and the arithmetic stays fp32. That is not a
    // claim of fast half-precision compute (`is_fast` needs a measurement), and
    // the generator still refuses `enable f16;`, so no f16 ALU is used.
    for dt in [DType::BF16, DType::F16] {
        arch.set_tier(dt, TierSupport { level: TierLevel::Storage, ..TierSupport::default() });
    }
    // The instruction-set version, straight from the driver. This is the one
    // fact a native kernel's capability floor is resolved against
    // (`kernels_cuda::best_for`), and it is published here rather than being
    // asked for again at each dispatch so that every consumer sees the SAME
    // answer the compiler was given for this device.
    arch.compute_capability = Some(ctx.compute_capability());
    // Native f16 arithmetic is not reported: the generator refuses `enable
    // f16;` outright rather than widening it to fp32, so no f16 ALU runs on
    // this backend - whatever the attached card could do.
    Ok(DeviceCaps {
        class: if i.integrated { DeviceClass::IntegratedGpu } else { DeviceClass::DiscreteGpu },
        compute_units: Some(i.multiprocessors),
        max_workgroup_size: i.max_threads_per_block,
        workgroup_mem_bytes: i.shared_mem_per_block,
        workgroup_mem_opt_in_bytes: i.shared_mem_optin.max(i.shared_mem_per_block),
        subgroup_size: Some(i.warp_size),
        unified_memory: i.integrated,
        // One work-group is one block and `__syncthreads()` is emitted for
        // `workgroupBarrier()`, so the cooperative kernels execute correctly.
        workgroup_reductions: true,
        // Measured, never queried and never guessed - `gpu_core::roof` fills
        // these in if and when something measures them.
        peak_bandwidth_gbs: None,
        peak_gflops: None,
        // The portable fp8 decode kernels are plain select/bitcast WGSL, the
        // same reasoning as bf16/f16 storage; `numeric_view` does not model it.
        numeric: NumericSupport { fp8_storage: true, ..arch.numeric_view() },
        arch,
    })
}

impl backend_api::Backend for CudaBackend {
    /// Compile every WGSL catalogue kernel; a kernel this backend cannot translate or NVRTC rejects (which a dispatch
    /// would panic on) is collected by name.
    fn compile_all(&self) -> Result<(), String> {
        let failed: Vec<String> = (0..self.native_base())
            .filter_map(|kind| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.compiled_for(kind);
                }))
                .err()
                .map(|p| p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| format!("kernel {kind}")))
            })
            .collect();
        if failed.is_empty() {
            Ok(())
        } else {
            Err(failed.join("; "))
        }
    }
    fn storage(&self, n: u64) -> DeviceBuffer {
        let mem = self.alloc(n * 4, "storage");
        // Zeroed, because every other backend hands back zeroed storage and
        // model code adds into freshly allocated accumulators.
        self.ctx.zero(&mem).unwrap_or_else(|e| panic!("backend-cuda: zeroing new storage failed: {e}"));
        self.wrap_initialised(mem)
    }

    fn storage_uninit(&self, n: u64) -> DeviceBuffer {
        let mem = self.alloc(n * 4, "storage");
        // Nothing clears the allocation: the caller promises a kernel writes every word first. A debug
        // build (every `cargo test`) fills it with 0xFF bytes instead, an f32 NaN and an i32 -1, so a
        // read of a word nobody wrote shows up in a test rather than as whatever the last tenant left.
        self.ctx.calls().left_uninitialised(mem.len());
        if cfg!(debug_assertions) {
            self.ctx.poison(&mem).unwrap_or_else(|e| panic!("backend-cuda: poisoning new storage failed: {e}"));
        }
        self.wrap_initialised(mem)
    }

    fn storage_init(&self, name: &str, data: &[f32]) -> DeviceBuffer {
        let buf = CudaBuf::wrap(self.alloc((data.len() * 4).max(4) as u64, name));
        let mem = &CudaBuf::of(&buf).mem;
        if !data.is_empty() {
            // SAFETY: `f32` has no padding, so any `[f32]` is a valid `[u8]`
            // of four times the length, read-only and for this scope only.
            let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
            self.ctx
                .upload(mem, bytes)
                .unwrap_or_else(|e| panic!("backend-cuda: uploading '{name}' failed: {e}"));
            // Another handle that uses this buffer waits for the copy.
            self.fence_out([(mem, true)]);
        } else {
            self.ctx.zero(mem).unwrap_or_else(|e| panic!("backend-cuda: zeroing '{name}' failed: {e}"));
        }
        buf
    }

    fn buffer(&self, label: &str, size: u64, _usage: BufUsage) -> DeviceBuffer {
        // `BufUsage` has no counterpart here: a CUDA allocation is a plain
        // device address usable as any kind of kernel argument, so there is
        // nothing to declare and nothing the driver would validate.
        let mem = self.alloc(size.max(4), label);
        self.ctx.zero(&mem).unwrap_or_else(|e| panic!("backend-cuda: zeroing '{label}' failed: {e}"));
        self.wrap_initialised(mem)
    }

    fn uniform_dynamic(&self, len: usize) -> DeviceBuffer {
        let mem = self.alloc((len * 4).max(4) as u64, "a dynamic uniform");
        self.ctx.zero(&mem).unwrap_or_else(|e| panic!("backend-cuda: zeroing a uniform failed: {e}"));
        self.wrap_initialised(mem)
    }

    fn write(&self, buf: &DeviceBuffer, data: &[u32]) {
        self.write_at(buf, 0, data);
    }

    fn write_at(&self, buf: &DeviceBuffer, offset_words: u64, data: &[u32]) {
        // A write is ordered after every submission before it, including the
        // ones an open pass is still holding.
        self.issue_held();
        self.counters.writes.fetch_add(1, Ordering::Relaxed);
        let mem = &CudaBuf::of(buf).mem;
        self.fence_in([(mem, true)]);
        self.ctx
            .upload_at(mem, (offset_words * 4) as usize, bytemuck_words(data))
            .unwrap_or_else(|e| panic!("backend-cuda: write failed: {e}"));
        self.fence_out([(mem, true)]);
    }

    fn enable_staged_writes(&self, bytes: u64) -> Result<bool, String> {
        let ring = crate::upload_ring::UploadRing::new(&self.ctx, bytes)?;
        // A second enable keeps the first ring: the budget the caller leased once is the budget in force.
        let _ = self.upload_ring.set(ring);
        Ok(true)
    }

    fn write_bytes_at(&self, buf: &DeviceBuffer, offset_words: u64, data: &[u8]) {
        assert!(data.len().is_multiple_of(4), "backend-cuda: {} bytes is not a whole number of words", data.len());
        let Some(ring) = self.upload_ring.get() else {
            // No ring: the plain synchronous path. The device is little-endian, so the bytes are the words.
            self.issue_held();
            self.counters.writes.fetch_add(1, Ordering::Relaxed);
            let mem = &CudaBuf::of(buf).mem;
            self.fence_in([(mem, true)]);
            self.ctx.upload_at(mem, (offset_words * 4) as usize, data).unwrap_or_else(|e| panic!("backend-cuda: write failed: {e}"));
            self.fence_out([(mem, true)]);
            return;
        };
        self.issue_held();
        self.counters.writes.fetch_add(1, Ordering::Relaxed);
        let mem = &CudaBuf::of(buf).mem;
        // The buffer's last user may be another handle (the allocation's own zeroing, a kernel that ran on it).
        self.fence_in([(mem, true)]);
        ring.write(&self.ctx, mem, (offset_words * 4) as usize, data).unwrap_or_else(|e| panic!("backend-cuda: staged write failed: {e}"));
    }

    fn flush_writes(&self, bufs: &[&DeviceBuffer]) {
        self.fence_out(bufs.iter().map(|b| (&CudaBuf::of(b).mem, true)));
    }

    fn share_rows(&self, buf: &DeviceBuffer) {
        self.issue_held();
        CudaBuf::of(buf).mem.share_rows().unwrap_or_else(|e| panic!("backend-cuda: waiting out the work pending on a shared pool failed: {e}"));
    }

    fn step(&self, kind: usize, bufs: &[&DeviceBuffer], params: &[u32], threads: u32) -> Step {
        self.record(kind, bufs, None, params, threads)
    }

    fn step_sliced(
        &self,
        kind: usize,
        bufs: &[&DeviceBuffer],
        offsets: &[(u64, u64)],
        params: &[u32],
        threads: u32,
    ) -> Step {
        assert_eq!(
            offsets.len(),
            bufs.len(),
            "backend-cuda: step_sliced got {} offsets for {} buffers",
            offsets.len(),
            bufs.len()
        );
        // Names the kind, not the kernel: resolving the name compiles it, which a recording must not do.
        backend_api::check_binding_offsets(&format!("kind {kind}"), offsets);
        self.record(kind, bufs, Some(offsets), params, threads)
    }

    /// The caller owns the uniform buffer here, so this backend has no
    /// parameters of its own to copy into it: `params` stays empty and no copy
    /// node is recorded for this step. Whatever the caller writes into that
    /// buffer is what the kernel reads, replay or not.
    fn step_buf(&self, kind: usize, ubuf: &DeviceBuffer, bufs: &[&DeviceBuffer], threads: u32) -> Step {
        let uniform = Some(CudaBuf::of(ubuf).mem.clone());
        let bufs: Vec<_> = bufs.iter().map(|b| (CudaBuf::of(b).mem.clone(), 0)).collect();
        let lens = bufs.iter().map(|(m, _)| bound_words(m, 0, 0)).collect();
        Step::new(CudaStep { kind, threads, uniform, params: Vec::new(), bufs, lens, library: None })
    }

    /// Capture `segments` as one graph with every parameter frozen at its current
    /// value - see [`crate::graph::Frozen`]. `None` when graph capture is off for
    /// this handle (`backend_api::runtime::set_graph_capture(false)`) or the driver refuses; the caller then
    /// submits the original steps, which is always correct.
    fn freeze(&self, segments: &[(Vec<&DeviceBuffer>, &[Step])]) -> Option<backend_api::Program> {
        self.graph.as_ref()?;
        // Resolution may compile a kernel and load a module - neither is a
        // stream operation a capture may contain - so all of it happens first.
        let resolved: Vec<(Vec<Arc<exec::DeviceMem>>, Vec<Resolved>)> = segments
            .iter()
            .map(|(clears, steps)| {
                (
                    clears.iter().map(|b| CudaBuf::of(b).mem.clone()).collect(),
                    steps.iter().map(|s| self.resolve(s.downcast_ref::<CudaStep>())).collect(),
                )
            })
            .collect();
        self.capturing.store(true, Ordering::Release);
        let frozen = Frozen::capture(&self.ctx, resolved);
        self.capturing.store(false, Ordering::Release);
        match frozen {
            Ok(f) => Some(backend_api::Program::new(f)),
            Err(e) => {
                tracing::warn!(reason = %e, "backend-cuda: freezing a recorded program failed; its steps will be submitted one by one");
                None
            }
        }
    }

    /// Per-kernel device time of a program, from events recorded INSIDE a frozen
    /// graph - see `backend_api::Backend::profile_program`.
    fn profile_program(&self, segments: &[(Vec<&DeviceBuffer>, &[Step])], reps: u32) -> Option<Vec<(String, f64, u64)>> {
        self.graph.as_ref()?;
        let resolved: Vec<(Vec<Arc<exec::DeviceMem>>, Vec<Resolved>)> = segments
            .iter()
            .map(|(clears, steps)| {
                (
                    clears.iter().map(|b| CudaBuf::of(b).mem.clone()).collect(),
                    steps.iter().map(|s| self.resolve(s.downcast_ref::<CudaStep>())).collect(),
                )
            })
            .collect();
        self.capturing.store(true, Ordering::Release);
        let captured = Frozen::capture_profiled(&self.ctx, resolved);
        self.capturing.store(false, Ordering::Release);
        let Profiled { frozen, stamps, start } = captured
            .map_err(|e| tracing::warn!(reason = %e, "backend-cuda: capturing a program for profiling failed"))
            .ok()?;
        let reps = reps.max(1);
        // Each dispatch's span, minimised over the measured runs: another
        // context time-sliced onto the device only ever lengthens a span, so
        // the minimum is the dispatch's own cost where a mean would fold the
        // neighbour in.
        let mut best = vec![f64::INFINITY; stamps.len()];
        // One launch to warm the graph (first launch uploads and may stall), then `reps` measured.
        let measured = (0..=reps).try_for_each(|rep| -> Result<(), String> {
            self.fence_in(frozen.touched.iter().map(|(m, w)| (m, *w)));
            self.ctx.launch_graph(&frozen.execs[0])?;
            self.fence_out(frozen.touched.iter().map(|(m, w)| (m, *w)));
            self.ctx.sync()?;
            if rep == 0 {
                return Ok(());
            }
            let mut prev = &start;
            for (slot, (_, ev)) in best.iter_mut().zip(&stamps) {
                *slot = slot.min(f64::from(self.ctx.elapsed_ms(prev, ev)?));
                prev = ev;
            }
            Ok(())
        });
        measured.map_err(|e| tracing::warn!(reason = %e, "backend-cuda: timing a profiled program failed")).ok()?;
        let mut totals: HashMap<&str, (f64, u64)> = HashMap::new();
        for ((name, _), ms) in stamps.iter().zip(&best) {
            let e = totals.entry(name.as_str()).or_insert((0.0, 0));
            e.0 += ms;
            e.1 += 1;
        }
        let mut rows: Vec<(String, f64, u64)> = totals.into_iter().map(|(n, (ms, c))| (n.to_string(), ms, c)).collect();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        Some(rows)
    }

    /// Launch a frozen program: one driver call. Declines while kernel timing is
    /// armed (the events that time each launch cannot sit inside a graph).
    fn launch_program(&self, program: &backend_api::Program) -> bool {
        if self.timing.load(Ordering::Acquire) {
            return false;
        }
        let f = program.downcast_ref::<Frozen>();
        let t0 = std::time::Instant::now();
        // A program binds hundreds of buffers (every weight): scanning them for other streams' work is the largest host
        // cost of its launch, and is owed only when another stream has published a fence since the last launch.
        let foreign = self.foreign_fences();
        if f.fenced_at.load(Ordering::Acquire) != foreign {
            self.fence_in(f.touched.iter().map(|(m, w)| (m, *w)));
            f.fenced_at.store(foreign, Ordering::Release);
        }
        for (at, exec) in f.execs.iter().enumerate() {
            if let Err(e) = self.ctx.launch_graph(exec) {
                tracing::warn!(reason = %e, "backend-cuda: launching a frozen program failed; submitting its steps one by one");
                return refuse_after_launch_failure(at, &e);
            }
        }
        self.fence_out(f.touched.iter().map(|(m, w)| (m, *w)));
        self.counters.submits.fetch_add(1, Ordering::Relaxed);
        self.counters.dispatches.fetch_add(f.dispatches as u64, Ordering::Relaxed);
        self.counters.host_launches.fetch_add(1, Ordering::Relaxed);
        self.counters.graph.replays.fetch_add(1, Ordering::Relaxed);
        self.bill_host(t0.elapsed().as_nanos() as u64);
        true
    }

    /// Compile and keep a provider's OWN CUDA C++ kernel, for the compute
    /// capability THIS handle's device reported.
    ///
    /// `None` rather than a panic on every refusal - a wrong-shaped spec, a
    /// kernel this card cannot host, no NVRTC on the box, or source NVRTC
    /// rejects. Each of those is an ordinary answer to "can you run this?",
    /// and the provider that asked has a portable path to fall back to; a
    /// panic here would turn a capability question into a crash. It is the
    /// one place in this backend where a compile failure is NOT fatal, and
    /// that is precisely because nothing has promised to run it yet.
    ///
    /// The two capability checks are read off [`Self::caps`], which was built
    /// from device queries at construction - a kernel is refused because THIS
    /// card answered that it has fewer threads per block or less shared
    /// memory than the kernel declares, never because of anything written
    /// down about any architecture.
    fn register_native(&self, spec: &backend_api::NativeSpec) -> Option<backend_api::NativeId> {
        let backend_api::NativeSpec::Cuda { name, src, entry, block_dim, bindings, shared_bytes, launch } = spec else {
            // SPIR-V is a Vulkan pipeline image and `HostFn` is a CPU
            // provider's own function; neither is source this driver can
            // compile. See `NativeSpec`'s own doc.
            tracing::info!("backend-cuda: register_native accepts only NativeSpec::Cuda");
            return None;
        };
        if *block_dim > self.caps.max_workgroup_size {
            tracing::info!(
                block_dim = *block_dim,
                limit = self.caps.max_workgroup_size,
                "backend-cuda: declining a native kernel that wants more threads per block than this device reported"
            );
            return None;
        }
        // Static shared memory is bounded by what every launch may use; the
        // dynamic part only by what the kernel has OPTED in to, up to the
        // device's own queried ceiling. Without the opt-in the driver would
        // refuse the launch, so the kernel is declined here, by name, instead.
        let total_shared = u64::from(*shared_bytes) + u64::from(launch.dynamic_shared_bytes);
        let shared_limit = if launch.shared_opt_in {
            u64::from(self.caps.workgroup_mem_opt_in_bytes)
        } else {
            u64::from(self.caps.workgroup_mem_bytes)
        };
        if total_shared > shared_limit {
            tracing::info!(
                entry = %entry,
                shared_bytes = total_shared,
                limit = shared_limit,
                opted_in = launch.shared_opt_in,
                "backend-cuda: declining a native kernel that wants more shared memory than it may use on this device"
            );
            return None;
        }
        if let Some(dims) = launch.cluster {
            // 8 is the portable cluster-size limit; a larger one is a
            // non-portable opt-in this registration does not offer.
            let size = dims.iter().map(|&d| u64::from(d)).product::<u64>();
            if dims.contains(&0) || size > 8 || !self.ctx.can_launch_clusters() {
                tracing::info!(entry = %entry, ?dims, "backend-cuda: declining a native kernel whose cluster this device cannot launch");
                return None;
            }
        }
        if !launch.scalars.is_empty() && bindings.contains(&backend_api::BindKind::Uniform) {
            tracing::info!(entry = %entry, "backend-cuda: declining a native kernel that declares both scalar arguments and a uniform block");
            return None;
        }
        let key = NativeKey { src, entry, block_dim: *block_dim, bindings, shared_bytes: *shared_bytes, launch: *launch };
        let id_of = |idx: usize| backend_api::NativeId((self.native_base() + idx) as u32);
        // The registry is shared by every sibling handle, so a registration
        // that always appended would load one more module per handle ever
        // built over a model carrying this kernel, for the life of the device.
        let existing = |native: &[Arc<Compiled>]| native.iter().position(|c| c.native_key == Some(key));
        if let Some(idx) = existing(&self.native.lock().unwrap_or_else(|e| e.into_inner())) {
            return Some(id_of(idx));
        }
        let options = exec::CompileOptions { features: launch.arch, defines: Vec::new() };
        let module = match self.ctx.compile_with(src, entry, &options) {
            Ok(m) => m,
            Err(e) => {
                tracing::info!(entry = %entry, reason = %e, "backend-cuda: this device declined a native kernel");
                return None;
            }
        };
        // Resolve the entry point NOW. A name that is not in the module is a
        // defect in the kernel's own registry metadata, and finding it at
        // registration means the provider gets a `None` it can fall back
        // from instead of a panic at the first dispatch. The handle is kept:
        // it cannot change while the module is loaded, and this struct owns
        // the module.
        let func = match module.function(entry) {
            Ok(f) => f.raw(),
            Err(e) => {
                tracing::info!(entry = %entry, reason = %e, "backend-cuda: a native kernel has no such entry point");
                return None;
            }
        };
        if launch.shared_opt_in && launch.dynamic_shared_bytes > 0 {
            // SAFETY: `func` was just resolved from `module`, still loaded.
            if let Err(e) = unsafe { self.ctx.allow_dynamic_shared(func, launch.dynamic_shared_bytes) } {
                tracing::info!(entry = %entry, reason = %e, "backend-cuda: the driver refused the shared-memory opt-in");
                return None;
            }
        }
        let c = Arc::new(Compiled {
            func,
            block_dim: *block_dim,
            // A device that cannot launch programmatically launches the kernel plainly: its `griddepcontrol` wait
            // is then a no-op behind an already complete predecessor.
            shape: exec::Shape { shared_bytes: launch.dynamic_shared_bytes, cluster: launch.cluster, programmatic: launch.programmatic && self.ctx.can_launch_programmatic() },
            scalars: launch.scalars,
            // STORAGE bindings only - the uniform is counted separately
            // below, exactly as it is for a generated kernel (whose
            // `bindings` list never includes it). Counting it here would
            // make every dispatch look one buffer short.
            n_bindings: bindings.iter().filter(|b| **b != backend_api::BindKind::Uniform).count(),
            writes: bindings.iter().filter(|b| **b != backend_api::BindKind::Uniform).map(|b| *b == backend_api::BindKind::StorageReadWrite).collect(),
            // The uniform (if any) is the kernel's first argument, exactly as
            // it is for a generated one.
            takes_uniform: bindings.contains(&backend_api::BindKind::Uniform),
            takes_lengths: false,
            name: name.to_string(),
            native_key: Some(key),
            _module: module,
        });
        let mut native = self.native.lock().unwrap_or_else(|e| e.into_inner());
        // Another handle may have registered the same kernel while this one
        // compiled; keep theirs and let this module unload with `c`.
        if let Some(idx) = existing(&native) {
            return Some(id_of(idx));
        }
        native.push(c);
        Some(id_of(native.len() - 1))
    }

    /// Record a dispatch of a [`Self::register_native`]d kernel. `threads` is
    /// the BLOCK count (see the trait's own contract).
    fn step_native(
        &self,
        id: backend_api::NativeId,
        bufs: &[&DeviceBuffer],
        params: &[u32],
        threads: u32,
    ) -> Option<Step> {
        self.step_native_sliced(id, bufs, &vec![(0, 0); bufs.len()], params, threads)
    }

    /// [`Self::step_native`] binding a sub-range of each buffer.
    ///
    /// Implemented for real rather than left at the trait's decline-on-any-
    /// offset default: a kernel argument here IS a bare device address, so a
    /// range is expressed by the address handed in and costs nothing - the
    /// same mechanism `step_sliced` already uses for a catalogue kernel.
    fn step_native_sliced(
        &self,
        id: backend_api::NativeId,
        bufs: &[&DeviceBuffer],
        offsets: &[(u64, u64)],
        params: &[u32],
        threads: u32,
    ) -> Option<Step> {
        let kind = id.0 as usize;
        let c = self.native_kernel_of(id);
        if c.is_none() || offsets.len() != bufs.len() {
            // An id from a different handle (or a different backend) names
            // nothing here. Answering `None` lets the provider fall back;
            // launching whatever happened to be at that index would run the
            // wrong kernel.
            return None;
        }
        let c = c?;
        // The parameter words are the kernel's scalar arguments, so the count
        // is part of its signature. A wrong count would read past the slice or
        // hand the kernel a half-formed 64-bit value.
        let want_words: usize = c.scalars.iter().map(|k| k.words()).sum();
        if !c.scalars.is_empty() && params.len() != want_words {
            tracing::info!(kernel = %c.name, got = params.len(), want = want_words, "backend-cuda: declining a native step with the wrong number of scalar words");
            return None;
        }
        // A cluster launch needs a grid of whole clusters; padding it would run
        // blocks the caller never asked for.
        if let Some(dims) = c.shape.cluster {
            let size: u32 = dims.iter().product();
            if !threads.is_multiple_of(size) {
                tracing::info!(kernel = %c.name, blocks = threads, cluster = size, "backend-cuda: declining a native step whose grid is not a whole number of clusters");
                return None;
            }
        }
        Some(self.record(kind, bufs, Some(offsets), params, threads))
    }

    fn library_gemm_unavailable(&self) -> Option<String> {
        self.ctx.library_gemm_unavailable()
    }

    fn step_library_gemm(&self, gemm: &backend_api::LibraryGemm, bufs: &[&DeviceBuffer], offsets: &[(u64, u64)]) -> Option<Step> {
        if bufs.len() != 3 || offsets.len() != 3 {
            return None;
        }
        if let Some(why) = self.ctx.library_gemm_unavailable() {
            tracing::info!(reason = %why, "backend-cuda: declining a library GEMM");
            return None;
        }
        // The placeholder only carries the three bindings through the same
        // fencing, signature and lifetime machinery as every other step.
        let id = self.register_native(&backend_api::NativeSpec::Cuda {
            name: "native:library_gemm_placeholder",
            src: LIBRARY_GEMM_PLACEHOLDER,
            entry: "brain_library_gemm_placeholder",
            block_dim: 32,
            bindings: &[backend_api::BindKind::StorageRead, backend_api::BindKind::StorageRead, backend_api::BindKind::StorageReadWrite],
            shared_bytes: 0,
            launch: backend_api::CudaLaunch::NONE,
        })?;
        Some(self.record_as(id.0 as usize, bufs, Some(offsets), &[], 1, Some(*gemm)))
    }

    fn native_max_active_blocks(&self, id: backend_api::NativeId) -> Option<u32> {
        let c = self.native_kernel_of(id)?;
        // SAFETY: `c.func` is an entry point of the module `c` keeps loaded.
        match unsafe { self.ctx.max_active_blocks(c.func, c.block_dim, c.shape.shared_bytes) } {
            Ok(n) => Some(n),
            Err(e) => {
                tracing::info!(kernel = %c.name, reason = %e, "backend-cuda: the driver would not answer an occupancy query");
                None
            }
        }
    }

    fn submit(&self, clears: &[&DeviceBuffer], steps: &[Step]) {
        // Wall-clock across the whole call, because that is what the host pays.
        // `submit` never waits for the device (see the module doc on
        // ordering), so this is host time by construction, not a device
        // measurement smuggled in under a host name.
        let t0 = std::time::Instant::now();
        self.counters.submits.fetch_add(1, Ordering::Relaxed);
        let clears: Vec<Arc<exec::DeviceMem>> = clears.iter().map(|c| CudaBuf::of(c).mem.clone()).collect();
        // Resolved up front, before anything is issued and before any capture
        // opens - compiling a kernel is not a stream operation.
        let resolved: Vec<Resolved> = steps.iter().map(|s| self.resolve(s.downcast_ref::<CudaStep>())).collect();
        self.counters.dispatches.fetch_add(resolved.len() as u64, Ordering::Relaxed);
        {
            let mut pass = self.pass.lock().unwrap_or_else(|e| e.into_inner());
            if pass.depth > 0 && clears.is_empty() {
                pass.held.extend(resolved);
                self.bill_host(t0.elapsed().as_nanos() as u64);
                return;
            }
        }
        // A clear is a node ordered before this submission's steps and after
        // everything submitted earlier; hoisting it above held steps would
        // zero a buffer they still have to write, so the held run goes first.
        self.issue_held();
        self.issue_all(clears, resolved, false);
        self.bill_host(t0.elapsed().as_nanos() as u64);
    }

    /// Inside a pass, issue what is held so far once [`PASS_FLUSH_STEPS`] steps
    /// are; otherwise a no-op, as it is for every backend that issues each
    /// submission as it is made.
    fn flush(&self) {
        let due = {
            let pass = self.pass.lock().unwrap_or_else(|e| e.into_inner());
            let at = if pass.issued { PASS_FLUSH_STEPS } else { PASS_FIRST_FLUSH_STEPS };
            pass.depth > 0 && pass.held.len() >= at
        };
        if due {
            let t0 = std::time::Instant::now();
            self.issue_held();
            self.bill_host(t0.elapsed().as_nanos() as u64);
        }
    }

    fn begin_pass(&self) {
        let mut pass = self.pass.lock().unwrap_or_else(|e| e.into_inner());
        if pass.depth == 0 {
            pass.issued = false;
        }
        pass.depth += 1;
    }

    fn end_pass(&self) {
        let outermost = {
            let mut pass = self.pass.lock().unwrap_or_else(|e| e.into_inner());
            assert!(pass.depth > 0, "backend-cuda: end_pass without a matching begin_pass");
            pass.depth -= 1;
            pass.depth == 0
        };
        if outermost {
            let t0 = std::time::Instant::now();
            self.issue_held();
            self.bill_host(t0.elapsed().as_nanos() as u64);
        }
    }

    /// The device blocks this handle's allocations (and those of the handles shared from it) hold, plus the freed
    /// ones this context's block cache and pool keep.
    fn memory_usage(&self) -> Option<backend_api::MemoryUsage> {
        let (live, peak_live) = self.ctx.memory_in_use();
        Some(backend_api::MemoryUsage { live, reserved: live + self.ctx.cached_bytes(), peak_live })
    }
    fn reset_memory_peak(&self) {
        self.ctx.reset_memory_peak();
    }
    fn read(&self, buf: &DeviceBuffer, n: usize) -> Vec<f32> {
        self.issue_held();
        self.refuse_during_capture("read");
        self.counters.readbacks.fetch_add(1, Ordering::Relaxed);
        // A launch reports only the errors it can see BEFORE running, so this
        // synchronise is where a faulting kernel is actually reported - and it
        // must happen before the copy, not as part of it.
        let mem = &CudaBuf::of(buf).mem;
        self.fence_in([(mem, false)]);
        self.poll_wait();
        let mut out = vec![0f32; n];
        // SAFETY: `out` owns `n * 4` writable bytes with no padding, and the
        // download bounds-checks against the allocation's own length.
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        self.ctx
            .download(mem, bytes)
            .unwrap_or_else(|e| panic!("backend-cuda: read-back of {n} f32 failed: {e}"));
        out
    }

    fn reads_ranges(&self) -> bool {
        true
    }

    fn read_into(&self, buf: &DeviceBuffer, offset_words: u64, out: &mut [f32]) {
        self.issue_held();
        self.refuse_during_capture("read_into");
        self.counters.readbacks.fetch_add(1, Ordering::Relaxed);
        let mem = &CudaBuf::of(buf).mem;
        self.fence_in([(mem, false)]);
        self.poll_wait();
        // SAFETY: `out` owns `out.len() * 4` writable bytes with no padding, and the download bounds-checks against
        // the allocation's own length.
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
        self.ctx
            .download_at(mem, (offset_words * 4) as usize, bytes)
            .unwrap_or_else(|e| panic!("backend-cuda: read-back of {} f32 at word {offset_words} failed: {e}", out.len()));
    }

    /// Block until the device has finished everything submitted so far.
    ///
    /// This is also the point the capture machinery learns the device has
    /// drained, which is what lets a replay overwrite its parameter staging
    /// without waiting: a decoder reads its logits between submissions, so the
    /// wait has already happened by the time the next one is built.
    fn poll_wait(&self) {
        self.issue_held();
        self.refuse_during_capture("poll_wait");
        let waited = std::time::Instant::now();
        self.drain_staging();
        self.ctx.calls().host_waited(waited.elapsed().as_nanos() as u64);
        // The device has drained, so an ordering event no buffer names any more has nothing left to order.
        self.fence_events.lock().unwrap_or_else(|e| e.into_inner()).retain(|e| Arc::strong_count(e) > 1);
        if self.timing.load(Ordering::Acquire) {
            self.collect_timings();
        }
        if let Some(cache) = &self.graph {
            cache.lock().unwrap_or_else(|e| e.into_inner()).drained(self.ctx.graph_epoch());
        }
    }

    /// Device-side per-kernel timing, from events around each launch. See
    /// [`KernelTimes`]. While on, submissions are issued launch by launch.
    fn set_kernel_timing(&self, on: bool) -> bool {
        // Held steps were resolved under the old setting; issue them under it.
        self.issue_held();
        if !on && self.timing.swap(false, Ordering::AcqRel) {
            // Launches already stamped still hold events: drain and read them
            // so nothing is lost or left pending behind a switched-off timer.
            let _ = self.ctx.sync();
            self.collect_timings();
        }
        if on {
            self.timing.store(true, Ordering::Release);
        }
        on
    }

    /// `(kernel name, milliseconds of device time, calls)` since the last
    /// reset, sorted by name. Waits for the device, because a launch's events
    /// only mean something once it has run.
    fn kernel_times(&self) -> Option<Vec<(String, f64, u64)>> {
        self.issue_held();
        let _ = self.ctx.sync();
        self.collect_timings();
        let kt = self.kernel_times.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows: Vec<(String, f64, u64)> = kt.totals.iter().map(|(n, (ms, calls))| (n.clone(), *ms, *calls)).collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        Some(rows)
    }

    fn reset_kernel_times(&self) {
        let _ = self.ctx.sync();
        self.collect_timings();
        self.kernel_times.lock().unwrap_or_else(|e| e.into_inner()).totals.clear();
    }

    fn hold_freed_blocks(&self, on: bool) {
        self.ctx.hold_freed_blocks(on);
    }

    fn retain_freed_blocks(&self, bytes: u64) {
        self.ctx.retain_freed_blocks(bytes);
    }

    /// Every launch, copy and clear of a handle goes onto its one stream; another handle's use of a buffer is
    /// ordered by the fences `fence_in` and `fence_out` keep.
    fn submissions_ordered(&self) -> bool {
        true
    }

    fn kind(&self) -> &'static str {
        "cuda"
    }

    /// The bindable range, from [`memory_limits_for`] - see there for why it is
    /// the u32 byte range and not this card's memory, and why tile budgets do
    /// not read it.
    fn max_storage_binding_bytes(&self) -> u64 {
        memory_limits_for(self.ctx.device_info().total_mem, 0).max_binding_bytes
    }

    /// Kernels take raw device pointers: the driver validates no binding, and the declared limits are the `u32`
    /// index reach ([`BINDABLE_BYTES_MAX`]) a kernel addresses without a wrap.
    fn enforces_binding_limit(&self) -> bool {
        false
    }

    /// A binding of 4-byte elements: a `u32` element index reaches 2^32 of
    /// them (see [`WORD_BINDABLE_BYTES_MAX`]), four times the byte figure.
    fn max_word_binding_bytes(&self) -> u64 {
        word_binding_bytes_for(self.ctx.device_info().total_mem)
    }

    /// The largest single allocation, from `cuMemGetInfo`.
    ///
    /// Free memory rather than total: an allocation larger than what is free
    /// fails, whoever else is resident. It is read live, so it moves with other
    /// processes; a sharding decision that needs a stable figure takes
    /// [`CudaDevice::total_mem`](crate::driver::CudaDevice) instead.
    fn max_buffer_bytes(&self) -> u64 {
        self.ctx.mem_info().map(|(free, _)| free).unwrap_or(0)
    }

    fn placement_facts(&self) -> backend_api::PlacementFacts {
        self.ctx.device_info().placement
    }

    /// Managed and system allocations, zero-filled. Refused, with the driver's
    /// reason, where the device cannot honour the policy: never a quiet device
    /// allocation, because the caller asked for something specific.
    fn alloc_placed(&self, label: &str, size: u64, policy: backend_api::AllocPolicy) -> Result<DeviceBuffer, String> {
        use backend_api::AllocPolicy;
        let mem = match policy {
            AllocPolicy::Device => return Ok(self.buffer(label, size, BufUsage::STORAGE)),
            AllocPolicy::Managed => self.ctx.alloc_managed(size.max(4) as usize),
            AllocPolicy::System => self.ctx.alloc_system(size.max(4) as usize),
            AllocPolicy::Pinned => self.ctx.alloc_pinned(size.max(4) as usize),
        }
        .map_err(|e| format!("backend-cuda: {policy:?} allocation of {size} bytes for {label} failed: {e}"))?;
        Ok(self.wrap_initialised(mem))
    }

    fn sparse_granule(&self) -> Option<u64> {
        self.ctx.sparse_granule().ok().map(|g| g as u64)
    }

    fn alloc_sparse(&self, label: &str, bytes: u64) -> Result<DeviceBuffer, String> {
        let mem = self.ctx.alloc_sparse(bytes as usize).map_err(|e| format!("backend-cuda: sparse allocation of {bytes} bytes for {label} failed: {e}"))?;
        Ok(self.wrap_initialised(mem))
    }

    fn back_sparse(&self, buf: &DeviceBuffer, first: u64, count: u64) -> Result<u64, String> {
        // Fresh memory reads as zero, but the kernels queued so far may still write the granules around it.
        CudaBuf::of(buf).mem.back(first as usize, count as usize).map(|n| n as u64)
    }

    fn unback_sparse(&self, buf: &DeviceBuffer, first: u64, count: u64) -> Result<u64, String> {
        self.issue_held();
        CudaBuf::of(buf).mem.unback(first as usize, count as usize).map(|n| n as u64)
    }

    fn prefetch(&self, buf: &DeviceBuffer, offset_bytes: u64, bytes: u64, target: backend_api::PrefetchTarget) -> Result<(), String> {
        let mem = &CudaBuf::of(buf).mem;
        self.ctx.prefetch(mem, offset_bytes as usize, bytes as usize, target == backend_api::PrefetchTarget::Device)?;
        self.fence_out([(mem, true)]);
        Ok(())
    }

    fn advise(&self, buf: &DeviceBuffer, advice: backend_api::MemAdvice) -> Result<(), String> {
        use backend_api::MemAdvice::*;
        // `CU_MEM_ADVISE_*` and whether the advice is about the host.
        let (code, host) = match advice {
            ReadMostly => (1, false),
            UnsetReadMostly => (2, false),
            PreferDevice => (3, false),
            PreferHost => (3, true),
            UnsetPreferred => (4, false),
            AccessedByDevice => (5, false),
            UnsetAccessedByDevice => (6, false),
        };
        self.ctx.advise(&CudaBuf::of(buf).mem, code, host)
    }

    fn memory_limits(&self) -> backend_api::MemoryLimits {
        memory_limits_for(self.ctx.device_info().total_mem, self.max_buffer_bytes())
    }

    /// A second handle onto this device: the same primary context, so the same
    /// address space and the same loaded modules, with its own stream, uniform
    /// pool, staging and graph cache. Cheap by design: nothing is recompiled
    /// and no device memory moves.
    fn share_urgent(&self) -> Option<Box<dyn backend_api::Backend>> {
        let ctx = self.ctx.share(true)
            .map_err(|e| tracing::warn!(reason = %e, "backend-cuda: cannot open an urgent handle on this device"))
            .ok()?;
        let graph = self.graph.as_ref().map(|_| Mutex::new(GraphCache::default()));
        Some(Box::new(CudaBackend::assemble(
            ctx,
            self.ordinal,
            self.caps.clone(),
            self.identity.clone(),
            graph,
            Arc::clone(&self.kernels),
            Arc::clone(&self.compiled),
            Arc::clone(&self.native),
        )))
    }

    fn is_idle(&self) -> bool {
        self.issue_held();
        self.ctx.stream_idle().unwrap_or_else(|e| panic!("backend-cuda: asking whether the stream is idle failed: {e}"))
    }

    /// A handle for `kernels` on THIS handle's card. Without it the facade
    /// falls back to a fresh backend on the ambient card, which need not be
    /// this one: a sub-model built from a handle the placement put on one
    /// card then allocates on another.
    fn new_like(&self, kernels: &[(&str, &str)]) -> Option<Box<dyn backend_api::Backend>> {
        CudaBackend::try_new_on_ordinal(kernels, self.ordinal)
            .map_err(|e| tracing::warn!(reason = %e, "backend-cuda: cannot open a handle for another kernel set on this device"))
            .ok()
            .map(|b| Box::new(b) as Box<dyn backend_api::Backend>)
    }

    fn share(&self) -> Option<Box<dyn backend_api::Backend>> {
        let ctx = self.ctx.share(false)
            .map_err(|e| tracing::warn!(reason = %e, "backend-cuda: cannot open a second handle on this device"))
            .ok()?;
        let graph = self.graph.as_ref().map(|_| Mutex::new(GraphCache::default()));
        Some(Box::new(CudaBackend::assemble(
            ctx,
            self.ordinal,
            self.caps.clone(),
            self.identity.clone(),
            graph,
            Arc::clone(&self.kernels),
            Arc::clone(&self.compiled),
            Arc::clone(&self.native),
        )))
    }

    fn caps(&self) -> DeviceCaps {
        self.caps.clone()
    }

    fn identity(&self) -> Option<GpuIdentity> {
        Some(self.identity.clone())
    }

    fn peer_link(&self, peer: &GpuIdentity) -> backend_api::PeerLink {
        let d = match crate::driver::driver() {
            Ok(d) => d,
            Err(e) => return backend_api::PeerLink::none(e),
        };
        let found = d.devices().map(|all| all.into_iter().find(|c| c.identity().same_device(peer)));
        let ordinal = match found {
            Ok(Some(c)) => c.ordinal,
            Ok(None) => return backend_api::PeerLink::none("the other card is not visible to the CUDA driver"),
            Err(e) => return backend_api::PeerLink::none(e),
        };
        if ordinal == self.ordinal {
            return backend_api::PeerLink { direct: true, performance_rank: Some(0), native_atomics: true, reason: None };
        }
        match d.peer_query(self.ordinal, ordinal) {
            Ok(q) if q.access => backend_api::PeerLink { direct: true, performance_rank: Some(q.performance_rank), native_atomics: q.native_atomics, reason: None },
            Ok(_) => backend_api::PeerLink::none("the CUDA driver reports no peer access between the two cards"),
            Err(e) => backend_api::PeerLink::none(e),
        }
    }

    fn copy_to_peer(&self, src: &DeviceBuffer, src_offset: u64, dst: &DeviceBuffer, dst_offset: u64, bytes: u64) -> Result<(), String> {
        let dst = dst.try_downcast_ref::<CudaBuf>().ok_or("the destination buffer is not a CUDA buffer")?;
        self.issue_held();
        self.refuse_during_capture("copy_to_peer");
        let (src, dst) = (&CudaBuf::of(src).mem, &dst.mem);
        // The source is read and the destination written: wait for the other handles' writers of the one and
        // for every user of the other, on this (the source's) stream.
        self.fence_in([(src, false), (dst, true)]);
        self.ctx.copy_between(src, src_offset as usize, dst, dst_offset as usize, bytes as usize)?;
        // Anything on the destination's handle that touches `dst` from now on waits for the copy.
        self.fence_out([(src, false), (dst, true)]);
        Ok(())
    }

    fn open_collective(&self, members: &[GpuIdentity]) -> Result<Box<dyn backend_api::DeviceCollective>, String> {
        let d = crate::driver::driver().map_err(str::to_string)?;
        let all = d.devices()?;
        let ordinals = members
            .iter()
            .map(|m| all.iter().find(|c| c.identity().same_device(m)).map(|c| c.ordinal).ok_or_else(|| format!("{} is not visible to the CUDA driver", m.name)))
            .collect::<Result<Vec<u32>, String>>()?;
        Ok(Box::new(crate::nccl::NcclGroup::open(&ordinals)?))
    }

    fn rank_collective_support(&self) -> Result<(), String> {
        crate::nccl::rank_support()
    }

    fn collective_id(&self) -> Result<backend_api::CollectiveId, String> {
        crate::nccl::unique_id()
    }

    fn join_collective(&self, id: &backend_api::CollectiveId, world: usize, rank: usize, timeout: std::time::Duration) -> Result<Box<dyn backend_api::RankCollective>, String> {
        Ok(Box::new(crate::nccl::NcclRank::join(self.ordinal, id, world, rank, timeout)?))
    }

    fn release_held(&self) {
        self.issue_held();
    }

    fn call_totals(&self) -> Option<backend_api::CallTotals> {
        Some(self.ctx.calls().read())
    }

    fn live_tally(&self) -> Option<backend_api::LiveTally> {
        let live = self.ctx.live().clone();
        Some(backend_api::LiveTally::new(move || live.read()))
    }

    fn stats(&self) -> Option<DeviceStats> {
        Some(DeviceStats {
            submits: self.counters.submits.load(Ordering::Relaxed),
            dispatches: self.counters.dispatches.load(Ordering::Relaxed),
            readbacks: self.counters.readbacks.load(Ordering::Relaxed),
            // Nothing on this API corresponds to a bind group: a launch takes
            // its pointers directly. 0 is the honest answer, not a gap.
            bind_groups: 0,
            uniform_allocs: self.counters.uniform_allocs.load(Ordering::Relaxed),
            writes: self.counters.writes.load(Ordering::Relaxed),
        })
    }

    fn queue_submits(&self) -> u64 {
        self.counters.submits.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn a_launch_that_runs_out_of_memory_after_the_first_graph_unwinds_with_the_typed_refusal() {
        // The first graph failing is a fallback to step-by-step submission, whatever the reason.
        assert!(!refuse_after_launch_failure(0, "cuGraphLaunch failed: out of memory"));
        let payload = std::panic::catch_unwind(|| refuse_after_launch_failure(3, "cuGraphLaunch failed: out of memory")).expect_err("a later graph cannot fall back");
        let oom = payload.downcast::<backend_api::DeviceOutOfMemory>().expect("the scheduler's payload, not a string panic");
        assert!(oom.what.contains("graph 3") && oom.detail.contains("out of memory"), "{oom:?}");
        // Any other failure there is a bug and stays a panic with its message.
        let other = std::panic::catch_unwind(|| refuse_after_launch_failure(2, "cuGraphLaunch failed: invalid value")).expect_err("a bug");
        assert!(other.downcast_ref::<String>().is_some_and(|m| m.contains("invalid value")));
    }

    /// The four limits answer four questions, so on a card with real memory they
    /// are four different numbers - and the slab a tiling pipeline aims for stays
    /// at the portable floor on a card of up to 32 GiB, growing only on a larger
    /// one.
    #[test]
    fn the_limits_are_separate_and_a_mid_size_card_keeps_its_slab() {
        let p40_class = memory_limits_for(24 * GIB, 23 * GIB);
        assert_eq!(p40_class.max_allocation_bytes, 23 * GIB);
        assert_eq!(p40_class.max_binding_bytes, u32::MAX as u64);
        assert_eq!(p40_class.working_set_bytes, 2 * GIB - 1, "a card of 32 GiB or less keeps the portable slab");
        assert!(p40_class.is_consistent());

        let big = memory_limits_for(96 * GIB, 90 * GIB);
        assert_eq!(big.max_allocation_bytes, 90 * GIB);
        assert_eq!(big.working_set_bytes, u32::MAX as u64, "6 GiB of slab is capped at what one binding names");
        assert_eq!(big.workspace_bytes, GIB, "a sixty-fourth of 96 GiB is 1.5 GiB, capped at 1 GiB");
        assert!(big.working_set_bytes > p40_class.working_set_bytes);
        assert!(big.is_consistent());
    }

    /// A binding of 4-byte elements reaches four times the byte figure (2^32
    /// elements), never more than the card holds.
    #[test]
    fn a_word_binding_reaches_four_times_the_byte_binding() {
        assert_eq!(word_binding_bytes_for(96 * GIB), 16 * GIB);
        assert_eq!(word_binding_bytes_for(GIB), GIB);
        assert!(word_binding_bytes_for(96 * GIB) > memory_limits_for(96 * GIB, 0).max_binding_bytes);
    }

    /// A card smaller than the portable binding must not be told it can bind more
    /// memory than it has.
    #[test]
    fn a_tiny_card_is_not_promised_more_than_it_has() {
        let tiny = memory_limits_for(GIB, GIB / 2);
        assert_eq!(tiny.max_binding_bytes, GIB);
        assert_eq!(tiny.working_set_bytes, GIB);
        assert!(tiny.workspace_bytes <= tiny.working_set_bytes);
        assert!(tiny.is_consistent());
    }

    /// The live backend reports what the pure function does for ITS driver's
    /// totals, and the allocation ceiling is a free-memory reading of the device.
    /// Skipped where there is no device.
    #[test]
    fn the_backend_reports_the_split_limits() {
        use backend_api::Backend as _;
        let Ok(b) = CudaBackend::try_new(&[]) else { return };
        let (_, total) = b.ctx.mem_info().expect("cuMemGetInfo");
        let l = b.memory_limits();
        let want = memory_limits_for(total, l.max_allocation_bytes);
        assert_eq!(l, want);
        assert_eq!(b.max_storage_binding_bytes(), l.max_binding_bytes);
        assert!(l.max_allocation_bytes > 0 && l.max_allocation_bytes <= total, "max_allocation_bytes must be a free-memory reading of this device");
    }

    /// While one handle is capturing a graph, another handle on the same card
    /// (on another thread) must still be able to transfer, clear and
    /// synchronise. Waiting on the whole shared primary context, or issuing
    /// legacy-stream copies from a blocking stream's domain, made every handle
    /// in the process fail whenever any one of them was mid-capture.
    #[test]
    fn a_handle_is_not_blocked_by_another_handle_capturing_a_graph() {
        let (Ok(a), Ok(b)) = (CudaBackend::try_new(&[]), CudaBackend::try_new(&[])) else {
            brain_testutil::skip_unavailable("no usable CUDA backend");
            return;
        };
        // Capture is thread-local, so the capturing thread may not synchronise
        // anything; the other handle's thread is the one that must still work.
        let capture = a.ctx.begin_capture().expect("begin capture");
        // The same goes for every other way a handle talks to its card: a
        // transfer or a clear from a thread that is not capturing.
        let result = std::thread::scope(|s| {
            s.spawn(|| -> Result<(), String> {
                let mem = b.ctx.alloc(64)?;
                b.ctx.zero(&mem)?;
                b.ctx.upload(&mem, &[7u8; 64])?;
                let mut back = [0u8; 64];
                b.ctx.download(&mem, &mut back)?;
                assert_eq!(back, [7u8; 64]);
                b.ctx.sync()
            })
            .join()
            .expect("transferring thread")
        });
        drop(capture);
        result.expect("transfers and synchronise on a handle that is not capturing");
    }

    /// The tiers CUDA reports are what weights land on: `Weight::upload` picks
    /// the bf16/f16 storage layout, the packed-int layouts and the fp8 decode
    /// kernels only on a device that says it can run them. All of those kernels
    /// are plain integer and bitcast WGSL that the generator translates, so
    /// this backend reports the same tiers the other GPU backends do for the
    /// same kernels. Reporting them `Absent` made every weight fall back to f32.
    #[test]
    fn storage_and_packed_tiers_match_what_the_translated_kernels_can_run() {
        use backend_api::arch::TierLevel;
        let Ok(b) = CudaBackend::try_new(&[]) else {
            brain_testutil::skip_unavailable("no usable CUDA backend");
            return;
        };
        let caps = backend_api::Backend::caps(&b);
        for dt in [DType::BF16, DType::F16] {
            assert_eq!(caps.arch.tier(dt).level, TierLevel::Storage, "{dt:?}");
        }
        for dt in [DType::I8, DType::Q4, DType::Q4K, DType::Q8K] {
            assert_eq!(caps.arch.tier(dt).level, TierLevel::Emulated, "{dt:?}");
        }
        assert!(caps.numeric.bf16_storage && caps.numeric.f16_storage && caps.numeric.fp8_storage);
        assert!(!caps.numeric.f16 && !caps.numeric.bf16, "storage is not fast arithmetic");
    }


    /// Registering a catalogue compiles nothing. The whole point of the lazy
    /// path is that a handle is cheap to build; a regression to eager
    /// compilation is invisible except as a slow start-up.
    #[test]
    fn construction_compiles_no_kernel() {
        let Ok(b) = CudaBackend::try_new(&[("add2", kernels::ADD2), ("mul", kernels::MUL)]) else {
            return;
        };
        assert_eq!(b.compiled_kernel_count(), 0, "a kernel was compiled before any dispatch asked for one");
    }

    /// Capabilities come from the driver, not from this file. Asserted as
    /// *relations* (positive, a power of two, consistent with each other)
    /// rather than as values, so this test is correct on any card - including
    /// ones with tensor cores that nothing here can be run against.
    #[test]
    fn capabilities_are_queried_and_internally_consistent() {
        use backend_api::Backend as _;
        let Ok(b) = CudaBackend::try_new(&[]) else { return };
        let c = b.caps();
        assert!(c.max_workgroup_size >= 64, "max threads per block {}", c.max_workgroup_size);
        assert!(c.workgroup_mem_bytes >= 16 * 1024, "shared memory per block {}", c.workgroup_mem_bytes);
        let sg = c.subgroup_size.expect("the warp size is queryable on this API");
        assert!(sg.is_power_of_two() && sg > 0, "warp size {sg}");
        assert!(c.compute_units.unwrap_or(0) > 0, "SM count");
        assert!(c.workgroup_reductions, "one work-group is one block; barriers execute");
        assert_eq!(c.peak_gflops, None, "a roofline is measured, never reported from a query");
        let (major, _) = b.compute_capability();
        assert!(major > 0, "the driver reported no compute capability");
    }

    /// Whatever a handle creates and initialises on its own stream (zeroed
    /// storage and buffers) is used by other handles on the
    /// same card - a model holds two, and steps recorded on one are submitted
    /// on the other. The initialising work is queued on the creator's stream,
    /// so unless it is fenced the other stream runs ahead of it and the zero
    /// lands afterwards, over data the other handle has already written.
    #[test]
    fn what_a_handle_creates_carries_a_fence_for_other_handles() {
        use backend_api::Backend as _;
        let (Ok(a), Ok(_b)) = (CudaBackend::try_new(&[]), CudaBackend::try_new(&[])) else { return };
        let fenced_by_a = |buf: &DeviceBuffer| {
            let fence = CudaBuf::of(buf).mem.fence.lock().unwrap();
            fence.writer.as_ref().is_some_and(|f| f.stream_id == a.ctx.stream_id())
        };
        assert!(fenced_by_a(&a.storage(4)), "zeroed storage");
        assert!(fenced_by_a(&a.buffer("b", 16, BufUsage::STORAGE)), "zeroed buffer");
        assert!(fenced_by_a(&a.uniform_dynamic(4)), "zeroed dynamic uniform");
    }

    /// Two streams reading one buffer (a weight a decode stream and a prefill
    /// stream both multiply by) must not be ordered against each other: a read
    /// waits only for the last write. A write waits for every read since, and
    /// then is the only work pending. A pool shared by rows records nothing.
    #[test]
    fn reads_wait_only_for_the_writer_and_a_write_waits_for_every_read() {
        use backend_api::Backend as _;
        let (Ok(a), Ok(b)) = (CudaBackend::try_new(&[]), CudaBackend::try_new(&[])) else { return };
        let buf = a.storage(4);
        let mem = &CudaBuf::of(&buf).mem;
        let (sa, sb) = (a.ctx.stream_id(), b.ctx.stream_id());
        a.fence_out([(mem, false)]);
        b.fence_out([(mem, false)]);
        {
            let f = mem.fence.lock().unwrap();
            assert_eq!(f.readers.iter().map(|r| r.stream_id).collect::<Vec<_>>(), vec![sa, sb], "one read per stream");
            assert_eq!(f.conflicting(false).map(|c| c.stream_id).collect::<Vec<_>>(), vec![sa], "a read waits only for the zeroing write");
            assert_eq!(f.conflicting(true).count(), 3, "a write waits for the write and both reads");
        }
        b.fence_out([(mem, true)]);
        {
            let f = mem.fence.lock().unwrap();
            assert!(f.writer.as_ref().is_some_and(|w| w.stream_id == sb) && f.readers.is_empty(), "the write is all that is pending");
        }
        a.share_rows(&buf);
        a.fence_out([(mem, true)]);
        b.fence_out([(mem, false)]);
        let f = mem.fence.lock().unwrap();
        assert!(f.writer.is_none() && f.readers.is_empty(), "a buffer shared by rows orders nothing");
    }
}
