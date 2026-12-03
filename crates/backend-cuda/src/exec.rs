// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Compile a kernel and run it on a device: context, allocations, modules,
//! launches.
//!
//! Swedish Embedded AB implements accelerator runtimes for its clients - the
//! context, memory and launch plumbing under a compute backend. If your team
//! needs expertise in driving a GPU from Rust without a vendor SDK in the
//! build, you can procure our services by sending an email to
//! info@swedishembedded.com.
//!
//! # Scope
//!
//! This is the execution substrate the generated (T0) tier is validated
//! against: enough to compile one kernel, move a few tiny buffers and launch a
//! grid. It is deliberately NOT [`backend_api::Backend`] - there is no
//! allocator, no stream, no graph and no step cache here, and a partial
//! `Backend` impl would be a backend that claims to run models and cannot.
//!
//! # The context is per device and shared
//!
//! `cuDevicePrimaryCtxRetain` rather than `cuCtxCreate`: the primary context is
//! what every other CUDA library on the process (and the runtime API, if
//! anything links it) uses, so retaining it keeps one context per device
//! instead of two competing ones. It is made current on the calling thread
//! before every operation, because a CUDA context is thread-local state and
//! this type is used from whichever test thread got it.
//!
//! # Nothing about the hardware is assumed
//!
//! The compute capability a kernel is compiled for is read back from the
//! device that will run it. There is no default and no fallback capability: a
//! cubin compiled for a capability the device does not have is either rejected
//! at module load or, worse, silently mis-scheduled.

use crate::driver::{
    CU_EVENT_DISABLE_TIMING, CU_EVENT_RECORD_EXTERNAL, CU_STREAM_NON_BLOCKING,
    CuContext, CuDevicePtr, CuFunction, CuGraph, CuGraphExec, CuGraphNode, CuKernelNodeParams,
    CuEvent, CuMemLocation, CuMemPool, CuMemPoolProps, MEM_ATTACH_GLOBAL, HOST_REGISTER_PORTABLE, CuModule, CuStream, Driver, ExecFns, GraphFns, PoolFns,
    CAPTURE_MODE_THREAD_LOCAL, CAPTURE_STATUS_ACTIVE, MEMPOOL_ATTR_RELEASE_THRESHOLD,
    MEMPOOL_ATTR_RESERVED_MEM_CURRENT, MEMPOOL_ATTR_USED_MEM_CURRENT,
};
use crate::nvrtc::Cc;
use std::ffi::{c_int, c_void, CString};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// `compute_61` as `(6, 1)`.
fn parse_compute(target: &str) -> Option<Cc> {
    let digits = target.strip_prefix("compute_")?;
    // The minor is one digit and the major the rest: `compute_100` is 10.0.
    let (major, minor) = digits.split_at(digits.len().checked_sub(1)?);
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// The part of a launch beyond the grid and block: dynamic shared memory and
/// a thread-block cluster. The default is a plain launch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    /// Dynamic shared memory per block, in bytes.
    pub shared_bytes: u32,
    /// Cluster dimensions in blocks.
    pub cluster: Option<[u32; 3]>,
    /// Programmatic dependent launch (`backend_api::CudaLaunch::programmatic`).
    pub programmatic: bool,
}

/// What a kernel declares about how it must be compiled, beyond its source.
#[derive(Clone, Debug, Default)]
pub struct CompileOptions {
    /// Whether it needs, can use, or must not use the arch-specific suffix.
    pub features: crate::nvrtc::ArchFeatures,
    /// Specialization macros, `-DNAME=VALUE`.
    pub defines: Vec<(String, String)>,
}

/// A compiled cubin, and whether it came back from the on-disk cache.
pub struct Cubin {
    pub cubin: Vec<u8>,
    /// The content-addressed cache key - see `nvrtc::cache_key`.
    pub key: String,
    /// True when this compilation was served from disk rather than run.
    pub cached: bool,
}

/// `CUDA_ERROR_NOT_READY`: work is still pending, which is an answer, not a failure.
const CU_NOT_READY: crate::driver::CuResult = 600;

/// Waits until `ready` says the device finished, at most the process-wide
/// `--gpu-wait-s` ceiling (`backend_api::hardware::wait_timeout`).
///
/// `cuStreamSynchronize` and `cuEventSynchronize` wait without a bound, so a
/// kernel that never completes would hold the lane forever; polling the
/// matching query keeps the bound every other backend's wait has. The poll
/// spins first (a decode step's kernels finish in microseconds, and the
/// driver's own blocking wait spins too), then yields, then sleeps briefly, so
/// a long wait does not take a core. Past the bound the failure is
/// [`backend_api::hardware::Wedged`], whose mark a scheduler reads to
/// quarantine the device.
fn wait_bounded(what: &str, ready: impl FnMut() -> Result<bool, String>) -> Result<(), String> {
    wait_bounded_for(backend_api::hardware::wait_timeout(), what, ready)
}

fn wait_bounded_for(timeout: std::time::Duration, what: &str, mut ready: impl FnMut() -> Result<bool, String>) -> Result<(), String> {
    use std::time::{Duration, Instant};
    const SPINS: u32 = 4096;
    let began = Instant::now();
    let mut polls = 0u32;
    loop {
        if ready()? {
            return Ok(());
        }
        let waited = began.elapsed();
        if waited >= timeout {
            return Err(backend_api::hardware::Wedged { what: what.to_string(), timeout }.to_string());
        }
        polls = polls.saturating_add(1);
        if polls < SPINS {
            std::hint::spin_loop();
        } else if waited < Duration::from_millis(2) {
            std::thread::yield_now();
        } else {
            std::thread::sleep(if waited < Duration::from_millis(100) { Duration::from_micros(50) } else { Duration::from_millis(1) });
        }
    }
}

/// Waits for everything queued on `stream`, bounded as [`wait_bounded`] says.
///
/// A stream wait, never a context wait: the primary context is shared by every handle on the device, and waiting
/// on the whole context fails while ANY handle's stream is capturing a graph. Even draining the device is a stream
/// wait per handle - see `Context::drain_other_handles`.
///
/// # Safety
/// `stream` belongs to the context current on this thread and outlives the call.
unsafe fn sync_stream(d: &Driver, fns: &ExecFns, stream: CuStream) -> Result<(), String> {
    wait_bounded("cuStreamSynchronize", || match unsafe { (fns.stream_query)(stream) } {
        CU_NOT_READY => Ok(false),
        rc => d.check(rc, "cuStreamQuery").map(|()| true),
    })
}


/// One retain of a device's primary context, released when the LAST holder
/// drops. The handle that made an allocation, an event or a pinned block is
/// routinely gone before it is (a model drops its device handle ahead of its
/// buffers; a buffer left on another handle's stream outlives its writer), and
/// destroying a device object after the context it belongs to has been released
/// is a crash inside the driver, not an error code - so every object that needs
/// the context to be alive holds a share of this rather than trusting the
/// handle that created it.
///
/// Because every such object holds one, it also names the live-resource tally
/// the object was counted into (`live`), so its free is counted down from that
/// tally whichever handle drops it.
pub(crate) struct PrimaryRef {
    fns: &'static ExecFns,
    dev: std::ffi::c_int,
    /// The tally of the handle that retained this, or of the handle it was shared from.
    live: Arc<crate::live::Live>,
}

impl Drop for PrimaryRef {
    fn drop(&mut self) {
        // SAFETY: balances the retain made in `Context::open`, exactly once.
        unsafe {
            (self.fns.primary_ctx_release)(self.dev);
        }
        self.live.primary_released();
    }
}

/// The tallies a [`Context`] counts into: fresh ones for a handle opened on its own, its parent's for a shared one.
#[derive(Default)]
struct Tallies {
    in_use: Arc<crate::live::InUse>,
    calls: Arc<crate::live::Calls>,
    live: Arc<crate::live::Live>,
}

/// The compute capability that introduced bf16 tensor-core products.
const LIBRARY_GEMM_MIN_CC: (u32, u32) = (8, 0);

pub struct Context {
    d: &'static Driver,
    fns: &'static ExecFns,
    ctx: CuContext,
    cc: (u32, u32),
    name: String,
    info: crate::driver::CudaDevice,
    /// Every dispatch and every clear this context issues goes here rather
    /// than on the legacy default stream, for one reason: the legacy stream
    /// cannot be captured. It is created blocking, so the synchronous host
    /// transfers that still use the legacy stream stay ordered against it.
    stream: CuStream,
    /// Owns `stream`: the stream is destroyed when the last holder goes, which
    /// can be a pooled block that outlives this handle (its free is enqueued on
    /// this stream).
    stream_guard: Option<Arc<StreamGuard>>,
    /// This handle's identity among streams, for [`Fence`]: two buffers touched
    /// by the same stream need no ordering between them.
    stream_id: u64,
    /// Keeps the primary context alive for every object this context hands out.
    primary: Arc<PrimaryRef>,
    /// Incremented every time a device allocation is freed.
    ///
    /// A freed address may be handed straight back out by the next
    /// `cuMemAlloc`, so anything that recorded a device address and expects to
    /// reuse it later has to be able to ask whether any free has happened
    /// since. That is a question about the allocator, not about any one
    /// allocation, which is why the counter lives on the context and is
    /// bumped in `DeviceMem`'s `Drop` - the one place a free actually occurs.
    alloc_epoch: Arc<AtomicU64>,
    /// Incremented only when a block that a captured graph names is freed - see
    /// [`Context::graph_epoch`]. A free of anything else cannot hand a graph's
    /// address to someone new, so it must not cost every graph its replay.
    graph_epoch: Arc<AtomicU64>,
    /// Freed device blocks held for reuse - see [`BlockCache`].
    cache: Arc<BlockCache>,
    /// The live device bytes this handle's allocations hold - see [`crate::live::InUse`]. Its own, or the parent's
    /// for a handle opened by [`Context::share`]; so are `calls` and the live-resource tally `primary` names.
    in_use: Arc<crate::live::InUse>,
    /// The host calls this handle makes - see [`crate::live::Calls`].
    calls: Arc<crate::live::Calls>,
    /// The stream-ordered pool backing held blocks, created on first use - see
    /// [`PoolRef`].
    pool: std::sync::OnceLock<Option<Arc<PoolRef>>>,
    /// Whether this handle wants its freed blocks kept
    /// ([`Context::hold_freed_blocks`]).
    holding: std::sync::atomic::AtomicBool,
    /// Whether kept blocks live in the stream-ordered pool (when the driver has
    /// one) rather than the exact-size cache. On unless
    /// `backend_api::runtime::set_stream_pool(false)` or [`Context::use_stream_ordered_pool`] says off.
    pool_wanted: std::sync::atomic::AtomicBool,
    /// Held for as long as this handle's stream is being captured. A drain
    /// started by another handle takes it before waiting on the stream; see
    /// [`Context::drain_other_handles`].
    capture_gate: Arc<Mutex<()>>,
    /// The vendor GEMM library's handle for this stream, created on first use
    /// and kept (or its failure) for the life of the context.
    blas: std::sync::OnceLock<Result<crate::cublas::Blas, String>>,
}

// The context handle is used under `cuCtxSetCurrent` before every call, so it
// is sound to move between threads; the driver's own entry points are
// thread-safe.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    /// Open the device at CUDA `ordinal`.
    ///
    /// An ordinal is a handle within THIS process, not an identity:
    /// `CUDA_VISIBLE_DEVICES` both filters and renumbers it. Callers that mean
    /// a particular physical card resolve it through the device registry's
    /// UUID first.
    pub fn open(ordinal: u32) -> Result<Context, String> {
        Context::open_with(ordinal, false, Tallies::default())
    }

    /// A second handle on this one's device, counted into this one's tallies: its live device bytes
    /// ([`Context::memory_in_use`]), its host calls ([`Context::calls`]) and its driver objects
    /// ([`Context::live`]), its own context retain and stream included, so a handle shared from another reports what
    /// the two hold and did together. `urgent` gives its stream the device's greatest priority: when it and other
    /// handles' streams all have blocks ready, the device starts this one's first. Work already running is not
    /// preempted, so another stream's long kernel delays it by a block, not by the whole kernel.
    pub(crate) fn share(&self, urgent: bool) -> Result<Context, String> {
        let tallies = Tallies { in_use: self.in_use.clone(), calls: self.calls.clone(), live: self.primary.live.clone() };
        Context::open_with(self.info.ordinal, urgent, tallies)
    }

    fn open_with(ordinal: u32, urgent: bool, tallies: Tallies) -> Result<Context, String> {
        let Tallies { in_use, calls, live } = tallies;
        let d = crate::driver::driver().map_err(str::to_string)?;
        let fns = d.exec().map_err(str::to_string)?;
        let devices = d.devices()?;
        let info = devices
            .get(ordinal as usize)
            .ok_or_else(|| format!("CUDA ordinal {ordinal} does not exist ({} devices)", devices.len()))?;
        let dev = d.device_handle(ordinal)?;
        let mut ctx: CuContext = std::ptr::null_mut();
        // SAFETY: `ctx` is a valid out-parameter and `dev` came from
        // `cuDeviceGet`. The retain is released in `Drop`.
        d.check(unsafe { (fns.primary_ctx_retain)(&mut ctx, dev) }, "cuDevicePrimaryCtxRetain")?;
        live.primary_retained();
        // Counted as soon as there is a `Context` to drop, because `Drop`
        // un-counts it: an early `?` below used to run `Drop` for a handle that
        // had never been counted, wrapping the counter and leaving every later
        // submission fencing against a second handle that did not exist.
        let others = OPEN_CONTEXTS.fetch_add(1, Ordering::AcqRel);
        let primary = Arc::new(PrimaryRef { fns, dev, live });
        let mut c = Context {
            d,
            fns,
            ctx,
            cc: (info.cc_major, info.cc_minor),
            name: info.name.clone(),
            info: info.clone(),
            stream: std::ptr::null_mut(),
            stream_guard: None,
            stream_id: NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed),
            primary: primary.clone(),
            alloc_epoch: Arc::new(AtomicU64::new(0)),
            graph_epoch: Arc::new(AtomicU64::new(0)),
            pool: std::sync::OnceLock::new(),
            holding: std::sync::atomic::AtomicBool::new(false),
            pool_wanted: std::sync::atomic::AtomicBool::new(backend_api::runtime::stream_pool()),
            cache: Arc::new(BlockCache::new(d, fns, ctx, primary, 0)),
            in_use,
            calls,
            capture_gate: Arc::new(Mutex::new(())),
            blas: std::sync::OnceLock::new(),
        };
        c.make_current()?;
        c.cache.set_cap(backend_api::runtime::block_cache_cap(c.mem_info().map(|m| m.1).unwrap_or(0)));
        // SAFETY: `stream` is a valid out-parameter and the context is
        // current. Non-blocking, so handles do not synchronise through the
        // legacy default stream - see `ExecFns::stream_create`.
        if urgent {
            let (mut least, mut greatest) = (0i32, 0i32);
            // SAFETY: two valid out-parameters; the context is current.
            d.check(unsafe { (fns.ctx_get_stream_priority_range)(&mut least, &mut greatest) }, "cuCtxGetStreamPriorityRange")?;
            // SAFETY: as for `cuStreamCreate` below.
            d.check(unsafe { (fns.stream_create_with_priority)(&mut c.stream, CU_STREAM_NON_BLOCKING, greatest) }, "cuStreamCreateWithPriority")?;
        } else {
            d.check(unsafe { (fns.stream_create)(&mut c.stream, CU_STREAM_NON_BLOCKING) }, "cuStreamCreate")?;
        }
        c.primary.live.stream_created();
        c.stream_guard = Some(Arc::new(StreamGuard { fns, ctx, stream: c.stream, primary: c.primary.clone() }));
        // The count went up BEFORE this drain, so any handle that submits after
        // this point already fences. The drain covers work another handle
        // issued before it could know a second handle would exist: its buffers
        // carry no fence, and anything still running on them is waited for here
        // once rather than guessed at later.
        let own_stream = c.stream as usize;
        OPEN_STREAMS.lock().unwrap_or_else(|p| p.into_inner()).push(OpenStream {
            ctx: ctx as usize,
            stream: own_stream,
            capture_gate: c.capture_gate.clone(),
        });
        if others > 0 {
            c.drain_other_handles()?;
        }
        Ok(c)
    }

    /// Wait for everything every OTHER handle on this device has issued.
    ///
    /// A stream wait per handle rather than `cuCtxSynchronize`, and never on a
    /// stream that is being captured. Another thread may be capturing a graph
    /// on its own handle, and the driver refuses to wait on a capturing stream
    /// ("operation not permitted when stream is capturing") - and the refusal
    /// also invalidates that capture, so merely trying costs the other thread
    /// its graph. Each handle's [`Context::capture_gate`] is held for the whole
    /// of its captures, so taking it here waits for a capture to end and keeps
    /// a new one from starting during the wait. Work issued on the stream
    /// before a capture began is still in flight, and is what this waits for.
    ///
    /// [`OPEN_STREAMS`] stays locked throughout. A handle's `Drop` takes the
    /// same lock before destroying its stream, so no stream is destroyed
    /// underneath the wait.
    fn drain_other_handles(&self) -> Result<(), String> {
        let open = OPEN_STREAMS.lock().unwrap_or_else(|p| p.into_inner());
        for other in open.iter().filter(|o| o.ctx == self.ctx as usize && o.stream != self.stream as usize) {
            let _not_capturing = other.capture_gate.lock().unwrap_or_else(|p| p.into_inner());
            // SAFETY: the context is current on this thread, the stream belongs
            // to it, and the lock held above keeps it alive.
            unsafe { sync_stream(self.d, self.fns, other.stream as CuStream) }?;
        }
        Ok(())
    }

    /// Destroy this handle's GEMM library handle, with the context current and no other handle's stream capturing.
    ///
    /// `cublasDestroy` synchronises the whole context (`cuCtxSynchronize`), which waits on every stream of the device
    /// including another handle's while it is being captured: the driver faults there (a SIGSEGV inside
    /// `cuCtxSynchronize` in about one run in four of a test binary whose other threads capture graphs while one engine
    /// build drops its scratch handle). So this is a drain like [`Self::drain_other_handles`]: every other handle's
    /// [`Context::capture_gate`] is held across the destroy, which waits for a capture in progress to end and keeps a
    /// new one from starting, and [`OPEN_STREAMS`] stays locked so no stream is destroyed underneath it.
    fn destroy_blas(&self, blas: crate::cublas::Blas) {
        let open = OPEN_STREAMS.lock().unwrap_or_else(|p| p.into_inner());
        let _not_capturing: Vec<_> = open
            .iter()
            .filter(|o| o.ctx == self.ctx as usize && o.stream != self.stream as usize)
            .map(|o| o.capture_gate.lock().unwrap_or_else(|p| p.into_inner()))
            .collect();
        // A failure leaves the handle to the driver's teardown: destroying it under another context would be worse.
        if self.make_current().is_ok() {
            drop(blas);
        } else {
            std::mem::forget(blas);
        }
    }

    /// The driver objects this handle and the handles shared from it hold, counted by kind.
    pub(crate) fn live(&self) -> &Arc<crate::live::Live> {
        &self.primary.live
    }

    /// The host-call totals this handle counts into (its own, or its parent's for a handle [`Context::share`] opened).
    pub(crate) fn calls(&self) -> &crate::live::Calls {
        &self.calls
    }

    /// `(live device bytes this handle's allocations hold, their peak since [`Context::reset_memory_peak`])`.
    pub(crate) fn memory_in_use(&self) -> (u64, u64) {
        self.in_use.read()
    }

    /// Start a new peak of [`Context::memory_in_use`] from the current live bytes.
    pub(crate) fn reset_memory_peak(&self) {
        self.in_use.reset_peak()
    }

    /// This handle's identity among streams.
    pub fn stream_id(&self) -> u64 {
        self.stream_id
    }

    /// How many device allocations this context has freed. See
    /// [`Context::alloc_epoch`]'s field doc: a caller that cached a device
    /// address compares this against what it saw when it cached.
    pub fn alloc_epoch(&self) -> u64 {
        self.alloc_epoch.load(Ordering::Acquire)
    }

    /// Incremented when a block that a captured graph names is freed: a graph
    /// captured under an older value may now describe memory someone else owns.
    ///
    /// Narrower than [`Self::alloc_epoch`], which any free bumps. A graph holds
    /// only the addresses of the blocks it recorded
    /// ([`DeviceMem::mark_graph_referenced`]), so the free of a scratch block it
    /// never saw cannot recycle one of them, and a prefill pass's temporaries no
    /// longer cost a decode graph its replay.
    pub fn graph_epoch(&self) -> u64 {
        self.graph_epoch.load(Ordering::Acquire)
    }

    /// The stream every dispatch and clear runs on.
    pub fn stream(&self) -> CuStream {
        self.stream
    }

    /// Everything the driver answered about this device, queried once when the
    /// context was opened. The ONE source a capability report may be built
    /// from - no field of it is written down anywhere in this crate.
    pub fn device_info(&self) -> &crate::driver::CudaDevice {
        &self.info
    }

    /// `cuMemGetInfo` on this device: `(free, total)` bytes, right now.
    ///
    /// The free figure moves while other processes run, so a caller that puts
    /// it in a cached capability must say when it was asked - see
    /// [`crate::backend::CudaBackend::caps`], which reads it once at
    /// construction on purpose rather than re-querying per call.
    pub fn mem_info(&self) -> Result<(u64, u64), String> {
        self.make_current()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: both are valid out-parameters for the duration of the call.
        self.d.check(unsafe { (self.fns.mem_get_info)(&mut free, &mut total) }, "cuMemGetInfo")?;
        Ok((free as u64, total as u64))
    }

    /// Compute capability of THIS device, as the driver reported it. Every
    /// compilation and every capability decision keys on this value; none may
    /// be written down anywhere.
    pub fn compute_capability(&self) -> (u32, u32) {
        self.cc
    }

    /// The device's product name, for error messages.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Why this context cannot run library GEMMs, or `None` when it can:
    /// bf16 tensor-core products need compute capability 8.0, a loadable
    /// `libcublas` and a handle that binds to this context's stream.
    pub fn library_gemm_unavailable(&self) -> Option<String> {
        if self.cc < LIBRARY_GEMM_MIN_CC {
            return Some(format!("compute capability {}.{} is below the {}.{} bf16 tensor-core floor", self.cc.0, self.cc.1, LIBRARY_GEMM_MIN_CC.0, LIBRARY_GEMM_MIN_CC.1));
        }
        self.blas().err()
    }

    fn blas(&self) -> Result<&crate::cublas::Blas, String> {
        self.blas
            .get_or_init(|| {
                self.make_current()?;
                // SAFETY: `self.stream` belongs to the context just made current
                // and lives as long as `self`, whose `Drop` destroys `blas` before
                // any field (see `Context::destroy_blas`).
                unsafe { crate::cublas::Blas::new(self.stream) }
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Enqueue a library GEMM on this context's stream over device addresses.
    pub fn library_gemm(&self, gemm: &backend_api::LibraryGemm, a: CuDevicePtr, b: CuDevicePtr, c: CuDevicePtr) -> Result<(), String> {
        let blas = self.blas()?;
        self.make_current()?;
        blas.gemm(gemm, a, b, c)
    }

    pub(crate) fn make_current(&self) -> Result<(), String> {
        // SAFETY: `self.ctx` is retained for the lifetime of `self`.
        self.d.check(unsafe { (self.fns.ctx_set_current)(self.ctx) }, "cuCtxSetCurrent")
    }

    /// Allocate `bytes` of device memory.
    ///
    /// A block of this exact size that an earlier allocation gave back is
    /// reissued without a driver call (see [`BlockCache`]); otherwise this is
    /// `cuMemAlloc`, and if the driver is out of memory while the cache holds
    /// blocks, the cache is returned to it and the allocation retried once.
    pub fn alloc(&self, bytes: usize) -> Result<DeviceMem, String> {
        let len = bytes.max(1);
        if let Some(pool) = self.pool_for(len) {
            return self.alloc_pooled(pool, bytes, len);
        }
        let (ptr, fence) = match self.cache.take(len) {
            Some(held) => {
                // Another handle's stream may still be working on this block: it
                // was the last to touch it, and nothing drained since. Reissuing
                // is a new use, so this stream waits for that work before it
                // zeroes or writes the block - exactly the wait any other use
                // of a fenced buffer pays - and from then on nothing foreign is
                // pending, so the new owner starts unfenced. The same stream
                // needs no wait: it orders its own work.
                for f in held.fence.iter().filter(|f| f.stream_id != self.stream_id) {
                    self.wait_event(&f.event)?;
                }
                (held.ptr, Fences::default())
            }
            None => {
                self.make_current()?;
                let mut ptr: CuDevicePtr = 0;
                // SAFETY: `ptr` is a valid out-parameter; the `_v2` entry point takes
                // a 64-bit size.
                let mut rc = unsafe { (self.fns.mem_alloc)(&mut ptr, len) };
                if rc != 0 && self.trim_cache() > 0 {
                    // SAFETY: as above; the trim returned blocks to the driver.
                    rc = unsafe { (self.fns.mem_alloc)(&mut ptr, len) };
                }
                self.d.check(rc, "cuMemAlloc")?;
                self.primary.live.device_alloc(len);
                self.calls.device_allocated();
                (ptr, Fences::default())
            }
        };
        self.in_use.alloc(len);
        Ok(DeviceMem {
            d: self.d,
            fns: self.fns,
            ctx: self.ctx,
            ptr,
            len: bytes,
            epoch: self.alloc_epoch.clone(),
            graph_epoch: self.graph_epoch.clone(),
            graph_pinned: std::sync::atomic::AtomicBool::new(false),
            fence: std::sync::Mutex::new(fence),
            rows_shared: std::sync::atomic::AtomicBool::new(false),
            origin: Origin::Driver { cache: self.cache.clone(), in_use: self.in_use.clone() },
            primary: self.primary.clone(),
        })
    }

    /// The pool a block of `len` bytes should come from, if holding is on, the
    /// driver has pools and the block is one worth pooling (a block over half
    /// the retention cap, a model weight, goes to the driver directly).
    fn pool_for(&self, len: usize) -> Option<&Arc<PoolRef>> {
        if !self.holding.load(Ordering::Acquire) || !self.pool_wanted.load(Ordering::Acquire) || len as u64 > self.cache.cap() / 2 {
            return None;
        }
        self.pool_ref()
    }

    /// This context's pool, created on first need. `None` when the driver or
    /// the device has no stream-ordered allocator, or creating one failed - an
    /// ordinary answer, after which held blocks live in the exact-size cache.
    fn pool_ref(&self) -> Option<&Arc<PoolRef>> {
        self.pool
            .get_or_init(|| match PoolRef::create(self) {
                Ok(p) => Some(Arc::new(p)),
                Err(e) => {
                    tracing::debug!(reason = %e, "backend-cuda: no stream-ordered pool; held blocks use the exact-size cache");
                    None
                }
            })
            .as_ref()
    }

    fn alloc_pooled(&self, pool: &Arc<PoolRef>, bytes: usize, len: usize) -> Result<DeviceMem, String> {
        self.make_current()?;
        let ptr = match pool.alloc(len) {
            Ok(p) => p,
            Err(first) => {
                // Out of memory while the pool or the cache holds some: return
                // it and ask again, so retention can never be what runs the
                // card out.
                if self.trim_cache() == 0 {
                    return Err(first);
                }
                pool.alloc(len)?
            }
        };
        self.calls.pool_allocated();
        self.in_use.alloc(len);
        Ok(DeviceMem {
            d: self.d,
            fns: self.fns,
            ctx: self.ctx,
            ptr,
            len: bytes,
            epoch: self.alloc_epoch.clone(),
            graph_epoch: self.graph_epoch.clone(),
            graph_pinned: std::sync::atomic::AtomicBool::new(false),
            fence: std::sync::Mutex::new(Fences::default()),
            rows_shared: std::sync::atomic::AtomicBool::new(false),
            origin: Origin::Pool { pool: pool.clone(), in_use: self.in_use.clone() },
            primary: self.primary.clone(),
        })
    }

    /// Allocate `bytes` of managed memory (`cuMemAllocManaged`), zero-filled.
    ///
    /// An explicit placement policy: the driver migrates the pages between host
    /// and device on demand, so nothing about where they live is promised. The
    /// zeroing is done by the host on pages no kernel has touched, which leaves
    /// them host-resident; the first device touch is then the fault the caller
    /// measures or avoids with [`Self::prefetch`].
    pub fn alloc_managed(&self, bytes: usize) -> Result<DeviceMem, String> {
        let pf = self.d.place().map_err(str::to_string)?;
        if !self.info.placement.managed_memory {
            return Err("this device does not support managed memory".to_string());
        }
        let len = bytes.max(1);
        self.make_current()?;
        let mut ptr: CuDevicePtr = 0;
        // SAFETY: `ptr` is a valid out-parameter.
        self.d.check(unsafe { (pf.alloc_managed)(&mut ptr, len, MEM_ATTACH_GLOBAL) }, "cuMemAllocManaged")?;
        self.primary.live.managed_alloc(len);
        // SAFETY: the block is `len` bytes of managed memory the host may write
        // while no kernel uses it, which is the case for a block not yet handed out.
        unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, len) };
        Ok(self.placed(ptr, bytes, Origin::Managed))
    }

    /// Allocate `bytes` of ordinary host memory for kernels to use directly,
    /// zero-filled without being touched (fresh pages), so first touch stays the
    /// caller's. Needs the device to access pageable memory; refused otherwise.
    pub fn alloc_system(&self, bytes: usize) -> Result<DeviceMem, String> {
        self.alloc_host(bytes, false)
    }

    /// [`Self::alloc_system`], page-locked with the driver (`cuMemHostRegister`), so copies between it and device memory
    /// run on the copy engine without holding the host. Needs the device to register host memory as well.
    pub fn alloc_pinned(&self, bytes: usize) -> Result<DeviceMem, String> {
        if !self.info.placement.host_register {
            return Err("this device cannot register host memory".to_string());
        }
        self.alloc_host(bytes, true)
    }

    fn alloc_host(&self, bytes: usize, pinned: bool) -> Result<DeviceMem, String> {
        if !self.info.placement.pageable_memory_access {
            return Err("this device cannot access pageable host memory".to_string());
        }
        let len = bytes.max(1);
        // 64 KiB: the largest base page this host is known to use, so the block
        // starts on a page boundary whichever page size the kernel runs.
        let layout = std::alloc::Layout::from_size_align(len, 1 << 16).map_err(|e| e.to_string())?;
        // SAFETY: `layout` has a non-zero size.
        let p = unsafe { std::alloc::alloc_zeroed(layout) };
        if p.is_null() {
            return Err(format!("host allocation of {len} bytes failed"));
        }
        if pinned {
            let registered = self.d.place().map_err(str::to_string).and_then(|pf| {
                self.make_current()?;
                // SAFETY: `p` is `len` freshly allocated bytes; they are unregistered before they are freed (`Drop`).
                self.d.check(unsafe { (pf.host_register)(p.cast(), len, HOST_REGISTER_PORTABLE) }, "cuMemHostRegister")
            });
            if let Err(e) = registered {
                // SAFETY: the block came from `alloc_zeroed` with this layout and nothing else holds it.
                unsafe { std::alloc::dealloc(p, layout) };
                return Err(e);
            }
        }
        self.primary.live.system_alloc(len);
        let stream = self.stream_guard.clone().ok_or("no stream")?;
        Ok(self.placed(p as CuDevicePtr, bytes, Origin::System { layout, stream, pinned }))
    }

    /// The granularity of a sparse buffer: physical memory is mapped and unmapped in whole multiples of this many
    /// bytes, at offsets that are multiples of it. `Err` where the driver has no virtual memory management.
    pub fn sparse_granule(&self) -> Result<usize, String> {
        let vmm = self.d.vmm().map_err(str::to_string)?;
        let prop = self.sparse_prop()?;
        self.make_current()?;
        let mut granule = 0usize;
        // SAFETY: `prop` is a fully initialised property block and `granule` a valid out-parameter.
        self.d.check(unsafe { (vmm.granularity)(&mut granule, &prop, 0) }, "cuMemGetAllocationGranularity")?;
        Ok(granule)
    }

    fn sparse_prop(&self) -> Result<crate::driver::CuMemAllocationProp, String> {
        Ok(crate::driver::CuMemAllocationProp {
            kind: 1,
            requested_handle_types: 0,
            location: self.device_location()?,
            win32_handle_meta_data: std::ptr::null_mut(),
            alloc_flags: [0; 8],
        })
    }

    /// Reserve `bytes` of address space (rounded up to the granule) with nothing behind it: a kernel that touches
    /// a part not yet backed ([`DeviceMem::back`]) faults. The memory is only what the caller maps in.
    pub fn alloc_sparse(&self, bytes: usize) -> Result<DeviceMem, String> {
        let vmm = self.d.vmm().map_err(str::to_string)?;
        let granule = self.sparse_granule()?;
        let len = bytes.max(1).div_ceil(granule) * granule;
        self.make_current()?;
        let mut ptr: CuDevicePtr = 0;
        // SAFETY: `ptr` is a valid out-parameter; alignment 0 asks for the default, which is at least the granule.
        self.d.check(unsafe { (vmm.address_reserve)(&mut ptr, len, 0, 0, 0) }, "cuMemAddressReserve")?;
        self.primary.live.sparse_alloc();
        let stream = self.stream_guard.clone().ok_or("no stream")?;
        let backing = SparseBacking { granule, handles: std::sync::Mutex::new(vec![0; len / granule]), prop: self.sparse_prop()?, stream };
        Ok(self.placed(ptr, len, Origin::Sparse(backing)))
    }

    fn placed(&self, ptr: CuDevicePtr, bytes: usize, origin: Origin) -> DeviceMem {
        DeviceMem {
            d: self.d,
            fns: self.fns,
            ctx: self.ctx,
            ptr,
            len: bytes,
            epoch: self.alloc_epoch.clone(),
            graph_epoch: self.graph_epoch.clone(),
            graph_pinned: std::sync::atomic::AtomicBool::new(false),
            fence: std::sync::Mutex::new(Fences::default()),
            rows_shared: std::sync::atomic::AtomicBool::new(false),
            origin,
            primary: self.primary.clone(),
        }
    }

    fn placed_range(&self, mem: &DeviceMem, offset: usize, bytes: usize) -> Result<(CuDevicePtr, usize), String> {
        if !matches!(mem.origin, Origin::Managed | Origin::System { .. }) {
            return Err("prefetch and advice apply to managed or system memory, not device memory".to_string());
        }
        if matches!(mem.origin, Origin::System { pinned: true, .. }) {
            return Err("prefetch and advice do not apply to pinned memory: its pages are locked where they are".to_string());
        }
        let end = offset.checked_add(bytes).ok_or("range overflows")?;
        if end > mem.len {
            return Err(format!("range {offset}..{end} is outside a {}-byte allocation", mem.len));
        }
        Ok((mem.ptr + offset as CuDevicePtr, bytes))
    }

    fn device_location(&self) -> Result<CuMemLocation, String> {
        Ok(CuMemLocation { kind: 1, id: self.d.device_handle(self.info.ordinal)? })
    }

    /// Enqueue a migration of `[offset, offset + bytes)` of a managed or system
    /// block to the device or the host, ordered on this handle's stream.
    pub fn prefetch(&self, mem: &DeviceMem, offset: usize, bytes: usize, to_device: bool) -> Result<(), String> {
        let pf = self.d.place().map_err(str::to_string)?;
        let (ptr, bytes) = self.placed_range(mem, offset, bytes)?;
        let loc = if to_device { self.device_location()? } else { CuMemLocation { kind: 2, id: 0 } };
        self.make_current()?;
        // SAFETY: the range was checked against the allocation above.
        self.d.check(unsafe { (pf.prefetch_async)(ptr, bytes, loc, 0, self.stream) }, "cuMemPrefetchAsync")
    }

    /// Apply `cuMemAdvise` to a whole managed or system block. `advice` is a
    /// `CU_MEM_ADVISE_*` value; `host` names the host rather than this device as
    /// the location the advice is about.
    pub fn advise(&self, mem: &DeviceMem, advice: i32, host: bool) -> Result<(), String> {
        let pf = self.d.place().map_err(str::to_string)?;
        let (ptr, bytes) = self.placed_range(mem, 0, mem.len)?;
        let loc = if host { CuMemLocation { kind: 2, id: 0 } } else { self.device_location()? };
        self.make_current()?;
        // SAFETY: the range is the whole allocation.
        self.d.check(unsafe { (pf.advise)(ptr, bytes, advice, loc) }, "cuMemAdvise")
    }

    /// Whether held blocks may live in a stream-ordered pool. On by default
    /// where the driver supports it; the exact-size cache is the other backing.
    pub fn use_stream_ordered_pool(&self, on: bool) {
        self.pool_wanted.store(on, Ordering::Release);
        self.apply_holding();
    }

    /// Whether held blocks are currently kept in a stream-ordered pool.
    pub fn holds_in_pool(&self) -> bool {
        self.holding.load(Ordering::Acquire) && self.pool_wanted.load(Ordering::Acquire) && self.pool_ref().is_some()
    }

    /// Bytes this context's pool has reserved from the driver, in use or not.
    pub fn pool_reserved_bytes(&self) -> u64 {
        self.pool.get().and_then(|p| p.as_ref()).map(|p| p.reserved()).unwrap_or(0)
    }

    fn apply_holding(&self) {
        let holding = self.holding.load(Ordering::Acquire);
        let pooled = holding && self.pool_wanted.load(Ordering::Acquire) && self.pool_ref().is_some();
        // Exactly one backing keeps freed blocks at a time.
        self.cache.set_enabled(holding && !pooled);
        if !holding {
            self.trim_cache();
        }
    }

    /// Start (`true`) or stop (`false`) holding freed blocks for reuse. Off is
    /// the state every context is opened in and it frees exactly as the driver
    /// would; turning it off returns whatever is held.
    pub fn hold_freed_blocks(&self, on: bool) {
        self.holding.store(on, Ordering::Release);
        self.apply_holding();
    }

    /// Raise what [`Self::cached_bytes`] may reach to `bytes`, at most the device's memory (see
    /// `backend_api::Backend::retain_freed_blocks`). The pool's release threshold follows, so the driver
    /// stops taking idle memory back at every synchronisation; an allocation that would fail still trims
    /// ([`Self::alloc`]).
    pub fn retain_freed_blocks(&self, bytes: u64) {
        let total = self.mem_info().map(|m| m.1).unwrap_or(0);
        let cap = if total == 0 { bytes } else { bytes.min(total) };
        if cap <= self.cache.cap() {
            return;
        }
        self.cache.set_cap(cap);
        if let Some(pool) = self.pool.get().and_then(|p| p.as_ref()) {
            pool.set_release_threshold(cap);
        }
    }

    /// Bytes of freed device blocks this context is holding for reuse. They are
    /// still allocated from the driver (and counted by
    /// [`Context::live`]) until reissued, trimmed, or the context and
    /// every block it handed out are gone.
    pub fn cached_bytes(&self) -> u64 {
        self.cache.bytes() + self.pool.get().and_then(|p| p.as_ref()).map(|p| p.idle_bytes()).unwrap_or(0)
    }

    /// The most [`Self::cached_bytes`] can ever be: a fraction of the card's
    /// memory, bounded both ways. `backend_api::runtime::set_block_cache_bytes` overrides it (`0`
    /// switches the cache off).
    pub fn cache_cap_bytes(&self) -> u64 {
        self.cache.cap()
    }

    /// Return every held block to the driver. Returns the bytes freed.
    pub fn trim_cache(&self) -> u64 {
        self.cache.trim() + self.pool.get().and_then(|p| p.as_ref()).map(|p| p.trim()).unwrap_or(0)
    }

    /// Page-locked host staging of `words` u32s.
    ///
    /// The only reason this exists rather than a `Vec<u32>`: a copy whose
    /// source is ordinary pageable memory is rejected during a stream capture,
    /// because the driver cannot defer a staging copy it would otherwise make
    /// synchronously. A captured host->device copy node therefore has to name
    /// host memory that is already pinned.
    pub fn pinned(&self, words: usize) -> Result<PinnedMem, String> {
        self.make_current()?;
        let bytes = (words * 4).max(4);
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: `p` is a valid out-parameter; the block is released in Drop.
        self.d.check(unsafe { (self.fns.mem_alloc_host)(&mut p, bytes) }, "cuMemAllocHost")?;
        self.primary.live.pinned_alloc(bytes);
        Ok(PinnedMem { d: self.d, fns: self.fns, ctx: self.ctx, ptr: p as *mut u32, words, primary: self.primary.clone() })
    }

    /// Write `value` into the first word of `mem` once everything enqueued on [`Self::stream`] before it has run
    /// (`cuStreamWriteValue32`, no kernel). `Ok(false)` when the driver has no stream memory operations.
    pub fn write_value(&self, mem: &PinnedMem, value: u32) -> Result<bool, String> {
        let Some(write) = self.fns.stream_write_value32 else { return Ok(false) };
        self.make_current()?;
        // SAFETY: the block is page-locked host memory of this context, which unified addressing maps at the same
        // address on the device; it outlives the write (the caller keeps it until the stream has drained).
        self.d.check(unsafe { write(self.stream, mem.ptr as CuDevicePtr, value, 0) }, "cuStreamWriteValue32")?;
        Ok(true)
    }

    /// Copy host bytes into a device allocation.
    pub fn upload(&self, mem: &DeviceMem, src: &[u8]) -> Result<(), String> {
        if src.len() > mem.len {
            return Err(format!("upload of {} bytes into a {}-byte allocation", src.len(), mem.len));
        }
        self.make_current()?;
        // SAFETY: `src` is valid for `src.len()` bytes and the destination was
        // allocated with at least that many. A pageable source is staged
        // before the call returns, so `src` may be reused immediately.
        self.d.check(
            unsafe { (self.fns.memcpy_htod_async)(mem.ptr, src.as_ptr() as *const c_void, src.len(), self.stream) },
            "cuMemcpyHtoDAsync",
        )
    }

    /// Copy host bytes into a device allocation starting `offset` bytes in.
    ///
    /// The offset form exists so a bounded host upload can be split into
    /// chunks (`backend_api::Backend::write_at`) instead of one call sized to
    /// a whole multi-gigabyte tensor.
    pub fn upload_at(&self, mem: &DeviceMem, offset: usize, src: &[u8]) -> Result<(), String> {
        let end = offset.checked_add(src.len()).ok_or("upload offset + length overflows")?;
        if end > mem.len {
            return Err(format!(
                "upload of {} bytes at offset {offset} into a {}-byte allocation",
                src.len(),
                mem.len
            ));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `src` is valid for `src.len()` bytes, and the bound above
        // proves the destination range lies inside the allocation.
        self.d.check(
            unsafe {
                (self.fns.memcpy_htod_async)(mem.ptr + offset as CuDevicePtr, src.as_ptr() as *const c_void, src.len(), self.stream)
            },
            "cuMemcpyHtoDAsync",
        )
    }

    /// Zero the whole allocation, enqueued on [`Self::stream`].
    ///
    /// Storage a caller asked for is zeroed on every other backend in this
    /// engine (wgpu maps buffers zero-filled, the CPU backend allocates a
    /// zeroed `Vec`), and model code relies on it - an accumulator buffer is
    /// allocated and then added into. `cuMemAlloc` returns whatever the last
    /// tenant left, so the zeroing is explicit here or it does not happen.
    ///
    /// It is stream-ordered, which is also what lets a submission put its
    /// clears *inside* a captured graph: a legacy-stream operation issued from
    /// a capturing thread is one of the "potentially unsafe API calls" a
    /// capture rejects.
    pub fn zero(&self, mem: &DeviceMem) -> Result<(), String> {
        if mem.len == 0 {
            return Ok(());
        }
        self.make_current()?;
        self.calls.zeroed(mem.len);
        // SAFETY: `mem.ptr` names `mem.len` bytes on this context, and `mem`
        // outlives the enqueue; the caller keeps it alive until the stream has
        // drained (every caller here holds an `Arc` to it).
        self.d.check(
            unsafe { (self.fns.memset_d8_async)(mem.ptr, 0, mem.len, self.stream) },
            "cuMemsetD8Async",
        )
    }

    /// Fill the whole allocation with 0xFF bytes, enqueued on [`Self::stream`]: the debug-build stand-in for
    /// "uninitialised" (see `Backend::storage_uninit`). Not counted as a clear.
    pub fn poison(&self, mem: &DeviceMem) -> Result<(), String> {
        if mem.len == 0 {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: as in `zero`.
        self.d.check(unsafe { (self.fns.memset_d8_async)(mem.ptr, 0xFF, mem.len, self.stream) }, "cuMemsetD8Async")
    }

    /// Enqueue a copy of `src`'s words into `mem` on [`Self::stream`].
    ///
    /// `src` must stay alive and unmodified until the stream reaches the copy,
    /// which is why it is a [`PinnedMem`] rather than a slice: the pinning is
    /// what a capture requires, and the ownership is what makes the lifetime
    /// statable.
    pub fn upload_async(&self, mem: &DeviceMem, src: &PinnedMem) -> Result<(), String> {
        self.upload_async_range(mem, src, 0, src.words)
    }

    /// [`Self::upload_async`] of `words` words starting `word_offset` words
    /// into `src` - what lets many small parameter blocks share one pinned
    /// allocation. The same lifetime rule applies to that range.
    pub fn upload_async_range(
        &self,
        mem: &DeviceMem,
        src: &PinnedMem,
        word_offset: usize,
        words: usize,
    ) -> Result<(), String> {
        let end = word_offset.checked_add(words).ok_or("async upload range overflows")?;
        if end > src.words {
            return Err(format!("async upload of words {word_offset}..{end} from a {}-word pinned block", src.words));
        }
        let bytes = words * 4;
        if bytes > mem.len {
            return Err(format!("async upload of {bytes} bytes into a {}-byte allocation", mem.len));
        }
        if bytes == 0 {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: the range check above proves `src` owns `bytes` page-locked
        // bytes at that offset, and the bound above proves the destination
        // holds at least that many.
        self.d.check(
            unsafe { (self.fns.memcpy_htod_async)(mem.ptr, src.ptr.add(word_offset) as *const c_void, bytes, self.stream) },
            "cuMemcpyHtoDAsync",
        )
    }

    /// Enqueue a copy of `bytes` bytes of `src`, from `src_offset`, into `mem` at `dst_offset` on
    /// [`Self::stream`]. The same lifetime rule as [`Self::upload_async`]: `src`'s range must stay alive and
    /// unmodified until the stream has run the copy (the caller records an event to know).
    pub fn upload_async_at(&self, mem: &DeviceMem, dst_offset: usize, src: &PinnedMem, src_offset: usize, bytes: usize) -> Result<(), String> {
        let src_end = src_offset.checked_add(bytes).ok_or("async upload source range overflows")?;
        let dst_end = dst_offset.checked_add(bytes).ok_or("async upload destination range overflows")?;
        if src_end > src.words * 4 {
            return Err(format!("async upload of bytes {src_offset}..{src_end} from a {}-byte pinned block", src.words * 4));
        }
        if dst_end > mem.len {
            return Err(format!("async upload of {bytes} bytes at offset {dst_offset} into a {}-byte allocation", mem.len));
        }
        if bytes == 0 {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: both ranges were bounds-checked above; `src` is page-locked, so the copy is truly asynchronous.
        self.d.check(
            unsafe {
                (self.fns.memcpy_htod_async)(mem.ptr + dst_offset as CuDevicePtr, (src.ptr as *const u8).add(src_offset) as *const c_void, bytes, self.stream)
            },
            "cuMemcpyHtoDAsync",
        )
    }

    /// Copy device bytes back to the host.
    pub fn download(&self, mem: &DeviceMem, dst: &mut [u8]) -> Result<(), String> {
        if dst.len() > mem.len {
            return Err(format!("download of {} bytes from a {}-byte allocation", dst.len(), mem.len));
        }
        self.make_current()?;
        // SAFETY: `dst` is writable for `dst.len()` bytes and the source holds
        // at least that many. The copy is enqueued behind every dispatch on
        // this stream, and the wait below makes `dst` complete on return.
        self.d.check(
            unsafe { (self.fns.memcpy_dtoh_async)(dst.as_mut_ptr() as *mut c_void, mem.ptr, dst.len(), self.stream) },
            "cuMemcpyDtoHAsync",
        )?;
        self.sync()
    }

    /// [`Self::download`] of the bytes starting `offset` bytes into the allocation.
    pub fn download_at(&self, mem: &DeviceMem, offset: usize, dst: &mut [u8]) -> Result<(), String> {
        let end = offset.checked_add(dst.len()).ok_or("download offset + length overflows")?;
        if end > mem.len {
            return Err(format!("download of {} bytes at offset {offset} from a {}-byte allocation", dst.len(), mem.len));
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `dst` is writable for `dst.len()` bytes and the bound above proves the source range lies inside the
        // allocation. The copy is enqueued behind every dispatch on this stream, and the wait below makes `dst`
        // complete on return.
        self.d.check(
            unsafe { (self.fns.memcpy_dtoh_async)(dst.as_mut_ptr() as *mut c_void, mem.ptr + offset as CuDevicePtr, dst.len(), self.stream) },
            "cuMemcpyDtoHAsync",
        )?;
        self.sync()
    }

    /// Copy `bytes` from `src` (an allocation of THIS context) into `dst`, which may live on another device,
    /// enqueued on [`Self::stream`]. The copy runs on the source's stream, over the device-to-device link when
    /// the allocations are on different devices: `Err` (with the driver's reason) when this pair cannot be
    /// reached directly, so the caller states it and stages through the host instead - never a silent staging
    /// inside the driver.
    ///
    /// Ordering against other streams is the caller's job (`CudaBackend::copy_to_peer` fences both
    /// allocations); this only enqueues.
    pub fn copy_between(&self, src: &DeviceMem, src_offset: usize, dst: &DeviceMem, dst_offset: usize, bytes: usize) -> Result<(), String> {
        let src_end = src_offset.checked_add(bytes).ok_or("peer copy source range overflows")?;
        let dst_end = dst_offset.checked_add(bytes).ok_or("peer copy destination range overflows")?;
        if src_end > src.len || dst_end > dst.len {
            return Err(format!(
                "peer copy of {bytes} bytes from offset {src_offset} of {} into offset {dst_offset} of {} is out of range",
                src.len, dst.len
            ));
        }
        if src.ctx != self.ctx {
            return Err("peer copy source belongs to another device than the handle issuing it".into());
        }
        if bytes == 0 {
            return Ok(());
        }
        let f = self.d.peer().map_err(str::to_string)?;
        self.make_current()?;
        let (from, to) = (src.ptr + src_offset as CuDevicePtr, dst.ptr + dst_offset as CuDevicePtr);
        if dst.ctx == self.ctx {
            // SAFETY: both ranges were bounds-checked against their allocations, which the borrows keep alive.
            return self.d.check(unsafe { (f.memcpy_dtod_async)(to, from, bytes, self.stream) }, "cuMemcpyDtoDAsync");
        }
        // SAFETY: `dst.ctx` is a live context (the allocation holds a share of it) and this one is current.
        let rc = unsafe { (f.ctx_enable_peer_access)(dst.ctx, 0) };
        if rc != 0 && rc != crate::driver::ERROR_PEER_ACCESS_ALREADY_ENABLED {
            return Err(format!("cuCtxEnablePeerAccess failed: {}", self.d.error_text(rc)));
        }
        // SAFETY: as above for the ranges; both contexts are alive and access is enabled.
        self.d.check(unsafe { (f.memcpy_peer_async)(to, dst.ctx, from, src.ctx, bytes, self.stream) }, "cuMemcpyPeerAsync")
    }

    /// A new event with timing enabled.
    pub fn event(&self) -> Result<Event, String> {
        self.event_with(0)
    }

    /// A new event that only orders streams, which is cheaper than one that
    /// carries a timestamp.
    pub fn ordering_event(&self) -> Result<Event, String> {
        self.event_with(CU_EVENT_DISABLE_TIMING)
    }

    fn event_with(&self, flags: u32) -> Result<Event, String> {
        self.make_current()?;
        let mut ev: CuEvent = std::ptr::null_mut();
        // SAFETY: `ev` is a valid out-parameter; the flags are driver constants.
        self.d.check(unsafe { (self.fns.event_create)(&mut ev, flags) }, "cuEventCreate")?;
        self.primary.live.event_created();
        Ok(Event { d: self.d, fns: self.fns, ctx: self.ctx, ev, primary: self.primary.clone() })
    }

    /// Work enqueued on [`Self::stream`] after this call starts only once
    /// `event` (recorded on another handle's stream) has completed.
    pub fn wait_event(&self, event: &Event) -> Result<(), String> {
        self.make_current()?;
        // SAFETY: both belong to this context's device; flags 0 is the default.
        self.d.check(unsafe { (self.fns.stream_wait_event)(self.stream, event.ev, 0) }, "cuStreamWaitEvent")
    }

    /// Stamp [`Self::stream`] with `event`: it completes when everything
    /// enqueued before it has run.
    pub fn record(&self, event: &Event) -> Result<(), String> {
        self.make_current()?;
        // SAFETY: both handles belong to this context.
        self.d.check(unsafe { (self.fns.event_record)(event.ev, self.stream) }, "cuEventRecord")
    }

    /// Record `event` from INSIDE an open stream capture, as an event-record
    /// node of the graph being captured: it stamps the event each time the
    /// graph runs, at its position in the captured work. [`Self::record`]
    /// there would only add a capture dependency and stamp nothing.
    pub fn record_in_capture(&self, event: &Event) -> Result<(), String> {
        let g = self.graphs().map_err(str::to_string)?;
        self.make_current()?;
        // SAFETY: both handles belong to this context; the flag is a driver constant.
        self.d.check(unsafe { (g.event_record_with_flags)(event.ev, self.stream, CU_EVENT_RECORD_EXTERNAL) }, "cuEventRecordWithFlags")
    }

    /// Device time in milliseconds between two recorded events. Both must have
    /// completed (after [`Self::sync`]); an event that has not is an error, not
    /// a zero.
    pub fn elapsed_ms(&self, start: &Event, end: &Event) -> Result<f32, String> {
        self.make_current()?;
        let mut ms = 0f32;
        // SAFETY: `ms` is a valid out-parameter and both events were recorded.
        self.d.check(unsafe { (self.fns.event_elapsed_time)(&mut ms, start.ev, end.ev) }, "cuEventElapsedTime")?;
        Ok(ms)
    }

    /// Compile `src` for THIS device's capability, through the on-disk cubin
    /// cache. Portable code: the plain `sm_XY` target.
    pub fn cubin(&self, src: &str, entry: &str) -> Result<Cubin, String> {
        self.cubin_with(src, entry, &CompileOptions::default())
    }

    /// [`Self::cubin`] with the kernel's declared architecture features and
    /// specialization macros. The target is resolved from THIS device's
    /// capability and the loaded NVRTC, so a kernel that declares
    /// [`ArchFeatures::Required`] is refused on a device that cannot run it.
    pub fn cubin_with(&self, src: &str, entry: &str, opts: &CompileOptions) -> Result<Cubin, String> {
        let version = crate::nvrtc::version()?;
        let target = crate::nvrtc::Target::resolve(self.cc, opts.features, version)?;
        let defines: Vec<(&str, &str)> = opts.defines.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let key = crate::nvrtc::cache_key(src, entry, &target, version, &defines);
        if let Some(cubin) = crate::nvrtc::cache_load(&key) {
            return Ok(Cubin { cubin, key, cached: true });
        }
        let cubin = crate::nvrtc::compile(src, &target, &defines)?;
        crate::nvrtc::cache_store(&key, &cubin);
        Ok(Cubin { cubin, key, cached: false })
    }

    /// Compile and load `src`, returning the module its entry points live in.
    pub fn compile(&self, src: &str, entry: &str) -> Result<Module, String> {
        self.compile_with(src, entry, &CompileOptions::default())
    }

    /// [`Self::compile`] under [`CompileOptions`].
    ///
    /// Where the machine code comes from, in order: an ahead-of-time cubin for
    /// this device (see [`crate::aot`]), the disk cache or NVRTC, and the
    /// ahead-of-time PTX the driver compiles itself. A candidate the driver
    /// refuses to load is skipped, not fatal: the next may be fine. When none
    /// works the error names every source tried and why it failed, because
    /// "no kernel" on a driver-only machine has exactly one remedy
    /// (`make cuda/aot`) and the message must say so.
    pub fn compile_with(&self, src: &str, entry: &str, opts: &CompileOptions) -> Result<Module, String> {
        let defines: Vec<(&str, &str)> = opts.defines.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let mut tried: Vec<String> = Vec::new();
        let store = match crate::aot::global() {
            Ok(s) => s,
            Err(e) => {
                tried.push(format!("AOT manifest unusable: {e}"));
                None
            }
        };

        if let Some(store) = store {
            for target in crate::aot::cubin_targets(self.cc, opts.features) {
                let key = crate::aot::aot_key(src, entry, &target.name(), &defines);
                if let Some(e) = store.find(&key) {
                    match store.image(e).and_then(|img| self.load(&img)) {
                        Ok(m) => {
                            tracing::debug!(entry, target = %target.name(), "backend-cuda: loaded an AOT cubin");
                            return Ok(m);
                        }
                        Err(why) => tried.push(format!("AOT {} rejected: {why}", target.name())),
                    }
                }
            }
        }

        match self.cubin_with(src, entry, opts).and_then(|c| self.load(&c.cubin)) {
            Ok(m) => return Ok(m),
            // A kernel that needs the arch-specific suffix on a device that
            // has none is not "missing a binary": it cannot run here at all,
            // and PTX cannot change that.
            Err(e) if opts.features == crate::nvrtc::ArchFeatures::Required && e.contains("arch-specific") => return Err(e),
            Err(e) => tried.push(format!("NVRTC: {e}")),
        }

        if let (Some(store), false) = (store, opts.features == crate::nvrtc::ArchFeatures::Required) {
            // The highest virtual architecture not above this device's: the
            // closest PTX the driver can compile for it.
            let mut ptx: Vec<(Cc, &crate::aot::Entry)> = store
                .entries()
                .iter()
                .filter(|e| e.kind == crate::aot::Kind::Ptx)
                .filter_map(|e| Some((parse_compute(&e.target)?, e)))
                .filter(|(cc, e)| *cc <= self.cc && e.key == crate::aot::aot_key(src, entry, &e.target, &defines))
                .collect();
            ptx.sort_by_key(|(cc, _)| std::cmp::Reverse(*cc));
            for (_, e) in ptx {
                match store.image(e).and_then(|img| self.load(&img)) {
                    Ok(m) => {
                        tracing::debug!(entry, target = %e.target, "backend-cuda: the driver compiled AOT PTX");
                        return Ok(m);
                    }
                    Err(why) => tried.push(format!("AOT PTX {} rejected: {why}", e.target)),
                }
            }
            if !tried.iter().any(|t| t.starts_with("AOT")) {
                tried.push(format!(
                    "AOT: {} has no image for this source (built for: {})",
                    store.dir().display(),
                    store.targets().join(", ")
                ));
            }
        } else if store.is_none() && !tried.iter().any(|t| t.starts_with("AOT")) {
            tried.push("AOT: no manifest (--cuda-aot-dir, or `cuda-aot` under the cache directory)".to_string());
        }
        Err(format!(
            "no usable binary for kernel `{entry}` on {} (sm_{}{}): {}. Run `make cuda/aot` with a CUDA toolkit to build ahead-of-time images, or make NVRTC available (--nvrtc, CUDA_PATH)",
            self.name,
            self.cc.0,
            self.cc.1,
            tried.join("; ")
        ))
    }

    /// Load an already-compiled cubin.
    pub fn load(&self, cubin: &[u8]) -> Result<Module, String> {
        self.make_current()?;
        let mut m: CuModule = std::ptr::null_mut();
        // SAFETY: `cubin` is a complete image for this device's capability and
        // outlives the call; the driver copies what it needs.
        self.d.check(
            unsafe { (self.fns.module_load_data)(&mut m, cubin.as_ptr() as *const c_void) },
            "cuModuleLoadData",
        )?;
        self.primary.live.module_loaded();
        Ok(Module { d: self.d, fns: self.fns, ctx: self.ctx, m, primary: self.primary.clone() })
    }

    /// Launch `f` over `grid` blocks of `block` threads with one pointer
    /// argument per entry in `args`, in order.
    ///
    /// `cuLaunchKernel` takes an array of pointers TO the argument values, so
    /// a pointer argument is passed as a pointer to the `CUdeviceptr` - not as
    /// the device address itself. Getting that one indirection wrong reads a
    /// host stack address as a device pointer, which faults rather than
    /// miscomputing, but only once a kernel dereferences it.
    pub fn launch(
        &self,
        f: &Function,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[&DeviceMem],
    ) -> Result<(), String> {
        let ptrs: Vec<CuDevicePtr> = args.iter().map(|a| a.ptr).collect();
        self.launch_at(f, grid, block, &ptrs)
    }

    /// [`Self::launch`] against raw device addresses rather than whole
    /// allocations - what a sub-range binding needs.
    ///
    /// A WGSL `step_sliced` binds `(word_offset, word_len)` of a buffer, which
    /// on this API is just the base address plus `4 * word_offset`: a kernel
    /// argument is a bare pointer, so the slice's start is the address handed
    /// in. A generated kernel is also handed the slice's length, as extra
    /// `u64` arguments after the pointers (see `wgsl_cuda::Kernel::bindings`),
    /// because WGSL confines every access to the bound range and a pointer
    /// alone cannot say where that range ends.
    pub fn launch_at(
        &self,
        f: &Function,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[CuDevicePtr],
    ) -> Result<(), String> {
        // SAFETY: `f` borrows the module that defines it, so it is loaded.
        unsafe { self.launch_raw(f.f, grid, block, args) }
    }

    /// [`Self::launch_at`] against an already-resolved entry point.
    ///
    /// The resolution is hoisted out for one reason: a launch that is being
    /// recorded into a graph should be a launch and nothing else, so the
    /// module lookup happens before the capture opens rather than inside it.
    ///
    /// # Safety
    /// `f` must name an entry point of a module that is still loaded in this
    /// context, and `args` must be exactly the arguments it takes.
    pub unsafe fn launch_raw(
        &self,
        f: CuFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[CuDevicePtr],
    ) -> Result<(), String> {
        self.launch_shaped(f, grid, block, &Shape::default(), args)
    }

    /// [`Self::launch_raw`] with the launch shape beyond the grid: dynamic
    /// shared memory and thread-block clusters.
    ///
    /// Each argument is one 64-bit slot, which is how both pointers and
    /// by-value scalars are passed: `cuLaunchKernel` reads from each slot as
    /// many bytes as the kernel's parameter is wide, so a 32-bit scalar is its
    /// value in the low half of its slot (this layout is little-endian) and a
    /// 64-bit one fills it.
    ///
    /// # Safety
    /// As [`Self::launch_raw`]; and a nonzero `shape.shared_bytes` above the
    /// default limit must have been opted in to for `f`.
    pub unsafe fn launch_shaped(
        &self,
        f: CuFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shape: &Shape,
        args: &[CuDevicePtr],
    ) -> Result<(), String> {
        self.make_current()?;
        let mut values: Vec<CuDevicePtr> = args.to_vec();
        let mut params: Vec<*mut c_void> =
            values.iter_mut().map(|v| v as *mut CuDevicePtr as *mut c_void).collect();
        if shape.cluster.is_none() && !shape.programmatic {
            // SAFETY: `params` names `args.len()` valid pointers to 64-bit
            // slots that outlive the call, and the function belongs to a module
            // still loaded in this context (the caller's obligation).
            return self.d.check(
                unsafe {
                    (self.fns.launch_kernel)(
                        f,
                        grid.0,
                        grid.1,
                        grid.2,
                        block.0,
                        block.1,
                        block.2,
                        shape.shared_bytes,
                        self.stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                },
                "cuLaunchKernel",
            );
        }
        let launch_ex = self.fns.launch_kernel_ex.ok_or("this driver has no cuLaunchKernelEx, so no cluster or programmatic launch")?;
        let mut attrs: Vec<crate::driver::CuLaunchAttribute> = Vec::with_capacity(2);
        if let Some(dims) = shape.cluster {
            attrs.push(crate::driver::CuLaunchAttribute::cluster(dims));
        }
        if shape.programmatic {
            attrs.push(crate::driver::CuLaunchAttribute::programmatic());
        }
        let config = crate::driver::CuLaunchConfig {
            grid_dim_x: grid.0,
            grid_dim_y: grid.1,
            grid_dim_z: grid.2,
            block_dim_x: block.0,
            block_dim_y: block.1,
            block_dim_z: block.2,
            shared_mem_bytes: shape.shared_bytes,
            stream: self.stream,
            attrs: attrs.as_mut_ptr(),
            num_attrs: attrs.len() as u32,
        };
        // SAFETY: as above, plus `config` and the attributes it points at
        // outlive the call.
        self.d.check(
            unsafe { launch_ex(&config, f, params.as_mut_ptr(), std::ptr::null_mut()) },
            "cuLaunchKernelEx",
        )
    }

    /// Allow `f` up to `bytes` of dynamic shared memory per block: the opt-in
    /// every launch above the default 48 KiB needs, and which the driver caps at
    /// the device's own limit ([`crate::driver::CudaDevice::shared_mem_optin`]).
    ///
    /// # Safety
    /// `f` must name an entry point of a module loaded in this context.
    pub unsafe fn allow_dynamic_shared(&self, f: CuFunction, bytes: u32) -> Result<(), String> {
        self.make_current()?;
        // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        const MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
        self.d.check(
            unsafe { (self.fns.func_set_attribute)(f, MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes as c_int) },
            "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
        )
    }

    /// How many blocks of `f` one multiprocessor keeps resident at `block`
    /// threads and `dynamic_shared` bytes of dynamic shared memory, as the
    /// driver computes it from the kernel's own register and shared-memory use.
    ///
    /// # Safety
    /// `f` must name an entry point of a module loaded in this context.
    pub unsafe fn max_active_blocks(&self, f: CuFunction, block: u32, dynamic_shared: u32) -> Result<u32, String> {
        self.make_current()?;
        let mut n: c_int = 0;
        self.d.check(
            unsafe { (self.fns.occupancy_max_active_blocks)(&mut n, f, block as c_int, dynamic_shared as usize) },
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        )?;
        Ok(n.max(0) as u32)
    }

    /// Whether this device and driver can launch thread-block clusters.
    pub fn can_launch_clusters(&self) -> bool {
        self.info.cluster_launch && self.fns.launch_kernel_ex.is_some()
    }

    /// Whether this device and driver can launch a kernel programmatically dependent on its predecessor
    /// (`griddepcontrol`, compute capability 9.0, through `cuLaunchKernelEx`).
    pub fn can_launch_programmatic(&self) -> bool {
        self.compute_capability() >= (9, 0) && self.fns.launch_kernel_ex.is_some()
    }

    /// Whether this driver exposes the CUDA Graphs entry points at all, and if
    /// not, why. An `Err` costs launch batching and nothing else.
    pub fn graphs(&self) -> Result<&'static GraphFns, &'static str> {
        self.d.graph()
    }

    /// Begin capturing [`Self::stream`] into a graph.
    ///
    /// The returned guard ends the capture whatever happens next, including a
    /// panic: a stream left in capture mode swallows every subsequent
    /// operation on it silently, so a dropped capture is not a leak but a
    /// device that stops computing.
    pub fn begin_capture(&self) -> Result<Capture<'_>, String> {
        let g = self.graphs().map_err(str::to_string)?;
        self.make_current()?;
        let gate = self.capture_gate.lock().unwrap_or_else(|p| p.into_inner());
        // SAFETY: the context is current and `self.stream` was created on it.
        // The mode is thread-local, so this constrains only this thread.
        self.d.check(
            unsafe { (g.stream_begin_capture)(self.stream, CAPTURE_MODE_THREAD_LOCAL) },
            "cuStreamBeginCapture",
        )?;
        Ok(Capture { ctx: self, g, ended: false, _gate: gate })
    }

    /// Instantiate `graph` into an executable one.
    pub fn instantiate(&self, graph: &Graph) -> Result<GraphExec, String> {
        let g = self.graphs().map_err(str::to_string)?;
        self.make_current()?;
        let mut e: CuGraphExec = std::ptr::null_mut();
        // SAFETY: `e` is a valid out-parameter and `graph` is a complete graph
        // built on this context. No instantiation flags are requested.
        self.d.check(unsafe { (g.graph_instantiate)(&mut e, graph.graph, 0) }, "cuGraphInstantiate")?;
        self.primary.live.graph_exec_created();
        Ok(GraphExec { d: self.d, g, ctx: self.ctx, e, primary: self.primary.clone() })
    }

    /// Enqueue a whole instantiated graph on [`Self::stream`] - one driver
    /// call in place of every launch it contains.
    pub fn launch_graph(&self, e: &GraphExec) -> Result<(), String> {
        let g = self.graphs().map_err(str::to_string)?;
        self.make_current()?;
        // SAFETY: `e` was instantiated on this context and every buffer its
        // nodes name is kept alive by the caller for as long as `e` lives.
        self.d.check(unsafe { (g.graph_launch)(e.e, self.stream) }, "cuGraphLaunch")
    }

    /// Re-point one already-instantiated kernel node at a new grid (and, if it
    /// moved, new arguments), without rebuilding or re-instantiating anything.
    ///
    /// This is what makes a captured graph survive a dispatch whose thread
    /// count grew - a sequence length advancing, most often. The alternative,
    /// one instantiated graph per grid size, costs more in instantiation than
    /// the batching saves.
    ///
    /// # Safety
    /// `node` must be a node of the graph `e` was instantiated from, and
    /// `params.kernel_params` must name exactly the arguments the node's
    /// function takes. The driver copies the argument values during the call.
    pub unsafe fn set_kernel_node_grid(
        &self,
        e: &GraphExec,
        node: CuGraphNode,
        params: &CuKernelNodeParams,
    ) -> Result<(), String> {
        let g = self.graphs().map_err(str::to_string)?;
        self.make_current()?;
        self.d.check(
            (g.graph_exec_kernel_node_set_params)(e.e, node, params),
            "cuGraphExecKernelNodeSetParams",
        )
    }

    /// Block until every launch on this handle's stream has completed. A
    /// launch is asynchronous and reports only the errors it can see BEFORE
    /// running, so this is where a faulting kernel is actually reported.
    ///
    /// It waits on [`Self::stream`] and not on the context: the primary
    /// context is shared by every handle on the device, and a context-wide
    /// wait fails (`operation not permitted when stream is capturing`) while
    /// any other handle is mid-capture. The synchronous copies this backend
    /// issues run on the legacy default stream, which a blocking stream
    /// orders against, so everything this handle submitted is covered.
    pub fn sync(&self) -> Result<(), String> {
        self.make_current()?;
        // SAFETY: the context is current on this thread and the stream was
        // created on it.
        unsafe { sync_stream(self.d, self.fns, self.stream) }
    }

    /// Whether everything enqueued on this handle's stream has run, without
    /// waiting for it.
    pub fn stream_idle(&self) -> Result<bool, String> {
        /// `CUDA_ERROR_NOT_READY`: work is still pending, which is an answer, not a failure.
        const NOT_READY: crate::driver::CuResult = 600;
        self.make_current()?;
        // SAFETY: the context is current on this thread and the stream was
        // created on it.
        match unsafe { (self.fns.stream_query)(self.stream) } {
            NOT_READY => Ok(false),
            rc => self.d.check(rc, "cuStreamQuery").map(|()| true),
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // Before any field: the library handle is bound to `stream`, which the
        // field order would otherwise destroy first.
        if let Some(Ok(blas)) = self.blas.take() {
            self.destroy_blas(blas);
        }
        // The stream itself is destroyed by `stream_guard`, when the last holder
        // (possibly a pooled block outliving this handle) goes; the primary
        // context is released by `PrimaryRef`, likewise.
        if !self.stream.is_null() {
            OPEN_STREAMS.lock().unwrap_or_else(|p| p.into_inner()).retain(|o| o.stream != self.stream as usize);
        }
        OPEN_CONTEXTS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// An in-progress stream capture. Ending it is [`Capture::finish`]; dropping it
/// without finishing ends the capture anyway and discards the graph.
///
/// The unconditional end in `Drop` is the important part. `cuStreamEndCapture`
/// is the ONLY way out of capture mode, and a stream still in capture mode
/// accepts every subsequent operation and executes none of them - so an error
/// path that forgot to end the capture would not leak a handle, it would
/// silently stop the device from computing anything for the rest of the
/// process.
pub struct Capture<'a> {
    ctx: &'a Context,
    g: &'static GraphFns,
    ended: bool,
    /// Keeps other handles' drains off this stream until the capture is over.
    _gate: MutexGuard<'a, ()>,
}

impl Capture<'_> {
    /// The node the launch just recorded on the capture stream.
    ///
    /// Read as the stream's current dependency set, which after a single
    /// recorded operation is exactly that operation's node.
    /// `cuGraphGetNodes` cannot answer this: it returns a graph's nodes in an
    /// unspecified order and so cannot say which node came from which launch.
    pub fn last_node(&self) -> Result<CuGraphNode, String> {
        let mut status: c_int = 0;
        let mut id: u64 = 0;
        let mut graph: CuGraph = std::ptr::null_mut();
        let mut deps: *const CuGraphNode = std::ptr::null();
        let mut n: usize = 0;
        // SAFETY: every out-parameter is valid for the call, and
        // `dependencies_out` borrows driver-owned storage that stays valid
        // until the next operation is recorded on this stream - it is read
        // below, before anything else is recorded.
        self.ctx.d.check(
            unsafe {
                (self.g.stream_get_capture_info)(
                    self.ctx.stream,
                    &mut status,
                    &mut id,
                    &mut graph,
                    &mut deps,
                    &mut n,
                )
            },
            "cuStreamGetCaptureInfo",
        )?;
        if status != CAPTURE_STATUS_ACTIVE {
            return Err(format!("the capture stream is no longer capturing (status {status})"));
        }
        if n != 1 || deps.is_null() {
            // More than one would mean the launch was not the only thing
            // recorded since the last read, which is a defect in this file's
            // own bookkeeping rather than a driver condition.
            return Err(format!("a single recorded launch left {n} capture dependencies, not 1"));
        }
        // SAFETY: `n == 1` and `deps` is non-null, so `deps[0]` is in bounds.
        Ok(unsafe { *deps })
    }

    /// End the capture and take the graph that was recorded.
    pub fn finish(mut self) -> Result<Graph, String> {
        self.ended = true;
        let mut graph: CuGraph = std::ptr::null_mut();
        // SAFETY: `graph` is a valid out-parameter; the stream is the one
        // `begin_capture` started on.
        let rc = unsafe { (self.g.stream_end_capture)(self.ctx.stream, &mut graph) };
        if rc != 0 && !graph.is_null() {
            // A failed end must not strand whatever graph the driver did hand
            // back: nothing else owns it.
            unsafe { (self.g.graph_destroy)(graph) };
        }
        self.ctx.d.check(rc, "cuStreamEndCapture")?;
        if graph.is_null() {
            return Err("cuStreamEndCapture produced no graph".into());
        }
        self.ctx.primary.live.graph_created();
        Ok(Graph { d: self.ctx.d, g: self.g, graph, primary: self.ctx.primary.clone() })
    }
}

impl Drop for Capture<'_> {
    fn drop(&mut self) {
        if self.ended {
            return;
        }
        let mut graph: CuGraph = std::ptr::null_mut();
        // SAFETY: ends the capture begun on this same stream. The graph it
        // hands back is discarded immediately - this path is reached only
        // when the capture is being abandoned.
        unsafe {
            (self.g.stream_end_capture)(self.ctx.stream, &mut graph);
            if !graph.is_null() {
                (self.g.graph_destroy)(graph);
            }
        }
    }
}

/// A recorded, not yet executable, graph.
pub struct Graph {
    d: &'static Driver,
    g: &'static GraphFns,
    graph: CuGraph,
    primary: Arc<PrimaryRef>,
}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: destroyed once; an instantiated `GraphExec` made from it
        // stays valid, the driver documents the two lifetimes as independent.
        unsafe {
            let rc = (self.g.graph_destroy)(self.graph);
            if rc != 0 {
                tracing::warn!("cuGraphDestroy failed: {}", self.d.error_text(rc));
            } else {
                self.primary.live.graph_destroyed();
            }
        }
    }
}

unsafe impl Send for Graph {}
unsafe impl Sync for Graph {}

/// An instantiated graph: the launchable form.
pub struct GraphExec {
    d: &'static Driver,
    g: &'static GraphFns,
    ctx: CuContext,
    e: CuGraphExec,
    primary: Arc<PrimaryRef>,
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        // SAFETY: the exec was instantiated on this context and is destroyed
        // once.
        unsafe {
            let rc = (self.g.graph_exec_destroy)(self.e);
            if rc != 0 {
                tracing::warn!("cuGraphExecDestroy failed: {}", self.d.error_text(rc));
            } else {
                self.primary.live.graph_exec_destroyed();
            }
            let _ = self.ctx;
        }
    }
}

unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}

/// Handles currently open on any device. While it is one, nothing needs ordering
/// between handles and the fencing in [`Fence`] is skipped entirely.
static OPEN_CONTEXTS: AtomicUsize = AtomicUsize::new(0);
/// A handle's stream, as another handle's drain needs to name it.
struct OpenStream {
    ctx: usize,
    stream: usize,
    capture_gate: Arc<Mutex<()>>,
}

/// The stream of every open handle, on every device. Guards stream lifetime
/// against [`Context::drain_other_handles`]: see there.
static OPEN_STREAMS: Mutex<Vec<OpenStream>> = Mutex::new(Vec::new());

/// Source of [`Context::stream_id`].
static NEXT_STREAM_ID: AtomicU64 = AtomicU64::new(1);

/// Whether more than one handle is open, which is when work on a shared buffer
/// has to be ordered between streams.
pub fn several_contexts_open() -> bool {
    OPEN_CONTEXTS.load(Ordering::Acquire) > 1
}

/// Work some handle's stream did to a buffer: the event it recorded
/// afterwards, and which stream that was. Another handle's stream waits on the
/// event before a use that conflicts with that work; the same stream needs no
/// wait, because a stream orders its own work.
pub struct Fence {
    pub stream_id: u64,
    pub event: std::sync::Arc<Event>,
    /// Position of the event's record among the records of its stream (rising along the stream): a stream that has
    /// waited for a record of this stream at or after `seq` has waited for this one too.
    pub seq: u64,
}

/// The work other streams may still be doing to an allocation, split by what
/// it does: the last WRITE, and the READS since it (the latest per stream).
///
/// A read only conflicts with a write, so it waits for the writer alone and two
/// streams reading one buffer - a weight both a decode and a prefill stream
/// multiply by - never wait for each other. A write conflicts with everything,
/// so it waits for the writer and every reader, and then is the only work left
/// to order against.
#[derive(Default)]
pub struct Fences {
    pub writer: Option<Fence>,
    pub readers: Vec<Fence>,
}

impl Fences {
    /// The events a use waits for before it may run: the writer's for a read,
    /// every one for a write.
    pub fn conflicting(&self, write: bool) -> impl Iterator<Item = &Fence> {
        self.writer.iter().chain(self.readers.iter().filter(move |_| write))
    }

    /// Record `fence` as a use: the new writer (no read before it is pending any
    /// more - the write waited for them), or this stream's latest read.
    pub fn record(&mut self, fence: Fence, write: bool) {
        if write {
            self.readers.clear();
            self.writer = Some(fence);
        } else if let Some(r) = self.readers.iter_mut().find(|r| r.stream_id == fence.stream_id) {
            *r = fence;
        } else {
            self.readers.push(fence);
        }
    }

    /// Every pending event, for whoever takes the allocation over next (a new
    /// owner writes it, so it waits for all of them).
    pub fn into_all(self) -> Vec<Fence> {
        self.writer.into_iter().chain(self.readers).collect()
    }
}

/// A CUDA event, destroyed when dropped. It is a timestamp on a stream: record
/// one before and one after a launch and [`Context::elapsed_ms`] gives the
/// device-side duration between them.
pub struct Event {
    d: &'static Driver,
    fns: &'static ExecFns,
    ctx: CuContext,
    ev: CuEvent,
    primary: Arc<PrimaryRef>,
}

impl Event {
    /// Block the calling thread until everything enqueued before the event's last record has run.
    pub fn synchronize(&self) -> Result<(), String> {
        // SAFETY: the event is valid until dropped; the context is made current first, as in every other use.
        unsafe {
            let rc = (self.fns.ctx_set_current)(self.ctx);
            if rc != 0 {
                return Err(format!("cuCtxSetCurrent: {}", self.d.error_text(rc)));
            }
            let (d, fns, ev) = (self.d, self.fns, self.ev);
            wait_bounded("cuEventSynchronize", || match (fns.event_query)(ev) {
                CU_NOT_READY => Ok(false),
                rc => d.check(rc, "cuEventQuery").map(|()| true),
            })
        }
    }

    /// Whether everything enqueued before the event's last record has run (an event never recorded has), without
    /// waiting.
    pub fn is_complete(&self) -> Result<bool, String> {
        /// `CUDA_ERROR_NOT_READY`: work is still pending, which is an answer, not a failure.
        const NOT_READY: crate::driver::CuResult = 600;
        // SAFETY: as in `synchronize`.
        unsafe {
            let rc = (self.fns.ctx_set_current)(self.ctx);
            if rc != 0 {
                return Err(format!("cuCtxSetCurrent: {}", self.d.error_text(rc)));
            }
            match (self.fns.event_query)(self.ev) {
                NOT_READY => Ok(false),
                rc => self.d.check(rc, "cuEventQuery").map(|()| true),
            }
        }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: the event was created on this context and is destroyed once.
        unsafe {
            if (self.fns.ctx_set_current)(self.ctx) == 0 {
                let rc = (self.fns.event_destroy)(self.ev);
                if rc != 0 {
                    tracing::warn!("cuEventDestroy failed: {}", self.d.error_text(rc));
                } else {
                    self.primary.live.event_destroyed();
                }
            }
        }
    }
}

// An event handle is not thread-affine once its context is current, which
// every use makes it.
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

/// A page-locked host block of `words` u32s.
pub struct PinnedMem {
    d: &'static Driver,
    fns: &'static ExecFns,
    ctx: CuContext,
    ptr: *mut u32,
    words: usize,
    primary: Arc<PrimaryRef>,
}

impl PinnedMem {
    /// Length in u32 words.
    pub fn words(&self) -> usize {
        self.words
    }

    /// Overwrite the block with `src`.
    ///
    /// `&self` rather than `&mut self`: the block is reachable through an
    /// `Arc` shared with a recorded graph node, and the node holds only the
    /// ADDRESS. Writing here is how a replay supplies new parameters, and it
    /// is the caller's obligation - stated on every caller in this crate - to
    /// do it while the stream that reads it has drained.
    ///
    /// # Panics
    /// If `src` is longer than the block.
    pub fn fill(&self, src: &[u32]) {
        self.fill_at(0, src);
    }

    /// Overwrite `src.len()` bytes starting `byte_offset` bytes into the block: the form a byte stream
    /// (a checkpoint tile) is copied through without first becoming words.
    ///
    /// # Panics
    /// If the range does not lie inside the block.
    pub fn fill_bytes_at(&self, byte_offset: usize, src: &[u8]) {
        assert!(
            byte_offset.checked_add(src.len()).is_some_and(|end| end <= self.words * 4),
            "backend-cuda: {} bytes written at byte {byte_offset} of a {}-byte pinned staging block",
            src.len(),
            self.words * 4
        );
        // SAFETY: the block owns `self.words * 4` bytes, the bound above proves the destination range lies inside
        // it, and the regions cannot overlap (page-locked driver memory against the caller's slice).
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), (self.ptr as *mut u8).add(byte_offset), src.len()) };
    }

    /// [`Self::fill`] starting `word_offset` words into the block.
    ///
    /// # Panics
    /// If the range does not lie inside the block.
    pub fn fill_at(&self, word_offset: usize, src: &[u32]) {
        assert!(
            word_offset.checked_add(src.len()).is_some_and(|end| end <= self.words),
            "backend-cuda: {} words written at word {word_offset} of a {}-word pinned staging block",
            src.len(),
            self.words
        );
        // SAFETY: the block owns `self.words` u32s, the bound above proves the
        // destination range lies inside it, and the two regions cannot overlap
        // (one is page-locked driver memory, the other is the caller's).
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(word_offset), src.len()) };
    }
}

impl PinnedMem {
    /// The word at `index` as the device last wrote it: a volatile read, no driver call.
    ///
    /// # Panics
    /// If `index` is outside the block.
    pub fn read_word(&self, index: usize) -> u32 {
        assert!(index < self.words.max(1), "backend-cuda: word {index} of a {}-word pinned block", self.words);
        // SAFETY: in bounds (above); the block is live and aligned for u32; a volatile read observes a write the
        // device made without the compiler caching an earlier value.
        unsafe { std::ptr::read_volatile(self.ptr.add(index)) }
    }
}

impl Drop for PinnedMem {
    fn drop(&mut self) {
        // SAFETY: the block came from `cuMemAllocHost` on this context and is
        // freed once.
        unsafe {
            if (self.fns.ctx_set_current)(self.ctx) == 0 {
                let rc = (self.fns.mem_free_host)(self.ptr as *mut c_void);
                if rc != 0 {
                    tracing::warn!("cuMemFreeHost failed: {}", self.d.error_text(rc));
                } else {
                    self.primary.live.pinned_free((self.words * 4).max(4));
                }
            }
        }
    }
}

// Same reasoning as `DeviceMem`: the context is made current before use, and
// page-locked host memory is not thread-affine.
unsafe impl Send for PinnedMem {}
unsafe impl Sync for PinnedMem {}

/// One device allocation, freed when dropped.
pub struct DeviceMem {
    d: &'static Driver,
    fns: &'static ExecFns,
    ctx: CuContext,
    ptr: CuDevicePtr,
    len: usize,
    /// The context's free counter, bumped here - see
    /// [`Context::alloc_epoch`]'s field doc.
    epoch: Arc<AtomicU64>,
    /// The context's graph-relevant free counter, bumped here only when a graph
    /// names this block - see [`Context::graph_epoch`].
    graph_epoch: Arc<AtomicU64>,
    /// Set once a captured graph has recorded this block's address.
    graph_pinned: std::sync::atomic::AtomicBool,
    /// The work handles' streams did to this allocation, when more than one
    /// handle is open. See [`Fences`].
    pub(crate) fence: std::sync::Mutex<Fences>,
    /// Set by [`DeviceMem::share_rows`]: the streams that use this allocation
    /// touch disjoint parts of it, so no use is ordered against another.
    pub(crate) rows_shared: std::sync::atomic::AtomicBool,
    /// Where this block goes when dropped.
    origin: Origin,
    /// Keeps the context this allocation lives in alive until it is freed.
    primary: Arc<PrimaryRef>,
}

impl DeviceMem {
    /// Length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// The device address of this allocation, for a caller building a
    /// sub-range binding - see [`Context::launch_at`].
    pub fn device_ptr(&self) -> CuDevicePtr {
        self.ptr
    }
    /// The host address of a managed or system block, which the host can read
    /// and write. `None` for device memory, which it cannot.
    pub fn host_ptr(&self) -> Option<*mut u8> {
        matches!(self.origin, Origin::Managed | Origin::System { .. }).then_some(self.ptr as *mut u8)
    }

    /// The granule of a sparse allocation ([`Context::sparse_granule`]), or `None` for any other.
    pub fn sparse_granule(&self) -> Option<usize> {
        match &self.origin {
            Origin::Sparse(b) => Some(b.granule),
            _ => None,
        }
    }

    /// Back the granules `first .. first + count` of a sparse allocation with fresh physical memory, readable and
    /// writable by this device. Granules already backed are left alone, so the call is idempotent; the contents of a
    /// newly backed granule are zero. Returns the number of granules newly backed.
    pub fn back(&self, first: usize, count: usize) -> Result<usize, String> {
        let Origin::Sparse(b) = &self.origin else { return Err("back: not a sparse allocation".to_string()) };
        let vmm = self.d.vmm().map_err(str::to_string)?;
        let mut handles = b.handles.lock().unwrap_or_else(|e| e.into_inner());
        let end = first.checked_add(count).filter(|&e| e <= handles.len()).ok_or_else(|| format!("back: granules {first}..{} are past the {} this allocation spans", first.saturating_add(count), handles.len()))?;
        // SAFETY: the context is retained for the life of `self`.
        self.d.check(unsafe { (self.fns.ctx_set_current)(self.ctx) }, "cuCtxSetCurrent")?;
        let access = crate::driver::CuMemAccessDesc { location: b.prop.location, flags: 3 };
        // Map every fresh granule first, then grant access once per contiguous run of them: one cuMemSetAccess covers a
        // fully mapped range of any number of allocations, and a call a granule was the larger part of the time a 96 GB
        // card's pool took to back at load (23392 granules).
        let fresh: Vec<usize> = (first..end).filter(|&g| handles[g] == 0).collect();
        let at = |g: usize| self.ptr + (g * b.granule) as CuDevicePtr;
        let mut mapped: Vec<(usize, u64)> = Vec::with_capacity(fresh.len());
        let undo = |mapped: &[(usize, u64)]| {
            for &(g, handle) in mapped {
                // SAFETY: undoes exactly the mapping this call made; an unmap of an unmapped range is the error we ignore.
                unsafe {
                    (vmm.unmap)(at(g), b.granule);
                    (vmm.release)(handle);
                }
            }
        };
        for &g in &fresh {
            let mut handle = 0u64;
            // SAFETY: `handle` is a valid out-parameter and `prop` describes device memory on this context's device.
            if let Err(e) = self.d.check(unsafe { (vmm.create)(&mut handle, b.granule, &b.prop, 0) }, "cuMemCreate") {
                undo(&mapped);
                return Err(e);
            }
            // SAFETY: `at(g) .. + granule` lies inside the reserved range and holds no mapping (its handle slot is 0).
            if let Err(e) = self.d.check(unsafe { (vmm.map)(at(g), b.granule, 0, handle, 0) }, "cuMemMap") {
                // SAFETY: the handle was created above and is mapped nowhere.
                unsafe { (vmm.release)(handle) };
                undo(&mapped);
                return Err(e);
            }
            mapped.push((g, handle));
        }
        let mut run = 0;
        while run < fresh.len() {
            let mut stop = run + 1;
            while stop < fresh.len() && fresh[stop] == fresh[stop - 1] + 1 {
                stop += 1;
            }
            // SAFETY: granules `fresh[run] .. fresh[stop - 1]` are consecutive and every one was just mapped.
            if let Err(e) = self.d.check(unsafe { (vmm.set_access)(at(fresh[run]), (stop - run) * b.granule, &access, 1) }, "cuMemSetAccess") {
                undo(&mapped);
                return Err(e);
            }
            run = stop;
        }
        for &(g, handle) in &mapped {
            handles[g] = handle;
            self.primary.live.sparse_backed(b.granule);
        }
        Ok(mapped.len())
    }

    /// Take the physical memory back from granules `first .. first + count` of a sparse allocation, after waiting
    /// for the work this handle's stream and the other streams have queued on it. Granules not backed are left
    /// alone. Returns the number newly unbacked. A kernel that reads an unbacked granule faults.
    pub fn unback(&self, first: usize, count: usize) -> Result<usize, String> {
        let Origin::Sparse(b) = &self.origin else { return Err("unback: not a sparse allocation".to_string()) };
        let vmm = self.d.vmm().map_err(str::to_string)?;
        let mut handles = b.handles.lock().unwrap_or_else(|e| e.into_inner());
        let end = first.checked_add(count).filter(|&e| e <= handles.len()).ok_or_else(|| format!("unback: granules {first}..{} are past the {} this allocation spans", first.saturating_add(count), handles.len()))?;
        if !handles[first..end].iter().any(|&h| h != 0) {
            return Ok(0);
        }
        self.d.check(unsafe { (self.fns.ctx_set_current)(self.ctx) }, "cuCtxSetCurrent")?;
        // SAFETY: the stream outlives this call (`b.stream` holds it).
        unsafe { sync_stream(self.d, self.fns, b.stream.stream) }?;
        for f in std::mem::take(&mut *self.fence.lock().unwrap_or_else(|e| e.into_inner())).into_all() {
            f.event.synchronize()?;
        }
        let mut freed = 0;
        for g in first..end {
            let handle = std::mem::take(&mut handles[g]);
            if handle == 0 {
                continue;
            }
            let at = self.ptr + (g * b.granule) as CuDevicePtr;
            // SAFETY: the granule is mapped to `handle` (its slot was nonzero) and no work of this device uses it.
            unsafe {
                self.d.check((vmm.unmap)(at, b.granule), "cuMemUnmap")?;
                self.d.check((vmm.release)(handle), "cuMemRelease")?;
            }
            self.primary.live.sparse_unbacked(b.granule);
            freed += 1;
        }
        Ok(freed)
    }

    /// Record that a captured graph names this block's address, so freeing it
    /// invalidates graphs ([`Context::graph_epoch`]). Idempotent.
    pub fn mark_graph_referenced(&self) {
        self.graph_pinned.store(true, Ordering::Release);
    }
}

/// Where a [`DeviceMem`] came from, and so where it goes when dropped.
enum Origin {
    /// `cuMemAllocManaged`: one address the driver migrates between host and
    /// device; `cuMemFree` frees it. An explicit placement policy.
    Managed,
    /// A host allocation brain made for kernels to use directly (needs address
    /// translation services). Freed on the host, after the device is done with
    /// it. An explicit placement policy.
    /// `pinned`: page-locked with the driver (`cuMemHostRegister`), unregistered before it is freed.
    System { layout: std::alloc::Layout, stream: Arc<StreamGuard>, pinned: bool },
    /// `cuMemAlloc`; goes to the exact-size cache when that is holding, else
    /// back to the driver. `in_use` is the tally the block was charged to.
    Driver { cache: Arc<BlockCache>, in_use: Arc<crate::live::InUse> },
    /// A stream-ordered pool block; freed back to its pool without waiting for
    /// the device. `in_use` as for `Driver`.
    Pool { pool: Arc<PoolRef>, in_use: Arc<crate::live::InUse> },
    /// A reserved address range whose granules are backed by physical memory on demand
    /// ([`DeviceMem::back`]); the memory is returned and the range freed when it drops.
    Sparse(SparseBacking),
}

/// The physical memory behind the mapped granules of a sparse [`DeviceMem`].
struct SparseBacking {
    granule: usize,
    /// Per granule: the physical allocation mapped there, or 0.
    handles: std::sync::Mutex<Vec<u64>>,
    prop: crate::driver::CuMemAllocationProp,
    /// Waited on before any granule is unmapped: a kernel of this handle may still be using it.
    stream: Arc<StreamGuard>,
}

// SAFETY: the property block's only pointer is null and never read by this process.
unsafe impl Send for SparseBacking {}
unsafe impl Sync for SparseBacking {}

impl DeviceMem {
    /// Stop ordering other streams' uses of this allocation against each other
    /// (see `backend_api::Backend::share_rows`), once the work already pending
    /// on it - its zeroing, an upload - has completed.
    pub(crate) fn share_rows(&self) -> Result<(), String> {
        let pending = std::mem::take(&mut *self.fence.lock().unwrap_or_else(|e| e.into_inner()));
        for f in pending.into_all() {
            f.event.synchronize()?;
        }
        self.rows_shared.store(true, Ordering::Release);
        Ok(())
    }
}

impl Drop for DeviceMem {
    fn drop(&mut self) {
        let len = self.len.max(1);
        let fence = std::mem::take(self.fence.get_mut().unwrap_or_else(|e| e.into_inner())).into_all();
        match &self.origin {
            // A block worth keeping goes to the cache, carrying the fence that says
            // which stream last touched it, so its next owner waits on that work
            // exactly as the first one would have. Anything else is freed here:
            // `cuMemFree` also waits for the device, which is what made it safe to
            // free a block another handle's stream was still reading.
            Origin::Driver { cache, in_use } => {
                in_use.free(len);
                if !cache.keep(self.ptr, len, fence) {
                    // The context must be current for the free to reach the right device.
                    // SAFETY: `ctx` is kept alive by the `Context` that made this
                    // allocation, and `ptr` came from `cuMemAlloc` on it.
                    unsafe {
                        if (self.fns.ctx_set_current)(self.ctx) == 0 {
                            let rc = (self.fns.mem_free)(self.ptr);
                            if rc != 0 {
                                tracing::warn!("cuMemFree failed: {}", self.d.error_text(rc));
                            } else {
                                self.primary.live.device_free(len);
                            }
                        }
                    }
                }
            }
            Origin::Pool { pool, in_use } => {
                in_use.free(len);
                pool.free(self.ptr, len, fence)
            }
            Origin::Managed => {
                // SAFETY: as for the driver arm; `cuMemFree` frees managed memory
                // too and waits for the device.
                unsafe {
                    if (self.fns.ctx_set_current)(self.ctx) == 0 {
                        let rc = (self.fns.mem_free)(self.ptr);
                        if rc != 0 {
                            tracing::warn!("cuMemFree of managed memory failed: {}", self.d.error_text(rc));
                        } else {
                            self.primary.live.managed_free(len);
                        }
                    }
                }
            }
            Origin::Sparse(b) => {
                // Same wait as for system memory: a kernel of any handle may still be using the mapped granules.
                // SAFETY: the context outlives the stream guard; every mapped handle is unmapped and released once,
                // then the range is freed.
                unsafe {
                    let mut idle = (self.fns.ctx_set_current)(self.ctx) == 0 && sync_stream(self.d, self.fns, b.stream.stream).is_ok();
                    for f in &fence {
                        idle = idle && f.event.synchronize().is_ok();
                    }
                    match self.d.vmm() {
                        Ok(vmm) if idle => {
                            for (g, handle) in b.handles.lock().unwrap_or_else(|e| e.into_inner()).iter_mut().enumerate() {
                                if *handle != 0 {
                                    (vmm.unmap)(self.ptr + (g * b.granule) as CuDevicePtr, b.granule);
                                    (vmm.release)(*handle);
                                    self.primary.live.sparse_unbacked(b.granule);
                                    *handle = 0;
                                }
                            }
                            (vmm.address_free)(self.ptr, len);
                            self.primary.live.sparse_free();
                        }
                        _ => tracing::warn!("a sparse allocation could not be waited for and was left mapped"),
                    }
                }
            }
            Origin::System { layout, stream, pinned } => {
                // The device may still be reading these host pages. Wait for this
                // handle's stream and for the last foreign stream that touched
                // them, and release them only if the wait succeeded: freeing
                // memory a kernel is still using is worse than holding it.
                // SAFETY: the context outlives the stream guard; the block came
                // from `alloc_zeroed` with this layout and is freed once.
                unsafe {
                    let mut idle = (self.fns.ctx_set_current)(self.ctx) == 0 && sync_stream(self.d, self.fns, stream.stream).is_ok();
                    for f in &fence {
                        idle = idle && f.event.synchronize().is_ok();
                    }
                    if idle && *pinned {
                        // A page-locked block is unlocked before the host allocator takes it back.
                        idle = crate::driver::driver().ok().and_then(|d| d.place().ok()).is_some_and(|pf| (pf.host_unregister)((self.ptr as *mut u8).cast()) == 0);
                    }
                    if idle {
                        std::alloc::dealloc(self.ptr as *mut u8, *layout);
                        self.primary.live.system_free(len);
                    } else {
                        tracing::warn!("a system-memory block could not be waited for and was left allocated");
                    }
                }
            }
        }
        // AFTER the free (or the hand-over to the cache or pool), and
        // unconditionally: from here on this address may be handed to anyone, so
        // anything caching device addresses must be able to see that it happened
        // even if the free itself failed. The graph counter moves only for a
        // block a graph names.
        if self.graph_pinned.load(Ordering::Acquire) {
            self.graph_epoch.fetch_add(1, Ordering::Release);
        }
        self.epoch.fetch_add(1, Ordering::Release);
    }
}

/// A stream, destroyed when the last holder drops. The owning [`Context`] and
/// every block pooled on its stream hold one, because a pooled block's free is
/// enqueued on the stream and the block may outlive the handle.
struct StreamGuard {
    fns: &'static ExecFns,
    ctx: CuContext,
    stream: CuStream,
    primary: Arc<PrimaryRef>,
}

impl Drop for StreamGuard {
    fn drop(&mut self) {
        // SAFETY: the stream was created on this context and is destroyed once;
        // `primary` keeps the context alive until after this.
        unsafe {
            if (self.fns.ctx_set_current)(self.ctx) == 0 && (self.fns.stream_destroy)(self.stream) == 0 {
                self.primary.live.stream_destroyed();
            }
        }
    }
}

unsafe impl Send for StreamGuard {}
unsafe impl Sync for StreamGuard {}

/// A stream-ordered memory pool (`cuMemPoolCreate`) owned by one [`Context`],
/// and the stream its allocations and frees are ordered on.
///
/// # Why
///
/// `cuMemFree` waits for the device, so a pass that frees a dozen activations
/// per layer runs in lock step with the card. `cuMemFreeAsync` is ordered on the
/// stream instead and returns at once; the pool keeps the block and hands any
/// block that fits to the next allocation, whatever its size, with no
/// size-class bookkeeping of ours to keep correct.
///
/// # Bounds and returns
///
/// The pool's release threshold is the retention cap, so after the stream next
/// synchronises it holds at most that many idle bytes; the rest goes back to the
/// driver. A block allocation that finds the card full trims the pool and
/// retries. Dropping the pool synchronises its stream and destroys it, which
/// returns everything; blocks keep it alive until they are freed.
pub(crate) struct PoolRef {
    d: &'static Driver,
    fns: &'static ExecFns,
    pf: &'static PoolFns,
    ctx: CuContext,
    pool: CuMemPool,
    stream: Arc<StreamGuard>,
    stream_id: u64,
    primary: Arc<PrimaryRef>,
}

unsafe impl Send for PoolRef {}
unsafe impl Sync for PoolRef {}

impl PoolRef {
    fn create(c: &Context) -> Result<PoolRef, String> {
        let pf = c.d.pool().map_err(str::to_string)?;
        if !c.d.supports_memory_pools(c.info.ordinal) {
            return Err("this device does not support memory pools".to_string());
        }
        let stream = c.stream_guard.clone().ok_or("no stream")?;
        c.make_current()?;
        let props = CuMemPoolProps {
            alloc_type: 1,
            handle_types: 0,
            location_type: 1,
            location_id: c.d.device_handle(c.info.ordinal)?,
            win32_security_attributes: std::ptr::null_mut(),
            tail: [0; 64],
        };
        let mut pool: CuMemPool = std::ptr::null_mut();
        // SAFETY: `props` is a fully initialised struct at least as large as
        // any driver's `CUmemPoolProps`; `pool` is a valid out-parameter.
        c.d.check(unsafe { (pf.pool_create)(&mut pool, &props) }, "cuMemPoolCreate")?;
        c.primary.live.mem_pool_created();
        let this = PoolRef {
            d: c.d,
            fns: c.fns,
            pf,
            ctx: c.ctx,
            pool,
            stream,
            stream_id: c.stream_id,
            primary: c.primary.clone(),
        };
        let mut threshold: u64 = c.cache.cap();
        // SAFETY: the attribute takes a `cuuint64_t`, which `threshold` is.
        c.d.check(
            unsafe { (pf.pool_set_attribute)(pool, MEMPOOL_ATTR_RELEASE_THRESHOLD, &mut threshold as *mut u64 as *mut c_void) },
            "cuMemPoolSetAttribute",
        )?;
        Ok(this)
    }

    fn set_release_threshold(&self, bytes: u64) {
        let mut threshold = bytes;
        // SAFETY: the attribute takes a `cuuint64_t`, which `threshold` is.
        let rc = unsafe {
            if (self.fns.ctx_set_current)(self.ctx) != 0 {
                return;
            }
            (self.pf.pool_set_attribute)(self.pool, MEMPOOL_ATTR_RELEASE_THRESHOLD, &mut threshold as *mut u64 as *mut c_void)
        };
        if rc != 0 {
            tracing::warn!("cuMemPoolSetAttribute (release threshold) failed: {}", self.d.error_text(rc));
        }
    }

    fn attribute(&self, attr: c_int) -> u64 {
        let mut v: u64 = 0;
        // SAFETY: the size attributes are `cuuint64_t`.
        unsafe {
            if (self.fns.ctx_set_current)(self.ctx) != 0 {
                return 0;
            }
            if (self.pf.pool_get_attribute)(self.pool, attr, &mut v as *mut u64 as *mut c_void) != 0 {
                return 0;
            }
        }
        v
    }

    /// Bytes reserved from the driver, in use or idle.
    fn reserved(&self) -> u64 {
        self.attribute(MEMPOOL_ATTR_RESERVED_MEM_CURRENT)
    }

    /// Reserved bytes that no live block is using.
    fn idle_bytes(&self) -> u64 {
        self.reserved().saturating_sub(self.attribute(MEMPOOL_ATTR_USED_MEM_CURRENT))
    }

    fn alloc(&self, len: usize) -> Result<CuDevicePtr, String> {
        let mut ptr: CuDevicePtr = 0;
        // SAFETY: `ptr` is a valid out-parameter; the pool and stream live as
        // long as `self`.
        self.d.check(unsafe { (self.pf.alloc_from_pool_async)(&mut ptr, len, self.pool, self.stream.stream) }, "cuMemAllocFromPoolAsync")?;
        self.primary.live.pool_alloc(len);
        Ok(ptr)
    }

    /// Enqueue the free on the pool's stream, after any work another handle's
    /// stream did on the block.
    fn free(&self, ptr: CuDevicePtr, len: usize, fence: Vec<Fence>) {
        // SAFETY: the context outlives the pool (`primary`), the stream lives
        // as long as `self`, and `ptr` came from this pool.
        unsafe {
            if (self.fns.ctx_set_current)(self.ctx) != 0 {
                return;
            }
            for f in fence.iter().filter(|f| f.stream_id != self.stream_id) {
                let rc = (self.fns.stream_wait_event)(self.stream.stream, f.event.ev, 0);
                if rc != 0 {
                    tracing::warn!("cuStreamWaitEvent before a pooled free failed: {}", self.d.error_text(rc));
                }
            }
            let rc = (self.pf.free_async)(ptr, self.stream.stream);
            if rc != 0 {
                tracing::warn!("cuMemFreeAsync failed: {}", self.d.error_text(rc));
            } else {
                self.primary.live.pool_free(len);
            }
        }
    }

    /// Return every idle byte to the driver; the stream is synchronised first so
    /// the frees still in flight count. Returns the bytes released.
    fn trim(&self) -> u64 {
        // SAFETY: as in `free`.
        unsafe {
            if (self.fns.ctx_set_current)(self.ctx) != 0 {
                return 0;
            }
            let before = self.reserved();
            if sync_stream(self.d, self.fns, self.stream.stream).is_err() {
                return 0;
            }
            if (self.pf.pool_trim_to)(self.pool, 0) != 0 {
                return 0;
            }
            before.saturating_sub(self.reserved())
        }
    }
}

impl Drop for PoolRef {
    fn drop(&mut self) {
        // SAFETY: as in `free`. The synchronise makes every enqueued free
        // complete, which `cuMemPoolDestroy` requires.
        unsafe {
            // A pool whose frees could not be waited for is left in place: destroying it under pending work is
            // undefined, holding it is a leak.
            if (self.fns.ctx_set_current)(self.ctx) == 0 && sync_stream(self.d, self.fns, self.stream.stream).is_ok() {
                let rc = (self.pf.pool_destroy)(self.pool);
                if rc != 0 {
                    tracing::warn!("cuMemPoolDestroy failed: {}", self.d.error_text(rc));
                } else {
                    self.primary.live.mem_pool_destroyed();
                }
            }
        }
    }
}

/// Freed device blocks, held by exact size for the next allocation of that size.
///
/// # Why
///
/// `cuMemFree` is an implicit device synchronisation, so freeing a
/// multi-megabyte activation on the host's hot path blocks the host until the
/// card has drained - lock step instead of running ahead. A prefill round drops
/// about a dozen such blocks per layer and allocates the same sizes again in the
/// next, and sampling the real 27B showed every host sample inside `cuMemFree`.
/// Holding the block and handing it to the next request of its size removes the
/// free and the allocation from the loop.
///
/// # What keeps it safe
///
/// * **Ordering.** Reuse is by this context's one stream, which orders the new
///   owner's zeroing and kernels after the old owner's. Another handle's
///   stream is covered by moving the block's [`Fence`] along with it and having
///   the allocating stream wait on it when the block is reissued.
/// * **Bounded.** Held bytes never exceed [`BlockCache::cap`]; a block that does
///   not fit goes straight to the driver. Blocks up to half the cap are held,
///   whatever their size: the multi-megabyte activations are what block the host
///   in `cuMemFree`, but a prefill round also frees a couple of thousand tiny
///   per-step uniforms, and at several microseconds per driver call each way
///   those cost about as much host time as the large blocks. A model weight is
///   larger than half the cap, so it goes back to the driver at once.
/// * **Returned.** The blocks are an `Arc` owned by the context AND by every
///   block it handed out, so they are freed - and counted as freed - when the
///   last of those goes, whichever is last. `OOM` while holding blocks trims
///   them and retries, so the cache can never be what runs the card out.
///
/// Held blocks are still allocated from the driver, so they are still counted by
/// the context's live-resource tally ([`Context::live`]) until they are reissued or freed.
struct BlockCache {
    d: &'static Driver,
    fns: &'static ExecFns,
    ctx: CuContext,
    cap: AtomicU64,
    /// Whether freed blocks are held at all - see [`Context::hold_freed_blocks`].
    enabled: std::sync::atomic::AtomicBool,
    held: std::sync::Mutex<Held>,
    /// Keeps the primary context alive until the last held block is freed.
    primary: Arc<PrimaryRef>,
}

#[derive(Default)]
struct Held {
    by_size: std::collections::HashMap<usize, Vec<HeldBlock>>,
    bytes: u64,
}

struct HeldBlock {
    ptr: CuDevicePtr,
    /// Everything other streams may still be doing to the block.
    fence: Vec<Fence>,
}


impl BlockCache {
    fn new(d: &'static Driver, fns: &'static ExecFns, ctx: CuContext, primary: Arc<PrimaryRef>, cap: u64) -> BlockCache {
        BlockCache { d, fns, ctx, cap: AtomicU64::new(cap), enabled: std::sync::atomic::AtomicBool::new(false), held: Default::default(), primary }
    }

    fn set_enabled(&self, on: bool) {
        self.enabled.store(on, Ordering::Release);
        if !on {
            self.trim();
        }
    }

    fn set_cap(&self, cap: u64) {
        self.cap.store(cap, Ordering::Release);
    }

    fn cap(&self) -> u64 {
        self.cap.load(Ordering::Acquire)
    }

    fn bytes(&self) -> u64 {
        self.held.lock().unwrap_or_else(|e| e.into_inner()).bytes
    }

    /// A held block of exactly `len` bytes, if there is one.
    fn take(&self, len: usize) -> Option<HeldBlock> {
        let mut h = self.held.lock().unwrap_or_else(|e| e.into_inner());
        let block = h.by_size.get_mut(&len)?.pop()?;
        h.bytes -= len as u64;
        Some(block)
    }

    /// Hold the block if it is worth it and fits; `false` means the caller frees it.
    fn keep(&self, ptr: CuDevicePtr, len: usize, fence: Vec<Fence>) -> bool {
        let cap = self.cap();
        if !self.enabled.load(Ordering::Acquire) || len as u64 > cap / 2 {
            return false;
        }
        let mut h = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if h.bytes + len as u64 > cap {
            return false;
        }
        h.bytes += len as u64;
        h.by_size.entry(len).or_default().push(HeldBlock { ptr, fence });
        true
    }

    /// Free every held block. Returns the bytes freed.
    fn trim(&self) -> u64 {
        let all = {
            let mut h = self.held.lock().unwrap_or_else(|e| e.into_inner());
            h.bytes = 0;
            std::mem::take(&mut h.by_size)
        };
        let mut freed = 0u64;
        for (len, blocks) in all {
            for b in blocks {
                // SAFETY: the context is kept alive by `primary`, and `ptr`
                // came from `cuMemAlloc` on it and is held by nobody else.
                unsafe {
                    if (self.fns.ctx_set_current)(self.ctx) == 0 {
                        let rc = (self.fns.mem_free)(b.ptr);
                        if rc != 0 {
                            tracing::warn!("cuMemFree of a held block failed: {}", self.d.error_text(rc));
                        } else {
                            self.primary.live.device_free(len);
                            freed += len as u64;
                        }
                    }
                }
            }
        }
        freed
    }
}

// The raw context handle is only used under `cuCtxSetCurrent`, and everything else
// is behind a `Mutex` or an atomic - the same reasoning as `Context` and
// `DeviceMem`, whose `Arc`s this is shared through.
unsafe impl Send for BlockCache {}
unsafe impl Sync for BlockCache {}

impl Drop for BlockCache {
    fn drop(&mut self) {
        self.trim();
    }
}

// Same reasoning as `Context`: a device address is not thread-affine, the
// context is made current before it is used.
unsafe impl Send for DeviceMem {}
unsafe impl Sync for DeviceMem {}

/// A loaded module, unloaded when dropped.
pub struct Module {
    d: &'static Driver,
    fns: &'static ExecFns,
    ctx: CuContext,
    m: CuModule,
    primary: Arc<PrimaryRef>,
}

impl Module {
    /// Resolve an entry point by name. The generated kernels are `extern "C"`,
    /// so the name in the source is the name in the symbol table.
    pub fn function(&self, name: &str) -> Result<Function<'_>, String> {
        let cname = CString::new(name).map_err(|_| "entry name contains a NUL byte".to_string())?;
        let mut f: CuFunction = std::ptr::null_mut();
        // SAFETY: `self.m` is loaded in `self.ctx`, and `cname` outlives the
        // call.
        self.d.check(
            unsafe { (self.fns.module_get_function)(&mut f, self.m, cname.as_ptr()) },
            "cuModuleGetFunction",
        )?;
        Ok(Function { f, _module: self })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: the module was loaded in this context and is unloaded once.
        unsafe {
            if (self.fns.ctx_set_current)(self.ctx) == 0 && (self.fns.module_unload)(self.m) == 0 {
                self.primary.live.module_unloaded();
            }
        }
    }
}

unsafe impl Send for Module {}
unsafe impl Sync for Module {}

/// An entry point. Borrows its module, because a `CUfunction` is only valid
/// while the module that defines it is loaded.
pub struct Function<'a> {
    f: CuFunction,
    _module: &'a Module,
}

impl Function<'_> {
    /// The raw handle, for a caller that keeps the owning [`Module`] alive by
    /// some other means than this borrow - a recorded graph node names a
    /// `CUfunction` and must outlive the resolution that produced it.
    pub fn raw(&self) -> CuFunction {
        self.f
    }
}

#[cfg(test)]
mod bounded_wait_tests {
    use super::*;
    use std::time::Duration;

    /// A wait that is answered returns at once; one that never is fails after the bound with the mark a
    /// scheduler reads to quarantine the device; a failing query is returned as it is.
    #[test]
    fn a_wait_ends_when_answered_and_past_the_bound_says_the_device_is_wedged() {
        let mut polls = 0;
        wait_bounded_for(Duration::from_secs(5), "test", || {
            polls += 1;
            Ok(polls > 10)
        })
        .unwrap();
        let wedged = wait_bounded_for(Duration::from_millis(30), "cuStreamSynchronize", || Ok(false)).unwrap_err();
        assert!(backend_api::hardware::is_wait_timeout(&wedged), "{wedged}");
        assert!(wedged.contains("cuStreamSynchronize"), "{wedged}");
        let failed = wait_bounded_for(Duration::from_secs(5), "test", || Err("cuStreamQuery: illegal address".to_string())).unwrap_err();
        assert_eq!(failed, "cuStreamQuery: illegal address");
    }
}
