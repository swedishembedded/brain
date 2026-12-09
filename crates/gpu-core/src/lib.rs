// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Compute-device facade.
//!
//! `Gpu` is a thin wrapper over a [`backend_api::Backend`] - the eager, per-step
//! compute contract. Model code holds a `Gpu` and calls `storage`/`step`/`submit`/
//! `read` without knowing which backend is behind it. The concrete backends live
//! in their own crates (`brain-backend-wgpu`, `brain-backend-cpu`,
//! `brain-backend-vulkan`), each implementing `Backend` and registering itself by
//! name; adding a backend is a new crate that depends only on `brain-backend-api`,
//! never this facade or its dispatch.
//!
//! The neutral [`DeviceBuffer`], [`Step`], and [`BufUsage`] types (re-exported
//! from `backend_api`) are what let the rest of the workspace avoid naming
//! `wgpu::*` / `ash::*` directly.
//!
//! ## Backend selection
//!
//! Native builds carry all three backends; a given `Gpu` uses exactly one, chosen
//! by [`set_default_backend`] (the CLI's `--device` flag); a process nothing configured runs on the CPU. On
//! wasm only the wgpu/WebGPU backend exists, so `Gpu` wraps it directly (no
//! `dyn`, and async device init / read-back via `new_async` / `read_async`).

pub use backend_api::{
    f, AllocPolicy, BufUsage, CollectiveDtype, CollectiveId, CommAborter, DeviceBuffer, DeviceCaps, DeviceClass, DeviceOutOfMemory, DeviceStats, LiveResources, LiveTally,
    MemAdvice, MemoryLimits, MemoryUsage, Lowering, NumericSupport, PlacementFacts, PortableDispatch, PrefetchTarget, Step, StepMeta,
    STORAGE_BINDING_OFFSET_ALIGN_BYTES,
};
#[cfg(not(target_arch = "wasm32"))]
pub use backend_api::hardware;
pub use backend_api::panic_payload;
pub use backend_api::runtime;
pub use backend_api::select;

/// How a kernel's threads map onto the work it is given, and how many params
/// words its uniform block reads.
///
/// Read off the WGSL itself rather than declared by hand: `@workgroup_size`
/// is in every shader, and a kernel that calls `workgroupBarrier` is one
/// whose threads COOPERATE on a single item - a row, a tile - so its
/// dispatch has to be counted in workgroups, not in threads.
///
/// That distinction used to live only in prose in each shader's header,
/// which left every one of several thousand dispatch sites to re-derive
/// it. A site that got it wrong dispatched too few workgroups, the kernel
/// wrote part of its output, and nothing anywhere could notice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelGrid {
    /// Threads per workgroup: the product of every `@workgroup_size` axis.
    pub wg_size: u32,
    /// Whether the threads of one workgroup cooperate on one item.
    pub cooperative: bool,
    /// The params block's size in 32-bit words ([`parse_params_words`]), when
    /// the source declares a flat one. A dispatch passing fewer is refused.
    pub params_words: Option<u32>,
    /// Bit `n` is set when the source binds `@binding(n)` as `var<storage, read_write>`
    /// ([`parse_written_bindings`]). Binding 0 is the params block, so buffer `i`
    /// of a dispatch is binding `i + 1`.
    pub written_bindings: u32,
}

/// What a caller is counting when it dispatches.
///
/// The caller states the UNIT and the device does the arithmetic, so
/// multiplying an item count by a workgroup size - the step that goes
/// wrong silently - is no longer the caller's to perform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispatch {
    /// One thread per item: `n` threads are dispatched.
    Threads(u32),
    /// One WORKGROUP per item: `n * wg_size` threads are dispatched.
    Workgroups(u32),
}

/// Strip WGSL comments, so the reading below is of CODE and not of prose.
///
/// Load-bearing, not tidiness: eight shaders name `workgroupBarrier` only in
/// their header, most of them to explain that they deliberately do NOT use
/// one (`moe_linear_gated_i8` and its q4/kq siblings, `bias_grad_part`,
/// `gn_dsum_part`, `prelu_bwd`, the two `gdn_chunk_*_cumsum_step`). Reading
/// the raw text called every one of them cooperative, which would refuse a
/// correct one-thread-per-item dispatch and invite the caller to "fix" it
/// into a grid 64x too small.
fn wgsl_code_only(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut it = src.chars().peekable();
    // WGSL block comments nest, so this is a depth and not a flag.
    let mut block = 0u32;
    while let Some(c) = it.next() {
        match (block, c, it.peek()) {
            (_, '/', Some('*')) => {
                it.next();
                block += 1;
            }
            (d, '*', Some('/')) if d > 0 => {
                it.next();
                block -= 1;
            }
            // Newlines survive a comment so line-oriented reading still works.
            (d, ch, _) if d > 0 => {
                if ch == '\n' {
                    out.push('\n');
                }
            }
            (_, '/', Some('/')) => {
                for ch in it.by_ref() {
                    if ch == '\n' {
                        out.push('\n');
                        break;
                    }
                }
            }
            (_, ch, _) => out.push(ch),
        }
    }
    out
}

/// Parse a shader's thread mapping out of its own source.
pub fn parse_kernel_grid(src: &str) -> KernelGrid {
    let code = wgsl_code_only(src);
    let mut wg_size = 1u32;
    if let Some(i) = code.find("@workgroup_size(") {
        let rest = &code[i + "@workgroup_size(".len()..];
        if let Some(j) = rest.find(')') {
            for part in rest[..j].split(',') {
                let d: u32 = part.trim().parse().unwrap_or(1);
                wg_size = wg_size.saturating_mul(d.max(1));
            }
        }
    }
    // `var<workgroup>` alone would over-report: a kernel can use scratch
    // without its threads sharing an item. A barrier means they do.
    let cooperative = code.contains("workgroupBarrier");
    KernelGrid { wg_size: wg_size.max(1), cooperative, params_words: parse_params_words(src), written_bindings: parse_written_bindings(src) }
}

/// Which `@binding(n)` slots (bit `n`) the shader declares `var<storage, read_write>`.
/// Bindings above 31 are not representable and are ignored: kernels are held to
/// at most 8 storage buffers.
pub fn parse_written_bindings(src: &str) -> u32 {
    let code = wgsl_code_only(src);
    let mut mask = 0u32;
    for (at, _) in code.match_indices("var<storage") {
        let Some(close) = code[at..].find('>') else { continue };
        if !code[at..at + close].contains("read_write") {
            continue;
        }
        // The attributes of this declaration sit between the previous statement and it.
        let head = &code[..at];
        let stmt = &head[head.rfind([';', '}']).map_or(0, |i| i + 1)..];
        let Some(b) = stmt.rfind("@binding(") else { continue };
        let digits: String = stmt[b + "@binding(".len()..].chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<u32>() {
            if n < 32 {
                mask |= 1 << n;
            }
        }
    }
    mask
}

/// Panic when a dispatch of kernel `name` binds one buffer to two slots and at least
/// one of them is `read_write`.
///
/// wgpu tracks a buffer's usage per dispatch as a whole, not per bound range, and
/// `STORAGE_READ_WRITE` is exclusive: the dispatch is a validation error on a GPU
/// even when the CPU backend runs it, and the error names no kernel. This is the
/// check that names it, from the kernel's own declared access, so the CPU test path
/// catches the class. Two read-only bindings of one buffer stay legal.
#[cfg(not(target_arch = "wasm32"))]
#[track_caller]
fn refuse_aliased_writes(name: &str, grid: Option<KernelGrid>, bufs: &[&DeviceBuffer]) {
    // A source declaring no read_write binding is one this reading did not
    // understand: fall back to the output-is-last heuristic rather than let it through.
    let Some(written) = grid.map(|g| g.written_bindings).filter(|w| *w != 0) else { return assert_no_output_alias(bufs) };
    let writes = |slot: usize| slot + 1 < 32 && (written >> (slot + 1)) & 1 != 0;
    for (i, a) in bufs.iter().enumerate() {
        for (j, b) in bufs.iter().enumerate().skip(i + 1) {
            if a.alloc_id() == b.alloc_id() && (writes(i) || writes(j)) {
                panic!(
                    "kernel '{name}' binds one buffer as both binding {} and binding {} and one of them is read_write; \
                     wgpu rejects that (STORAGE_READ_WRITE is exclusive within a dispatch, whatever the bound ranges). \
                     Copy through a scratch buffer, or use a form of the kernel with a single read_write binding.",
                    i + 1,
                    j + 1
                );
            }
        }
    }
}

/// The size, in 32-bit words, of the struct a shader binds as its
/// `var<uniform>` params block - `None` when there is no single uniform, or
/// when any field is not a 4-byte scalar (`u32`/`i32`/`f32`).
///
/// Declining the non-scalar case is deliberate: vector and nested-struct
/// members carry WGSL uniform alignment padding, and a guessed size that is
/// too large would refuse a correct dispatch. Every flat block is counted
/// exactly, which is what [`Gpu::step`]'s short-params refusal needs.
pub fn parse_params_words(src: &str) -> Option<u32> {
    let code = wgsl_code_only(src);
    let mut uniforms = code.match_indices("var<uniform>").map(|(i, _)| &code[i + "var<uniform>".len()..]);
    let decl = uniforms.next()?;
    if uniforms.next().is_some() {
        return None;
    }
    // `var<uniform> p: Params;` -> `Params`
    let ty = decl.split_once(':')?.1.split(|c: char| c == ';' || c.is_whitespace()).find(|s| !s.is_empty())?;
    let open = code.match_indices("struct").find_map(|(i, _)| {
        let rest = code[i + "struct".len()..].trim_start();
        let name_end = rest.find(|c: char| !(c.is_alphanumeric() || c == '_'))?;
        (&rest[..name_end] == ty).then(|| rest[name_end..].trim_start())
    })?;
    let body = open.strip_prefix('{')?.split('}').next()?;
    let mut words = 0u32;
    for field in body.split([',', ';']).map(str::trim).filter(|s| !s.is_empty()) {
        // An `@align`/`@size` attribute moves the layout off the packed count.
        if field.contains('@') {
            return None;
        }
        match field.split_once(':')?.1.trim() {
            "u32" | "i32" | "f32" => words += 1,
            _ => return None,
        }
    }
    Some(words)
}

/// One handle's pipeline set: the kernel names, and each kernel's thread
/// mapping read from the source this handle registered under that name.
///
/// Per handle, never per process. Model crates pick kernel names themselves
/// and two of them use one name for different sources (`ce_value` is a
/// two-word params block in one crate and a three-word one in another), so a
/// process-wide table keyed by name kept whichever source arrived first and
/// held every other crate's dispatch to it.
#[derive(Debug)]
pub(crate) struct KernelSet {
    names: Vec<String>,
    grids: Vec<KernelGrid>,
}

impl KernelSet {
    /// Read each kernel's thread mapping now, while its source is in hand:
    /// a handle never sees the source again.
    pub(crate) fn new(kernels: &[(&str, &str)]) -> KernelSet {
        KernelSet {
            names: kernels.iter().map(|(n, _)| n.to_string()).collect(),
            grids: kernels.iter().map(|(_, src)| parse_kernel_grid(src)).collect(),
        }
    }

    /// The thread mapping of kernel slot `kind`.
    pub(crate) fn grid(&self, kind: usize) -> Option<KernelGrid> {
        self.grids.get(kind).copied()
    }
}

impl std::ops::Deref for KernelSet {
    type Target = Vec<String>;
    fn deref(&self) -> &Vec<String> {
        &self.names
    }
}

/// Panic when `params` is shorter than the params block kernel `name`
/// declares. See [`KernelGrid::params_words`] for why short is the case
/// that matters: the backends zero-pad the uniform, so the missing trailing
/// fields read 0.0 instead of failing anywhere.
fn refuse_short_params(name: &str, grid: Option<KernelGrid>, params: &[u32]) {
    if let Some(words) = grid.and_then(|g| g.params_words) {
        assert!(
            params.len() >= words as usize,
            "kernel '{name}' declares a {words}-word params block but was dispatched with {} word(s); \
             the missing trailing field(s) would silently read 0",
            params.len()
        );
    }
}


/// The element type of the activation stream between matrix products, chosen per device - see [`act_precision::ActPrecision`].
pub mod act_precision;
pub use act_precision::{ActChoice, ActPrecision};

/// Per-kernel FLOP/int-OPS/bytes formulas + step-list accounting (offline
/// `Gpu::cost_of`, online `Gpu::ops_counters`).
pub mod cost;

/// File-backed persistence for measured kernel choices (S5).
#[cfg(not(target_arch = "wasm32"))]
pub mod tune;
/// The workspace's one cache-directory resolution - see [`tune::cache_dir`].
#[cfg(not(target_arch = "wasm32"))]
pub use tune::cache_dir;
/// Name the workspace's cache directory ([`cache_dir`]), from the CLI's `--cache-dir`.
#[cfg(not(target_arch = "wasm32"))]
pub use backend_api::set_cache_dir;
/// The backends' build-time options, set by the application before it builds a device: range-checked kernels
/// (`--checked-kernels`), the graphics API's validation (`--gpu-validation`) and the CPU backend's native fast paths (`--no-cpu-fast-paths`).
#[cfg(not(target_arch = "wasm32"))]
pub use backend_api::{checked_kernels, cpu_fast_paths, set_checked_kernels, set_cpu_fast_paths};
pub use backend_api::{gpu_validation, set_gpu_validation, GpuValidation};

/// The device's own measured roofline - the denominator every "% of peak"
/// claim in this engine divides by, so that claim is about the device that ran.
#[cfg(not(target_arch = "wasm32"))]
pub mod roof;
/// Per-launch device timings and the guard that flags them when the card is shared.
#[cfg(not(target_arch = "wasm32"))]
pub mod launch_stats;
/// What one card does, measured with brain's best kernels: the device rows of `brain perf roofline`.
#[cfg(not(target_arch = "wasm32"))]
pub mod device_rates;
/// The vendor's published peaks per device: the comparison column of `brain
/// perf roofline`, never a grading denominator.
pub mod published_peak;
/// Collectives over several cards: device all-reduce and all-gather when the
/// backend has them, the host otherwise, with the reason stated once.
#[cfg(not(target_arch = "wasm32"))]
pub mod devgroup;
/// How two cards reach each other: topology, measured bandwidth, and the
/// once-stated reason when a transfer has to go through the host.
#[cfg(not(target_arch = "wasm32"))]
pub mod link;

/// Named host ranges on the driver-native profiler's timeline (NVTX on NVIDIA),
/// for every model and backend.
pub mod markers;

/// Per-kernel-kind profiling of a recorded pass - the one implementation the
/// model benches share.
#[cfg(not(target_arch = "wasm32"))]
pub mod profile;

/// Recorded dispatches a hot loop replays instead of rebuilding - see
/// [`Gpu::enable_step_cache`]. Native-only: the browser facade has its own
/// `step` and no such loop.
#[cfg(not(target_arch = "wasm32"))]
mod stepcache;

/// Drop-in fast kernels a model inherits without editing its dispatch sites.
mod upgrade;

/// [`upgrade`]'s second tier: a native kernel in place of the
/// WGSL fast variant, on a backend that can compile it. Native-only, like the
/// `register_native` seam it dispatches through.
#[cfg(not(target_arch = "wasm32"))]
mod native_upgrade;
#[cfg(not(target_arch = "wasm32"))]
mod native_tune;
#[cfg(not(target_arch = "wasm32"))]
mod gdn_prefill_tune;

/// Native kernels a model asks for by name - see [`native_upgrade::Fused`].
#[cfg(not(target_arch = "wasm32"))]
pub use native_upgrade::{
    fp8_block_generic, fp8_params, grouped_dq_params, native_kernels_enabled, set_native_kernels, Fp32Gemm, Fp8Block, Fused, StoredBank, BF16_GEMV_SPLITK_MAX_ROWS, FP8_BLOCK_128, GROUPED_DQ_SLOTS, GROUPED_TC_SLOTS,
};
pub use upgrade::set_kernel_upgrade;
/// The form an FP8-weight linear's chosen candidate reads its activations in ([`Gpu::fp8_linear_act`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8Act {
    /// The fp32 rows rounded to bf16 (one `cast_f32_bf16`): the dequantize-in-register candidates.
    Bf16,
    /// The rows quantised to E4M3 with a scale per row per 128 of K (`quant_e4m3_128`): the FP8 tensor-core GEMM.
    E4m3,
}

#[cfg(not(target_arch = "wasm32"))]
pub use native_tune::{check_grouped as native_check_grouped, time_grouped as native_time_grouped, check_grouped_dq as native_check_grouped_dq, time_grouped_dq as native_time_grouped_dq, time_mxfp4_gemv as native_time_mxfp4_gemv, REFERENCE as NATIVE_REFERENCE, check_portable as native_check_portable, PORTABLE as NATIVE_PORTABLE, check_fp8_bf16_out as native_check_fp8_bf16_out, time_fp8_bf16_out as native_time_fp8_bf16_out, check_fp8_shape as native_check_fp8_shape, check_shape as native_check_shape, clear_forced as clear_forced_candidates, force_candidate, offered as native_candidates_offered, report as native_selection_report, report_for_default_device as native_selection_report_for_default_device, set_autotune as set_native_autotune, set_retune as set_native_retune, graded as native_selection_graded, tune_and_grade as native_tune_and_grade, ClassBound as NativeClassBound, ClassRow as NativeClassRow, ExtraRoofs as NativeExtraRoofs, Roof as NativeRoof, SlotVerdict as NativeSlotVerdict, TableReport as NativeTableReport, verdict_line as native_verdict_line, read_roof as native_read_roof, time_fp8_candidates as native_time_fp8_candidates, time_fp8_shape as native_time_fp8_shape, unknown_forced as unknown_forced_candidates, pin_candidate, CandidatePin, Verdict as NativeVerdict};

/// The `OperatorProvider` ABI, registry, WGSL reference provider and
/// cross-provider parity harness (`kernel-performance.md` Phase 8, M8.3).
/// Native-only: `backend_api::Backend::register_native`/`step_native` (what
/// a wave-2 non-WGSL provider dispatches through) are native-only, and this
/// module's own tests build a `Gpu` via `testgpu`, itself native-only.
#[cfg(not(target_arch = "wasm32"))]
pub mod provider;

/// Recorded dispatch tapes: build a pass once, replay it as one submission.
/// Native-only, like the backends' graph capture it exists to feed.
#[cfg(not(target_arch = "wasm32"))]
pub mod tape;

/// Replay arena for the per-iteration scratch of a repeated pass.
#[cfg(not(target_arch = "wasm32"))]
pub mod scratch;

/// Device prefix scan and stable radix sort.
pub mod sort;

/// Which stream of a device work runs on: the urgent lane a decode step takes
/// while a prefill keeps the device busy.
#[cfg(not(target_arch = "wasm32"))]
pub mod lane;

/// Defaults chosen from the hardware: ranked candidates per setting, the first
/// that fits the machine wins.
#[cfg(not(target_arch = "wasm32"))]
pub mod defaults;

/// Per-iteration device objects that reclaim their own memory - the one
/// correct shape for a loop that streams a layer at a time. See the module
/// doc for why polling without dropping first is the trap it removes.
pub mod transient;
pub use transient::{reclaiming, Transient};

/// Conv-as-GEMM lowering: the scratch budget and chunk arithmetic the 1D, 2D
/// and 3D lowerings share.
pub mod lower;

/// 1D convolution and transposed convolution `Step`-builders (direct and
/// GEMM-lowered), their CPU reference oracles and the weight-norm fold.
/// Native-only, like the library GEMM provider the lowering may route through.
#[cfg(not(target_arch = "wasm32"))]
pub mod conv;

/// `--device` parsing and resolution: which compute is *schedulable*.
#[cfg(not(target_arch = "wasm32"))]
pub mod devices;

/// What memory each card has FREE right now - the one live hardware probe
/// every budget in brain is built from. Lives beside the device registry
/// because it is keyed by it, and so that any crate that can name a device can
/// also ask what that device has left.
#[cfg(not(target_arch = "wasm32"))]
pub mod capacity;
#[cfg(not(target_arch = "wasm32"))]
pub use devices::{
    ambient_compute_set, publish_compute_set, published_compute_set, select_compute, select_compute_from_args, select_single_device_from_args, ComputeSet, DeviceSpec,
    Inventory,
};

/// Declare that the process is exiting, after which GPU devices are leaked
/// rather than destroyed - see `backend_wgpu::set_process_exiting` for the
/// measured multi-device teardown fault this exists to avoid. Call it once,
/// from a process's own shutdown path, never from library code.
#[cfg(not(target_arch = "wasm32"))]
pub fn set_process_exiting() {
    backend_wgpu::set_process_exiting();
}

/// Wait every device this process has built idle, each bounded by `timeout` -
/// see `backend_wgpu::drain_all_devices` for the measured, real segfault
/// (a one-shot CLI run that already printed its correct answer, killed by its
/// own `std::process::exit` racing a live NVIDIA driver worker thread) this
/// exists to remove. A one-shot CLI's LAST action before it exits, never a
/// step in normal operation - call it once, right before
/// [`set_process_exiting`] and `std::process::exit`, from a process's own
/// shutdown path, never from library code.
#[cfg(not(target_arch = "wasm32"))]
pub fn drain_all_devices(timeout: std::time::Duration) {
    backend_wgpu::drain_all_devices(timeout);
}

/// Terminate the process immediately via the raw `_exit(2)` syscall wrapper,
/// bypassing glibc's `atexit`/C++ static-destructor machinery entirely -
/// unlike [`std::process::exit`], no `atexit`-registered handler (including
/// any the NVIDIA/Vulkan userspace driver library itself may register) runs.
///
/// The SECOND candidate fix for the segfault [`drain_all_devices`] documents:
/// draining every live device idle FIRST did not stop it (measured: both
/// live devices reported `poll(Wait)` complete cleanly - no error, no
/// timeout - and the process still segfaulted moments later, so the race is
/// not "pending GPU work"). It happens in, or immediately after, whatever
/// runs as part of glibc's own `exit()` sequence, which `_exit()` skips
/// outright instead of trying to out-wait it.
///
/// Rust's buffered `Stdout`/`Stderr` are flushed FIRST: `_exit()` skips the
/// flush-on-exit `std::rt` normally performs on a clean return from `main`
/// or a `std::process::exit` call, and an unflushed buffer (routine the
/// moment output is redirected to a file/pipe rather than a TTY) would
/// otherwise silently truncate a caller's own answer - a worse regression
/// than the crash this works around.
#[cfg(not(target_arch = "wasm32"))]
pub fn hard_exit(code: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // SAFETY: `_exit` takes a plain status code and never returns; nothing
    // after this call executes, which is exactly what the `-> !` signature
    // and the flushes above already account for.
    unsafe { libc::_exit(code) }
}


/// A process-wide device fixture for **test binaries** - explicit, documented,
/// and torn down before exit.
///
/// libtest runs tests concurrently in one process, and each GPU test that
/// builds its own `Gpu` puts another live device on the card. On the NVIDIA
/// driver this box runs, that shape fails two ways, both measured:
/// many concurrent devices deadlock, in a large fraction of runs, with every
/// thread in futex wait; and a device *leaked in a static* at process exit segfaults the
/// driver's worker thread during teardown - after every test has passed.
///
/// So: one parent device per test binary, one handle per kernel set via
/// [`Gpu::new_like`], and an `atexit` hook that drops everything in an orderly
/// fashion (drain, destroy pipelines, destroy device - under the same lock as
/// creation) before the process tears the driver's threads down.
///
/// Production code must NOT use this: it states its sharing explicitly at its
/// own call sites (`Gpu::share` / `Gpu::new_like`), and a process that exits
/// drops its engines first.
#[cfg(not(target_arch = "wasm32"))]
pub mod testgpu {
    use super::{Gpu, WeakGpu};

    /// The cards a test may open: the GPUs the process's selection names (`--device`, through the
    /// one ambient compute set), and none at all when the selected backend is the CPU. On a shared node the other cards
    /// belong to someone else; a test that enumerates "every GPU" opens these instead.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn cards() -> Vec<&'static crate::devices::DeviceId> {
        if crate::backend_name() == "cpu" {
            return Vec::new();
        }
        crate::devices::schedulable_gpus()
    }

    /// The device capability a test that opens a real GPU (`Gpu::new_gpu`, `Gpu::new_wgpu`) needs and this process
    /// lacks, or `None` when it has a card it may open ([`cards`]): the reason a test hands
    /// `brain_testutil::gpu_unavailable` so it skips by name instead of panicking inside the adapter request. The
    /// selection decides, as for every device test: with the CPU backend selected (`--device cpu`,
    /// `--backend cpu`) or no card visible (no Vulkan ICD or wgpu adapter, no CUDA device), there is none.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn missing_gpu() -> Option<String> {
        if !cards().is_empty() {
            return None;
        }
        Some(format!(
            "a GPU adapter: this process may open none (backend '{}': the CPU selected with --device / --backend, or no Vulkan ICD, wgpu adapter or CUDA device visible)",
            crate::backend_name()
        ))
    }

    /// The canonical indices of the `n` cards a multi-card test places its stages on: `requested` (a test's
    /// `--param shard-gpus`) when given, else the first `n` of [`cards`]. `Err` names why the selection cannot serve it,
    /// for the test's `skip_unavailable`; a requested card the selection does not name is refused, never opened.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn stage_cards(requested: Option<&[usize]>, n: usize) -> Result<Vec<usize>, String> {
        let selected: Vec<u32> = cards().iter().map(|d| d.index).collect();
        admit_cards(requested, n, &selected)
    }

    /// [`stage_cards`]'s rule over an explicit `selected` list of canonical indices.
    pub fn admit_cards(requested: Option<&[usize]>, n: usize, selected: &[u32]) -> Result<Vec<usize>, String> {
        if let Some(requested) = requested {
            if let Some(card) = requested.iter().find(|&&i| !selected.iter().any(|&s| s as usize == i)) {
                return Err(format!("gpu{card} is not among the selected cards {selected:?} (--device)"));
            }
            return Ok(requested.to_vec());
        }
        if selected.len() < n {
            return Err(format!("needs {n} selected GPU(s); the selection names {} ({selected:?})", selected.len()));
        }
        Ok(selected[..n].iter().map(|&i| i as usize).collect())
    }

    /// The card behind canonical index `index`, refused (a panic naming the selection) unless the selection names it:
    /// how a test opens one card by index.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn card(index: u32) -> &'static crate::devices::DeviceId {
        cards().into_iter().find(|d| d.index == index).unwrap_or_else(|| {
            let selected: Vec<u32> = cards().iter().map(|d| d.index).collect();
            panic!("gpu{index} is not among the cards this test may open {selected:?} (--device)")
        })
    }
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};

    /// Held for the whole body of a test that builds its OWN `Gpu` (a kernel
    /// set `dev` cannot serve, or a device the test must own), so at most one
    /// such device is alive at a time. See [`exclusive`].
    static EXCLUSIVE: DeviceLock = DeviceLock::new();

    /// How long ONE holder may keep [`exclusive`] before the process is
    /// aborted. The slowest device test in this workspace runs in well under
    /// a minute on a GPU; a holder past this has wedged inside the driver.
    /// It bounds a single hold, not the queue: a long line of healthy tests
    /// behind each other never trips it.
    const EXCLUSIVE_HOLD_LIMIT: std::time::Duration = std::time::Duration::from_secs(600);

    /// The hold limit that applies on the backend named `backend`. The limit detects a holder wedged inside a
    /// GPU driver; the CPU backend has no driver to wedge in, and its tests are legitimately slow (a real model
    /// through the WGSL interpreter takes minutes, more while the other test threads compete for the same cores),
    /// so a long CPU hold is slowness and not a wedge: no limit.
    fn hold_limit(backend: &str) -> Option<std::time::Duration> {
        (backend != "cpu").then_some(EXCLUSIVE_HOLD_LIMIT)
    }

    /// A mutex that also records since when its current holder has held it,
    /// so a waiter can tell "the queue is long" from "the holder is wedged".
    pub struct DeviceLock {
        lock: Mutex<()>,
        /// Milliseconds since [`epoch`] at which the current holder acquired
        /// the lock, plus one; 0 while nobody holds it.
        held_since_ms: AtomicU64,
    }

    /// The guard of a [`DeviceLock`]; clears the holder's timestamp, then
    /// releases the lock, on drop.
    pub struct DeviceGuard {
        owner: &'static DeviceLock,
        _guard: std::sync::MutexGuard<'static, ()>,
    }

    impl Drop for DeviceGuard {
        fn drop(&mut self) {
            self.owner.held_since_ms.store(0, Ordering::Release);
        }
    }

    fn epoch() -> std::time::Instant {
        static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
        *EPOCH.get_or_init(std::time::Instant::now)
    }

    fn now_ms() -> u64 {
        epoch().elapsed().as_millis() as u64 + 1
    }

    impl DeviceLock {
        const fn new() -> Self {
            Self { lock: Mutex::new(()), held_since_ms: AtomicU64::new(0) }
        }

        /// The lock, waiting as long as the queue needs; `Err(held)` once the
        /// CURRENT holder has held it longer than `limit` (`held` is how
        /// long; no `limit`, no error). A poisoned lock (a `should_panic` test, a failed assertion)
        /// is still a free lock.
        fn acquire_within(&'static self, limit: Option<std::time::Duration>) -> Result<DeviceGuard, std::time::Duration> {
            loop {
                let guard = match self.lock.try_lock() {
                    Ok(g) => g,
                    Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                    Err(std::sync::TryLockError::WouldBlock) => {
                        // 0 means the holder is between acquiring and stamping: not wedged.
                        let since = self.held_since_ms.load(Ordering::Acquire);
                        if since != 0 {
                            let held = std::time::Duration::from_millis(now_ms().saturating_sub(since));
                            if limit.is_some_and(|limit| held >= limit) {
                                return Err(held);
                            }
                        }
                        std::thread::sleep(std::time::Duration::from_millis(5));
                        continue;
                    }
                };
                self.held_since_ms.store(now_ms(), Ordering::Release);
                return Ok(DeviceGuard { owner: self, _guard: guard });
            }
        }
    }

    /// The one lock every test that builds its own `Gpu` takes, replacing the
    /// per-file `DEVICE_SERIAL` statics: concurrent device creation and
    /// teardown from several libtest threads livelocks the NVIDIA driver
    /// (measured: three tests of `model/tests/ops_kquant.rs`, one run in
    /// fourteen, a thread spinning in the driver's thread-exit
    /// destructor with the others parked on its lock - hours, not an error).
    ///
    /// The wait is bounded by the holder, not the queue. A holder wedged in
    /// the driver cannot be interrupted, so a waiter that finds the current
    /// holder past [`EXCLUSIVE_HOLD_LIMIT`] aborts the process with a message
    /// naming the test, instead of leaving CI to find a 100%-CPU binary after
    /// hours. Returns the guard; drop order makes it outlive the `Gpu` the
    /// test declares after it.
    pub fn exclusive() -> DeviceGuard {
        EXCLUSIVE.acquire_within(hold_limit(crate::backend_name())).unwrap_or_else(|held| {
            let test = std::thread::current();
            eprintln!(
                "FATAL: test `{}` is waiting for the device lock; the test holding it has held it {}s (limit {}s) and is wedged in the GPU driver",
                test.name().unwrap_or("<unnamed>"),
                held.as_secs(),
                EXCLUSIVE_HOLD_LIMIT.as_secs()
            );
            crate::hard_exit(101)
        })
    }

    /// A device of its own, for a test that compares the device's live or peak
    /// bytes. [`dev`] hands every test of the binary one shared device, whose
    /// allocation tally then counts every concurrent test's buffers too; a
    /// device built here has its own tally. It holds [`exclusive`] for its
    /// whole life, so it is the one test-owned device alive, and it derefs to
    /// the [`Gpu`]; [`Gpu::new_like`] gives further handles on it.
    pub struct PrivateGpu {
        // Declared first so it drops first: the device is torn down while the
        // lock is still held.
        gpu: Gpu,
        _exclusive: DeviceGuard,
    }

    impl std::ops::Deref for PrivateGpu {
        type Target = Gpu;
        fn deref(&self) -> &Gpu {
            &self.gpu
        }
    }

    /// [`PrivateGpu`] for `kernels`.
    pub fn private(kernels: &'static [(&'static str, &'static str)]) -> PrivateGpu {
        let guard = exclusive();
        PrivateGpu { gpu: Gpu::new(kernels), _exclusive: guard }
    }

    /// Keyed by the backend the caller's thread builds on (see
    /// [`crate::with_backend`]) and the kernel slice's address: kernel sets are
    /// `'static` consts, so the pointer is a stable identity.
    static POOL: OnceLock<Mutex<HashMap<(&'static str, usize), WeakGpu>>> = OnceLock::new();

    /// A handle for `kernels` on this test binary's shared device.
    ///
    /// The pool holds only **weak** references: the device stays alive exactly
    /// as long as some test holds a handle, and dies in an orderly in-process
    /// destruction with the last one. That lifecycle is the entire point - a
    /// device that survives into process exit (leaked static) crashed the
    /// driver's worker threads intermittently, and tearing one down from an
    /// `atexit` hook crashed every run. Overlapping tests share one device;
    /// a gap in the schedule lets it die and the next test rebuilds it. A test
    /// inside a [`crate::with_backend`] scope shares the device of that backend.
    pub fn dev(kernels: &'static [(&'static str, &'static str)]) -> Gpu {
        let cell = POOL.get_or_init(|| Mutex::new(HashMap::new()));
        let mut map = cell.lock().unwrap_or_else(|e| e.into_inner());
        let backend = crate::backend_name();
        let key = (backend, kernels.as_ptr() as usize);
        if let Some(g) = map.get(&key).and_then(|w| w.upgrade()) {
            return g;
        }
        // Any live entry of the same backend can parent a new kernel set on the same device.
        let parent = map.iter().filter(|((b, _), _)| *b == backend).find_map(|(_, w)| w.upgrade());
        let g = match parent {
            Some(p) => p.new_like(kernels),
            None => Gpu::new(kernels),
        };
        if let Some(w) = g.downgrade() {
            map.insert(key, w);
        }
        g
    }

    /// Run `work` on a worker thread placed on the first card of the device registry
    /// ([`crate::devices::with_gpu`]), once a CUDA device has opened there, so every ambient `Gpu::new` inside it
    /// builds on that card through CUDA: what a cross-backend test compares the CPU backend against.
    ///
    /// `Err` names why nothing ran, for the caller to skip with: the registry lists no card, no CUDA device opens on
    /// it, opening one took longer than `open_deadline` (a card loaded by other work, where creation can take tens of
    /// seconds), or the process's ambient backend is not CUDA. A panic inside `work` is re-raised on the caller's
    /// thread. The device opened to time the deadline stays open while `work` runs; after a missed deadline the
    /// worker finishes opening it and ends without running `work`.
    pub fn on_cuda<R: Send + 'static>(kernels: &'static [(&'static str, &'static str)], open_deadline: std::time::Duration, work: impl FnOnce() -> R + Send + 'static) -> Result<R, String> {
        enum FromCard<R> {
            Opened(Result<(), String>),
            Ran(R),
        }
        let card = crate::devices::gpus().first().map(|d| d.index).ok_or("the device registry lists no GPU")?;
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let placed = crate::devices::with_gpu(card, || {
                let probe = match Gpu::try_new_cuda(kernels) {
                    Ok(probe) => probe,
                    Err(e) => return tx.send(FromCard::Opened(Err(format!("no CUDA device opens on gpu{card}: {e}")))).unwrap_or(()),
                };
                let backend = crate::backend_name();
                let ready = match backend {
                    "cuda" => Ok(()),
                    other => Err(format!("the process's ambient backend is {other}, not cuda")),
                };
                let run = ready.is_ok();
                if tx.send(FromCard::Opened(ready)).is_err() || !run {
                    return; // the deadline passed, or there is nothing to run on
                }
                let ran = work();
                drop(probe);
                let _ = tx.send(FromCard::Ran(ran));
            });
            placed.unwrap_or_else(|e| panic!("gpu{card}: {e}"));
        });
        let rethrow = |worker: std::thread::JoinHandle<()>| -> ! {
            match worker.join() {
                Err(panic) => std::panic::resume_unwind(panic),
                Ok(()) => panic!("testgpu::on_cuda: the worker on gpu{card} ended without a result"),
            }
        };
        match rx.recv_timeout(open_deadline) {
            Ok(FromCard::Opened(Ok(()))) => {}
            Ok(FromCard::Opened(Err(why))) => return Err(why),
            Ok(FromCard::Ran(_)) => unreachable!("the worker reports the device before it runs"),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => return Err(format!("opening the CUDA device on gpu{card} took longer than {open_deadline:?} (the card is loaded)")),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => rethrow(worker),
        }
        match rx.recv() {
            Ok(FromCard::Ran(ran)) => Ok(ran),
            _ => rethrow(worker),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::time::Duration;

        /// The limit applies to one holder, not to the queue: waiters behind
        /// a series of short holds never give up, one holder past the limit
        /// is reported with its hold time, and a lock released by a
        /// panicking holder is free.
        #[test]
        fn the_device_lock_limit_measures_the_holder_not_the_queue() {
            static LOCK: DeviceLock = DeviceLock::new();
            let limit = Duration::from_millis(300);

            // Four waiters in line, each holder 150 ms: the last waits 600 ms > limit.
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    std::thread::spawn(move || {
                        let g = LOCK.acquire_within(Some(limit)).expect("a long queue of short holds must not abort");
                        std::thread::sleep(Duration::from_millis(150));
                        drop(g);
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("waiter");
            }

            let held = LOCK.acquire_within(Some(limit)).expect("free lock");
            std::thread::sleep(Duration::from_millis(400));
            let reported = LOCK.acquire_within(Some(limit)).err().expect("a holder past the limit must be reported");
            assert!(reported >= limit, "reported hold {reported:?}");
            drop(held);

            let _ = std::thread::spawn(|| {
                let _g = LOCK.acquire_within(Some(Duration::from_secs(1))).expect("free lock");
                panic!("holder fails");
            })
            .join();
            assert!(LOCK.acquire_within(Some(Duration::from_secs(1))).is_ok(), "a poisoned lock is still free");
        }

        /// A long hold is a wedge only where a driver can wedge: the CPU backend's slow tests must never abort the
        /// binary (a broad filter of the Mirage tests did, twice, with the message lost to libtest's capture).
        #[test]
        fn only_driver_backends_have_a_hold_limit() {
            assert_eq!(hold_limit("cpu"), None);
            for driver in ["cuda", "vulkan", "wgpu"] {
                assert_eq!(hold_limit(driver), Some(EXCLUSIVE_HOLD_LIMIT), "{driver}");
            }
            static LOCK: DeviceLock = DeviceLock::new();
            let held = LOCK.acquire_within(None).expect("free lock");
            std::thread::sleep(Duration::from_millis(50));
            let waiter = std::thread::spawn(|| LOCK.acquire_within(None).map(|_| ()));
            std::thread::sleep(Duration::from_millis(100));
            drop(held);
            assert!(waiter.join().expect("waiter").is_ok(), "without a limit a waiter outlasts any hold");
        }
    }
}

// ---- native facade ----------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
mod native_facade {
    /// The arena [`Gpu::scratch_scope`] draws from: the one every caller that
    /// does not name its own shares.
    const DEFAULT_ARENA: &str = "";

    use super::{BuildTarget, DeviceBuffer, Step};
    use backend_api::{BufUsage, StepMeta};
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::{Arc, Mutex};

    /// Which compute backend a `Gpu` uses. A selection enum for the CLI - distinct
    /// from the [`backend_api::Backend`] *trait* the backends implement.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Backend {
        Wgpu,
        Cpu,
        /// Native Vulkan compute (ash + naga WGSL->SPIR-V). Falls back to wgpu if
        /// no Vulkan device/ICD is present.
        Vulkan,
        /// Native CUDA driver API (see `Gpu::try_new_cuda`). Kernels compile
        /// through NVRTC on first dispatch; selecting it on a box without a
        /// usable driver is an error, never a fall-back to another backend.
        Cuda,
    }

    static DEFAULT_BACKEND: AtomicU8 = AtomicU8::new(0); // 0=unset, 1=Wgpu, 2=Cpu, 3=Vulkan, 4=Cuda

    /// Bytes a `storage(n)`/`storage_init(data)` call really reserves: `n`
    /// four-byte words, with the backends' minimum of one word for `n == 0`
    /// (an empty buffer is not a legal binding).
    fn storage_bytes(words: u64) -> u64 {
        (words * 4).max(4)
    }

    /// Bytes a `uniform_dynamic(len)` call really reserves: `len` four-byte
    /// words rounded up to the 16-byte uniform-buffer alignment, minimum one
    /// 16-byte block.
    fn uniform_bytes(len: usize) -> u64 {
        (((len * 4).div_ceil(16) * 16).max(16)) as u64
    }

    /// Set the process-wide default backend that `Gpu::new` builds. The CLI sets
    /// this from its `--device` flag; it is a process entry point's choice, and
    /// code that shares its process with other work scopes its own choice with
    /// [`with_backend`] instead. When unset, the ambient compute set selects it
    /// (the published compute set, else the CPU).
    pub fn set_default_backend(b: Backend) {
        DEFAULT_BACKEND.store(backend_code(b), Ordering::Relaxed);
    }

    /// The code [`DEFAULT_BACKEND`] and [`SCOPED_BACKEND`] store for `b`; 0 means unset.
    fn backend_code(b: Backend) -> u8 {
        match b {
            Backend::Wgpu => 1,
            Backend::Cpu => 2,
            Backend::Vulkan => 3,
            Backend::Cuda => 4,
        }
    }

    thread_local! {
        /// The backend a [`with_backend`] scope on this thread selects; 0 outside any scope.
        static SCOPED_BACKEND: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    }

    /// Run `f` with every `Gpu::new` on this thread building on `b`, whatever the process default says; other
    /// threads keep theirs. The thread-scoped form of [`set_default_backend`] for code that shares its process with
    /// other work: a test binary runs its tests side by side, and a test that set the process default moved every
    /// device built after it, in every other test, onto its backend. Scopes nest, and the outer choice returns when
    /// `f` ends or unwinds.
    pub fn with_backend<R>(b: Backend, f: impl FnOnce() -> R) -> R {
        let _scope = backend_scope(b);
        f()
    }

    /// [`with_backend`] for the rest of the caller's scope: every `Gpu::new` on this thread builds on `b` until the
    /// returned guard drops, when the outer choice returns.
    #[must_use = "the backend applies only while the guard lives"]
    pub fn backend_scope(b: Backend) -> BackendScope {
        BackendScope(SCOPED_BACKEND.with(|s| s.replace(backend_code(b))))
    }

    /// The guard of [`backend_scope`].
    pub struct BackendScope(u8);

    impl Drop for BackendScope {
        fn drop(&mut self) {
            SCOPED_BACKEND.with(|s| s.set(self.0));
        }
    }

    thread_local! {
        /// The charges made on this thread inside a [`with_transient_charges`] scope; `None` outside any.
        static TRANSIENT_GRANTS: std::cell::RefCell<Option<Vec<memauth::Grant>>> = const { std::cell::RefCell::new(None) };
    }

    /// Run `f`, whose allocations on this thread are all dropped by the time it returns, releasing their charges
    /// against the memory ceiling when it ends or unwinds instead of when their handle dies.
    ///
    /// A charge normally lives as long as its handle, because a buffer has no drop hook to release it (see
    /// `Gpu::grants`). That over-counts a handle that churns temporaries, and one churn was unbounded: measuring a
    /// device's kernel choices builds gigabytes of synthetic problems on the handle being tuned, so a model built on a
    /// start with no stored table carried the whole sweep as its own charge (26 GiB on a 2.6 GiB Qwen3-0.6B build) and
    /// a ceiling refused it memory it never held. The charges still count while `f` runs, so a sweep cannot exceed
    /// the ceiling either. Scopes nest; the outermost releases.
    pub(crate) fn with_transient_charges<R>(f: impl FnOnce() -> R) -> R {
        struct Release(bool);
        impl Drop for Release {
            fn drop(&mut self) {
                if self.0 {
                    drop(TRANSIENT_GRANTS.with(|t| t.borrow_mut().take()));
                }
            }
        }
        let outermost = TRANSIENT_GRANTS.with(|t| {
            let mut t = t.borrow_mut();
            let outermost = t.is_none();
            if outermost {
                *t = Some(Vec::new());
            }
            outermost
        });
        let _release = Release(outermost);
        f()
    }

    /// True iff a backend was explicitly selected, via [`set_default_backend`]
    /// (i.e. the CLI saw a `--device` flag) or a [`with_backend`] scope on this
    /// thread. Lets callers that historically defaulted to CPU (yolo) opt into
    /// the selected backend only when one was actually chosen.
    pub fn backend_selected() -> bool {
        selected_backend().is_some()
    }

    /// The backend explicitly selected for this thread: its [`with_backend`] scope, else the process's
    /// [`set_default_backend`]. `None` when neither chose one. Work handed to other threads carries this into a
    /// [`with_backend`] scope of their own, since a scope does not cross threads.
    pub fn selected_backend() -> Option<Backend> {
        scoped_backend().or_else(|| backend_of(DEFAULT_BACKEND.load(Ordering::Relaxed)))
    }

    /// The backend of this thread's innermost [`with_backend`] scope, if any.
    fn scoped_backend() -> Option<Backend> {
        backend_of(SCOPED_BACKEND.with(std::cell::Cell::get))
    }

    /// The backend a stored code names ([`backend_code`]'s inverse); `None` for 0, unset.
    fn backend_of(code: u8) -> Option<Backend> {
        match code {
            1 => Some(Backend::Wgpu),
            2 => Some(Backend::Cpu),
            3 => Some(Backend::Vulkan),
            4 => Some(Backend::Cuda),
            _ => None,
        }
    }

    /// The registry name of the backend that will be (or was) selected -
    /// `"wgpu" | "cpu" | "vulkan" | "cuda"`. Public so callers that record *what actually
    /// ran* (the perf suite's result fingerprint) don't have to re-derive it.
    pub fn backend_name() -> &'static str {
        resolve_backend_name()
    }

    /// Where a [`Gpu::new`] on this thread would build, and whether a CPU build was asked for: what a caller that
    /// must not run on the CPU by accident (a training run) checks before it builds anything.
    pub fn build_target() -> BuildTarget {
        if builds_on_software_adapter() {
            return BuildTarget::Device("wgpu");
        }
        let name = resolve_backend_name();
        let degraded = degrades_to_host_tier(name);
        let name = if degraded { "cpu" } else { name };
        classify_build(name, scoped_backend() == Some(Backend::Cpu), crate::devices::ambient_compute_set(), crate::devices::on_host_tier() || degraded)
    }

    /// Whether a [`Gpu::new`] on this thread builds on the software Vulkan adapter: the process runs there (`--device
    /// software`) and this thread did not ask for the CPU backend. A [`with_backend`]`(Cpu)` scope outranks the process's
    /// choice as every scope does ([`resolve_backend_name`]); the CPU backend needs no adapter to honour it.
    fn builds_on_software_adapter() -> bool {
        crate::devices::software_adapter_selected() && scoped_backend() != Some(Backend::Cpu)
    }

    /// Whether a [`Gpu::new`] that resolved `name` builds on the CPU backend instead: no preference was expressed
    /// and the installed placement policy says no card can hold anything right now.
    fn degrades_to_host_tier(name: &str) -> bool {
        name != "cpu" && crate::devices::current_gpu().is_none() && crate::devices::auto_host_tier()
    }

    /// [`build_target`] over its inputs: the backend `name` a build resolves to, whether this thread's
    /// [`with_backend`] scope asked for the CPU, the process's compute `set`, and whether the placer moved the work
    /// to the host tier. The CPU was asked for when a scope said so, when the set names it explicitly (`--device
    /// cpu`), or when a CPU backend drives a set that has cards (`--backend cpu`); otherwise a
    /// CPU build is a fallback, and the reason says which.
    pub(crate) fn classify_build(name: &'static str, scoped_cpu: bool, set: &crate::devices::ComputeSet, host_tier: bool) -> BuildTarget {
        if name != "cpu" {
            return BuildTarget::Device(name);
        }
        if scoped_cpu || (set.backend == crate::devices::Backend::Cpu && (set.explicit || set.gpu_enabled())) {
            return BuildTarget::CpuAsked;
        }
        if host_tier {
            BuildTarget::CpuFallback("no card has room for it right now")
        } else {
            BuildTarget::CpuFallback("the process may use no GPU")
        }
    }

    /// How many distinct physical discrete GPUs this machine has. `0` on a
    /// GPU-less box (where `--device gpu` still works, via a software
    /// rasteriser). Multi-GPU tests gate on this so they skip instead of
    /// faulting inside the driver. Answered by the canonical device registry -
    /// one enumeration, cached.
    pub fn discrete_gpu_count() -> usize {
        crate::devices::gpus()
            .iter()
            .filter(|d| d.identity.class == backend_api::DeviceClass::DiscreteGpu)
            .count()
    }

    /// How many GPUs the wgpu backend can actually schedule work on - discrete
    /// cards, or (only when no discrete card is present) the integrated GPU.
    /// This is the canonical device registry's own count, which already applies
    /// that discrete-preferred precedence (see `devices::DeviceRegistry`).
    /// Unlike [`discrete_gpu_count`], an integrated-only box (e.g. Intel Arc on
    /// Meteor Lake) reports 1 here, not 0 - use this wherever "is there GPU
    /// hardware brain should schedule on" is the real question (the `--device`
    /// default set, the no-nvidia-smi budgeting fallback); keep
    /// `discrete_gpu_count` where multi-GPU sharding specifically needs distinct
    /// discrete cards.
    pub fn visible_gpu_count() -> usize {
        crate::devices::gpus().len()
    }

    /// Identities of the physical GPUs the wgpu backend can bind, in its own
    /// enumeration order - for `brain devices` to report per-card backend
    /// visibility against the canonical registry (matched by identity).
    pub fn wgpu_visible_gpus() -> Vec<backend_api::GpuIdentity> {
        backend_wgpu::enumerate_gpus()
    }

    /// The GPU backends this machine can actually build, wgpu/Vulkan first.
    ///
    /// For tests and tools that compare a GPU against the CPU reference and must
    /// not assume which API reaches the card: asking for a backend that is
    /// absent does not return an error, it panics in a driver thread, so
    /// presence is established first. Empty on a machine with no GPU.
    pub fn available_gpu_backends() -> Vec<Backend> {
        let mut v = Vec::new();
        if !wgpu_visible_gpus().is_empty() {
            v.push(Backend::Vulkan);
        }
        if crate::devices::cuda_ordinal(0).is_some() {
            v.push(Backend::Cuda);
        }
        v
    }

    /// The wgpu adapter this process selected, if a wgpu backend was built:
    /// `(description, is_software)`. `None` on a pure CPU/Vulkan run.
    ///
    /// A box with no real GPU still serves `--device gpu` through a software
    /// rasteriser, so any recorded performance number must carry this to be
    /// interpretable.
    pub fn adapter_info() -> Option<(String, bool)> {
        backend_wgpu::adapter_desc().map(|a| (a.description, a.software))
    }

    /// The capabilities of the first device this process built, if any - the
    /// machine-readable sibling of [`adapter_info`], for result fingerprints
    /// (`brain perf`'s env block). Per-handle callers use [`Gpu::caps`].
    pub fn device_caps() -> Option<backend_api::DeviceCaps> {
        CAPS.get().cloned()
    }

    static CAPS: std::sync::OnceLock<backend_api::DeviceCaps> = std::sync::OnceLock::new();

    /// Remember the first-built device's caps for [`device_caps`] (first write
    /// wins, mirroring the adapter record).
    fn record_caps(inner: &dyn backend_api::Backend) {
        let _ = CAPS.set(inner.caps());
    }

    /// The registry name of the selected backend: this thread's [`with_backend`]
    /// scope first, then the host tier, then the process's selection.
    ///
    /// When no backend was explicitly selected via [`set_default_backend`]
    /// (the CLI's `--device` path), this goes through
    /// [`crate::devices::ambient_compute_set`]: the published `--device` set, else
    /// the CPU.
    fn resolve_backend_name() -> &'static str {
        // A thread's own explicit choice outranks everything the process decided for it.
        if let Some(b) = scoped_backend() {
            return registry_name(b);
        }
        // A part the placer put on the HOST TIER runs on the CPU backend, and
        // that decision outranks the ambient selection: the host tier is only
        // ever chosen when no card can hold the part, so honouring a `--device
        // gpu` here would mean allocating exactly the VRAM the placer just
        // decided was not available. See `devices::with_host_tier`.
        // The software adapter outranks it: `--device software` exists to run
        // GPU kernels on the host, and the host tier's CPU JIT cannot.
        if crate::devices::on_host_tier() && !crate::devices::software_adapter_selected() {
            return "cpu";
        }
        selected_backend().map_or_else(|| crate::devices::ambient_compute_set().backend.name(), registry_name)
    }

    /// The registry name of `b`.
    fn registry_name(b: Backend) -> &'static str {
        match b {
            Backend::Wgpu => "wgpu",
            Backend::Cpu => "cpu",
            Backend::Vulkan => "vulkan",
            Backend::Cuda => "cuda",
        }
    }

    /// Register the built-in backends' factories once (idempotent).
    fn register_builtins() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            backend_wgpu::register();
            backend_cpu::register();
            backend_vulkan::register();
        });
    }


    /// A weak `Gpu` handle: holds the device's compiled state without keeping it
    /// alive. The point is lifecycle: a pooled device must die with its **last
    /// real handle** - an orderly in-process destruction - because a device that
    /// survives into process exit (leaked in a static, or torn down from an
    /// `atexit` hook) crashes the NVIDIA driver's worker threads during
    /// teardown. Measured on the test suite: in-test drops never crash; a
    /// leaked static crashed intermittently; atexit teardown crashed every run.
    pub struct WeakGpu {
        weak: Box<dyn backend_api::WeakBackend>,
        names: Arc<crate::KernelSet>,
        /// The pool the upgraded handle charges to - carried from the handle
        /// this was downgraded from, since it is the same physical device.
        mem_device: memauth::Device,
    }

    impl WeakGpu {
        /// A fresh strong handle, if the device is still alive.
        pub fn upgrade(&self) -> Option<Gpu> {
            self.weak.upgrade().map(|inner| Gpu::wrap_on(inner, self.names.clone(), self.mem_device))
        }
    }

    /// The compute device: a runtime-selected eager backend behind a trait object.
    /// All are compiled in; a given instance uses exactly one. Adding a backend
    /// never touches this type - the dispatch just forwards to `self.inner`.
    pub struct Gpu {
        inner: Box<dyn backend_api::Backend>,
        /// Kernel names of this handle's pipeline set, index-aligned with the
        /// `kind` passed to `step*` - what resolves a recorded step back to a
        /// cost formula.
        names: Arc<crate::KernelSet>,
        /// Online OPS counters for THIS handle, folded in at `submit`. Handles
        /// are per model/stage by construction (`share`/`new_like` start fresh
        /// counters), so these are per-device, per-model numbers.
        counters: Mutex<crate::cost::CostReport>,
        /// Whether `submit` folds steps into `counters` at all. OFF by default:
        /// the online tally is a mutex lock + a ~110-arm string match PER
        /// DISPATCH, which a production decode loop must not pay for a ledger
        /// nothing reads. Armed by [`Gpu::reset_ops_counters`] - the call every
        /// measuring consumer (flops CLI, flops tests, benches) already makes
        /// before its measured run, so measurement flows are unchanged.
        cost_enabled: std::sync::atomic::AtomicBool,
        /// Active transparent kernel upgrades for THIS device:
        /// which registered slot redirects to which faster slot. Usually empty;
        /// see [`crate::upgrade`] for what qualifies and why the seam exists.
        upgrades: Vec<crate::upgrade::Active>,
        /// Native-kernel redirects layered over [`Self::upgrades`] - see
        /// [`crate::native_upgrade`]. Empty on every backend that cannot
        /// compile the registry's source.
        native_upgrades: Vec<crate::native_upgrade::Active>,
        /// `native_upgrades` grouped by pipeline slot, each group in the original (preference) order: a dispatch
        /// of slot `kind` reads only that slot's few rows ([`Gpu::native_rows_of`]) instead of scanning every row
        /// on the handle - which every dispatch of every other kernel would otherwise do for nothing.
        native_by_kind: Vec<(usize, Vec<crate::native_upgrade::Active>)>,
        /// [`Self::native_by_kind`] as a handle on [`crate::Fp32Gemm::Fma`] reads it: the fused-multiply-add rungs of the
        /// training GEMM slots ahead of those slots' reference rows. Built, compiling the rungs, the first time the
        /// handle is set to that arithmetic ([`Gpu::set_fp32_gemm`]).
        fma_by_kind: std::sync::OnceLock<Vec<(usize, Vec<crate::native_upgrade::Active>)>>,
        /// The device's measured choice among the candidates of each native slot - see [`crate::native_tune`].
        tuned: std::sync::OnceLock<Option<Arc<crate::native_tune::Tuned>>>,
        /// The FP8 linear's table, measured on first use ([`Gpu::prepare_fp8_linear`]) so a model with no FP8 weight never
        /// pays for it.
        tuned_fp8: std::sync::OnceLock<Option<Arc<crate::native_tune::Tuned>>>,
        /// The stored-bank grouped GEMMs' table ([`Gpu::prepare_grouped_dq`]), measured on first use like the FP8 linear's.
        tuned_dq: std::sync::OnceLock<Option<Arc<crate::native_tune::Tuned>>>,
        /// The measured choice of the Gated DeltaNet serving prefill form, see [`Self::prepare_gdn_prefill`].
        gdn_prefill: std::sync::OnceLock<crate::gdn_prefill_tune::Choice>,
        /// The native fused kernels this handle has been asked about, and what
        /// the backend answered - resolved lazily, because resolving compiles
        /// the kernel and most handles never ask. See [`Gpu::fused_step`].
        fused: Mutex<Vec<(crate::native_upgrade::Fused, Option<backend_api::NativeId>)>>,
        /// Which pool this handle's allocations are charged to under
        /// `--limit-vram-total`/`--limit-ram-total` - the physical card this
        /// device was built on, or `Cpu` for the CPU backend. Resolved once at
        /// construction from the SAME ambient selection `Gpu::new` itself uses
        /// (`devices::current_gpu()`: scoped `with_gpu` > `--device gpu<i>` pin),
        /// never a second mechanism.
        mem_device: memauth::Device,
        /// RAII claims against the process-wide ceiling, one per allocation
        /// made through this handle, released together when the handle drops.
        ///
        /// Held here rather than on `DeviceBuffer` because `DeviceBuffer` has
        /// deliberately no size and no drop hook: it is `Arc<Erased>`, clones
        /// alias, and a sub-range binding's "size" would be a lie (see
        /// `memauth`'s module doc). The consequence is deliberate and worth
        /// stating: a charge is released when the HANDLE dies, not when an
        /// individual buffer does, so a long-lived handle that churns
        /// temporaries over-counts. That matches how this engine already
        /// scopes VRAM - a fresh `Gpu` per call, released between calls (see
        /// `ltxv::dit::forward_q_streamed`'s `Gpu::open`) - and erring
        /// toward over-counting is the safe direction for a ceiling. Empty,
        /// never locked and never allocated when no ceiling is set.
        grants: Mutex<Vec<memauth::Grant>>,
        /// Bytes of host data this handle has handed to the device through
        /// `storage_init` and the `write*` family; see [`Gpu::uploaded_bytes`].
        uploaded: std::sync::atomic::AtomicU64,
        /// The scratch replay arenas of THIS handle, by lane and name, one live
        /// only between [`Gpu::scratch_scope`] and the returned guard's drop.
        /// None live - the state every handle is built in and the only one a
        /// model that has not opted in ever sees - makes [`Gpu::storage`]
        /// allocate exactly as it always did. See [`crate::scratch`] for the
        /// aliasing argument; the lane is part of the key because the two
        /// streams run concurrently, and a slot one is still using must never
        /// be handed to the other. Shared with the handle it was taken from by
        /// [`Gpu::share_scratch`], private otherwise.
        arena: Arc<ScratchArenas>,
        /// This handle's second, high-priority handle on the same device, opened
        /// the first time work is issued in the urgent lane (see [`crate::lane`]);
        /// `None` inside when the backend cannot prioritise.
        urgent: std::sync::OnceLock<Option<Box<dyn backend_api::Backend>>>,
        /// Native kernels already offered to this handle's backend, by registry
        /// name, with the backend's answer - see [`Gpu::native_kernel`].
        natives: Mutex<std::collections::HashMap<&'static str, Option<backend_api::NativeId>>>,
        /// The name each native kernel registered through [`Gpu::register_native`] is reported under, so a raw
        /// [`Gpu::step_native`] step is accounted under what runs rather than as `"<no-meta>"`.
        native_names: Mutex<std::collections::HashMap<backend_api::NativeId, &'static str>>,
        /// Whether [`Gpu::step`] consults [`Self::memo`] at all. OFF until
        /// [`Gpu::enable_step_cache`], and read as a relaxed atomic so a
        /// handle that never opted in pays one load, not a lock, per
        /// dispatch - the same shape [`Self::cost_enabled`] uses for the same
        /// reason.
        memo_enabled: std::sync::atomic::AtomicBool,
        /// Recorded dispatches to replay - see [`crate::stepcache`].
        memo: Mutex<Option<crate::stepcache::StepCache>>,
        /// The tape being recorded, between [`Gpu::begin_tape`] and
        /// [`Gpu::end_tape`]. While `Some`, [`Gpu::submit`] appends here instead
        /// of launching - see [`crate::tape`].
        tape: Mutex<Option<crate::tape::Tape>>,
        /// Mirrors `tape.is_some()` so the hot paths that must refuse to run
        /// during a recording (`read`, `poll_wait`) pay a relaxed load, not a lock.
        taping: std::sync::atomic::AtomicBool,
        /// Whether the vendor library declines products (see [`Gpu::set_declines_library`]).
        declines_library_flag: std::sync::atomic::AtomicBool,
        /// Whether the fp32 training GEMMs run as [`crate::Fp32Gemm::Fma`] ([`Gpu::set_fp32_gemm`]).
        fp32_fma: std::sync::atomic::AtomicBool,
        /// The device bytes this handle may hold ([`Gpu::set_device_cap`]); `u64::MAX` for the whole card.
        device_cap: std::sync::atomic::AtomicU64,
    }

    impl Gpu {
        fn wrap(inner: Box<dyn backend_api::Backend>, names: Arc<crate::KernelSet>) -> Gpu {
            let mem_device = Self::ambient_mem_device(inner.kind());
            Gpu::wrap_on(inner, names, mem_device)
        }

        /// [`Gpu::wrap`] for a handle whose physical card is known explicitly
        /// (`new_on`/`new_on_index`/`new_wgpu_multi`), rather than inherited
        /// from the ambient selection.
        fn wrap_on(inner: Box<dyn backend_api::Backend>, names: Arc<crate::KernelSet>, mem_device: memauth::Device) -> Gpu {
            // Per handle, once: the policy is a pure function of names + caps,
            // so `step` costs one compare against a usually-empty list.
            let upgrades = crate::upgrade::resolve(&names, &inner.caps());
            let native_upgrades = crate::native_upgrade::resolve(&names, inner.as_ref(), &upgrades);
            let native_by_kind = Self::group_by_kind(native_upgrades.iter().cloned());
            let gpu = Gpu {
                inner,
                names,
                counters: Mutex::new(Default::default()),
                cost_enabled: std::sync::atomic::AtomicBool::new(false),
                upgrades,
                native_upgrades,
                native_by_kind,
                fma_by_kind: std::sync::OnceLock::new(),
                tuned: std::sync::OnceLock::new(),
                tuned_fp8: std::sync::OnceLock::new(),
                tuned_dq: std::sync::OnceLock::new(),
                gdn_prefill: std::sync::OnceLock::new(),
                fused: Mutex::new(Vec::new()),
                mem_device,
                grants: Mutex::new(Vec::new()),
                uploaded: std::sync::atomic::AtomicU64::new(0),
                arena: Arc::new(Mutex::new(Vec::new())),
                urgent: std::sync::OnceLock::new(),
                natives: Mutex::new(Default::default()),
                native_names: Mutex::new(Default::default()),
                memo_enabled: std::sync::atomic::AtomicBool::new(false),
                memo: Mutex::new(None),
                tape: Mutex::new(None),
                taping: std::sync::atomic::AtomicBool::new(false),
                declines_library_flag: std::sync::atomic::AtomicBool::new(false),
                fp32_fma: std::sync::atomic::AtomicBool::new(false),
                device_cap: std::sync::atomic::AtomicU64::new(u64::MAX),
            };
            // A slot with several native candidates has its choice measured once per device (or read from the
            // store) before the handle is used; every other handle skips this at the cost of one scan.
            let mut slots: Vec<(usize, &'static str)> = gpu
                .native_upgrades
                .iter()
                .filter(|a| a.slow != crate::native_upgrade::FP8_KIND && !crate::native_upgrade::GROUPED_DQ_KINDS.contains(&a.slow))
                .map(|a| (a.slow, a.slot))
                .collect();
            slots.dedup();
            let _ = gpu.tuned.set(crate::native_tune::ensure(&gpu, &slots));
            gpu
        }

        /// `rows` grouped by pipeline slot, each group in the order its rows came.
        fn group_by_kind(rows: impl Iterator<Item = crate::native_upgrade::Active>) -> Vec<(usize, Vec<crate::native_upgrade::Active>)> {
            let mut grouped: Vec<(usize, Vec<crate::native_upgrade::Active>)> = Vec::new();
            for a in rows {
                match grouped.iter_mut().find(|(k, _)| *k == a.slow) {
                    Some((_, group)) => group.push(a),
                    None => grouped.push((a.slow, vec![a])),
                }
            }
            grouped
        }

        /// The native candidates resolved for this handle, for [`crate::native_tune`].
        pub(crate) fn native_rows(&self) -> &[crate::native_upgrade::Active] {
            &self.native_upgrades
        }

        /// One launch of native kernel `id` over `bufs`, bypassing the candidate choice: how the tuner times and checks each candidate.
        pub(crate) fn native_step_raw(&self, id: backend_api::NativeId, bufs: &[&DeviceBuffer], params: &[u32], blocks: u32) -> Option<Step> {
            self.be().step_native(id, bufs, params, blocks)
        }

        /// One dispatch of WGSL pipeline slot `kind` at `grid`, bypassing every native redirect: how the tuner times and
        /// checks a slot's own reference ([`crate::native_tune::REFERENCE`]).
        pub(crate) fn wgsl_step_raw(&self, kind: usize, bufs: &[&DeviceBuffer], params: &[u32], grid: crate::Dispatch) -> Step {
            let threads = self.threads_for(kind, grid);
            let (k, t) = crate::upgrade::apply(&self.upgrades, kind, Some(params), threads);
            self.be().step(k, bufs, params, t)
        }

        /// The native rows of pipeline slot `kind`, in preference order (empty for a slot with none). O(slots with
        /// native rows), a handful, whatever the number of rows on the handle.
        fn native_rows_of(&self, kind: usize) -> &[crate::native_upgrade::Active] {
            let by_kind = match self.fma_by_kind.get() {
                Some(fma) if self.fp32_fma.load(std::sync::atomic::Ordering::Relaxed) => fma,
                _ => &self.native_by_kind,
            };
            by_kind.iter().find(|(k, _)| *k == kind).map_or(&[], |(_, rows)| rows.as_slice())
        }

        /// [`Self::native_by_kind`] with the training GEMM slots' fused-multiply-add rungs ahead of their reference rows.
        fn fma_rows(&self) -> &Vec<(usize, Vec<crate::native_upgrade::Active>)> {
            self.fma_by_kind.get_or_init(|| {
                let rungs = crate::native_upgrade::resolve_ladders(&self.names, self.inner.as_ref());
                Self::group_by_kind(rungs.into_iter().chain(self.native_upgrades.iter().cloned()))
            })
        }

        fn tuned_table(&self) -> Option<&crate::native_tune::Tuned> {
            self.tuned.get().and_then(|t| t.as_deref())
        }

        /// Every tuned table this handle holds (its slots', and the FP8 linear's once prepared).
        pub(crate) fn tuned_tables(&self) -> Vec<&crate::native_tune::Tuned> {
            [self.tuned.get(), self.tuned_fp8.get(), self.tuned_dq.get()].into_iter().flatten().filter_map(|t| t.as_deref()).collect()
        }

        /// Measure (once per device and build, or read from the store) the FP8 linear's candidates before the first FP8
        /// weight is used: called when an FP8 weight is placed on the device, so the tuning never runs inside a recorded
        /// step. A handle with no FP8 candidates (a backend that cannot compile the registry, a device below their floor)
        /// does nothing.
        pub fn prepare_fp8_linear(&self) {
            self.tuned_fp8.get_or_init(|| crate::native_tune::ensure(self, &[(crate::native_upgrade::FP8_KIND, crate::native_upgrade::FP8_SLOT)]));
        }

        /// Measure (once per handle) whether this device serves the Gated DeltaNet prefill faster in the bf16 form than in the
        /// exact TF32 form ([`crate::gdn_prefill_tune`]). Called when a model with Gated DeltaNet layers is placed, so the
        /// measurement never runs inside a recorded step; until it has run (and under a forced `exact` candidate) the exact
        /// form is served.
        pub fn prepare_gdn_prefill(&self) {
            if crate::native_tune::forced_candidate(crate::gdn_prefill_tune::SLOT).is_none() {
                self.gdn_prefill.get_or_init(|| crate::gdn_prefill_tune::choose(self));
            }
        }

        /// The measured choice of the Gated DeltaNet prefill form, if [`Self::prepare_gdn_prefill`] has run.
        pub fn gdn_prefill_choice(&self) -> Option<crate::gdn_prefill_tune::Choice> {
            self.gdn_prefill.get().copied()
        }

        /// Measure (once per device and build, or read from the store) the stored-bank grouped expert GEMMs' candidates
        /// ([`crate::GROUPED_DQ_SLOTS`]) before the first such product: called when an expert bank held as stored is placed on
        /// the device, so the tuning never runs inside a recorded step. A handle without the slots does nothing.
        pub fn prepare_grouped_dq(&self) {
            self.tuned_dq.get_or_init(|| {
                let slots: Vec<(usize, &'static str)> = (0..2).map(|d| (crate::native_upgrade::GROUPED_DQ_KINDS[d], crate::native_upgrade::GROUPED_DQ_SLOTS[d])).collect();
                crate::native_tune::ensure(self, &slots)
            });
        }

        /// Whether this handle has native candidates for the stored-bank grouped GEMM `dir` (0 the forward, 1 the input
        /// gradient) over `bank` at all.
        pub fn has_grouped_dq(&self, dir: usize, bank: crate::StoredBank) -> bool {
            let probe = crate::grouped_dq_params(128, 32, 1, 1, bank, false);
            self.native_rows_of(crate::native_upgrade::GROUPED_DQ_KINDS[dir]).iter().any(|a| (a.serves)(&probe))
        }

        /// The step of a grouped expert GEMM over a bank held as stored ([`crate::GROUPED_DQ_SLOTS`]`[dir]`) on the candidate the
        /// tuned table names for the shape class: `bufs` are the bf16 rows (x for the forward, dy for the input gradient), the
        /// bank's codes and scales, the f32 output and the grouped tables (row start, row count, first tile), `offsets` their
        /// windows, `params` [`crate::grouped_dq_params`]. With the name the backend times it under. `None` when no candidate
        /// serves the dispatch or the table measured the portable path faster for its class
        /// ([`crate::native_tune::PORTABLE`]): the caller decodes the bank and runs the tensor-core grouped slot.
        pub fn grouped_dq_step(&self, dir: usize, bufs: &[&DeviceBuffer], offsets: &[(u64, u64)], params: &[u32]) -> Option<(Step, &'static str)> {
            let tuned = self.tuned_dq.get().and_then(|t| t.as_deref());
            let kind = crate::native_upgrade::GROUPED_DQ_KINDS[dir];
            let a = crate::native_upgrade::serving(self.native_rows_of(kind), kind, params, tuned, Some(offsets), None, true)?;
            let step = self.be().step_native_sliced(a.id, bufs, offsets, params, (a.blocks)(params, a.tile))?;
            Some((step, a.reported))
        }

        /// Whether this handle has native candidates for the FP8 linear at all.
        pub fn has_fp8_linear(&self) -> bool {
            self.native_upgrades.iter().any(|a| a.slow == crate::native_upgrade::FP8_KIND)
        }

        /// The step for an FP8-weight linear (E4M3 bytes with a block scale) on the candidate the tuned table names for the
        /// shape class, among those that serve the weight's scale block: `bufs` are the bf16 activation rows, the weight
        /// bytes, the block scales and the output (`offsets` their windows), `params` is [`crate::fp8_params`]
        /// (`[m, k/4, n, 0, bn, bk]`). With the name the backend times it under. `None`
        /// when no candidate serves the dispatch (a shape outside every candidate, a binding off their alignment) or the tuned
        /// table measured the portable path faster for the class ([`crate::native_tune::PORTABLE`]): the caller keeps the tile
        /// decode. `out` is the element type of the output binding: with
        /// [`crate::ActPrecision::Bf16`] the chosen candidate's bf16-output twin writes `[m, n]` bf16 rows (the output window
        /// counted in words of two elements), and `None` also means the chosen candidate has no twin.
        pub fn fp8_linear_step(&self, act: crate::Fp8Act, out: crate::ActPrecision, bufs: &[&DeviceBuffer], offsets: &[(u64, u64)], params: &[u32]) -> Option<(Step, &'static str)> {
            let tuned = self.tuned_fp8.get().and_then(|t| t.as_deref());
            let form = match act {
                crate::Fp8Act::Bf16 => crate::native_upgrade::ActFormat::Bf16,
                crate::Fp8Act::E4m3 => crate::native_upgrade::ActFormat::Fp8Group128,
            };
            let rows = self.native_rows_of(crate::native_upgrade::FP8_KIND);
            let mut a = crate::native_upgrade::serving(rows, crate::native_upgrade::FP8_KIND, params, tuned, Some(offsets), Some(form), true)?;
            if out == crate::ActPrecision::Bf16 {
                // The candidate the tuned table names for this class, in its bf16-output form; a candidate without one (the
                // streaming GEMVs of the decode regime, whose outputs are small) leaves the product to the f32 output.
                let twin = crate::native_upgrade::fp8_bf16_out_twin(a.kernel)?;
                let mut asked = params.to_vec();
                *asked.get_mut(3)? = crate::native_upgrade::FP8_OUT_BF16;
                a = rows.iter().find(|t| t.kernel == twin && (t.serves)(&asked) && offsets.iter().all(|&(off, _)| off % t.align_words == 0))?;
            }
            let step = self.be().step_native_sliced(a.id, bufs, offsets, params, (a.blocks)(params, a.tile))?;
            Some((step, a.reported))
        }

        /// The activation form the candidate this device's tuned table names for an FP8-weight linear (`params` =
        /// [`crate::fp8_params`]) reads, or `None` when no candidate serves the shape: the caller prepares that form (the bf16
        /// rows, or the E4M3 rows with their scales) and hands it to [`Self::fp8_linear_step`]. Also `None` where the tuned table
        /// names the portable path for the class: the caller then runs that path (the tile decode).
        pub fn fp8_linear_act(&self, params: &[u32]) -> Option<crate::Fp8Act> {
            let tuned = self.tuned_fp8.get().and_then(|t| t.as_deref());
            let a = crate::native_upgrade::serving(self.native_rows_of(crate::native_upgrade::FP8_KIND), crate::native_upgrade::FP8_KIND, params, tuned, None, None, true)?;
            Some(match a.input.act {
                crate::native_upgrade::ActFormat::Fp8Group128 => crate::Fp8Act::E4m3,
                _ => crate::Fp8Act::Bf16,
            })
        }

        /// The memory device a handle on this backend, on this thread, is
        /// charged against. The CPU backend's bytes are host RAM; everything
        /// else lands on the canonically-indexed card the ambient selection
        /// resolves to (index 0 when nothing is selected, matching
        /// `selected_device`'s own fallback).
        /// The backend work issued now goes to: the urgent handle inside
        /// [`crate::lane::urgent`] where the device has one, this handle's own
        /// otherwise.
        fn be(&self) -> &dyn backend_api::Backend {
            if crate::lane::current() == crate::lane::Lane::Urgent {
                if let Some(urgent) = self.urgent.get_or_init(|| self.inner.share_urgent()).as_deref() {
                    return urgent;
                }
            }
            self.inner.as_ref()
        }

        /// Whether this device can run work ahead of other work: a backend
        /// that can, work issued in [`crate::lane::urgent`] goes to a stream
        /// of its own; one that cannot runs it in order with everything else.
        pub fn has_urgent_lane(&self) -> bool {
            self.urgent.get_or_init(|| self.inner.share_urgent()).is_some()
        }

        /// Whether everything this handle submitted in the current lane has
        /// finished, without waiting where the backend can tell (see
        /// `backend_api::Backend::is_idle`).
        pub fn is_idle(&self) -> bool {
            self.be().is_idle()
        }

        fn ambient_mem_device(kind: &str) -> memauth::Device {
            match kind {
                "cpu" => memauth::Device::Cpu,
                _ => memauth::Device::Gpu(crate::devices::current_gpu().unwrap_or(0)),
            }
        }

        fn kernel_names(kernels: &[(&str, &str)]) -> Arc<crate::KernelSet> {
            Arc::new(crate::KernelSet::new(kernels))
        }

        /// The caller's kernel list with any drop-in fast variants **appended**
        /// (see [`crate::upgrade`]). Every constructor funnels through this, so
        /// a model inherits the faster kernel by registering the slow one -
        /// which is what `crates/vae` did not get when `gn_stats` was fixed
        /// for DIAMOND.
        /// Returns a borrowed view when there is nothing to add.
        /// `cpu_jit` says whether the handle being built will run on
        /// `backend-cpu`'s WGSL JIT, so GPU-only fast variants are not appended
        /// to a kernel set that backend would only have to skip (and warn
        /// about) - it can never dispatch them, since it reports
        /// `workgroup_reductions: false`.
        fn expanded<'a>(kernels: &'a [(&'a str, &'a str)], cpu_jit: bool) -> std::borrow::Cow<'a, [(&'a str, &'a str)]> {
            let out = match crate::upgrade::expand(kernels, cpu_jit) {
                Some(v) => std::borrow::Cow::Owned(v),
                None => std::borrow::Cow::Borrowed(kernels),
            };
            out
        }
        /// Build the default backend (see [`set_default_backend`] and [`crate::devices::ambient_compute_set`]).
        /// Vulkan falls back to wgpu when no Vulkan device/ICD is present, so the
        /// build stays usable everywhere.
        ///
        /// GPU placement is ambient, resolved through the canonical device
        /// registry: a scoped [`crate::devices::with_gpu`] selection, else the
        /// `--device gpu<i>` pin, else canonical card 0. Explicit placement uses [`Gpu::new_on`].
        pub fn new(kernels: &[(&str, &str)]) -> Gpu {
            register_builtins();
            let mut name = resolve_backend_name();
            if builds_on_software_adapter() {
                return Self::new_software(kernels);
            }
            // No preference was expressed AND the installed placement policy
            // says no card can hold anything right now: build on the host tier
            // rather than on card 0. `selected_device()` returns `None` in
            // that case, which the wgpu arm below would otherwise read as "no
            // physical card, use the backend's own default" - i.e. a GPU
            // anyway. Announced once: automatic degradation must never be
            // silent, since the whole run is about to be much slower.
            if degrades_to_host_tier(name) {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    eprintln!("brain: no GPU has room right now; building on the CPU backend (slower, and it will return to the GPU once VRAM frees)");
                });
                name = "cpu";
            }
            let name = name;
            let kernels = &Self::expanded(kernels, name == "cpu");
            let inner: Box<dyn backend_api::Backend> = match name {
                "wgpu" => Self::build_wgpu(kernels, crate::devices::selected_device()),
                "vulkan" => {
                    let dev = crate::devices::selected_device();
                    let built = match dev {
                        Some(d) => backend_vulkan::VulkanBackend::try_new_on(kernels, &d.identity),
                        None => backend_vulkan::VulkanBackend::try_new(kernels),
                    };
                    match built {
                        Ok(b) => Box::new(b),
                        Err(e) => {
                            eprintln!("brain: Vulkan backend unavailable ({e}); falling back to wgpu");
                            Self::build_wgpu(kernels, dev)
                        }
                    }
                }
                "cuda" => Self::build_cuda(kernels, crate::devices::selected_device()),
                _ => match backend_api::create_backend(name, kernels) {
                    Ok(inner) => inner,
                    Err(e) => panic!("failed to build backend '{name}': {e}"),
                },
            };
            record_caps(inner.as_ref());
            Gpu::wrap(inner, Self::kernel_names(kernels))
        }

        /// Build on the software Vulkan adapter `--device software` selected,
        /// announced loudly once: nothing measured on it is a GPU number, and
        /// it never touches a physical card. Panics when the machine has no
        /// such adapter, since a silent fall-back would defeat the request.
        fn new_software(kernels: &[(&str, &str)]) -> Gpu {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                eprintln!(
                    "brain: WARNING: --device software runs on a SOFTWARE Vulkan adapter (CPU); \
                     for kernel validation only, no timing from it is a GPU number"
                );
            });
            let kernels = &Self::expanded(kernels, false);
            let inner: Box<dyn backend_api::Backend> = match backend_wgpu::WgpuBackend::new_software(kernels) {
                Ok(b) => Box::new(b),
                Err(e) => panic!("brain: --device software was requested but cannot be built: {e}"),
            };
            record_caps(inner.as_ref());
            // Host memory, not a card's ceiling: the adapter is the CPU.
            Gpu::wrap_on(inner, Self::kernel_names(kernels), memauth::Device::Cpu)
        }

        /// An explicitly selected `cuda` backend, on `dev` when a card was
        /// pinned and on whatever the driver exposes first otherwise.
        ///
        /// Failure PANICS naming the reason rather than falling through to
        /// wgpu: an explicitly requested backend is a hard contract, and a
        /// silent demotion is exactly what makes a run's real backend
        /// undiscoverable afterwards. The reason carried through is the
        /// driver's own - no such library, `cuInit` refusing, no device, a
        /// missing entry point - so the message says what is actually wrong
        /// rather than merely that something failed.
        fn build_cuda(
            kernels: &[(&str, &str)],
            dev: Option<&crate::devices::DeviceId>,
        ) -> Box<dyn backend_api::Backend> {
            let built = match dev {
                Some(d) => backend_cuda::CudaBackend::try_new_on(kernels, &d.identity),
                None => backend_cuda::CudaBackend::try_new(kernels),
            };
            match built {
                Ok(b) => Box::new(b),
                Err(e) => panic!(
                    "brain: the CUDA backend was requested explicitly and could not be built: {e}. \
                     brain will not silently substitute another backend - re-run with \
                     --backend wgpu, vulkan or cpu if that is what you want."
                ),
            }
        }

        /// wgpu backend on `dev` (identity-matched) or wgpu's own default when
        /// no physical card exists (the software-rasteriser fallback).
        fn build_wgpu(
            kernels: &[(&str, &str)],
            dev: Option<&crate::devices::DeviceId>,
        ) -> Box<dyn backend_api::Backend> {
            Box::new(match dev {
                Some(d) => backend_wgpu::WgpuBackend::new_on(kernels, &d.identity),
                None => backend_wgpu::WgpuBackend::new(kernels),
            })
        }

        /// Build on the specific physical card `dev` - explicit placement, no
        /// ambient/env input consulted. Respects the selected backend *class*:
        /// under `--device cpu` this still builds the CPU
        /// backend (there is one CPU; the card is moot), so device-plumbing
        /// call sites work unchanged on CPU-only runs.
        pub fn new_on(dev: &crate::devices::DeviceId, kernels: &[(&str, &str)]) -> Gpu {
            register_builtins();
            let backend = resolve_backend_name();
            let kernels = &Self::expanded(kernels, backend == "cpu");
            let inner: Box<dyn backend_api::Backend> = match backend {
                "cpu" => Box::new(backend_cpu::CpuBackend::new(kernels)),
                "vulkan" => match backend_vulkan::VulkanBackend::try_new_on(kernels, &dev.identity) {
                    Ok(b) => Box::new(b),
                    Err(e) => {
                        eprintln!("brain: Vulkan backend unavailable ({e}); falling back to wgpu");
                        Box::new(backend_wgpu::WgpuBackend::new_on(kernels, &dev.identity))
                    }
                },
                "cuda" => Self::build_cuda(kernels, Some(dev)),
                _ => Box::new(backend_wgpu::WgpuBackend::new_on(kernels, &dev.identity)),
            };
            record_caps(inner.as_ref());
            // Explicit placement, so the ceiling charges the card the caller
            // named - not whatever the ambient selection happens to be.
            let mem = match inner.kind() {
                "cpu" => memauth::Device::Cpu,
                _ => memauth::Device::Gpu(dev.index),
            };
            Gpu::wrap_on(inner, Self::kernel_names(kernels), mem)
        }

        /// [`Gpu::new_on`] by canonical index - the common call shape where the
        /// index came from a `Shard`, `residency::Device::Gpu(i)`, or a parsed
        /// user string. Errors on an out-of-range index when the machine has
        /// cards; on a GPU-less box it falls back to [`Gpu::new`] (the CPU or
        /// software path - placement is moot there).
        pub fn new_on_index(index: u32, kernels: &[(&str, &str)]) -> Result<Gpu, String> {
            if crate::devices::gpus().is_empty() {
                return Ok(Gpu::new(kernels));
            }
            Ok(Gpu::new_on(crate::devices::device(index)?, kernels))
        }

        /// Build a handle for an optional, caller-supplied device token - the
        /// ONE mapping from "the `--device`-shaped string a CLI flag, a
        /// `Shard`, or a config handed me" to a `Gpu`.
        ///
        /// `None` means *do not override*: it is exactly [`Gpu::new`], so the
        /// ambient `--device` selection still decides. A
        /// `Some(_)` token overrides that selection for this handle only.
        ///
        /// | token | handle |
        /// |---|---|
        /// | `cpu` | [`Gpu::new_cpu`] |
        /// | `gpu` | [`Gpu::new_gpu`] |
        /// | `wgpu` | [`Gpu::new_wgpu`] |
        /// | `gpu<i>` | [`Gpu::new_on_index`] - that physical card |
        /// | anything else | what [`crate::devices::open_target`] resolves it to: the thread's own card when the token names it, else its lowest-numbered card, the CPU, or the software adapter the process runs - a token it refuses panics, naming it |
        ///
        /// The `gpu<i>` arm is the reason this is shared rather than
        /// re-written per crate: seventeen private copies of this match
        /// existed across `vae`/`diamond`/`s3dit`/`wan`/`gemma4`/`ltxv`, and
        /// every one of them fell an indexed card through to the ambient arm -
        /// so a caller asking for the second card silently got the first, and
        /// no two-card placement was expressible. Out-of-range indices panic
        /// with the offending token rather than clamping (AGENTS.md: "Out-of-
        /// range indices are errors, never silent clamps").
        pub fn open(device: Option<&str>, kernels: &[(&str, &str)]) -> Gpu {
            match device {
                Some("cpu") => Gpu::new_cpu(kernels),
                Some("gpu") => Gpu::new_gpu(kernels),
                Some("wgpu") => Gpu::new_wgpu(kernels),
                Some(tok) => match tok.strip_prefix("gpu").and_then(|i| i.parse::<u32>().ok()) {
                    Some(index) => Gpu::new_on_index(index, kernels)
                        .unwrap_or_else(|e| panic!("device '{tok}': {e}")),
                    None => {
                        use crate::devices::{open_target, OpenTarget};
                        match open_target(tok, &crate::devices::Inventory::probe(), crate::devices::ambient_compute_set(), crate::devices::current_gpu()).unwrap_or_else(|e| panic!("{e}")) {
                            OpenTarget::Cpu => Gpu::new_cpu(kernels),
                            OpenTarget::Card(index) => Gpu::new_on_index(index, kernels).unwrap_or_else(|e| panic!("device '{tok}': {e}")),
                            OpenTarget::Ambient => Gpu::new(kernels),
                        }
                    }
                },
                None => Gpu::new(kernels),
            }
        }

        /// A second handle onto **this** device: same adapter, queue and compiled
        /// pipelines, its own command stream.
        ///
        /// Building a device costs seconds (device init + one shader compile per
        /// kernel), and several concurrent devices on one card are hostile to the
        /// driver. A process that needs many `Gpu`s - a server running several
        /// models, a test binary - should build one and `share()` it, rather than
        /// calling `new()` per model. Sharing is explicit so the number of real
        /// devices stays answerable by reading the code.
        ///
        /// Only the wgpu backend can share today; other backends fall back to
        /// building a fresh device, which is correct, just not free.
        pub fn share(&self) -> Gpu {
            match self.inner.share() {
                // The same physical device, so the same memory pool: a shared
                // handle must charge where its parent charges, never re-resolve
                // the ambient selection (which may have moved on).
                Some(inner) => self.inheriting_arithmetic(Gpu::wrap_on(inner, self.names.clone(), self.mem_device)),
                None => panic!(
                    "this backend cannot share a device; build a new Gpu instead"
                ),
            }
        }

        /// `shared` with the fp32 GEMM arithmetic this handle has now ([`Self::set_fp32_gemm`]): the handles a model
        /// makes of its own device (the op façade, the adapter runtime) run the products it does.
        fn inheriting_arithmetic(&self, shared: Gpu) -> Gpu {
            shared.set_fp32_gemm(self.fp32_gemm());
            shared
        }

        /// [`Gpu::share`], drawing its [`Self::storage`] from THIS handle's scratch arenas: while a
        /// [`Self::scratch_scope`] is open on this handle, on this thread's lane, the shared handle's allocations
        /// take their place in the scope's replayed sequence instead of reaching the driver.
        ///
        /// For a helper that records into a pass of this handle - an op façade (`model::ops::Ops`) whose
        /// quantised activations and product temporaries are part of a block forward run inside the block's
        /// scope - on the same thread. A handle another thread runs its own scopes on takes [`Self::share`]: a
        /// lane holds one open scope at a time.
        pub fn share_scratch(&self) -> Gpu {
            let mut gpu = self.share();
            gpu.arena = self.arena.clone();
            gpu
        }

        /// [`Gpu::share`] when the backend supports it, else a fresh build of
        /// `kernels` - for callers that must work on every backend (the CPU JIT
        /// has no shareable device; building fresh there is cheap and correct).
        pub fn share_or_new(&self, kernels: &[(&str, &str)]) -> Gpu {
            match self.inner.share() {
                Some(inner) => self.inheriting_arithmetic(Gpu::wrap_on(inner, self.names.clone(), self.mem_device)),
                None => self.fresh_like(kernels),
            }
        }

        /// A fresh handle for `kernels` on this handle's backend, for a backend whose device cannot be shared (the CPU
        /// JIT compiles per kernel set). Never the ambient backend: a CPU handle's sibling built by [`Gpu::new`] landed
        /// on CUDA under a CUDA ambient set, so a model built "on the CPU" from it ran on a card.
        fn fresh_like(&self, kernels: &[(&str, &str)]) -> Gpu {
            match self.kind() {
                "cpu" => Gpu::new_cpu(kernels),
                _ => Gpu::new(kernels),
            }
        }

        /// A `Gpu` for a **different kernel set** on the **same device** - how a
        /// process holds many models on one card. Backends without a shareable
        /// device (the CPU JIT compiles per kernel set anyway) just build fresh,
        /// which is correct and cheap there.
        pub fn new_like(&self, kernels: &[(&str, &str)]) -> Gpu {
            let kernels = &Self::expanded(kernels, self.kind() == "cpu");
            match self.inner.new_like(kernels) {
                Some(inner) => Gpu::wrap_on(inner, Self::kernel_names(kernels), self.mem_device),
                None => self.fresh_like(kernels),
            }
        }

        /// Which backend this handle executes on: `"wgpu" | "cpu" | "vulkan"`.
        pub fn kind(&self) -> &'static str {
            self.inner.kind()
        }

        /// Stable identity of the PHYSICAL card this handle runs on - see
        /// `backend_api::GpuIdentity`. `None` where the backend has not been
        /// wired to expose one (today: everything except `backend-wgpu` and
        /// `backend-cuda`), in which case a per-device consumer must treat every handle on that
        /// backend as one shared device - the same process-wide,
        /// first-device-wins behaviour every backend had before this existed.
        pub fn identity(&self) -> Option<backend_api::GpuIdentity> {
            self.inner.identity()
        }

        /// Whether this handle's device was granted the WGSL `enable f16;`
        /// native-compute extension - availability only, never a speed claim
        /// (see `backend_api::Backend::supports_native_f16`'s own doc for why
        /// a caller MUST check this before compiling `enable f16;` source, and
        /// `crate::provider::native_f16` for the one production consumer,
        /// M8.7).
        pub fn supports_native_f16(&self) -> bool {
            self.inner.supports_native_f16()
        }

        /// What this device can actually do - class, limits, numeric tiers.
        /// Cached at backend construction; reading it is free.
        ///
        /// The two roofline fields are overlaid from whatever
        /// [`crate::roof`] has already *measured* - reading caps never has the
        /// side effect of running probe kernels, so they stay `None` until a
        /// caller asks for them with `roof::ensure`. An unknown capability is
        /// never assumed present.
        pub fn caps(&self) -> backend_api::DeviceCaps {
            let mut c = self.inner.caps();
            if let Some(r) = crate::roof::known(self.kind(), self.identity().as_ref()) {
                c.peak_gflops = Some(r.gflops);
                c.peak_bandwidth_gbs = Some(r.gbs);
            }
            c
        }

        /// Turn per-kernel DEVICE timing on/off; `false` = this backend cannot
        /// time kernels. See [`Self::kernel_times`].
        pub fn set_kernel_timing(&self, on: bool) -> bool {
            self.inner.set_kernel_timing(on)
        }

        /// Per-kernel accumulated DEVICE time since the last reset, as
        /// `(kernel, ms, calls)`. `None` where the backend cannot time kernels.
        ///
        /// This is the ONLY honest source for attributing time BETWEEN kernels.
        /// Host wall-clock around a drained slice measures launch + execute +
        /// fence, whose floor is roughly constant and therefore inflates small
        /// kernels in inverse proportion to their size - by more than an order
        /// of magnitude, measured, enough to invert a ranking.
        pub fn kernel_times(&self) -> Option<Vec<(String, f64, u64)>> {
            self.inner.kernel_times()
        }

        /// Zero the per-kernel accumulators.
        pub fn reset_kernel_times(&self) {
            self.inner.reset_kernel_times()
        }

        /// Device-op accounting for this handle (submits/dispatches/readbacks)
        /// since creation. `None` where the backend does not count - report
        /// null, never zero.
        pub fn stats(&self) -> Option<backend_api::DeviceStats> {
            self.inner.stats()
        }

        /// The host-call totals (driver allocations, kernel launches, graph replays, ...) of this handle together
        /// with the handles shared from it and the one it was shared from ([`backend_api::CallTotals`]): what a model
        /// built on this handle cost the host, whatever other handles of the process do meanwhile. `None` where the
        /// backend does not count them.
        pub fn call_totals(&self) -> Option<backend_api::CallTotals> {
            self.inner.call_totals()
        }

        /// The driver objects (allocations, streams, modules, graphs, ...) this handle, the handles shared from it and
        /// the one it was shared from hold ([`backend_api::LiveResources`]), as a reader that outlives them: a model's
        /// leak check takes it from the model's handle, drops the model and the handle, and expects it to read zero
        /// of everything, whatever other handles of the process hold meanwhile. `None` where the backend does not
        /// count them.
        pub fn live_tally(&self) -> Option<backend_api::LiveTally> {
            self.inner.live_tally()
        }

        /// Print the per-kernel `--kernel-profile` table now - the resident-model
        /// escape hatch for a profile that otherwise only prints at drop.
        pub fn dump_profile(&self) {
            self.inner.dump_profile()
        }

        /// A weak handle for pools/fixtures - see [`WeakGpu`]. `None` when the
        /// backend has no shared state to weakly reference.
        pub fn downgrade(&self) -> Option<WeakGpu> {
            self.inner.downgrade().map(|weak| WeakGpu { weak, names: self.names.clone(), mem_device: self.mem_device })
        }

        /// Run `f` with the CPU backend's parallel loops confined to `threads`
        /// threads (see `backend_cpu::par::with_threads`): for a tiny model, whose
        /// kernels cost less than waking a pool sized for a large one.
        pub fn with_cpu_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
            backend_cpu::par::with_threads(threads, f)
        }

        /// Build on the native CPU backend regardless of the default selection.
        pub fn new_cpu(kernels: &[(&str, &str)]) -> Gpu {
            let kernels = &Self::expanded(kernels, true);
            let inner: Box<dyn backend_api::Backend> =
                Box::new(backend_cpu::CpuBackend::new(kernels));
            record_caps(inner.as_ref());
            Gpu::wrap(inner, Self::kernel_names(kernels))
        }

        /// A real GPU, on whichever API this machine drives its cards with:
        /// wgpu where Vulkan or wgpu enumerates them (the historical choice),
        /// CUDA where CUDA is the only API that does - a driver-only machine
        /// with no Vulkan ICD and no wgpu adapter. For the code that wants "the
        /// GPU", not a particular backend; [`Gpu::new_wgpu`] stays for the code
        /// (and the tests) that mean wgpu specifically. Placement is ambient,
        /// like [`Gpu::new`].
        pub fn new_gpu(kernels: &[(&str, &str)]) -> Gpu {
            match crate::devices::registry().source() {
                "cuda" => {
                    let kernels = &Self::expanded(kernels, false);
                    let inner = Self::build_cuda(kernels, crate::devices::selected_device());
                    record_caps(inner.as_ref());
                    Gpu::wrap(inner, Self::kernel_names(kernels))
                }
                _ => Self::new_wgpu(kernels),
            }
        }

        /// Build on the wgpu backend regardless of the default selection.
        /// Placement is ambient (registry-resolved), like [`Gpu::new`].
        pub fn new_wgpu(kernels: &[(&str, &str)]) -> Gpu {
            let kernels = &Self::expanded(kernels, false);
            let inner = Self::build_wgpu(kernels, crate::devices::selected_device());
            record_caps(inner.as_ref());
            Gpu::wrap(inner, Self::kernel_names(kernels))
        }

        /// Build `count` wgpu devices on DISTINCT physical GPUs - canonical
        /// cards `0..count`, each selected by identity through the registry
        /// (identity matching is what makes repeated builds collision-free;
        /// position-indexed enumeration was observed to reorder between calls).
        /// GPU-less boxes fall back to the single-enumeration position path so
        /// its "need N GPUs" assertion still reports honestly.
        #[cfg(not(target_arch = "wasm32"))]
        pub fn new_wgpu_multi(kernels: &[(&str, &str)], count: usize) -> Vec<Gpu> {
            let kernels = &Self::expanded(kernels, false);
            let names = Self::kernel_names(kernels);
            let devs = crate::devices::gpus();
            if devs.len() >= count {
                return devs[..count]
                    .iter()
                    .map(|d| {
                        let inner: Box<dyn backend_api::Backend> =
                            Box::new(backend_wgpu::WgpuBackend::new_on(kernels, &d.identity));
                        record_caps(inner.as_ref());
                        Gpu::wrap_on(inner, names.clone(), memauth::Device::Gpu(d.index))
                    })
                    .collect();
            }
            backend_wgpu::WgpuBackend::new_multi(kernels, count)
                .into_iter()
                .map(|b| Gpu::wrap(Box::new(b), names.clone()))
                .collect()
        }

        /// Build on the native Vulkan backend, or `Err` if no Vulkan device is present.
        pub fn try_new_vulkan(kernels: &[(&str, &str)]) -> Result<Gpu, String> {
            let kernels = &Self::expanded(kernels, false);
            backend_vulkan::VulkanBackend::try_new(kernels)
                .map(|g| Gpu::wrap(Box::new(g), Self::kernel_names(kernels)))
        }

        /// Build on the native CUDA backend, or `Err` naming why this box
        /// cannot: no `libcuda.so.1`, `cuInit` refusing, no device at that
        /// ordinal, or a driver missing an execution entry point.
        ///
        /// `Err` is an ordinary, expected outcome - most machines are not
        /// NVIDIA machines - so a caller that wants CUDA *or nothing* uses
        /// this, while a caller that asked for it on the command line goes
        /// through [`Gpu::new`], which turns the same failure into a hard
        /// error rather than a silent demotion.
        ///
        /// `Ok` does NOT mean a kernel can be compiled. NVRTC ships with the
        /// toolkit rather than the driver, and this backend compiles on first
        /// dispatch of each kernel, so a box with a driver and no toolkit gets
        /// a handle here and fails at the first `step` that needs one - named,
        /// not silently.
        ///
        /// On a machine with cards, it opens only a card the selection names. A selection with no card in it (`cpu`,
        /// or a placement policy that chose the host) is refused, naming the selection: "no card selected" used to
        /// open CUDA ordinal 0, the first card of the machine, which on a shared node is another job's.
        pub fn try_new_cuda(kernels: &[(&str, &str)]) -> Result<Gpu, String> {
            let cards = crate::devices::gpus();
            let names_no_card = crate::devices::ambient_compute_set().gpus.is_empty();
            let selected = if names_no_card { None } else { crate::devices::selected_device() };
            if !cards.is_empty() && selected.is_none() {
                return Err(format!(
                    "the device selection names no GPU card (this machine has {}): select one with --device gpuN instead of opening the first card",
                    cards.len()
                ));
            }
            let kernels = &Self::expanded(kernels, false);
            let (identity, mem_device) = Self::cuda_target(selected);
            let inner = match &identity {
                Some(id) => backend_cuda::CudaBackend::try_new_on(kernels, id)?,
                None => backend_cuda::CudaBackend::try_new(kernels)?,
            };
            record_caps(&inner);
            Ok(Gpu::wrap_on(Box::new(inner), Self::kernel_names(kernels), mem_device))
        }

        /// Which physical card a CUDA handle opens for the ambient selection, and
        /// which memory pool its allocations are charged to.
        ///
        /// The two must name the same card: a handle opened on CUDA ordinal 0 and
        /// charged to the ambient `gpu1` spent one card's memory against the
        /// other card's ceiling. With a registry card selected the handle opens
        /// THAT card by identity and is charged to its canonical index; with none
        /// (no enumerated card) it opens ordinal 0 and is charged to `gpu0`.
        pub(crate) fn cuda_target(selected: Option<&crate::devices::DeviceId>) -> (Option<backend_api::GpuIdentity>, memauth::Device) {
            match selected {
                Some(d) => (Some(d.identity.clone()), memauth::Device::Gpu(d.index)),
                None => (None, memauth::Device::Gpu(0)),
            }
        }

        // ---- allocation, and the process-wide ceiling it is charged to -----
        //
        // These four are the one place essentially every model crate reaches
        // device memory, which is why `--limit-vram-total`/`--limit-ram-total`
        // are enforced HERE and nowhere else: a new model inherits the ceiling
        // by allocating the way every other model already does, with nothing
        // to remember and nothing to copy.
        //
        // Each `bytes` figure is the backend's own sizing formula for that
        // call (see `backend-wgpu`'s `storage`/`uniform_dynamic`), so the
        // charge matches what is really reserved rather than the caller's
        // logical element count. A backend that pads differently is off by its
        // own padding, which is why the doc says best-effort.

        /// Which memory pool this handle's allocations are charged to.
        pub fn memory_device(&self) -> memauth::Device {
            self.mem_device
        }

        /// The card this handle's allocations live on; `None` for a handle whose memory is the host's (the CPU
        /// backend) or an NPU's.
        pub fn card(&self) -> Option<u32> {
            match self.mem_device {
                memauth::Device::Gpu(i) => Some(i),
                _ => None,
            }
        }

        /// Bytes this handle currently holds against the process-wide ceiling.
        /// Always 0 when no ceiling is set (nothing is charged at all).
        pub fn charged_bytes(&self) -> u64 {
            self.grants.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|g| g.bytes()).sum()
        }

        /// Keep `grant` for as long as the memory it covers can be alive: to the end of the enclosing
        /// [`with_transient_charges`] scope on this thread, else for this handle's lifetime.
        fn hold(&self, grant: memauth::Grant) {
            let grant = TRANSIENT_GRANTS.with(|t| match t.borrow_mut().as_mut() {
                Some(scope) => {
                    scope.push(grant);
                    None
                }
                None => Some(grant),
            });
            if let Some(grant) = grant {
                self.grants.lock().unwrap_or_else(|e| e.into_inner()).push(grant);
            }
        }

        /// Claim `bytes` against the ceiling, keeping the grant alive for this
        /// handle's lifetime. `Ok(())` immediately - one relaxed atomic load,
        /// no lock, no allocation - when no ceiling is published, which is the
        /// case for every run that does not pass the flags.
        #[inline]
        fn try_charge(&self, tag: &'static str, bytes: u64) -> Result<(), memauth::Denied> {
            self.check_device_cap(tag, bytes);
            let Some(auth) = memauth::authority() else { return Ok(()) };
            self.hold(auth.request(self.mem_device, bytes, tag)?);
            Ok(())
        }

        /// What the driver says about sharing memory between host and device -
        /// see `backend_api::PlacementFacts`. Asked once when the backend was
        /// built; `PlacementFacts::NONE` on a backend that asks nothing.
        pub fn placement_facts(&self) -> backend_api::PlacementFacts {
            self.inner.placement_facts()
        }

        /// A zero-filled buffer under an explicit placement policy.
        ///
        /// `AllocPolicy::Device` is the ordinary [`Self::buffer`]. `Managed` and
        /// `System` are opt-in for data that is touched rarely, is larger than the
        /// card or is shared with the host: nothing in the engine selects them for
        /// model weights or hot buffers, and a device that cannot honour one
        /// refuses it here instead of allocating on the card. The bytes are
        /// charged to the pool that holds them (see [`Self::placed_pool`]), and a
        /// denial is returned as the message the infallible methods panic with.
        pub fn try_alloc_placed(&self, label: &str, size: u64, policy: backend_api::AllocPolicy) -> Result<DeviceBuffer, String> {
            if !self.inner.placement_facts().supports(policy) {
                return Err(format!("the {} backend on this device cannot make a {policy:?} allocation", self.inner.kind()));
            }
            let pool = self.placed_pool(policy);
            if let Some(auth) = memauth::authority() {
                // Managed pages may sit in either tier, so they take the card's
                // pool and, only where the process opted in to a coherent tier,
                // spill into host memory. System memory is the host's. Without
                // the opt-in both are charged exactly as before tiers existed.
                let tier = match policy {
                    backend_api::AllocPolicy::Managed => memauth::TierPolicy::AllowCoherentSpill,
                    _ => memauth::TierPolicy::DeviceOnly,
                };
                self.hold(auth.request_tiered(pool, size, "placed", tier).map_err(|d| memauth::denial_message(pool, "placed", size, d))?);
            }
            self.be().alloc_placed(label, size, policy)
        }

        /// The granule of this device's sparse buffers ([`Self::try_alloc_sparse`]), or `None` when the backend has none.
        pub fn sparse_granule(&self) -> Option<u64> {
            self.inner.sparse_granule()
        }

        /// A sparse buffer of `bytes`: an address range with no memory behind it until [`Self::back_sparse`] attaches
        /// some to granules of it (`backend_api::Backend::alloc_sparse` has the contract). `charged` is what this
        /// buffer adds to the process ceiling, if one is published: the share of the device's memory the caller
        /// plans to back it with, since several sparse buffers draw on the same memory and the ceiling counts it once.
        pub fn try_alloc_sparse(&self, label: &str, bytes: u64, charged: u64) -> Result<DeviceBuffer, String> {
            self.try_charge("sparse", charged).map_err(|d| memauth::denial_message(self.mem_device, "sparse", charged, d))?;
            self.be().alloc_sparse(label, bytes)
        }

        /// Attach memory to the granules `first .. first + count` of a sparse buffer; returns how many were newly backed.
        pub fn back_sparse(&self, buf: &DeviceBuffer, first: u64, count: u64) -> Result<u64, String> {
            self.be().back_sparse(buf, first, count)
        }

        /// Take the memory back from granules `first .. first + count` of a sparse buffer; returns how many were newly
        /// unbacked. See [`Self::unback_sparse_many`].
        pub fn unback_sparse(&self, buf: &DeviceBuffer, first: u64, count: u64) -> Result<u64, String> {
            self.unback_sparse_many(&[(buf, first, count)])
        }

        /// [`Self::unback_sparse`] for several `(buffer, first granule, count)` ranges after one wait. The work queued on this
        /// device in either lane finishes first, since a kernel of the other lane may be using the granules; the caller has to
        /// have stopped issuing work that reaches them.
        pub fn unback_sparse_many(&self, ranges: &[(&DeviceBuffer, u64, u64)]) -> Result<u64, String> {
            self.inner.poll_wait();
            if let Some(urgent) = self.urgent.get().and_then(|u| u.as_deref()) {
                urgent.poll_wait();
            }
            let mut freed = 0;
            for &(buf, first, count) in ranges {
                freed += self.inner.unback_sparse(buf, first, count)?;
            }
            Ok(freed)
        }

        /// The memory device an allocation under `policy` is charged to: the
        /// card for device and managed memory (managed pages may migrate to it, so
        /// the card's share is the safe count), the host for system and pinned memory.
        pub fn placed_pool(&self, policy: backend_api::AllocPolicy) -> memauth::Device {
            match policy {
                backend_api::AllocPolicy::System | backend_api::AllocPolicy::Pinned => memauth::Device::Cpu,
                _ => self.mem_device,
            }
        }

        /// Move a byte range of a managed or system buffer toward `target`; see
        /// `backend_api::Backend::prefetch`.
        pub fn prefetch(&self, buf: &DeviceBuffer, offset_bytes: u64, bytes: u64, target: backend_api::PrefetchTarget) -> Result<(), String> {
            self.be().prefetch(buf, offset_bytes, bytes, target)
        }

        /// Advise the driver about a managed or system buffer; see
        /// `backend_api::Backend::advise`.
        pub fn advise(&self, buf: &DeviceBuffer, advice: backend_api::MemAdvice) -> Result<(), String> {
            self.be().advise(buf, advice)
        }

        /// Hold this handle to `bytes` of device memory (`None`: the whole card). An allocation that would take the
        /// handle's live bytes ([`Self::memory_usage`], blocks it keeps for reuse included) past the cap is refused
        /// the way the driver refuses one on a full card: it unwinds with [`backend_api::DeviceOutOfMemory`], which a serving
        /// scheduler answers by sending the step's sequences back. A cap on a backend that does not account for its
        /// allocations refuses nothing. Lets a caller give a model a share of a card, and a test run a card out at
        /// the step it chooses.
        pub fn set_device_cap(&self, bytes: Option<u64>) {
            self.device_cap.store(bytes.unwrap_or(u64::MAX), std::sync::atomic::Ordering::Relaxed);
        }

        /// Refuse an allocation of `bytes` past [`Self::set_device_cap`]'s cap as a full card would be refused.
        #[inline]
        fn check_device_cap(&self, tag: &'static str, bytes: u64) {
            let cap = self.device_cap.load(std::sync::atomic::Ordering::Relaxed);
            if cap == u64::MAX {
                return;
            }
            let live = self.be().memory_usage().map_or(0, |m| m.live);
            if live.saturating_add(bytes) > cap {
                backend_api::DeviceOutOfMemory { bytes, what: tag.to_string(), detail: format!("this handle's cap of {cap} bytes is reached ({live} live)") }.raise();
            }
        }

        /// [`Self::try_charge`] for the infallible facade methods. Allocation
        /// failure has always been fatal here (the backends themselves panic
        /// or abort inside the driver on a failed `create_buffer`), so this
        /// keeps that shape rather than introducing a second, inconsistent
        /// one. What changes is that it now fails EARLY, deterministically,
        /// and with a message naming the flag to raise, instead of a
        /// driver-level OOM. Callers that want to handle the refusal
        /// themselves use the `try_*` variants below.
        #[inline]
        fn charge(&self, tag: &'static str, bytes: u64) {
            if let Err(denied) = self.try_charge(tag, bytes) {
                panic!("brain: {}", memauth::denial_message(self.mem_device, tag, bytes, denied));
            }
        }

        /// Device storage for `n` u32/f32 words.
        pub fn storage(&self, n: u64) -> DeviceBuffer {
            self.storage_with(n, false)
        }

        /// [`Self::storage`] for a buffer whose every word a kernel writes before anything reads it: the
        /// contents are unspecified (a CUDA debug build fills them with 0xFF bytes, so a read of an unwritten
        /// word is visible in a test), and the backend skips the clear a zeroed allocation costs. A replayed
        /// arena slot is handed back as it was left, exactly as for [`Self::storage`].
        pub fn storage_uninit(&self, n: u64) -> DeviceBuffer {
            self.storage_with(n, true)
        }

        fn storage_with(&self, n: u64, uninit: bool) -> DeviceBuffer {
            if let Some(b) = crate::tape::routed_storage(self.mem_device, n, |words| self.fresh_storage(words, uninit)) {
                return b;
            }
            let mut g = self.arena.lock().unwrap_or_else(|e| e.into_inner());
            let lane = crate::lane::current();
            if let Some((_, _, a)) = g.iter_mut().find(|(l, _, a)| *l == lane && a.active()) {
                match a.take(n) {
                    crate::scratch::Slot::Hit(b) => return b,
                    crate::scratch::Slot::Miss(i) => {
                        let b = self.fresh_storage(n, uninit);
                        a.install(i, n, b.clone());
                        return b;
                    }
                }
            }
            drop(g);
            self.fresh_storage(n, uninit)
        }

        /// [`Self::storage`] bypassing the arena - the allocation itself, and
        /// the only place the ceiling is charged (a recycled buffer was
        /// charged when it was created and is still held).
        fn fresh_storage(&self, n: u64, uninit: bool) -> DeviceBuffer {
            self.charge("storage", storage_bytes(n));
            if uninit {
                self.be().storage_uninit(n)
            } else {
                self.be().storage(n)
            }
        }

        /// Draw this handle's [`Self::storage`] calls from a replay arena
        /// until the returned guard drops.
        ///
        /// The contract the caller has to meet is in [`crate::scratch`]: the
        /// work recorded inside one scope must be DRAINED before the next
        /// scope opens, and a buffer that outlives its scope keeps its
        /// allocation (the arena takes a fresh one for that slot) rather than
        /// being aliased. Scopes do not nest; entering one while another is
        /// open panics, because a nested cursor would hand the inner sequence
        /// the outer sequence's buffers.
        pub fn scratch_scope(&self) -> ScratchScope<'_> {
            self.scratch_scope_in(DEFAULT_ARENA)
        }

        /// [`Self::scratch_scope`] on the arena called `name`.
        ///
        /// One handle can run several repeating sequences - a decode step's
        /// layer stack and the head that follows it are two - and a single
        /// arena replays by call ORDER, so two sequences sharing it would take
        /// turns evicting each other's slots and re-allocate every buffer of
        /// both on every iteration. Each sequence names its own arena and keeps
        /// its slots across the others' scopes. Still ONE scope open at a time
        /// per handle: scopes do not nest, under any names.
        pub fn scratch_scope_in(&self, name: &'static str) -> ScratchScope<'_> {
            let mut g = self.arena.lock().unwrap_or_else(|e| e.into_inner());
            let lane = crate::lane::current();
            assert!(
                !g.iter().any(|(l, _, a)| *l == lane && a.active()),
                "gpu_core::scratch: a scope is already open on this handle. Scopes do not nest, and two THREADS sharing one handle would interleave one cursor - give each its own `Gpu::share`"
            );
            let at = match g.iter().position(|(l, n, _)| *l == lane && *n == name) {
                Some(i) => i,
                None => {
                    g.push((lane, name, crate::scratch::Arena::default()));
                    g.len() - 1
                }
            };
            g[at].2.enter();
            drop(g);
            // A repeated pass is exactly the workload that frees and reallocates
            // the same sizes every iteration; let the backend hold the freed
            // blocks until `scratch_release`.
            self.be().hold_freed_blocks(true);
            ScratchScope { gpu: self, lane }
        }

        /// Bracket one iteration of a repeating loop - a decode step - as a
        /// **pass** until the returned guard drops: see
        /// [`backend_api::Backend::begin_pass`]. A backend that can record the
        /// whole pass and replay it holds the pass's submissions and issues
        /// them as one when the guard drops; program order is preserved
        /// against every `read`, `write` and `poll_wait`. Every other backend
        /// sees a no-op.
        ///
        /// Pairs with [`Self::scratch_scope`]: a replayable pass needs the same
        /// device addresses every iteration, which the arena provides. Open the
        /// arena scope FIRST so the pass ends (and issues) before the scope
        /// does.
        pub fn pass_scope(&self) -> PassScope<'_> {
            let backend = self.be();
            backend.begin_pass();
            PassScope { backend }
        }

        /// Buffers the default scratch arena is holding, and the words they
        /// total. `(0, 0)` when this handle has no such arena.
        pub fn scratch_held(&self) -> (usize, u64) {
            self.arena
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .find(|(l, n, _)| *l == crate::lane::current() && *n == DEFAULT_ARENA)
                .map(|(_, _, a)| a.held())
                .unwrap_or((0, 0))
        }

        /// Ask this handle's backend to keep freed device blocks for reuse
        /// (`true`) or to return them and free immediately again (`false`) - see
        /// [`backend_api::Backend::hold_freed_blocks`]. [`Self::scratch_scope`]
        /// switches it on for its own handle; a model whose passes run on more
        /// than one handle (a `share`d ops handle allocates the quantised
        /// activations) switches it on for those too.
        pub fn hold_freed_blocks(&self, on: bool) {
            self.be().hold_freed_blocks(on);
        }

        /// Let this handle's backend keep up to `bytes` of freed device memory for reuse
        /// ([`backend_api::Backend::retain_freed_blocks`]): a repeated pass whose working set is larger than the
        /// default bound (a training step) calls it with `u64::MAX` so its steady state allocates nothing from
        /// the driver.
        pub fn retain_freed_blocks(&self, bytes: u64) {
            self.be().retain_freed_blocks(bytes);
        }

        /// See [`backend_api::Backend::submissions_ordered`].
        pub fn submissions_ordered(&self) -> bool {
            self.inner.submissions_ordered()
        }

        /// Drop the default arena and every buffer it is holding. Blocks the backend
        /// has been holding for reuse stay held until the handle is dropped or
        /// [`Self::hold_freed_blocks`] is turned off: the next round wants
        /// them, and returning and re-taking hundreds of them per round is the
        /// cost holding exists to avoid.
        pub fn scratch_release(&self) {
            self.scratch_release_in(DEFAULT_ARENA);
        }

        /// Drop the arena called `name` and every buffer it is holding. The
        /// other arenas of this handle are untouched.
        pub fn scratch_release_in(&self, name: &'static str) {
            self.arena.lock().unwrap_or_else(|e| e.into_inner()).retain(|(_, n, _)| *n != name);
        }

        /// Close the open scope. The arena and its buffers stay - that is what
        /// the next scope replays.
        fn scratch_leave(&self, lane: crate::lane::Lane) {
            for (_, _, a) in self.arena.lock().unwrap_or_else(|e| e.into_inner()).iter_mut().filter(|(l, _, _)| *l == lane) {
                a.leave();
            }
        }
        /// The device memory this handle's allocations hold (with those of the handles [`Self::share`] gave from it),
        /// by the backend's own accounting: live, reserved and the peak of live since [`Self::reset_memory_peak`]
        /// (`backend_api::MemoryUsage`). `None` on a backend that does not account for its allocations.
        pub fn memory_usage(&self) -> Option<backend_api::MemoryUsage> {
            self.be().memory_usage()
        }
        /// Start a new peak of [`Self::memory_usage`]'s live bytes from the current figure.
        pub fn reset_memory_peak(&self) {
            self.be().reset_memory_peak()
        }

        /// [`Self::storage`], returning the ceiling's refusal instead of
        /// panicking on it.
        pub fn try_storage(&self, n: u64) -> Result<DeviceBuffer, memauth::Denied> {
            self.try_charge("storage", storage_bytes(n))?;
            Ok(self.be().storage(n))
        }
        pub fn storage_init(&self, name: &str, data: &[f32]) -> DeviceBuffer {
            self.charge("storage_init", storage_bytes(data.len() as u64));
            self.count_upload(data.len() as u64 * 4);
            self.be().storage_init(name, data)
        }
        /// [`Self::storage_init`], returning the ceiling's refusal instead of
        /// panicking on it.
        pub fn try_storage_init(&self, name: &str, data: &[f32]) -> Result<DeviceBuffer, memauth::Denied> {
            self.try_charge("storage_init", storage_bytes(data.len() as u64))?;
            self.count_upload(data.len() as u64 * 4);
            Ok(self.be().storage_init(name, data))
        }
        pub fn buffer(&self, label: &str, size: u64, usage: BufUsage) -> DeviceBuffer {
            self.charge("buffer", size);
            self.be().buffer(label, size, usage)
        }
        /// [`Self::buffer`], returning the ceiling's refusal instead of
        /// panicking on it.
        pub fn try_buffer(&self, label: &str, size: u64, usage: BufUsage) -> Result<DeviceBuffer, memauth::Denied> {
            self.try_charge("buffer", size)?;
            Ok(self.be().buffer(label, size, usage))
        }
        pub fn uniform_dynamic(&self, len: usize) -> DeviceBuffer {
            self.charge("uniform", uniform_bytes(len));
            self.be().uniform_dynamic(len)
        }
        /// [`Self::uniform_dynamic`], returning the ceiling's refusal instead
        /// of panicking on it.
        pub fn try_uniform_dynamic(&self, len: usize) -> Result<DeviceBuffer, memauth::Denied> {
            self.try_charge("uniform", uniform_bytes(len))?;
            Ok(self.be().uniform_dynamic(len))
        }
        pub fn write(&self, buf: &DeviceBuffer, data: &[u32]) {
            crate::tape::refuse_write_into_routed(buf);
            self.count_upload(data.len() as u64 * 4);
            self.be().write(buf, data)
        }

        fn count_upload(&self, bytes: u64) {
            self.uploaded.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        }

        /// Bytes of host data this handle has uploaded since it was built:
        /// every `storage_init` and `write`/`write_at`/`write_bytes_at` payload
        /// (zeroed allocations and device kernels move no host bytes; a
        /// [`Self::copy_to`] staged through the host counts its pieces). Take
        /// the difference of two readings to price a stretch of work; it is
        /// what a test asserts to prove a buffer stays resident instead of
        /// being re-uploaded.
        pub fn uploaded_bytes(&self) -> u64 {
            self.uploaded.load(std::sync::atomic::Ordering::Relaxed)
        }
        /// [`Self::write`] for a host `f32` slice - the bit reinterpretation the
        /// backend's `u32` upload wants.
        ///
        /// The inverse of [`Self::read`], which already returns `Vec<f32>`; this
        /// side was missing, so every model that uploads host floats re-derived
        /// `data.iter().map(f32::to_bits).collect()` at its call site. Two of
        /// those had congealed into byte-identical private `fn write` helpers
        /// (`sdxlunet::model`, `controlnet::model`) - AGENTS.md's "one
        /// implementation" rule, and the reason this lives on the device facade
        /// that owns the `u32` half rather than in any model crate.
        pub fn write_f32(&self, buf: &DeviceBuffer, data: &[f32]) {
            self.write(buf, bytemuck::cast_slice(data))
        }
        /// [`Self::write`] starting at `offset_words` (u32 words) into `buf`,
        /// rather than always the start. See `backend_api::Backend::write_at`
        /// for why this exists: on this engine's non-ReBAR discrete GPUs, one
        /// `write`/`write_f32` call sized to a whole multi-GB tensor leaves a
        /// same-size wgpu staging allocation permanently resident (measured as
        /// an exact doubling, `crates/gpu-core/tests/it/vram_overhead.rs`). A caller streaming
        /// a large upload should chunk through this (or [`Self::write_f32_chunked`])
        /// instead of one `write_f32` for the whole tensor.
        pub fn write_at(&self, buf: &DeviceBuffer, offset_words: u64, data: &[u32]) {
            crate::tape::refuse_write_into_routed(buf);
            self.count_upload(data.len() as u64 * 4);
            self.be().write_at(buf, offset_words, data)
        }
        /// A second handle onto this device for host->device transfers: its own stream, so an upload runs
        /// while this handle's kernels do, and (on a backend that stages writes, today CUDA) a bounded
        /// page-locked ring of `staging_bytes` the bytes are copied through. Allocate the destinations with
        /// the returned handle's [`Self::storage_uninit`], fill them with [`Self::write_bytes_at`], and call
        /// [`Self::flush_writes`] before any other handle uses them. The caller accounts `staging_bytes`
        /// against its pinned-host budget (`checkpoint::packed::Pool::Pinned`). On a backend without
        /// staging the handle still works, as plain synchronous writes.
        pub fn upload_handle(&self, staging_bytes: u64) -> Result<Gpu, String> {
            let handle = self.share();
            handle.inner.enable_staged_writes(staging_bytes)?;
            // A streamer allocates a layer's weights and frees them a pass later, over and over: held blocks are
            // reused instead of freed, because a free waits for the whole device (every stream, the transfers
            // still in flight included) and would stall the very compute the upload is meant to overlap.
            handle.hold_freed_blocks(true);
            Ok(handle)
        }
        /// [`Self::write_at`] for little-endian bytes (a whole number of words): the form a checkpoint tile
        /// arrives in. Asynchronous on a handle from [`Self::upload_handle`]; see
        /// `backend_api::Backend::write_bytes_at`.
        pub fn write_bytes_at(&self, buf: &DeviceBuffer, offset_words: u64, data: &[u8]) {
            crate::tape::refuse_write_into_routed(buf);
            self.count_upload(data.len() as u64);
            self.be().write_bytes_at(buf, offset_words, data)
        }
        /// Order the staged writes to `bufs` before any other handle's later use of them.
        pub fn flush_writes(&self, bufs: &[&DeviceBuffer]) {
            self.be().flush_writes(bufs)
        }
        /// See `backend_api::Backend::share_rows`: the handles using `buf` touch disjoint parts of it, so
        /// their work on it is not ordered against each other.
        pub fn share_rows(&self, buf: &DeviceBuffer) {
            self.be().share_rows(buf)
        }
        /// [`Self::write_at`] for a host `f32` slice.
        pub fn write_f32_at(&self, buf: &DeviceBuffer, offset_words: u64, data: &[f32]) {
            self.write_at(buf, offset_words, bytemuck::cast_slice(data))
        }
        /// Upload `data` into `buf` (starting at word 0) in `chunk_words`-sized
        /// pieces via repeated [`Self::write_f32_at`] calls, bounding the
        /// resident staging cost of a large weight-tensor upload to roughly
        /// `chunk_words * 4` bytes instead of the whole tensor. See
        /// `write_at`'s doc for why this matters on non-ReBAR discrete GPUs.
        /// `chunk_words` of 0 or larger than `data.len()` degrades to one
        /// `write_f32` call.
        pub fn write_f32_chunked(&self, buf: &DeviceBuffer, data: &[f32], chunk_words: usize) {
            let chunk = if chunk_words == 0 { data.len().max(1) } else { chunk_words };
            for (i, part) in data.chunks(chunk).enumerate() {
                self.write_f32_at(buf, (i * chunk) as u64, part);
            }
        }
        pub fn read(&self, buf: &DeviceBuffer, n: usize) -> Vec<f32> {
            assert!(!self.taping.load(std::sync::atomic::Ordering::Relaxed), "Gpu::read while a tape is being recorded: the recorded dispatches have not run, so the data would be stale");
            self.be().read(buf, n)
        }
        /// [`Self::read`] of words `[offset_words, offset_words + out.len())` into `out`, which the caller reuses
        /// from tile to tile: a fresh multi-megabyte `Vec` per read is faulted in page by page while the copy
        /// engine waits on it, a warm one is copied into at the link's speed.
        pub fn read_into(&self, buf: &DeviceBuffer, offset_words: u64, out: &mut [f32]) {
            assert!(!self.taping.load(std::sync::atomic::Ordering::Relaxed), "Gpu::read_into while a tape is being recorded: the recorded dispatches have not run, so the data would be stale");
            self.be().read_into(buf, offset_words, out)
        }
        /// How this device reaches `other`'s memory directly - the driver's topology answer, no measurement
        /// (that is [`crate::link::bandwidth`]). No direct path for two different backends, a backend without
        /// device identity, or a backend with no device-to-device copy, and the link says why.
        pub fn peer_link(&self, other: &Gpu) -> backend_api::PeerLink {
            if self.kind() != other.kind() {
                return backend_api::PeerLink::none(format!("the cards run on different backends ({} and {})", self.kind(), other.kind()));
            }
            match other.identity() {
                Some(id) => self.be().peer_link(&id),
                None => backend_api::PeerLink::none(format!("the {} backend does not identify its cards", other.kind())),
            }
        }

        /// Copy `bytes` of `src` starting at `src_offset_bytes` into `dst` (a buffer of `dst_gpu`, usually
        /// another card) at `dst_offset_bytes`, by the fastest path the pair has: straight over the
        /// device-to-device link when the driver offers one, through the host otherwise (the reason is printed
        /// once per pair). Returns the path used.
        ///
        /// Ordered, not blocking: the copy runs after every use of the two ranges submitted so far on any handle
        /// and anything that uses `dst` afterwards waits for it, so a stage boundary needs no device-wide sync.
        /// Only the host-staged path waits for `self`'s device, because it has to read the bytes.
        ///
        /// # Panics
        /// If an offset or the length is not a whole number of 32-bit words, a range lies outside its buffer,
        /// or either handle is recording a tape.
        pub fn copy_to(&self, src: &DeviceBuffer, src_offset_bytes: u64, dst_gpu: &Gpu, dst: &DeviceBuffer, dst_offset_bytes: u64, bytes: u64) -> crate::link::Path {
            assert!(
                (src_offset_bytes | dst_offset_bytes | bytes).is_multiple_of(4),
                "Gpu::copy_to: offsets ({src_offset_bytes}, {dst_offset_bytes}) and length ({bytes}) must be whole 32-bit words"
            );
            for g in [self, dst_gpu] {
                assert!(!g.taping.load(Ordering::Relaxed), "Gpu::copy_to while a tape is being recorded: the recorded dispatches have not run");
            }
            self.be().release_held();
            dst_gpu.be().release_held();
            match self.be().copy_to_peer(src, src_offset_bytes, dst, dst_offset_bytes, bytes) {
                Ok(()) => crate::link::Path::Peer,
                Err(reason) => {
                    crate::link::state_host_staging(self, dst_gpu, &reason);
                    self.copy_via_host(src, src_offset_bytes, dst_gpu, dst, dst_offset_bytes, bytes);
                    crate::link::Path::HostStaged
                }
            }
        }

        /// A device collective over `members` (this backend's cards, rank = position), or why there is none.
        pub(crate) fn open_device_collective(&self, members: &[&Gpu]) -> Result<Box<dyn backend_api::DeviceCollective>, String> {
            let mut ids = Vec::with_capacity(members.len());
            for m in members {
                if m.kind() != self.kind() {
                    return Err(format!("the cards run on different backends ({} and {})", self.kind(), m.kind()));
                }
                ids.push(m.identity().ok_or_else(|| format!("the {} backend does not identify its cards", m.kind()))?);
            }
            self.be().open_collective(&ids)
        }

        /// Whether this card could join a device collective of one rank per process, or why not.
        pub(crate) fn rank_collective_support(&self) -> Result<(), String> {
            self.be().rank_collective_support()
        }

        /// A fresh rendezvous id for a device collective of one rank per process, or why this backend has none.
        pub(crate) fn collective_id(&self) -> Result<backend_api::CollectiveId, String> {
            self.be().collective_id()
        }

        /// Join the device collective `id` names as `rank` of `world` on this card; see
        /// `backend_api::Backend::join_collective`.
        pub(crate) fn join_collective(&self, id: &backend_api::CollectiveId, world: usize, rank: usize, timeout: std::time::Duration) -> Result<Box<dyn backend_api::RankCollective>, String> {
            self.be().join_collective(id, world, rank, timeout)
        }

        /// Issue what this handle still holds back in an open pass; see `backend_api::Backend::release_held`.
        pub(crate) fn release_held_work(&self) {
            self.be().release_held()
        }

        /// [`Self::copy_to`] through a host buffer, in bounded pieces. The path every backend has.
        pub(crate) fn copy_via_host(&self, src: &DeviceBuffer, src_offset_bytes: u64, dst_gpu: &Gpu, dst: &DeviceBuffer, dst_offset_bytes: u64, bytes: u64) {
            const PIECE_WORDS: u64 = 1 << 20;
            let mut host = vec![0f32; PIECE_WORDS.min(bytes / 4) as usize];
            let (mut at, words) = (0u64, bytes / 4);
            while at < words {
                let n = PIECE_WORDS.min(words - at) as usize;
                self.read_into(src, src_offset_bytes / 4 + at, &mut host[..n]);
                dst_gpu.write_f32_at(dst, dst_offset_bytes / 4 + at, &host[..n]);
                at += n as u64;
            }
        }

        /// Whether [`Self::read_into`] copies only the range asked for on this device; see
        /// `backend_api::Backend::reads_ranges`.
        pub fn reads_ranges(&self) -> bool {
            self.be().reads_ranges()
        }
        pub fn poll_wait(&self) {
            assert!(!self.taping.load(std::sync::atomic::Ordering::Relaxed), "Gpu::poll_wait while a tape is being recorded: nothing recorded has been submitted");
            self.be().poll_wait()
        }
        /// Bytes of device memory already dropped by their last host handle
        /// but not yet reclaimed - what the next [`Self::poll_wait`] hands
        /// back. `0` on a backend that frees on drop.
        ///
        /// The quantity a streaming loop leaks when it forgets to reclaim
        /// between iterations, exposed so that behaviour is testable at
        /// kilobyte scale rather than only at the multi-gigabyte ceiling
        /// where `backend_wgpu::WgpuBackend::track` gives up. See
        /// [`crate::transient`].
        pub fn pending_reclaim_bytes(&self) -> u64 {
            self.be().pending_reclaim_bytes()
        }
        /// How many dropped-but-unreclaimed bytes this device tolerates before
        /// it refuses the next allocation - the ceiling
        /// [`Self::pending_reclaim_bytes`] is measured against.
        ///
        /// Exposed so a loop that allocates per iteration can drain on BYTES
        /// rather than on an iteration count it would have to tune per shape:
        /// the same loop is free at a small working set and fatal at a large
        /// one, and only this number says where the line is on THIS device.
        /// Resolved through `backend_api::hardware::reclaim_ceiling`, so it
        /// honours `backend_api::hardware::set_reclaim_ceiling` exactly as the check itself
        /// does - a caller budgeting against it cannot disagree with the
        /// backend about where the ceiling is.
        pub fn reclaim_ceiling_bytes(&self) -> u64 {
            backend_api::hardware::reclaim_ceiling(self.max_buffer_bytes())
        }
        /// Whether a loop that allocates per iteration should drain now: more bytes sit dropped-and-unreclaimed than half
        /// of [`Self::reclaim_ceiling_bytes`], so one more iteration's allocations could cross it. The ceiling is only
        /// looked up when something is pending (on a backend that tracks nothing it is never asked: reading it costs a
        /// driver query).
        pub fn reclaim_due(&self) -> bool {
            let pending = self.pending_reclaim_bytes();
            pending > 0 && pending > self.reclaim_ceiling_bytes() / 2
        }
        /// [`Self::poll_wait`], bounded: `false` on timeout instead of blocking
        /// forever. See `backend_api::Backend::poll_wait_timeout`'s doc for the
        /// full contract, including which backends actually bound anything
        /// (currently only `backend-wgpu`) versus inheriting the
        /// always-blocking default.
        pub fn poll_wait_timeout(&self, timeout: std::time::Duration) -> bool {
            self.be().poll_wait_timeout(timeout)
        }
        /// Largest single storage-buffer binding this device allows, in bytes -
        /// the hardware ceiling a kernel's biggest buffer must fit under. Used to
        /// pick attention backends per-card instead of assuming a fixed limit.
        pub fn max_storage_binding_bytes(&self) -> u64 {
            self.inner.max_storage_binding_bytes()
        }
        /// Largest binding of a 4-byte-element array (`array<f32>`,
        /// `array<u32>`) in bytes: at least [`Self::max_storage_binding_bytes`],
        /// and larger where the backend addresses with more than 32 bits. Word
        /// buffers - gradient records, sort keys - size against this.
        pub fn max_word_binding_bytes(&self) -> u64 {
            self.inner.max_word_binding_bytes()
        }
        /// Whether the device refuses a binding past [`Self::max_word_binding_bytes`] (`Backend::enforces_binding_limit`):
        /// wgpu and Vulkan validate every bind group; the CPU JIT and CUDA bind raw memory.
        pub fn enforces_binding_limit(&self) -> bool {
            self.inner.enforces_binding_limit()
        }
        /// `Ok` when a word buffer of `bytes` that a kernel binds whole (a fused expert bank) fits one binding on this
        /// device ([`Self::max_word_binding_bytes`]), or the device enforces no binding limit
        /// ([`Self::enforces_binding_limit`]); else the refusal a loader returns before allocating it, naming `what`, its
        /// size and the device's limit. Binding it anyway is a validation error that faults the device.
        pub fn binds_whole(&self, what: &str, bytes: u64) -> Result<(), String> {
            let limit = self.max_word_binding_bytes();
            if bytes <= limit || !self.enforces_binding_limit() {
                return Ok(());
            }
            Err(format!(
                "{what}: {bytes} bytes are bound whole as one storage binding, and this device binds at most {limit} bytes; \
                 place the model on a device that binds it or hold the experts at a narrower tier"
            ))
        }
        /// The device's memory limits as four separate answers - allocation,
        /// binding, workspace and working set. See `backend_api::MemoryLimits`
        /// for which consumer reads which; tile and slab budgets read the
        /// working set, never the binding ceiling.
        pub fn memory_limits(&self) -> backend_api::MemoryLimits {
            self.inner.memory_limits()
        }
        /// Largest single ALLOCATION this device allows, in bytes - see
        /// `backend_api::Backend::max_buffer_bytes` for why this is a separate
        /// (and usually larger) number than the binding ceiling above.
        pub fn max_buffer_bytes(&self) -> u64 {
            self.inner.max_buffer_bytes()
        }
        /// Start all recorded work on the device without waiting (frame
        /// pipelining: overlap host work with device compute; a later `read`
        /// synchronises). No-op on eager backends (CPU).
        pub fn flush(&self) {
            self.be().flush()
        }
        /// Bytes currently buried (dropped, not yet actually freed on-device)
        /// by a backend whose reclaim is deferred - see
        /// `backend_api::Backend::buried_bytes`'s doc. 0 on backends that
        /// reclaim eagerly.
        pub fn buried_bytes(&self) -> u64 {
            self.be().buried_bytes()
        }
        /// Total queue submissions (each a blocking submit + fence wait) since
        /// construction - see `backend_api::Backend::queue_submits`'s doc. 0 on
        /// backends that don't count (CPU/eager backends have no separate
        /// submit step).
        pub fn queue_submits(&self) -> u64 {
            self.be().queue_submits()
        }
        /// Count of actual deferred-reclaim events since construction - see
        /// `backend_api::Backend::reclaim_event_count`'s doc. 0 on backends
        /// that reclaim eagerly.
        pub fn reclaim_event_count(&self) -> u64 {
            self.be().reclaim_event_count()
        }
        /// Record one dispatch of pipeline `kind`.
        ///
        /// `kind`/`threads` pass through [`crate::upgrade`] first: where a
        /// contract-identical faster kernel is registered and this device wants
        /// it, the *dispatch* is redirected and its thread count scaled.
        ///
        /// The recorded [`StepMeta`] deliberately keeps the CALLER's `kind` and
        /// `threads`. The upgrade is transparent by definition, so it must not
        /// leak into the caller's index space: profilers and cost harnesses map
        /// `meta.kernel` through *their own* kernel list (`flux2_bench` does
        /// exactly that), and an appended pipeline slot would index past the end
        /// of it. Which kernel physically ran is the backend's record -
        /// `--kernel-profile` names the real pipeline.
        /// Dispatch, with the caller stating what it is counting.
        ///
        /// Prefer this to [`Gpu::step`] everywhere; for a cooperative kernel
        /// it is the only correct entry point, and [`Gpu::step`] refuses
        /// those outright.
        pub fn dispatch(&self, kind: usize, bufs: &[&DeviceBuffer], params: &[u32], grid: crate::Dispatch) -> Step {
            let threads = self.threads_for(kind, grid);
            self.step_unchecked(kind, bufs, params, threads)
        }

        /// [`Gpu::dispatch`] for a kernel reading bound sub-ranges.
        pub fn dispatch_sliced(
            &self,
            kind: usize,
            bufs: &[&DeviceBuffer],
            offsets: &[(u64, u64)],
            params: &[u32],
            grid: crate::Dispatch,
        ) -> Step {
            let threads = self.threads_for(kind, grid);
            self.step_sliced_unchecked(kind, bufs, offsets, params, threads)
        }

        /// This handle's thread mapping for kernel slot `kind`.
        pub fn kernel_grid_at(&self, kind: usize) -> Option<crate::KernelGrid> {
            self.names.grid(kind)
        }

        /// `step` (an unpriced native launch) priced as the portable `chain` of this handle's dispatches it replaces
        /// ([`crate::cost::portable_work`]): the site builds that chain without submitting it, so the price follows
        /// the fallback as it is. `step` unchanged when it is already priced or the chain's work cannot be stated.
        pub fn priced_as_chain(&self, step: Step, chain: &[Step]) -> Step {
            crate::cost::priced_as_chain(&self.names, step, chain)
        }

        /// [`crate::cost::portable_work`] of `steps` built on this handle.
        pub fn portable_work(&self, steps: &[Step]) -> Option<Vec<backend_api::PortableDispatch>> {
            crate::cost::portable_work(&self.names, steps)
        }

        /// The thread count [`Self::dispatch`] records for slot `kind` at `grid`.
        pub fn threads_for(&self, kind: usize, grid: crate::Dispatch) -> u32 {
            match grid {
                crate::Dispatch::Threads(n) => n,
                crate::Dispatch::Workgroups(n) => n.saturating_mul(self.kernel_grid_at(kind).map(|g| g.wg_size).unwrap_or(1)),
            }
        }

        /// Dispatch a raw thread count.
        ///
        /// REFUSES workgroup-cooperative kernels. Their threads share one
        /// item, so passing an item count here dispatches `items / wg_size`
        /// workgroups and leaves most of the output unwritten - a defect with
        /// no symptom at the call site, and none in any loss either, because
        /// training reads those buffers through a different kernel.
        pub fn step(&self, kind: usize, bufs: &[&DeviceBuffer], params: &[u32], threads: u32) -> Step {
            self.refuse_cooperative(kind);
            self.step_unchecked(kind, bufs, params, threads)
        }

        /// Panic if `kind` names a kernel whose threads share one item.
        fn refuse_cooperative(&self, kind: usize) {
            if let Some(g) = self.kernel_grid_at(kind) {
                assert!(
                    !g.cooperative,
                    "kernel '{}' is workgroup-cooperative ({} threads per workgroup share one item), \
                     so a raw thread count cannot describe its dispatch. Use \
                     dispatch(kind, bufs, params, Dispatch::Workgroups(items)).",
                    self.names.get(kind).map(String::as_str).unwrap_or("?"),
                    g.wg_size
                );
            }
        }

        fn step_unchecked(&self, kind: usize, bufs: &[&DeviceBuffer], params: &[u32], threads: u32) -> Step {
            crate::refuse_aliased_writes(self.names.get(kind).map(String::as_str).unwrap_or("?"), self.kernel_grid_at(kind), bufs);
            // See `enable_step_cache`: OFF is one relaxed load, and a hit
            // returns the dispatch the miss below would have built. The lock
            // is taken for the lookup and again for the insert, never across
            // the backend call in between - two threads racing the same miss
            // both build a valid dispatch and the second simply replaces the
            // first, which is cheaper than serialising every recording on one
            // handle behind a driver call.
            let armed = self.memo_enabled.load(Ordering::Relaxed);
            if armed {
                let hit = self
                    .memo
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_mut()
                    .and_then(|c| c.get(kind, bufs, &[], params, threads));
                if let Some(s) = hit {
                    return s;
                }
            }
            let meta = StepMeta { kernel: kind, params: Some(params.to_vec()), threads };
            let step = match self.native_step(kind, bufs, None, params) {
                Some(s) => s.with_meta(meta),
                None => {
                    let (k, t) = crate::upgrade::apply(&self.upgrades, kind, Some(params), threads);
                    crate::refuse_short_params(self.names.get(k).map(String::as_str).unwrap_or("?"), self.kernel_grid_at(k), params);
                    self.be().step(k, bufs, params, t).with_meta(meta)
                }
            };
            if armed {
                if let Some(c) = self.memo.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    c.put(kind, bufs, &[], params, threads, &step);
                }
            }
            step
        }

        /// **Replay recorded dispatches instead of rebuilding them.**
        ///
        /// Arms [`crate::stepcache`] on this handle with room for
        /// `max_entries` distinct `(kernel, buffers, bind offsets, params,
        /// threads)` calls. From here on a repeated [`Self::step`] or
        /// [`Self::step_sliced`] returns the `Step` it
        /// returned the first time rather than asking the backend to build
        /// another - on wgpu that is a fresh uniform buffer plus a fresh bind
        /// group per dispatch, tens of microseconds of driver work each, and
        /// it is what dominates any loop that re-records a wide tape every
        /// iteration (an incremental decoder; a sparse MoE that dispatches
        /// every expert).
        ///
        /// **The result is bit-identical, not approximately so**: a dispatch
        /// is a pure function of exactly those four inputs, so a hit is the
        /// dispatch a miss would have produced. Buffer CONTENTS are outside
        /// the key and free to change between submits - a bind group names
        /// buffers, not their values - which is precisely what makes replay
        /// legal for a decode step whose tape differs between tokens only in
        /// what it reads.
        ///
        /// Opt-in and capped because an entry keeps its buffers alive (see
        /// [`crate::stepcache`]): arm it on a handle whose buffers are
        /// long-lived - a built model's weights and scratch - and not on one
        /// that allocates fresh device memory per call, which would pin every
        /// temporary it ever dispatched against. `max_entries` should leave
        /// room for the repeating tape PLUS whatever churn runs alongside it;
        /// at capacity the entries that have never been reused are the ones
        /// dropped, so a tape that repeats survives a seam that cannot.
        ///
        /// Idempotent: arming an already-armed handle keeps the entries it
        /// has and re-caps it.
        pub fn enable_step_cache(&self, max_entries: usize) {
            let mut memo = self.memo.lock().unwrap_or_else(|e| e.into_inner());
            if memo.is_none() {
                *memo = Some(crate::stepcache::StepCache::new(max_entries));
            }
            self.memo_enabled.store(true, Ordering::Relaxed);
        }

        /// Stop replaying and drop every recorded dispatch (releasing the
        /// buffer handles the entries pinned). A handle that was never armed
        /// is unaffected.
        pub fn clear_step_cache(&self) {
            self.memo_enabled.store(false, Ordering::Relaxed);
            *self.memo.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }

        /// `(hits, misses, live entries)` since [`Self::enable_step_cache`],
        /// or `None` on a handle that never armed one. What a test asserts
        /// against to show a replayed tape is actually being replayed rather
        /// than silently rebuilt.
        pub fn step_cache_stats(&self) -> Option<(u64, u64, usize)> {
            self.memo.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|c| c.stats())
        }
        /// [`Self::step`] for a kernel reading bound sub-ranges.
        ///
        /// REFUSES workgroup-cooperative kernels on the same terms and for the
        /// same reason - a sliced dispatch under-covers its output exactly as
        /// silently as a whole-buffer one, and the packed-span attention paths
        /// that use this entry point are where the miscount is hardest to see.
        pub fn step_sliced(&self, kind: usize, bufs: &[&DeviceBuffer], offsets: &[(u64, u64)], params: &[u32], threads: u32) -> Step {
            self.refuse_cooperative(kind);
            self.step_sliced_unchecked(kind, bufs, offsets, params, threads)
        }

        fn step_sliced_unchecked(&self, kind: usize, bufs: &[&DeviceBuffer], offsets: &[(u64, u64)], params: &[u32], threads: u32) -> Step {
            // Sliced views of ONE buffer at disjoint offsets are legal and common
            // here while every one of them is read-only; one read_write binding
            // of a buffer another binding shares is not, whatever the ranges.
            crate::refuse_aliased_writes(self.names.get(kind).map(String::as_str).unwrap_or("?"), self.kernel_grid_at(kind), bufs);
            //
            // Memoized on the same terms as `step` (see `enable_step_cache`),
            // with the bind OFFSETS in the key: a sliced dispatch is a pure
            // function of exactly these five inputs too. This is the path that
            // matters most for a model whose tape is re-recorded per call,
            // because a packed-span attention builds one sliced dispatch per
            // span per layer - several hundred bind groups per rebuild, and
            // the only ones `step`'s memo could never return.
            let armed = self.memo_enabled.load(Ordering::Relaxed);
            if armed {
                let hit = self
                    .memo
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_mut()
                    .and_then(|c| c.get(kind, bufs, offsets, params, threads));
                if let Some(s) = hit {
                    return s;
                }
            }
            let meta = StepMeta { kernel: kind, params: Some(params.to_vec()), threads };
            let step = match self.native_step(kind, bufs, Some(offsets), params) {
                Some(s) => s.with_meta(meta),
                None => {
                    let (k, t) = crate::upgrade::apply(&self.upgrades, kind, Some(params), threads);
                    crate::refuse_short_params(self.names.get(k).map(String::as_str).unwrap_or("?"), self.kernel_grid_at(k), params);
                    self.be().step_sliced(k, bufs, offsets, params, t).with_meta(meta)
                }
            };
            if armed {
                if let Some(c) = self.memo.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    c.put(kind, bufs, offsets, params, threads, &step);
                }
            }
            step
        }
        pub fn step_buf(&self, kind: usize, ubuf: &DeviceBuffer, bufs: &[&DeviceBuffer], threads: u32) -> Step {
            // The uniform lives in a caller-owned buffer: shape params unknown
            // here, so the cost side gets only kernel + threads.
            let (k, t) = crate::upgrade::apply(&self.upgrades, kind, None, threads);
            self.be()
                .step_buf(k, ubuf, bufs, t)
                .with_meta(StepMeta { kernel: kind, params: None, threads })
        }
        /// [`Self::step_buf`] for a caller that already holds the values it
        /// wrote into `ubuf` and wants a shape-specialised [`crate::upgrade`]
        /// row to see them - closes the blind spot `crate::upgrade`'s own doc
        /// names: the seam cannot read a caller-owned uniform buffer, but the
        /// caller already computed `shape` to build that buffer, so handing it
        /// back costs nothing extra. `shape` is read-only probing data for the
        /// seam; it is never re-uploaded, so it must match `ubuf`'s contents or
        /// the wrong bucket gets picked.
        pub fn step_buf_shaped(
            &self,
            kind: usize,
            ubuf: &DeviceBuffer,
            bufs: &[&DeviceBuffer],
            shape: &[u32],
            threads: u32,
        ) -> Step {
            let (k, t) = crate::upgrade::apply(&self.upgrades, kind, Some(shape), threads);
            self.be()
                .step_buf(k, ubuf, bufs, t)
                .with_meta(StepMeta { kernel: kind, params: Some(shape.to_vec()), threads })
        }
        /// [`backend_api::Backend::register_native`] - the enabling seam a
        /// non-WGSL [`crate::provider::OperatorProvider`] (native f16,
        /// cooperative-matrix, a CPU ISA pack) dispatches through, rather
        /// than escaping `Backend` and losing async submission/tape capture/
        /// cost accounting/profiling - see that method's own doc comment for
        /// the full argument. `None` when this backend has no native
        /// compilation path for `spec`, or declines it (e.g. hardware
        /// without the capability the kernel needs) - never a panic.
        ///
        /// A thin forwarder, deliberately: `crate::upgrade`'s transparent-
        /// redirect table is keyed by WGSL kernel INDEX (`self.names`, the
        /// WGSL catalogue's own name table), which a native id never has one
        /// of, so there is nothing here for it to consult or attribute cost
        /// against.
        pub fn register_native(&self, spec: &backend_api::NativeSpec) -> Option<backend_api::NativeId> {
            let id = self.inner.register_native(spec)?;
            if let backend_api::NativeSpec::Cuda { name, .. } = spec {
                self.native_names.lock().unwrap_or_else(|e| e.into_inner()).insert(id, name);
            }
            Some(id)
        }

        /// A raw native step named by the kernel registered under `id`, unpriced: the caller that chose it states the
        /// portable work it replaces ([`Step::priced_as`]). A step whose kernel this handle never registered is left
        /// as the backend built it.
        fn native_named(&self, id: backend_api::NativeId, step: Step) -> Step {
            match self.native_names.lock().unwrap_or_else(|e| e.into_inner()).get(&id) {
                Some(name) => step.with_lowering(backend_api::Lowering::unpriced(*name)),
                None => step,
            }
        }

        /// [`backend_api::Backend::native_max_active_blocks`]: how many blocks of
        /// the registered native kernel `id` one multiprocessor keeps resident
        /// (`None` where the backend cannot say). Times the multiprocessor count
        /// in `caps()` it is the grid that fills the device.
        pub fn native_max_active_blocks(&self, id: backend_api::NativeId) -> Option<u32> {
            self.inner.native_max_active_blocks(id)
        }

        /// The native id of `which` on this handle, resolved on first ask.
        fn fused_id(&self, which: crate::native_upgrade::Fused) -> Option<backend_api::NativeId> {
            let mut known = self.fused.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, id)) = known.iter().find(|(f, _)| *f == which) {
                return *id;
            }
            let id = crate::native_upgrade::resolve_fused(self.inner.as_ref(), which);
            known.push((which, id));
            id
        }

        /// Whether this device is offered the native fused kernel `which`: a
        /// CUDA device whose capability meets the kernel's floor, with native
        /// kernels not withheld ([`crate::set_native_kernels`]). A model that
        /// gets `false` builds its
        /// own chain of WGSL dispatches instead.
        pub fn has_fused(&self, which: crate::native_upgrade::Fused) -> bool {
            self.fused_id(which).is_some()
        }

        /// One dispatch of the native fused kernel `which`, or `None` where it
        /// is not offered or `params` is a shape it does not serve - the caller
        /// then builds the WGSL chain the kernel replaces. `bufs` and `params`
        /// are the kernel's own contract (see [`crate::Fused`]); the block count is
        /// derived from `params`.
        ///
        /// Carries no [`StepMeta`], like [`Self::step_native`]: the kernel is not
        /// in the WGSL catalogue. It is priced as the portable chain its params
        /// fix ([`crate::Fused::portable`]), or left for the caller to price
        /// ([`Step::priced_as`]) where the chain is the caller's knowledge.
        pub fn fused_step(&self, which: crate::native_upgrade::Fused, bufs: &[&DeviceBuffer], params: &[u32]) -> Option<Step> {
            if !which.serves(params) {
                return None;
            }
            let which = which.form_for(params, self.caps().arch.compute_capability);
            let id = self.fused_id(which)?;
            let step = self.step_native(id, bufs, params, which.blocks_on(params, self.caps().arch.compute_capability))?;
            Some(self.fused_named(which, params, step))
        }

        /// A fused step named by the kernel that runs it, priced as the portable chain `params` fix
        /// ([`crate::Fused::portable`]), unpriced where only the caller knows the chain ([`Step::priced_as`]).
        fn fused_named(&self, which: crate::native_upgrade::Fused, params: &[u32], step: Step) -> Step {
            match self.caps().arch.compute_capability.and_then(|cc| which.reported_on(cc)) {
                Some(name) => step.with_lowering(match which.portable(params) {
                    Some(work) => backend_api::Lowering::priced(name, work),
                    None => backend_api::Lowering::unpriced(name),
                }),
                None => step,
            }
        }

        /// [`Self::fused_step`] binding a sub-range of each buffer, with
        /// [`Self::step_sliced`]'s `(offset_words, len_words)` convention.
        /// `None` where the kernel is not offered, does not serve `params`, or
        /// the backend has no native slicing path.
        pub fn fused_step_sliced(&self, which: crate::native_upgrade::Fused, bufs: &[&DeviceBuffer], offsets: &[(u64, u64)], params: &[u32]) -> Option<Step> {
            if !which.serves(params) {
                return None;
            }
            let which = which.form_for(params, self.caps().arch.compute_capability);
            let id = self.fused_id(which)?;
            let step = self.step_native_sliced(id, bufs, offsets, params, which.blocks_on(params, self.caps().arch.compute_capability))?;
            Some(self.fused_named(which, params, step))
        }

        /// How the native dense-conv weight gradient of `params` (the ten-word
        /// conv uniform `[N, Cin, H, W, Cout, K, stride, pad, Ho, Wo]`) is split
        /// on this device: `(slices, positions per slice)`. `None` where the
        /// native kernels are not offered or do not serve the shape - the
        /// caller dispatches `conv2d_dw` instead.
        pub fn conv2d_dw_split(&self, params: &[u32]) -> Option<(u32, u32)> {
            if !self.has_fused(crate::Fused::Conv2dDwPartial) || !self.has_fused(crate::Fused::Conv2dDwReduce) {
                return None;
            }
            crate::native_upgrade::conv2d_dw_split(params, self.caps().compute_units.unwrap_or(1))
        }

        /// Scratch words [`Self::conv2d_dw_steps`] needs for `params`: `Some(0)`
        /// when the gradient fits one slice and needs none, `None` where the
        /// native path is not offered.
        pub fn conv2d_dw_scratch_words(&self, params: &[u32]) -> Option<u64> {
            let (splits, _) = self.conv2d_dw_split(params)?;
            let weights = u64::from(params[4]) * u64::from(params[1]) * u64::from(params[5]) * u64::from(params[5]);
            Some(if splits > 1 { u64::from(splits) * weights } else { 0 })
        }

        /// The native dense-conv weight gradient: `dw += conv2d_dw(dy, x)`, the
        /// same contract as the `conv2d_dw` kernel, as one dispatch or - when
        /// the reduction is split over positions - a partial-sum dispatch into
        /// `scratch` followed by the fixed-order reduction into `dw`. Submit the
        /// steps in order. `scratch` must hold
        /// [`Self::conv2d_dw_scratch_words`] words; `None` where the native path
        /// is not offered or `scratch` is missing.
        pub fn conv2d_dw_steps(
            &self,
            dy: &DeviceBuffer,
            x: &DeviceBuffer,
            dw: &DeviceBuffer,
            scratch: Option<&DeviceBuffer>,
            params: &[u32],
        ) -> Option<Vec<Step>> {
            let (splits, chunk) = self.conv2d_dw_split(params)?;
            let mut partial = params.to_vec();
            partial.extend([splits, chunk]);
            if splits == 1 {
                return Some(vec![self.fused_step(crate::Fused::Conv2dDwPartial, &[dy, x, dw], &partial)?]);
            }
            let scratch = scratch?;
            let total = params[4] * params[1] * params[5] * params[5];
            Some(vec![
                self.fused_step(crate::Fused::Conv2dDwPartial, &[dy, x, scratch], &partial)?,
                self.fused_step(crate::Fused::Conv2dDwReduce, &[scratch, dw], &[total, splits])?,
            ])
        }

        /// How the native fused conv of `params` (the eleven words of `conv_act`: the ten-word conv uniform and the
        /// activation selector) splits its reduction over blocks on this device: the run count. `conv_act` is the
        /// model's pipeline slot of that kernel. `None` where the device is not offered the split kernels, the shape
        /// does not need cutting (its grid already fills the device) or the layer takes a different native kernel
        /// (the direct 3x3 form): the caller dispatches `conv_act` itself then.
        pub fn conv2d_act_split(&self, conv_act: usize, params: &[u32]) -> Option<u32> {
            if params.len() != 11 || !self.has_fused(crate::Fused::Conv2dFwdSplitK) || !self.has_fused(crate::Fused::Conv2dActReduce) {
                return None;
            }
            if self.native_kernel_for(conv_act, params) != Some("conv2d_act_fwd_f32") {
                return None;
            }
            crate::native_upgrade::conv2d_fwd_split(&params[..10], self.caps().compute_units.unwrap_or(1))
        }

        /// Scratch words [`Self::conv2d_act_split_steps`] needs for `params` split into `splits` runs.
        pub fn conv2d_act_scratch_words(&self, params: &[u32], splits: u32) -> u64 {
            u64::from(splits) * u64::from(params[0]) * u64::from(params[4]) * u64::from(params[8]) * u64::from(params[9])
        }

        /// The native fused conv `y = act(conv(x, w) * sb[2co] + sb[2co + 1])` with its reduction split into
        /// `splits` runs ([`Self::conv2d_act_split`]): a partial-sum dispatch into `scratch` followed by the
        /// fixed-order reduction through the affine and the activation into `y`. Submit the steps in order.
        /// `scratch` must hold [`Self::conv2d_act_scratch_words`] words; `None` where the kernels are not offered.
        pub fn conv2d_act_split_steps(
            &self,
            x: &DeviceBuffer,
            w: &DeviceBuffer,
            sb: &DeviceBuffer,
            y: &DeviceBuffer,
            scratch: &DeviceBuffer,
            params: &[u32],
            splits: u32,
        ) -> Option<Vec<Step>> {
            let mut partial = params[..10].to_vec();
            partial.push(splits);
            let total = params[0] * params[4] * params[8] * params[9];
            Some(vec![
                self.fused_step(crate::Fused::Conv2dFwdSplitK, &[x, w, scratch], &partial)?,
                self.fused_step(crate::Fused::Conv2dActReduce, &[scratch, sb, y], &[total, params[4], params[8] * params[9], splits, params[10]])?,
            ])
        }

        /// Whether this device is offered the int8 convolution (`Fused::ConvI8Quant`, `ConvI8Fwd` and the split pair): a
        /// CUDA device with `dp4a` that is not running native kernels withheld.
        pub fn has_conv2d_i8(&self) -> bool {
            [crate::Fused::ConvI8Quant, crate::Fused::ConvI8Fwd, crate::Fused::ConvI8FwdSplitK, crate::Fused::ConvI8Reduce]
                .into_iter()
                .all(|which| self.has_fused(which))
        }

        /// Whether the int8 forward serves the convolution `params` (the eleven words of `conv_act`): Cin a multiple of 16
        /// on a device that [`Self::has_conv2d_i8`].
        pub fn conv2d_i8_serves(&self, params: &[u32]) -> bool {
            self.has_conv2d_i8() && crate::Fused::ConvI8Fwd.serves(params)
        }

        /// How the int8 forward of `params` (the eleven words of `conv_act`) splits its reduction over blocks on this
        /// device: the run count, `None` where one run is the whole reduction.
        pub fn conv2d_i8_split(&self, params: &[u32]) -> Option<u32> {
            crate::native_upgrade::conv_i8_split(params.get(..10)?, self.caps().compute_units.unwrap_or(1))
        }

        /// Words of int8 activations ([`Self::conv2d_i8_steps`]'s `xq`) the convolution `params` reads: four channels a word.
        pub fn conv2d_i8_input_words(&self, params: &[u32]) -> u64 {
            u64::from(params[0]) * u64::from(params[1] / 4) * u64::from(params[2]) * u64::from(params[3])
        }

        /// Words of partial-sum scratch ([`Self::conv2d_i8_steps`]'s `part`) the convolution `params` needs split into `splits` runs.
        pub fn conv2d_i8_scratch_words(&self, params: &[u32], splits: u32) -> u64 {
            u64::from(splits) * u64::from(params[0]) * u64::from(params[4]) * u64::from(params[8]) * u64::from(params[9])
        }

        /// The int8 convolution `y = act(f32(sum(xq * wq)) * esb[2co] + esb[2co + 1])` of an fp32 NCHW input `x`:
        /// quantise `x` with the symmetric scale whose reciprocal is `inv_scale` into `xq`, then one dispatch or - for a
        /// `splits` run count from [`Self::conv2d_i8_split`] - a partial-sum dispatch into `part` and its reduction. `wq`
        /// is the packed weight (`[Cout, K * K * Cin / 4]` words, tap major) and `esb` the per-channel dequantising
        /// affine; `params` the eleven words of `conv_act`. Submit the steps in order. `None` where the device or the
        /// shape is not served, or `part` is missing for a split.
        #[allow(clippy::too_many_arguments)]
        pub fn conv2d_i8_steps(
            &self,
            x: &DeviceBuffer,
            xq: &DeviceBuffer,
            wq: &DeviceBuffer,
            esb: &DeviceBuffer,
            y: &DeviceBuffer,
            part: Option<&DeviceBuffer>,
            params: &[u32],
            inv_scale: f32,
            splits: Option<u32>,
        ) -> Option<Vec<Step>> {
            if !self.conv2d_i8_serves(params) {
                return None;
            }
            let hw = params[2] * params[3];
            let mut steps = vec![self.fused_step(crate::Fused::ConvI8Quant, &[x, xq], &[params[0], params[1], hw, crate::f(inv_scale)])?];
            match (splits, part) {
                (None, _) => steps.push(self.fused_step(crate::Fused::ConvI8Fwd, &[xq, wq, esb, y], params)?),
                (Some(runs), Some(part)) => {
                    let mut partial = params[..10].to_vec();
                    partial.push(runs);
                    let total = params[0] * params[4] * params[8] * params[9];
                    steps.push(self.fused_step(crate::Fused::ConvI8FwdSplitK, &[xq, wq, part], &partial)?);
                    steps.push(self.fused_step(crate::Fused::ConvI8Reduce, &[part, esb, y], &[total, params[4], params[8] * params[9], runs, params[10]])?);
                }
                (Some(_), None) => return None,
            }
            Some(steps)
        }

        /// The id under which this handle's backend holds the native CUDA
        /// kernel `kernel`, offering it on the first ask and remembering the
        /// answer. `None` is the backend declining - it cannot compile CUDA C++
        /// (every backend but CUDA), has no NVRTC, or the device cannot host the
        /// kernel's block size or shared memory - and is as final as a success:
        /// a caller falls back to the portable kernel it was going to use
        /// anyway.
        ///
        /// `bindings` is the kernel's argument list - uniform first, then the storage
        /// pointers in order - which a native kernel's own signature fixes and the
        /// launcher cannot infer from the source.
        ///
        /// Whether the DEVICE is capable enough is a different question, asked
        /// by the caller against `caps().arch.compute_capability` and the
        /// kernel's own floor before it gets here.
        pub fn native_kernel(&self, kernel: &'static kernels_cuda::CudaKernel, bindings: &'static [backend_api::BindKind]) -> Option<backend_api::NativeId> {
            self.native_kernel_launched(kernel, bindings, backend_api::CudaLaunch::NONE)
        }

        /// [`Self::native_kernel`] for a kernel that is launched with more than
        /// static shared memory (dynamic shared memory above the default limit).
        /// The answer is remembered per kernel name, so one kernel is always
        /// asked for with one `launch`.
        pub fn native_kernel_launched(
            &self,
            kernel: &'static kernels_cuda::CudaKernel,
            bindings: &'static [backend_api::BindKind],
            launch: backend_api::CudaLaunch,
        ) -> Option<backend_api::NativeId> {
            let mut offered = self.natives.lock().unwrap_or_else(|e| e.into_inner());
            *offered.entry(kernel.name).or_insert_with(|| {
                self.register_native(&backend_api::NativeSpec::Cuda {
                    name: kernel.reported,
                    src: kernel.src,
                    entry: kernel.entry,
                    block_dim: kernel.block_dim,
                    bindings,
                    shared_bytes: kernel.shared_bytes,
                    launch: backend_api::CudaLaunch { programmatic: launch.programmatic || kernel.programmatic, ..launch },
                })
            })
        }

        /// [`backend_api::Backend::step_native`] - the native-pipeline
        /// analogue of [`Self::step`]. Unlike `step`/`step_sliced`/`step_buf`
        /// above, this does NOT attach a [`StepMeta`]: a native id indexes a
        /// per-backend table `self.names`/`crate::cost` know nothing about,
        /// so there is no `kernel: usize` this facade could honestly report.
        /// The step is named by the kernel registered under `id` and unpriced
        /// ([`backend_api::Lowering::unpriced`]): the caller that chose the
        /// native kernel knows which portable work it replaces and states it
        /// ([`Step::priced_as`]); until then `crate::cost` lists it uncovered
        /// under its own name, never under a made-up formula. `None` when this
        /// backend does not recognise `id`.
        pub fn step_native(&self, id: backend_api::NativeId, bufs: &[&DeviceBuffer], params: &[u32], threads: u32) -> Option<Step> {
            crate::assert_no_output_alias(bufs);
            Some(self.native_named(id, self.be().step_native(id, bufs, params, threads)?))
        }

        /// [`backend_api::Backend::step_library_gemm`]: one product served by the
        /// device's vendor GEMM library, or `None` when it declines.
        ///
        /// The step is named by [`backend_api::LibraryGemm::label`], the row the
        /// backend times it under, and is unpriced: which portable product it
        /// replaces is the caller's to state ([`Step::priced_as`]).
        pub fn step_library_gemm(&self, gemm: &backend_api::LibraryGemm, bufs: &[&DeviceBuffer; 3], offsets: &[(u64, u64); 3]) -> Option<Step> {
            if self.declines_library() {
                return None;
            }
            Some(self.be().step_library_gemm(gemm, bufs, offsets)?.with_lowering(backend_api::Lowering::unpriced(gemm.label())))
        }

        /// [`backend_api::Backend::library_gemm_unavailable`].
        pub fn library_gemm_unavailable(&self) -> Option<String> {
            self.be().library_gemm_unavailable()
        }

        /// [`backend_api::Backend::step_native_sliced`] - [`Self::step_native`]
        /// binding a sub-range of each buffer, with the same
        /// `(offset_words, len_words)` convention [`Self::step_sliced`] uses.
        /// Carries no [`StepMeta`], for the same reason `step_native` does
        /// not. `None` when this backend does not recognise `id`, or has no
        /// native slicing path (the trait's default declines any non-zero
        /// offset rather than quietly dropping it).
        pub fn step_native_sliced(
            &self,
            id: backend_api::NativeId,
            bufs: &[&DeviceBuffer],
            offsets: &[(u64, u64)],
            params: &[u32],
            threads: u32,
        ) -> Option<Step> {
            crate::assert_no_output_alias(bufs);
            Some(self.native_named(id, self.be().step_native_sliced(id, bufs, offsets, params, threads)?))
        }

        pub fn submit(&self, clears: &[&DeviceBuffer], steps: &[Step]) {
            if self.taping.load(std::sync::atomic::Ordering::Relaxed) {
                if let Some(tape) = self.tape.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    tape.push(clears, steps);
                    return;
                }
            }
            self.submit_now(clears, steps)
        }

        /// [`Self::submit`] without the tape check: what a replay and a normal
        /// submission both end in.
        fn submit_now(&self, clears: &[&DeviceBuffer], steps: &[Step]) {
            // Only when armed (see `cost_enabled`): tallying is a mutex lock
            // plus a per-dispatch string match - measurement machinery, not a
            // cost every production decode step should pay.
            if !steps.is_empty() && self.cost_enabled.load(std::sync::atomic::Ordering::Relaxed) {
                let mut ctr = self.counters.lock().unwrap_or_else(|e| e.into_inner());
                crate::cost::tally(&mut ctr, &self.names, steps);
            }
            // A thread-scoped `cost::Recording`, if one is open, sees every
            // handle this thread submits through - including the device a model
            // opened for itself, which the per-handle counters above cannot
            // reach. A DRY recording folds the steps in and drops them here,
            // which is what lets a whole generation be priced without running.
            if crate::cost::record_submitted(&self.names, steps) {
                return;
            }
            self.be().submit(clears, steps)
        }

        /// Start recording: until [`Self::end_tape`], `submit` appends to a tape
        /// instead of launching. Panics if a recording is already open on this
        /// handle (a nested tape would swallow the outer one's dispatches).
        pub fn begin_tape(&self) {
            let mut t = self.tape.lock().unwrap_or_else(|e| e.into_inner());
            assert!(t.is_none(), "Gpu::begin_tape: a tape is already being recorded on this handle");
            *t = Some(crate::tape::Tape::default());
            self.taping.store(true, std::sync::atomic::Ordering::Relaxed);
        }

        /// [`Self::begin_tape`] as a guard: the recording ends with [`TapeRecording::finish`], and is abandoned when the
        /// guard is dropped any other way. A recording that an unwind passes through (a full card refusing an
        /// allocation while a step is being built is the case that happens) would otherwise stay open on the handle, and
        /// every later `read`, `poll_wait` or recording on it would fail with "a tape is being recorded" until the
        /// process restarted.
        pub fn record_tape(&self) -> TapeRecording<'_> {
            self.begin_tape();
            TapeRecording { gpu: self, open: true, route: None }
        }

        /// [`Self::record_tape`] with every scratch buffer the recording allocates on this device, through any handle,
        /// taken from `scratch`: the recordings made against one [`crate::tape::TapeScratch`] share one working set
        /// (see `gpu_core::tape` for the contract).
        pub fn record_tape_on(&self, scratch: &crate::tape::TapeScratch) -> TapeRecording<'_> {
            let route = crate::tape::Route::open(self.mem_device, scratch);
            self.begin_tape();
            TapeRecording { gpu: self, open: true, route: Some(route) }
        }

        /// Drop an open recording and what it recorded, if one is open (nothing recorded has run).
        pub fn abandon_tape(&self) {
            self.taping.store(false, std::sync::atomic::Ordering::Relaxed);
            drop(self.tape.lock().unwrap_or_else(|e| e.into_inner()).take());
        }

        /// While `on`, the vendor library declines every product on this handle, so each is built from the in-house
        /// kernels. A recording that is replayed as a graph sets it around the build: the in-house kernels are the
        /// dispatches a replay runs identically every time.
        pub fn set_declines_library(&self, on: bool) {
            self.declines_library_flag.store(on, std::sync::atomic::Ordering::Relaxed);
        }

        /// Whether the vendor library is declining products right now ([`Self::set_declines_library`]).
        pub fn declines_library(&self) -> bool {
            self.declines_library_flag.load(std::sync::atomic::Ordering::Relaxed)
        }

        /// Choose the arithmetic of the fp32 training GEMMs dispatched through this handle
        /// ([`crate::Fp32Gemm`]). The default is the bit-exact reference; handles made by [`Self::share`] afterwards
        /// start with this handle's choice. A device without native kernels keeps the reference whatever is asked
        /// ([`Self::offers_fp32_fma`]).
        pub fn set_fp32_gemm(&self, arithmetic: crate::Fp32Gemm) {
            if arithmetic == crate::Fp32Gemm::Fma {
                self.fma_rows();
            }
            self.fp32_fma.store(arithmetic == crate::Fp32Gemm::Fma, std::sync::atomic::Ordering::Relaxed);
        }

        /// The arithmetic chosen by [`Self::set_fp32_gemm`].
        pub fn fp32_gemm(&self) -> crate::Fp32Gemm {
            if self.fp32_fma.load(std::sync::atomic::Ordering::Relaxed) { crate::Fp32Gemm::Fma } else { crate::Fp32Gemm::Reference }
        }

        /// Whether this device runs [`crate::Fp32Gemm::Fma`] kernels: a CUDA device whose handle compiled them.
        pub fn offers_fp32_fma(&self) -> bool {
            self.fma_rows().iter().any(|(_, rows)| rows.iter().any(|a| a.rung))
        }

        /// The native kernel and block count a dispatch of slot `kind` with caller `params` launches on this device,
        /// under the arithmetic chosen by [`Self::set_fp32_gemm`], or `None` when it keeps the WGSL tier. For tests and
        /// diagnostics: what [`Self::native_kernel_for`] names, with the grid the kernel launches.
        pub fn native_launch_for(&self, kind: usize, params: &[u32]) -> Option<(&'static str, u32)> {
            let a = crate::native_upgrade::serving(self.native_rows_of(kind), kind, params, self.tuned_table(), None, Some(crate::native_upgrade::ActFormat::Int8Group32), false)?;
            Some((a.kernel, (a.blocks)(params, a.tile)))
        }

        /// Stop recording and return what was recorded. Panics if none is open.
        pub fn end_tape(&self) -> crate::tape::Tape {
            self.taping.store(false, std::sync::atomic::Ordering::Relaxed);
            self.tape.lock().unwrap_or_else(|e| e.into_inner()).take().expect("Gpu::end_tape: no tape is being recorded")
        }

        /// Submit a recorded tape: each recorded submission in order, and - the
        /// common case, a recording with no clears - as one submission.
        pub fn replay_tape(&self, tape: &crate::tape::Tape) {
            assert!(!self.taping.load(std::sync::atomic::Ordering::Relaxed), "Gpu::replay_tape while a tape is being recorded");
            // A backend that can freeze the recording launches it as one
            // program: nothing is re-resolved or re-matched per replay.
            if let Some(program) = tape.frozen(|segs| self.be().freeze(segs)) {
                if self.be().launch_program(program) {
                    if self.cost_enabled.load(std::sync::atomic::Ordering::Relaxed) {
                        let mut ctr = self.counters.lock().unwrap_or_else(|e| e.into_inner());
                        for (_, steps) in tape.segments() {
                            crate::cost::tally(&mut ctr, &self.names, steps);
                        }
                    }
                    return;
                }
            }
            for (clears, steps) in tape.segments() {
                self.submit_now(&clears, steps);
            }
        }

        /// Freeze `tape` into the backend's program now (a CUDA graph is captured and instantiated) without running it, so
        /// its first [`Self::replay_tape`] launches at once instead of doing that host work while the device waits. A
        /// backend that does not freeze recordings does nothing.
        pub fn prepare_tape(&self, tape: &crate::tape::Tape) {
            assert!(!self.taping.load(std::sync::atomic::Ordering::Relaxed), "Gpu::prepare_tape while a tape is being recorded");
            let _ = tape.frozen(|segs| self.be().freeze(segs));
        }

        /// Per-kernel DEVICE time of a recorded tape: it is run `reps` times as one
        /// program and each dispatch is timed from the previous one's completion,
        /// minimised over the runs (`(kernel, ms per run, dispatches per run)`,
        /// slowest first - see `Backend::profile_program`). Unlike
        /// per-dispatch timing of eagerly launched kernels this carries none of the
        /// host's launch latency, so it prices a step the way a replay runs it.
        /// `None` on a backend that cannot time a program. Executes the tape.
        pub fn profile_tape(&self, tape: &crate::tape::Tape, reps: u32) -> Option<Vec<(String, f64, u64)>> {
            assert!(!self.taping.load(std::sync::atomic::Ordering::Relaxed), "Gpu::profile_tape while a tape is being recorded");
            let segs: Vec<(Vec<&DeviceBuffer>, &[Step])> = tape.segments().collect();
            self.be().profile_program(&segs, reps)
        }

        // ---- FLOP/OPS accounting (see `gpu_core::cost`) ---------------------

        /// OFFLINE cost of a recorded step list - no execution. The steps must
        /// have been recorded through a handle of this kernel set (kernel
        /// indices resolve through this handle's pipeline names).
        pub fn cost_of(&self, steps: &[Step]) -> crate::cost::CostReport {
            let mut r = crate::cost::CostReport::default();
            crate::cost::tally(&mut r, &self.names, steps);
            r
        }

        /// ONLINE counters: everything submitted through THIS handle since the
        /// last [`Gpu::reset_ops_counters`] - which is also what ARMS the
        /// tally (it is off by default; see `cost_enabled`). One handle is one
        /// device context, so a sharded pipeline reads per-stage numbers from
        /// each stage's handle.
        pub fn ops_counters(&self) -> crate::cost::CostReport {
            self.counters.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }

        /// Reset the online counters and ENABLE per-submit tallying on this
        /// handle (after warm-up, before a measured run - the call every
        /// measuring consumer already makes first). Tallying starts disabled
        /// so production serving never pays for a ledger nothing reads.
        pub fn reset_ops_counters(&self) {
            self.cost_enabled.store(true, std::sync::atomic::Ordering::Relaxed);
            *self.counters.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
        }

        /// The registered name of pipeline slot `kind` on this handle.
        pub fn kernel_name(&self, kind: usize) -> Option<&str> {
            self.names.get(kind).map(|s| s.as_str())
        }

        /// Every pipeline a dispatch of slot `kind` can PHYSICALLY run on this
        /// device: the redirected slot(s) when a transparent [`crate::upgrade`]
        /// applies, otherwise just `kind`'s own name.
        ///
        /// A SET, not one name, because a shape-specialised upgrade row has one
        /// pipeline per bucket and a single pass can dispatch several of them
        /// through the same caller slot (`matmul_gemv` at two different row
        /// counts). Backend device-timing maps ([`Gpu::kernel_times`]) are keyed
        /// by physical names, so a profiler must SUM over this set - taking only
        /// the first would drop every other bucket's time into an invisible
        /// zero, which is the exact defect the single-name version of this
        /// method was added to fix. Everything else keeps seeing the caller's
        /// own index space (see `step`'s doc).
        pub fn physical_kernel_names(&self, kind: usize) -> Vec<&str> {
            for a in &self.upgrades {
                if a.slow == kind {
                    return a.slots.iter().filter_map(|&(_, i)| self.names.get(i).map(|s| s.as_str())).collect();
                }
            }
            self.names.get(kind).map(|s| vec![s.as_str()]).unwrap_or_default()
        }

        /// Every name the backend may time a dispatch of slot `kind` under:
        /// its physical WGSL pipelines ([`Self::physical_kernel_names`]) and
        /// each native kernel [`crate::native_upgrade`] redirects some of its
        /// dispatches to. A profile sums these to bill the slot its whole time.
        pub fn timed_kernel_names(&self, kind: usize) -> Vec<&str> {
            let mut names = self.physical_kernel_names(kind);
            names.extend(self.native_upgrades.iter().filter(|a| a.slow == kind).map(|a| a.reported));
            names
        }

        /// The native step for a dispatch of kernel slot `kind`, when
        /// [`crate::native_upgrade`] redirects it on this device. `None` keeps
        /// the WGSL tier - including when the backend declines the step
        /// (an id it does not recognise, or no native slicing path), which is
        /// a fallback and never a failure.
        fn native_step(&self, kind: usize, bufs: &[&DeviceBuffer], offsets: Option<&[(u64, u64)]>, params: &[u32]) -> Option<Step> {
            let (id, blocks) = crate::native_upgrade::apply(self.native_rows_of(kind), kind, params, self.tuned_table(), offsets)?;
            match offsets {
                None => self.be().step_native(id, bufs, params, blocks),
                Some(o) => self.be().step_native_sliced(id, bufs, o, params, blocks),
            }
        }

        /// The `kernels_cuda` registry kernel a dispatch of slot `kind` with
        /// caller `params` would run instead of its WGSL pipeline on this
        /// device, or `None` when it keeps the WGSL tier. The native analogue
        /// of [`Gpu::physical_kernel_names`], for tests and diagnostics to
        /// assert the redirect really fired.
        pub fn native_kernel_for(&self, kind: usize, params: &[u32]) -> Option<&'static str> {
            crate::native_upgrade::serving(self.native_rows_of(kind), kind, params, self.tuned_table(), None, Some(crate::native_upgrade::ActFormat::Int8Group32), false).map(|a| a.kernel)
        }

        /// The step for a prefill-sized int8 GEMM (`params` is `matmul_i8_dyn`'s `[m, k/4, n]`, `bufs` its five
        /// bindings with their `offsets`) on the candidate this device's tuned table names for the shape class, with
        /// the name the backend times it under. `None` when no candidate of the prefill slot serves the dispatch (the
        /// handle's model does not register `matmul_i8_dyn`, the shape is outside every candidate, or a binding is
        /// off every candidate's alignment): the caller keeps the WGSL tier.
        pub fn prefill_gemm_step(&self, bufs: &[&DeviceBuffer], offsets: &[(u64, u64)], params: &[u32]) -> Option<(Step, &'static str)> {
            let a = crate::native_upgrade::serving(self.native_rows_of(crate::native_upgrade::PREFILL_KIND), crate::native_upgrade::PREFILL_KIND, params, self.tuned_table(), Some(offsets), Some(crate::native_upgrade::ActFormat::Int8Group32), false)?;
            let step = self.be().step_native_sliced(a.id, bufs, offsets, params, (a.blocks)(params, a.tile))?;
            Some((step, a.reported))
        }

        /// The slot of the int8 linear candidate set that serves `m` rows on this handle: the decode GEMV's pipeline
        /// slot up to the decode regime, the prefill slot past it.
        pub(crate) fn int8_linear_kind(&self, m: u32) -> Option<usize> {
            if m <= backend_api::select::DECODE_REGIME_MAX_ROWS {
                self.kernel_index("matmul_i8_gemv")
            } else {
                Some(crate::native_upgrade::PREFILL_KIND)
            }
        }

        /// Whether the candidate this device's tuned table names for an int8-weight linear (`params` = `[m, k/4, n]`)
        /// dequantises the weights in registers against bf16 rows: the caller then hands
        /// [`Self::int8_dequant_step`] the bf16 rows and need not quantise the activations for this product. `false`
        /// when the packed int8 form serves (the default, every device without a bf16 candidate, an untuned device).
        pub fn int8_linear_bf16_input(&self, params: &[u32]) -> bool {
            let Some(kind) = self.int8_linear_kind(params[0]) else { return false };
            crate::native_upgrade::serving(self.native_rows_of(kind), kind, params, self.tuned_table(), None, None, true).is_some_and(|a| a.input.act == crate::native_upgrade::ActFormat::Bf16)
        }

        /// Whether the tuned table (or a forced choice) names the portable path for an int8-weight linear past the decode
        /// regime (`params` = `[m, k/4, n]`): the weight decoded to bf16, then the vendor bf16 GEMM, measured faster for the
        /// shape class than every native prefill candidate ([`crate::native_tune::PORTABLE`]). The caller then runs that path
        /// rather than asking for a native step; `false` within the decode regime, on an untuned device and where a native
        /// candidate won.
        pub fn int8_linear_portable(&self, params: &[u32]) -> bool {
            self.int8_linear_kind(params[0]) == Some(crate::native_upgrade::PREFILL_KIND)
                && crate::native_upgrade::portable_chosen(self.native_rows_of(crate::native_upgrade::PREFILL_KIND), crate::native_upgrade::PREFILL_KIND, params, self.tuned_table())
        }

        /// Whether no int8-weight linear of `m` rows and a `kg * 4`-wide input reads the packed int8 activations on
        /// this device: every shape class of that row bucket and width names a candidate that reads bf16 rows
        /// (and the tuned table exists, so an untuned device keeps quantising). The caller then skips the
        /// activation quantisation, and makes it on demand if a product still needs it.
        pub fn int8_packed_unneeded(&self, m: u32, kg: u32) -> bool {
            let Some(kind) = self.int8_linear_kind(m) else { return false };
            let Some(tuned) = self.tuned_table() else { return false };
            let slot = if kind == crate::native_upgrade::PREFILL_KIND { crate::native_upgrade::PREFILL_SLOT } else { "matmul_i8_gemv" };
            // The portable path reads the fp32 rows (rounded to bf16 by the caller's cast), never the packed ones.
            let bf16 = |name: &str| {
                name == crate::native_tune::PORTABLE
                    || self.native_rows_of(kind).iter().any(|a| a.slow == kind && a.kernel == name && a.input.act == crate::native_upgrade::ActFormat::Bf16)
            };
            tuned.all_classes_accept(slot, m, kg, &bf16)
        }

        /// The step for an int8-weight linear on the dequantize-in-register candidate the tuned table names for the
        /// shape class: `bufs` are the bf16 activation rows, the int8 weight codes, the weight scales and the output
        /// (`offsets` their windows), `params` is `[m, k/4, n]`. With the name the backend times it under. `None`
        /// when no such candidate serves the dispatch (a binding off every candidate's alignment, a shape outside
        /// them): the caller keeps the packed form.
        pub fn int8_dequant_step(&self, bufs: &[&DeviceBuffer], offsets: &[(u64, u64)], params: &[u32]) -> Option<(Step, &'static str)> {
            let kind = self.int8_linear_kind(params[0])?;
            let a = crate::native_upgrade::serving(self.native_rows_of(kind), kind, params, self.tuned_table(), Some(offsets), Some(crate::native_upgrade::ActFormat::Bf16), true)?;
            let step = self.be().step_native_sliced(a.id, bufs, offsets, params, (a.blocks)(params, a.tile))?;
            Some((step, a.reported))
        }

        /// The pipeline slot a kernel name occupies on this handle, or `None`
        /// if this model did not register it.
        ///
        /// The inverse of [`Gpu::kernel_name`], for **shared block builders**
        /// that want to use an optional faster kernel variant without forcing
        /// every model's `KernelIds` literal to grow a field: the builder asks
        /// whether the variant is present and falls back when it is not, so a
        /// model opts in purely by adding the kernel to its PIPELINES list.
        /// A model with fixed indices should still pass them explicitly - this
        /// is for the shared builders, not for hot per-element lookups.
        /// Compile every kernel this handle registered, now (`backend_api::Backend::compile_all`). Every backend
        /// compiles a kernel on its first dispatch instead, so a handle pays only for what it runs; a caller that must
        /// never compile on its serving path (or a gate that every kernel compiles) warms the whole set up front.
        /// `Err` names each kernel that does not compile.
        pub fn compile_all(&self) -> Result<(), String> {
            self.inner.compile_all()
        }

        pub fn kernel_index(&self, name: &str) -> Option<usize> {
            self.names.iter().position(|n| n == name)
        }

        /// The pipeline slot of the cooperative twin of the kernel at slot `kind` (`rmsnorm` -> `rmsnorm_rows`, ...), or
        /// `None` when that kernel has no twin or this handle does not carry it (the CPU JIT, `--no-kernel-upgrade`).
        /// The handle appends the twin itself when the model registered the canonical reference - see
        /// [`crate::upgrade`] - so a shared seam asks here instead of requiring each model to list the twin.
        pub fn twin_of(&self, kind: usize) -> Option<usize> {
            self.twin_for(kind, crate::select::KernelVariant::WorkgroupPerOutput)
        }

        /// [`Self::twin_of`] for the twin of another candidate family (`select::KernelVariant::RowTiled`: the extended
        /// attention's query-tiled form), or `None` when that kernel has none or this handle does not carry it.
        pub fn twin_for(&self, kind: usize, variant: crate::select::KernelVariant) -> Option<usize> {
            self.kernel_index(crate::upgrade::twin_name(self.names.get(kind)?, variant)?)
        }
    }

    /// A handle's scratch replay arenas, by lane and name (see [`Gpu::scratch_scope`]).
    type ScratchArenas = Mutex<Vec<(crate::lane::Lane, &'static str, crate::scratch::Arena)>>;

    /// The open scratch scope returned by [`Gpu::scratch_scope`]. While it is
    /// alive, this handle's `storage` calls replay the arena; dropping it ends
    /// the scope but KEEPS the buffers, which is what the next scope reuses.
    pub struct ScratchScope<'a> {
        gpu: &'a Gpu,
        /// The lane the scope was opened in, which it closes whatever lane is
        /// current when it drops.
        lane: crate::lane::Lane,
    }

    /// An open recording on a handle ([`Gpu::record_tape`]): [`Self::finish`] ends it and returns the tape; dropped any
    /// other way (an unwind, an early return) it abandons the recording, so the handle is usable again.
    pub struct TapeRecording<'g> {
        pub(super) gpu: &'g Gpu,
        pub(super) open: bool,
        /// The shared scratch this recording's allocations are routed to, until it ends.
        pub(super) route: Option<crate::tape::Route>,
    }

    impl TapeRecording<'_> {
        /// Stop recording and return what was recorded.
        pub fn finish(mut self) -> crate::tape::Tape {
            self.open = false;
            self.route = None;
            self.gpu.end_tape()
        }
    }

    impl Drop for TapeRecording<'_> {
        fn drop(&mut self) {
            if self.open {
                self.gpu.abandon_tape();
            }
        }
    }

    /// The open pass returned by [`Gpu::pass_scope`]; dropping it ends the
    /// pass and issues anything the backend held for it.
    pub struct PassScope<'a> {
        /// The backend the pass began on - the lane's - which ends it.
        backend: &'a dyn backend_api::Backend,
    }

    impl Drop for PassScope<'_> {
        fn drop(&mut self) {
            self.backend.end_pass();
        }
    }

    impl Drop for ScratchScope<'_> {
        fn drop(&mut self) {
            self.gpu.scratch_leave(self.lane);
        }
    }

    /// A position in an open scope's request sequence, from
    /// [`ScratchScope::mark`].
    #[derive(Clone, Copy, Debug)]
    pub struct ScratchMark(usize);

    impl ScratchScope<'_> {
        fn with_arena<R>(&self, f: impl FnOnce(&mut crate::scratch::Arena) -> R) -> R {
            let mut g = self.gpu.arena.lock().unwrap_or_else(|e| e.into_inner());
            let (_, _, a) = g.iter_mut().find(|(l, _, a)| *l == self.lane && a.active()).expect("gpu_core::scratch: the scope's arena is open");
            f(a)
        }

        /// Where this scope's request sequence is now - what [`Self::rewind`]
        /// returns to.
        pub fn mark(&self) -> ScratchMark {
            ScratchMark(self.with_arena(|a| a.cursor()))
        }

        /// Serve the requests that follow from the slots handed out since
        /// `mark`, after draining everything recorded so far.
        ///
        /// For a sequence with phases whose intermediates do not overlap - a
        /// transformer block's attention, then its FFN - this makes the scope's
        /// peak the larger phase rather than their sum. The drain is what keeps
        /// it as safe as reuse across scopes: every dispatch that read a slot
        /// has finished before the next request can be handed that slot. A slot
        /// whose buffer the caller still holds is never handed out again, so the
        /// caller drops a phase's intermediates before rewinding over them.
        pub fn rewind(&self, mark: ScratchMark) {
            self.gpu.poll_wait();
            self.with_arena(|a| a.rewind(mark.0));
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
/// Where [`Gpu::new`] would build: see [`build_target`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildTarget {
    /// A device backend (`"cuda"`, `"vulkan"`, `"wgpu"`).
    Device(&'static str),
    /// The CPU backend, because the thread or the process asked for it.
    CpuAsked,
    /// The CPU backend, because nothing else can take the work; the reason, for a refusal or a warning.
    CpuFallback(&'static str),
}

#[cfg(not(target_arch = "wasm32"))]
pub use native_facade::{
    adapter_info, backend_name, backend_selected, build_target, device_caps, discrete_gpu_count,
    available_gpu_backends, selected_backend, set_default_backend, visible_gpu_count, with_backend, backend_scope, BackendScope, wgpu_visible_gpus, Backend, Gpu, PassScope, ScratchMark,
    ScratchScope, TapeRecording, WeakGpu,
};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native_facade::with_transient_charges;

/// Process-wide, monotonic CUDA host-call totals (allocations, individual
/// launches, graph replays) - what a decode profile differences around a token
/// to show that a steady-state token pays none of the first two. All zero when
/// the CUDA backend is not in use.
#[cfg(not(target_arch = "wasm32"))]
pub use backend_cuda::{call_totals as cuda_call_totals, zeroed_by_size as cuda_zeroed_by_size, CallTotals as CudaCallTotals};
/// Where the CUDA backend finds ahead-of-time kernel images and NVRTC (set by the application before it opens a device).
#[cfg(not(target_arch = "wasm32"))]
pub use backend_cuda::{aot as cuda_aot, nvrtc as cuda_nvrtc};

/// What `Gpu::try_storage` and friends return when the process-wide ceiling
/// (`--limit-vram-total`/`--limit-ram-total`) refuses an allocation.
/// Re-exported so a caller handling a refusal needs no direct `memauth`
/// dependency of its own.
pub use memauth::Denied;

// ---- wasm facade ------------------------------------------------------------

// On wasm there is only the wgpu/WebGPU backend; `Gpu` wraps it concretely (no
// `dyn`), and device init / read-back are async (no blocking executor / poll in
// the browser). Model code that uses `gpu_core::{Gpu, DeviceBuffer, Step}`
// compiles unchanged against either target.
#[cfg(target_arch = "wasm32")]
mod wasm_facade {
    use super::{DeviceBuffer, Step};
    use backend_api::{Backend, BufUsage, StepMeta};
    use backend_wgpu::WgpuBackend;
    use std::sync::Mutex;

    pub struct Gpu {
        inner: WgpuBackend,
        names: crate::KernelSet,
        counters: Mutex<crate::cost::CostReport>,
        /// See the native facade: online tallying is off until
        /// `reset_ops_counters` arms it.
        cost_enabled: std::sync::atomic::AtomicBool,
        /// See the native facade / [`crate::upgrade`].
        upgrades: Vec<crate::upgrade::Active>,
    }

    impl Gpu {
        /// Async device init + pipeline compile (the browser has no blocking
        /// executor, so there is no synchronous `new`).
        pub async fn new_async(kernels: &[(&str, &str)]) -> Gpu {
            let expanded = crate::upgrade::expand(kernels, false);
            let kernels: &[(&str, &str)] = expanded.as_deref().unwrap_or(kernels);
            let inner = WgpuBackend::new_async(kernels).await;
            // The one place this facade sees kernel SOURCE, so it is where
            // each kernel's thread mapping is read. Without it
            // `Dispatch::Workgroups` would find no recorded workgroup size
            // here and quietly multiply by one.
            let names = crate::KernelSet::new(kernels);
            let upgrades = crate::upgrade::resolve(&names, &Backend::caps(&inner));
            Gpu { inner, names, counters: Mutex::new(Default::default()), cost_enabled: std::sync::atomic::AtomicBool::new(false), upgrades }
        }

        pub fn storage(&self, n: u64) -> DeviceBuffer {
            Backend::storage(&self.inner, n)
        }
        pub fn storage_init(&self, name: &str, data: &[f32]) -> DeviceBuffer {
            Backend::storage_init(&self.inner, name, data)
        }
        pub fn buffer(&self, label: &str, size: u64, usage: BufUsage) -> DeviceBuffer {
            Backend::buffer(&self.inner, label, size, usage)
        }
        pub fn uniform_dynamic(&self, len: usize) -> DeviceBuffer {
            Backend::uniform_dynamic(&self.inner, len)
        }
        pub fn write(&self, buf: &DeviceBuffer, data: &[u32]) {
            Backend::write(&self.inner, buf, data)
        }
        /// [`Self::write`] for a host `f32` slice. Kept in step with the native
        /// facade so a model is written once against one `Gpu` surface.
        pub fn write_f32(&self, buf: &DeviceBuffer, data: &[f32]) {
            self.write(buf, bytemuck::cast_slice(data))
        }
        /// [`Self::write`] starting at word `offset_words` of `buf`: WebGPU's
        /// `queue.writeBuffer` at a byte offset.
        pub fn write_at(&self, buf: &DeviceBuffer, offset_words: u64, data: &[u32]) {
            Backend::write_at(&self.inner, buf, offset_words, data)
        }
        /// [`Self::write_at`] for a host `f32` slice.
        pub fn write_f32_at(&self, buf: &DeviceBuffer, offset_words: u64, data: &[f32]) {
            self.write_at(buf, offset_words, bytemuck::cast_slice(data))
        }
        /// See the native facade's `Gpu::dispatch`. Kept in step with it so a
        /// model states its dispatch unit once and compiles for either target.
        pub fn dispatch(&self, kind: usize, bufs: &[&DeviceBuffer], params: &[u32], grid: crate::Dispatch) -> Step {
            let threads = self.threads_for(kind, grid);
            self.step_unchecked(kind, bufs, params, threads)
        }
        /// [`Self::dispatch`] for a kernel reading bound sub-ranges.
        pub fn dispatch_sliced(
            &self,
            kind: usize,
            bufs: &[&DeviceBuffer],
            offsets: &[(u64, u64)],
            params: &[u32],
            grid: crate::Dispatch,
        ) -> Step {
            let threads = self.threads_for(kind, grid);
            self.step_sliced_unchecked(kind, bufs, offsets, params, threads)
        }
        /// This handle's thread mapping for kernel slot `kind`.
        pub fn kernel_grid_at(&self, kind: usize) -> Option<crate::KernelGrid> {
            self.names.grid(kind)
        }
        /// See the native facade's `Gpu::priced_as_chain`.
        pub fn priced_as_chain(&self, step: Step, chain: &[Step]) -> Step {
            crate::cost::priced_as_chain(&self.names, step, chain)
        }
        /// See the native facade's `Gpu::portable_work`.
        pub fn portable_work(&self, steps: &[Step]) -> Option<Vec<backend_api::PortableDispatch>> {
            crate::cost::portable_work(&self.names, steps)
        }
        /// See the native facade's `Gpu::threads_for`.
        pub fn threads_for(&self, kind: usize, grid: crate::Dispatch) -> u32 {
            match grid {
                crate::Dispatch::Threads(n) => n,
                crate::Dispatch::Workgroups(n) => {
                    n.saturating_mul(self.kernel_grid_at(kind).map(|g| g.wg_size).unwrap_or(1))
                }
            }
        }
        /// Panic if `kind` names a kernel whose threads share one item - the
        /// native facade's `refuse_cooperative`, for the same reason.
        fn refuse_cooperative(&self, kind: usize) {
            if let Some(g) = self.kernel_grid_at(kind) {
                assert!(
                    !g.cooperative,
                    "kernel '{}' is workgroup-cooperative ({} threads per workgroup share one item), \
                     so a raw thread count cannot describe its dispatch. Use \
                     dispatch(kind, bufs, params, Dispatch::Workgroups(items)).",
                    self.names.get(kind).map(String::as_str).unwrap_or("?"),
                    g.wg_size
                );
            }
        }
        pub fn step(&self, kind: usize, bufs: &[&DeviceBuffer], params: &[u32], threads: u32) -> Step {
            self.refuse_cooperative(kind);
            self.step_unchecked(kind, bufs, params, threads)
        }
        fn step_unchecked(&self, kind: usize, bufs: &[&DeviceBuffer], params: &[u32], threads: u32) -> Step {
            crate::assert_no_output_alias(bufs);
            let (k, t) = crate::upgrade::apply(&self.upgrades, kind, Some(params), threads);
            crate::refuse_short_params(self.names.get(k).map(String::as_str).unwrap_or("?"), self.kernel_grid_at(k), params);
            Backend::step(&self.inner, k, bufs, params, t)
                .with_meta(StepMeta { kernel: kind, params: Some(params.to_vec()), threads })
        }
        pub fn step_sliced(&self, kind: usize, bufs: &[&DeviceBuffer], offsets: &[(u64, u64)], params: &[u32], threads: u32) -> Step {
            self.refuse_cooperative(kind);
            self.step_sliced_unchecked(kind, bufs, offsets, params, threads)
        }
        fn step_sliced_unchecked(&self, kind: usize, bufs: &[&DeviceBuffer], offsets: &[(u64, u64)], params: &[u32], threads: u32) -> Step {
            let (k, t) = crate::upgrade::apply(&self.upgrades, kind, Some(params), threads);
            crate::refuse_short_params(self.names.get(k).map(String::as_str).unwrap_or("?"), self.kernel_grid_at(k), params);
            Backend::step_sliced(&self.inner, k, bufs, offsets, params, t)
                .with_meta(StepMeta { kernel: kind, params: Some(params.to_vec()), threads })
        }
        pub fn step_buf(&self, kind: usize, ubuf: &DeviceBuffer, bufs: &[&DeviceBuffer], threads: u32) -> Step {
            let (k, t) = crate::upgrade::apply(&self.upgrades, kind, None, threads);
            Backend::step_buf(&self.inner, k, ubuf, bufs, t)
                .with_meta(StepMeta { kernel: kind, params: None, threads })
        }
        /// See the native facade's `step_buf_shaped` - closes the same
        /// `crate::upgrade` blind spot for the wasm/WebGPU target.
        pub fn step_buf_shaped(
            &self,
            kind: usize,
            ubuf: &DeviceBuffer,
            bufs: &[&DeviceBuffer],
            shape: &[u32],
            threads: u32,
        ) -> Step {
            let (k, t) = crate::upgrade::apply(&self.upgrades, kind, Some(shape), threads);
            Backend::step_buf(&self.inner, k, ubuf, bufs, t)
                .with_meta(StepMeta { kernel: kind, params: Some(shape.to_vec()), threads })
        }
        pub fn submit(&self, clears: &[&DeviceBuffer], steps: &[Step]) {
            // Off until armed - see the native facade's `submit`.
            if !steps.is_empty() && self.cost_enabled.load(std::sync::atomic::Ordering::Relaxed) {
                let mut ctr = self.counters.lock().unwrap_or_else(|e| e.into_inner());
                crate::cost::tally(&mut ctr, &self.names, steps);
            }
            // Thread-scoped offline recording - see the native facade's `submit`.
            if crate::cost::record_submitted(&self.names, steps) {
                return;
            }
            Backend::submit(&self.inner, clears, steps)
        }

        /// OFFLINE cost of a recorded step list - see the native facade.
        pub fn cost_of(&self, steps: &[Step]) -> crate::cost::CostReport {
            let mut r = crate::cost::CostReport::default();
            crate::cost::tally(&mut r, &self.names, steps);
            r
        }

        /// ONLINE counters accumulated at `submit` - see the native facade.
        pub fn ops_counters(&self) -> crate::cost::CostReport {
            self.counters.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }

        /// Reset the online counters and arm tallying - see the native facade.
        pub fn reset_ops_counters(&self) {
            self.cost_enabled.store(true, std::sync::atomic::Ordering::Relaxed);
            *self.counters.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
        }

        /// Async buffer readback (browser): awaits the map callback.
        pub async fn read_async(&self, buf: &DeviceBuffer, n: usize) -> Vec<f32> {
            self.inner.read_async_buf(buf, n).await
        }

        /// Device capabilities (the browser floor plus whatever WebGPU reports).
        pub fn caps(&self) -> backend_api::DeviceCaps {
            Backend::caps(&self.inner)
        }

        /// See the native facade: the largest storage binding, read from the
        /// limits the WebGPU device was granted.
        pub fn max_storage_binding_bytes(&self) -> u64 {
            self.inner.max_storage_binding_bytes()
        }

        /// See the native facade: the largest single buffer, read from the
        /// limits the WebGPU device was granted.
        pub fn max_buffer_bytes(&self) -> u64 {
            self.inner.max_buffer_bytes()
        }

        /// The registered name of pipeline slot `kind` on this handle.
        pub fn kernel_name(&self, kind: usize) -> Option<&str> {
            self.names.get(kind).map(|s| s.as_str())
        }

        /// The pipeline slot a kernel name occupies - see the native facade's
        /// `kernel_index`; shared block builders use it to pick an optional
        /// kernel variant without changing every model's `KernelIds`.
        /// See the native facade's `compile_all`.
        pub fn compile_all(&self) -> Result<(), String> {
            backend_api::Backend::compile_all(&self.inner)
        }

        pub fn kernel_index(&self, name: &str) -> Option<usize> {
            self.names.iter().position(|n| n == name)
        }

        /// See the native facade's `twin_of`.
        pub fn twin_of(&self, kind: usize) -> Option<usize> {
            self.twin_for(kind, crate::select::KernelVariant::WorkgroupPerOutput)
        }

        /// [`Self::twin_of`] for the twin of another candidate family (`select::KernelVariant::RowTiled`: the extended
        /// attention's query-tiled form), or `None` when that kernel has none or this handle does not carry it.
        pub fn twin_for(&self, kind: usize, variant: crate::select::KernelVariant) -> Option<usize> {
            self.kernel_index(crate::upgrade::twin_name(self.names.get(kind)?, variant)?)
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub use wasm_facade::Gpu;

/// Reject a dispatch that binds its OUTPUT buffer as an input as well.
///
/// wgpu treats `STORAGE_READ_WRITE` as exclusive within one dispatch, so
/// `f(x, y, x)` is a validation error there even though the CPU backend would
/// happily run it - the failure then shows up only on GPU, often surfacing at
/// an unrelated later call. Binding a buffer twice READ-ONLY is fine (the
/// chunked-attention trio deliberately binds one fused qkv buffer as both the
/// q and kv views), so only the output slot is checked. Kernels that must
/// accumulate into themselves have a dedicated `*_inplace` form with a single
/// read_write binding.
#[track_caller]
fn assert_no_output_alias(bufs: &[&DeviceBuffer]) {
    // The output is the last binding (for the `*_inplace` family it is the
    // first, but then the *other* operand is last, so the same test holds).
    if let Some(out) = bufs.last() {
        if bufs.iter().filter(|b| b.alloc_id() == out.alloc_id()).count() > 1 {
            panic!(
                "dispatch binds its output buffer as an input as well; this is a \
                 wgpu usage-scope violation (STORAGE_READ_WRITE is exclusive). \
                 Use the kernel's *_inplace form, or write to a distinct buffer."
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A CUDA handle opens, and is charged against, the card the ambient
    /// selection resolves to - not ordinal 0 under the selected card's pool.
    #[test]
    fn a_cuda_handle_is_opened_and_charged_on_the_selected_card() {
        let second = crate::devices::DeviceId {
            index: 1,
            identity: backend_api::GpuIdentity {
                name: "second".into(),
                vendor_id: 0x10de,
                device_id: 0,
                uuid: Some([7; 16]),
                pci_bus: None,
                ordinal: 1,
                vram_bytes: 0,
                class: DeviceClass::DiscreteGpu,
            },
        };
        let (id, pool) = Gpu::cuda_target(Some(&second));
        assert_eq!(id.as_ref(), Some(&second.identity), "the selected card is opened by identity");
        assert_eq!(pool, memauth::Device::Gpu(1), "and charged to its own canonical index");
        let (id, pool) = Gpu::cuda_target(None);
        assert!(id.is_none(), "with no enumerated card the first CUDA ordinal is opened");
        assert_eq!(pool, memauth::Device::Gpu(0), "and charged to gpu0, the card that ordinal is");
    }

    /// Placement is opt-in and honest: the device policy is the ordinary buffer
    /// everywhere, and a backend with no shared memory refuses the others
    /// instead of quietly giving back device memory.
    #[test]
    fn placement_policies_are_refused_where_the_backend_cannot_honour_them() {
        let gpu = Gpu::new_cpu(&[("add2", kernels::ADD2)]);
        assert_eq!(gpu.placement_facts(), PlacementFacts::NONE);
        assert!(gpu.try_alloc_placed("device", 64, AllocPolicy::Device).is_ok());
        for policy in [AllocPolicy::Managed, AllocPolicy::System, AllocPolicy::Pinned] {
            let e = gpu.try_alloc_placed("placed", 64, policy).err().expect("refused");
            assert!(e.contains("cannot make"), "{e}");
        }
        assert_eq!(gpu.placed_pool(AllocPolicy::System), memauth::Device::Cpu, "system memory is the host's bytes");
        assert_eq!(gpu.placed_pool(AllocPolicy::Pinned), memauth::Device::Cpu, "pinned memory is the host's bytes");
        assert_eq!(gpu.placed_pool(AllocPolicy::Device), gpu.memory_device());
    }

    #[test]
    fn f_packs_float_bits() {
        assert_eq!(f(1.0), 1.0f32.to_bits());
        assert_eq!(f(-2.5), (-2.5f32).to_bits());
        assert_eq!(f32::from_bits(f(7.2589)), 7.2589f32);
    }

    /// The capability contract every consumer relies on: fp32 is always
    /// available, the CPU backend reports itself honestly (class, cores,
    /// unified memory), and nothing unknowable is assumed present.
    #[test]
    fn cpu_caps_are_honest() {
        let gpu = Gpu::new_cpu(&[("add2", kernels::ADD2)]);
        let c = gpu.caps();
        assert_eq!(c.class, DeviceClass::Cpu);
        assert!(c.numeric.f32, "fp32 is the portable baseline - always true");
        assert!(c.compute_units.unwrap_or(0) >= 1);
        assert!(c.unified_memory, "host memory IS device memory on the CPU");
        // The CPU JIT cannot run the multi-barrier packed-int8 GEMMs, and
        // fast-f16/coop-matrix don't exist there: claiming any of these would
        // send a selector down a path that cannot execute.
        assert!(!c.numeric.int8_dot && !c.numeric.f16 && !c.numeric.coop_matrix);
    }

    /// A template-specialised kernel (S3) is just another (name, source) pair:
    /// it compiles and runs beside its base through the ordinary backend path,
    /// and the tuned constant actually changes what executes.
    #[test]
    fn specialised_kernel_variant_runs_beside_its_base() {
        static SRC: &str = "const SCALE: u32 = 2u;\n\
            struct P { n: u32 };\n\
            @group(0) @binding(0) var<uniform> p: P;\n\
            @group(0) @binding(1) var<storage, read> x: array<f32>;\n\
            @group(0) @binding(2) var<storage, read_write> y: array<f32>;\n\
            @compute @workgroup_size(64)\n\
            fn main(@builtin(global_invocation_id) gid: vec3<u32>,\n\
                    @builtin(num_workgroups) nwg: vec3<u32>) {\n\
                let i = gid.y * (nwg.x * 64u) + gid.x;\n\
                if (i >= p.n) { return; }\n\
                y[i] = x[i] * f32(SCALE);\n\
            }";
        let (name, spec) = kernels::template::interned("scale", SRC, &[("SCALE", 5)]).unwrap();
        let gpu = Gpu::new_cpu(&[("scale", SRC), (name, spec)]);
        let x = gpu.storage_init("x", &[1.0, 2.0, 3.0]);
        let y = gpu.storage(3);
        let s0 = gpu.step(0, &[&x, &y], &[3], 3);
        gpu.submit(&[], &[s0]);
        assert_eq!(gpu.read(&y, 3), vec![2.0, 4.0, 6.0], "base kernel: SCALE=2");
        let s1 = gpu.step(1, &[&x, &y], &[3], 3);
        gpu.submit(&[], &[s1]);
        assert_eq!(gpu.read(&y, 3), vec![5.0, 10.0, 15.0], "variant: SCALE=5");
    }

    /// A kernel's thread mapping is read from its CODE, never from its prose.
    ///
    /// The shaders that discuss `workgroupBarrier` in a header without using
    /// one are not hypothetical: eight of them exist, and most say so exactly
    /// because their one-thread-per-item shape is the interesting fact about
    /// them. Calling those cooperative makes `Gpu::step` refuse a correct
    /// dispatch, and the obvious way to satisfy it - counting the same number
    /// in workgroups - asks for a grid 64x too small.
    #[test]
    fn a_barrier_named_only_in_a_comment_is_not_a_barrier() {
        let prose = "// this kernel needs no workgroupBarrier(), unlike the tiled one\n\
                     /* nor a /* nested */ one */\n\
                     @compute @workgroup_size(64)\n\
                     fn main() {}";
        assert_eq!(crate::parse_kernel_grid(prose), crate::KernelGrid { wg_size: 64, cooperative: false, params_words: None, written_bindings: 0 });

        let real = "// a tiled GEMM\n\
                    @compute @workgroup_size(16, 16)\n\
                    fn main() { workgroupBarrier(); }";
        assert_eq!(crate::parse_kernel_grid(real), crate::KernelGrid { wg_size: 256, cooperative: true, params_words: None, written_bindings: 0 });
    }

    /// The uniform block's size is read from the struct the kernel actually
    /// binds as `var<uniform>`, in 32-bit words, and only when every field is
    /// a scalar - a nested/vector layout carries WGSL alignment padding this
    /// reading does not model, so it declines rather than guess.
    #[test]
    fn params_words_are_read_from_the_bound_uniform_struct() {
        let flat = "struct Params {\n  d: u32, // rows\n  rows: u32,\n  eps: f32,\n};\n\
                    @group(0) @binding(3) var<uniform> p: Params;";
        assert_eq!(crate::parse_params_words(flat), Some(3));

        let renamed = "struct Knobs { a: u32, b: i32 }\n@group(0) @binding(0) var<uniform> pr: Knobs;";
        assert_eq!(crate::parse_params_words(renamed), Some(2));

        let nested = "struct View { m: vec4<f32>, };\nstruct Params { v: View, n: u32, };\n\
                      @group(0) @binding(0) var<uniform> p: Params;";
        assert_eq!(crate::parse_params_words(nested), None);

        let commented = "/* struct Params { a: u32, b: u32, c: u32 } */\n\
                         struct Params { a: u32 };\n@group(0) @binding(0) var<uniform> p: Params;";
        assert_eq!(crate::parse_params_words(commented), Some(1));

        assert_eq!(crate::parse_params_words("fn main() {}"), None);
    }

    /// A params list SHORTER than the kernel's uniform block is refused at
    /// the dispatch, naming the kernel.
    ///
    /// The backends zero-pad the uniform to its 16-byte binding size, so a
    /// missing trailing field is not an error anywhere else: it silently
    /// reads 0. That is how an `eps` field added to a kernel becomes
    /// `eps = 0.0` at every call site nobody updated.
    #[test]
    #[should_panic(expected = "rmsnorm")]
    fn a_dispatch_shorter_than_its_params_block_is_refused() {
        let gpu = Gpu::new_cpu(&[("rmsnorm", kernels::RMSNORM)]);
        let x = gpu.storage_init("x", &[1.0, 2.0, 3.0, 4.0]);
        let w = gpu.storage_init("w", &[1.0; 4]);
        let out = gpu.storage(4);
        // `rmsnorm` declares {d_model, seq_len, eps}; eps is missing here.
        let _ = gpu.step(0, &[&x, &w, &out], &[4, 1], 1);
    }

    /// Passing the full block still dispatches (and passing MORE words than
    /// the block holds stays legal: shared call sites hand one list to
    /// several variants whose blocks differ in length).
    #[test]
    fn a_dispatch_with_the_full_params_block_runs() {
        let gpu = Gpu::new_cpu(&[("rmsnorm", kernels::RMSNORM)]);
        let x = gpu.storage_init("x", &[1.0, 2.0, 3.0, 4.0]);
        let w = gpu.storage_init("w", &[1.0; 4]);
        let out = gpu.storage(4);
        let s = gpu.step(0, &[&x, &w, &out], &[4, 1, f(1e-6), 7], 1);
        gpu.submit(&[], &[s]);
        let y = gpu.read(&out, 4);
        let rms = ((1.0f32 + 4.0 + 9.0 + 16.0) / 4.0 + 1e-6).sqrt();
        for (i, v) in y.iter().enumerate() {
            assert!((v - (i as f32 + 1.0) / rms).abs() < 1e-6, "{y:?}");
        }
    }

    /// Kernel with its read_write binding FIRST, so the aliasing it guards against is
    /// not the "output is the last binding" case `assert_no_output_alias` already knows.
    const ACCUMULATE: &str = "struct P { n: u32 }\n\
        @group(0) @binding(0) var<uniform> p: P;\n\
        @group(0) @binding(1) var<storage, read_write> acc: array<f32>;\n\
        @group(0) @binding(2)\nvar<storage, read> x: array<f32>;\n\
        @group(0) @binding(3) var<storage, read> y: array<f32>;\n\
        @compute @workgroup_size(64)\n\
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) { if (gid.x < p.n) { acc[gid.x] = x[gid.x] + y[gid.x]; } }";

    #[test]
    fn the_written_bindings_are_read_from_the_source() {
        assert_eq!(crate::parse_written_bindings(ACCUMULATE), 0b0010);
        assert_eq!(crate::parse_written_bindings(kernels::ADD2), 0b1000, "the output is the last of three storage bindings");
        let commented = "// @group(0) @binding(1) var<storage, read_write> a: array<f32>;\n@group(0) @binding(2) var<storage, read> b: array<f32>;";
        assert_eq!(crate::parse_written_bindings(commented), 0);
    }

    /// A buffer bound to a `read_write` slot and to any other slot of one dispatch is a
    /// wgpu validation error on a GPU, so it is refused here, on any backend, naming the
    /// kernel; read-only repeats stay legal.
    #[test]
    #[should_panic(expected = "kernel 'accumulate' binds one buffer as both binding 1 and binding 2")]
    fn a_written_buffer_bound_twice_is_refused_naming_the_kernel() {
        let gpu = Gpu::new_cpu(&[("accumulate", ACCUMULATE)]);
        let a = gpu.storage_init("a", &[1.0, 2.0]);
        let y = gpu.storage_init("y", &[1.0, 2.0]);
        let _ = gpu.step(0, &[&a, &a, &y], &[2], 2);
    }

    #[test]
    fn a_read_only_buffer_may_be_bound_twice() {
        let gpu = Gpu::new_cpu(&[("accumulate", ACCUMULATE)]);
        let acc = gpu.storage(2);
        let x = gpu.storage_init("x", &[1.0, 2.0]);
        let step = gpu.step(0, &[&acc, &x, &x], &[2], 2);
        gpu.submit(&[], &[step]);
        assert_eq!(gpu.read(&acc, 2), vec![2.0, 4.0]);
    }

    #[test]
    fn dispatch_storage_and_readback() {
        // Exercises the whole plumbing: storage_init, step, submit, read. Uses the
        // CPU backend so it runs on headless CI with no GPU (both backends share
        // this dispatch contract, so it covers the wgpu path's plumbing too).
        let gpu = Gpu::new_cpu(&[("add2", kernels::ADD2)]);
        let a = gpu.storage_init("a", &[1.0, 2.0, 3.0, 4.0]);
        let b = gpu.storage_init("b", &[10.0, 20.0, 30.0, 40.0]);
        let out = gpu.storage(4);
        let step = gpu.step(0, &[&a, &b, &out], &[4], 4);
        gpu.submit(&[], &[step]);
        assert_eq!(gpu.read(&out, 4), vec![11.0, 22.0, 33.0, 44.0]);
    }

    /// Same dispatch contract on the native **Vulkan** backend, when a Vulkan
    /// device/ICD is present. Skips (does not fail) on hosts without Vulkan, so CI
    /// stays green; on a real device it validates the ash pipeline/descriptor/
    /// barrier/readback path against the CPU reference result.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn vulkan_dispatch_storage_and_readback() {
        let gpu = match Gpu::try_new_vulkan(&[("add2", kernels::ADD2)]) {
            Ok(g) => g,
            Err(e) => {
                brain_testutil::skip_unavailable(&format!("no Vulkan device: {e}"));
                return;
            }
        };
        let a = gpu.storage_init("a", &[1.0, 2.0, 3.0, 4.0]);
        let b = gpu.storage_init("b", &[10.0, 20.0, 30.0, 40.0]);
        let out = gpu.storage(4);
        let step = gpu.step(0, &[&a, &b, &out], &[4], 4);
        gpu.submit(&[], &[step]);
        assert_eq!(gpu.read(&out, 4), vec![11.0, 22.0, 33.0, 44.0]);

        // Multi-dispatch with a read-after-write dependency exercises the inter-
        // dispatch memory barrier: out2 = (a+b) + b.
        let out2 = gpu.storage(4);
        let s1 = gpu.step(0, &[&a, &b, &out], &[4], 4);
        let s2 = gpu.step(0, &[&out, &b, &out2], &[4], 4);
        gpu.submit(&[], &[s1, s2]);
        assert_eq!(gpu.read(&out2, 4), vec![21.0, 42.0, 63.0, 84.0]);
    }
}
