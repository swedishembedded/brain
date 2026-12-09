// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! wgpu eager [`Backend`] - the portable GPU backend (Vulkan/Metal/DX12/GL on
//! native, WebGPU on wasm). A WGSL kernel is compiled into its compute pipeline
//! the first time a dispatch of it is recorded, not when its kernel set is
//! registered, so a handle pays only for the kernels it runs; dispatches are
//! lazily accumulated and flushed into a single compute pass per forward (see
//! [`WgpuBackend::submit`]).
//!
//! The inherent methods operate on native `wgpu::Buffer`/[`WgpuStep`]; the thin
//! `impl Backend` downcasts the neutral [`DeviceBuffer`]/[`Step`] handles and
//! delegates to them, so `brain-gpu-core` can treat this as a `dyn Backend`.

use backend_api::{Backend, BufUsage, DeviceBuffer, NumericSupport, Step};
use wgpu::util::DeviceExt;

/// A recorded dispatch: (pipeline index, bind group, grid_x, grid_y, sliced). The
/// grid is 1D (grid_y = 1) until the workgroup count exceeds the per-dimension
/// limit, then it tiles into Y; shaders reconstruct the linear thread index from
/// `num_workgroups`, so the split is transparent.
///
/// `sliced` is true when any storage buffer in the bind group is bound at a
/// non-zero offset (built by [`WgpuBackend::step_sliced`]) -- see
/// [`WgpuBackend::flush_serialized`]'s doc comment for why this needs tracking
/// per dispatch at all.
pub type WgpuStep = (usize, wgpu::BindGroup, u32, u32, bool);

/// What adapter this process actually got. Captured the first time a backend is
/// built, so callers can *record* it rather than only see it on stderr.
///
/// `software` is the load-bearing field: a box with no real GPU still serves
/// `--device gpu` through a software rasteriser (llvmpipe/lavapipe/SwiftShader).
/// A benchmark that reports such a run as a "GPU number" is worse than useless,
/// so `brain perf` embeds this in every result artifact.
#[derive(Clone, Debug)]
pub struct AdapterDesc {
    /// `"<name> (<device_type>, <backend>)"` - the same text `log_adapter` prints.
    pub description: String,
    pub name: String,
    pub device_type: String,
    pub backend: String,
    pub software: bool,
}

static ADAPTER: std::sync::OnceLock<AdapterDesc> = std::sync::OnceLock::new();

/// The instance options every backend is built from.
///
/// wgpu's default `InstanceFlags` are `from_build_config()`, which turns on
/// `DEBUG | VALIDATION` whenever `debug_assertions` is set - so a plain
/// `cargo test` / `make build` silently enables the Vulkan validation layers and
/// `VK_EXT_debug_utils` object naming, while `make release` does not.
///
/// That divergence is not harmless: on a software Vulkan ICD (lavapipe, the only
/// Vulkan device on a box with no real GPU) `vkSetDebugUtilsObjectNameEXT`
/// faults inside the loader, so every debug-profile test that writes a buffer
/// from more than one thread dies with SIGSEGV in `libvulkan.so.1`. Validation
/// also costs real time in exactly the builds used for iterating.
///
/// So: opt **in**, never by default. `backend_api::set_gpu_validation` restores
/// the layers when you actually want them, and debug and release build the same
/// instance.
fn instance_descriptor() -> wgpu::InstanceDescriptor {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    // PRIMARY (Vulkan/Metal/DX12/WebGPU) - never the GL fallback. brain reaches
    // old GPUs through Vulkan and browsers through WebGPU, so GL adds nothing;
    // enumerating it initialises EGL, and the EGL driver cores are the crash
    // site of two distinct suite failures: Mesa's loader faulted under
    // concurrent debug-build init (lavapipe, SIGSEGV in libvulkan), and
    // NVIDIA's eglcore worker thread ("[vkps] Update") segfaulted
    // intermittently while tests ran concurrently.
    desc.backends = wgpu::Backends::PRIMARY;
    desc.flags = instance_flags(backend_api::gpu_validation());
    desc
}

/// The instance flags a validation level asks for: none by default, wgpu's debug and validation flags for any layer
/// level (GPU-assisted checks exist only on the native Vulkan backend).
fn instance_flags(validation: backend_api::GpuValidation) -> wgpu::InstanceFlags {
    match validation {
        backend_api::GpuValidation::Off => wgpu::InstanceFlags::empty(),
        backend_api::GpuValidation::Layers | backend_api::GpuValidation::GpuAssisted => wgpu::InstanceFlags::debugging(),
    }
}

/// The process's ONE `wgpu::Instance`, created on first use and never
/// destroyed.
///
/// This is a correctness requirement, not an optimisation. Creating a
/// `wgpu::Instance` makes the Vulkan loader `dlopen` every installed ICD, and
/// destroying the last one makes it `dlclose` them again. Some vendor ICDs do
/// not survive that cycle: with the NVIDIA driver the loader still *finds* the
/// shared object on the tenth round but can no longer resolve
/// `vkCreateInstance` through it, reporting
///
/// ```text
/// loader_scanned_icd_add: Could not get 'vkCreateInstance' via
///     'vk_icdGetInstanceProcAddr' for ICD libGLX_nvidia.so.0
/// ```
///
/// From that point the process enumerates ZERO physical GPUs while every
/// other process still sees the cards. That is silent rather than fatal,
/// because [`WgpuBackend::new_on_async`] then falls back to `request_adapter`,
/// which hands back the software rasteriser - so the run continues on a CPU
/// adapter whose `max_storage_buffer_binding_size` is a fraction of the real
/// card's, until the first allocation that needs the real card's limits dies
/// in `create_bind_group` validation instead.
///
/// A process reaches that point easily: every model built on "open a fresh
/// device per forward call" creates an instance per call, and nine were
/// enough to kill enumeration for the rest of the process. Keeping exactly
/// one instance alive for the process lifetime means the loader never unloads
/// an ICD at all, so the cycle that breaks it cannot happen. An instance owns
/// no VRAM and no per-device state - devices built from it are still created
/// and destroyed normally - so nothing is leaked by holding it beyond the
/// handful of driver handles a Vulkan instance needs.
#[cfg(not(target_arch = "wasm32"))]
fn instance() -> &'static wgpu::Instance {
    static INSTANCE: std::sync::OnceLock<wgpu::Instance> = std::sync::OnceLock::new();
    INSTANCE.get_or_init(|| {
        tracing::info!("creating the process-lifetime wgpu::Instance (once, never destroyed)");
        wgpu::Instance::new(instance_descriptor())
    })
}

/// wasm has one WebGPU implementation, no ICD loader and no `dlclose`, so the
/// native single-instance rule above has nothing to protect against there;
/// `wgpu::Instance` is also not `Sync` on that target, so it could not live in
/// a `static` anyway.
#[cfg(target_arch = "wasm32")]
fn instance() -> wgpu::Instance {
    wgpu::Instance::new(instance_descriptor())
}

/// Serialises backend construction/teardown against every other THREAD in
/// this process.
///
/// Building a backend creates a `wgpu::Instance`, which enumerates **every**
/// graphics backend - including GL via EGL. Mesa's EGL/GL loader is not safe
/// to enter concurrently from several threads in one process: doing so
/// faults inside the driver (seen as `MESA: error: ZINK: failed to choose
/// pdev` followed by SIGSEGV) whenever more than one test thread builds a
/// device at the same time.
///
/// Deliberately NOT cross-process: a host-wide lock here once caused one
/// brain process's device work to stall an unrelated process targeting a
/// different, idle card, with neither side able to see why - coordinating
/// GPU access across processes is a scheduling decision for whatever embeds
/// brain, not something this library should impose. See
/// [`backend_api::hardware`]'s own module doc for the full reasoning.
///
/// [`backend_api::hardware::device_init_lock`] is shared with every other
/// backend that opens the same silicon - `brain-vulkan` reaches the same
/// P40s through raw `ash` and takes the same lock, which it could not do
/// while this lived here as a private function.
#[cfg(not(target_arch = "wasm32"))]
fn init_lock() -> backend_api::hardware::DeviceInitGuard {
    backend_api::hardware::device_init_lock()
}

/// The adapter this process selected, or `None` if no wgpu backend was built
/// (e.g. a pure `--device cpu` run).
pub fn adapter_desc() -> Option<AdapterDesc> {
    ADAPTER.get().cloned()
}

// ---- adapter identity (canonical-registry matching) -------------------------

/// Identity of one wgpu adapter. `wgpu::AdapterInfo` exposes neither the PCI
/// bus id nor the device UUID, so for Vulkan-backed adapters both are read off
/// the raw `VkPhysicalDevice` through the `Adapter::as_hal` escape hatch
/// (wgpu-hal and this crate share the same `ash` 0.38, so the types line up).
/// Non-Vulkan adapters carry only the fallback key (vendor:device + ordinal).
///
/// The property-query sequence intentionally mirrors `backend-vulkan`'s
/// `pd_identity` rather than calling it: backends depend only on
/// `brain-backend-api` (a cross-backend dependency would break that layering),
/// and both sides must fill `GpuIdentity` identically for `same_device` to
/// match across enumerations - the contract `backend_api::GpuIdentity` states.
///
/// `ordinal` is the position among adapters with the same (vendor, device) pair
/// in the caller's enumeration order - for Vulkan adapters that order is
/// `vkEnumeratePhysicalDevices` (the same ICD order the ash enumeration in
/// `backend-vulkan` sees), which is what makes the fallback key match across
/// the two enumerations.
#[cfg(not(target_arch = "wasm32"))]
fn adapter_identity(adapter: &wgpu::Adapter, ordinal: usize) -> backend_api::GpuIdentity {
    let info = adapter.get_info();
    let (uuid, pci_bus, vram_bytes) = vulkan_identity(adapter).unwrap_or((None, None, 0));
    backend_api::GpuIdentity {
        name: info.name.clone(),
        vendor_id: info.vendor,
        device_id: info.device,
        uuid,
        pci_bus,
        ordinal,
        vram_bytes,
        class: match info.device_type {
            wgpu::DeviceType::DiscreteGpu => backend_api::DeviceClass::DiscreteGpu,
            wgpu::DeviceType::Cpu => backend_api::DeviceClass::Cpu,
            _ => backend_api::DeviceClass::IntegratedGpu,
        },
    }
}

/// The device UUID, PCI bus id and largest device-local heap of a
/// Vulkan-backed adapter, read off its raw `VkPhysicalDevice`; `None` for any
/// other adapter.
#[cfg(all(not(target_arch = "wasm32"), not(target_vendor = "apple")))]
fn vulkan_identity(adapter: &wgpu::Adapter) -> Option<(Option<[u8; 16]>, Option<String>, u64)> {
    use ash::vk;
    if adapter.get_info().backend != wgpu::Backend::Vulkan {
        return None;
    }
    // SAFETY: the guard is only dereferenced, never destroyed; the raw
    // handles are used for read-only property queries.
    let hal = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }?;
    let instance = hal.shared_instance().raw_instance();
    let pd = hal.raw_physical_device();
    // SAFETY: read-only property queries on a live physical device.
    unsafe {
        let mut idp = vk::PhysicalDeviceIDProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut idp);
        instance.get_physical_device_properties2(pd, &mut p2);
        let uuid = (idp.device_uuid != [0u8; 16]).then_some(idp.device_uuid);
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
        Some((uuid, pci_bus, vram_bytes))
    }
}

/// wgpu has no Vulkan backend on Apple systems (Metal is theirs), so no
/// adapter there carries a `VkPhysicalDevice` to read.
#[cfg(all(not(target_arch = "wasm32"), target_vendor = "apple"))]
fn vulkan_identity(_adapter: &wgpu::Adapter) -> Option<(Option<[u8; 16]>, Option<String>, u64)> {
    None
}

/// The physical-GPU adapter list this backend selects cards from: real GPUs
/// only (no software rasteriser), narrowed to one graphics backend - Vulkan
/// when present - so a card enumerated once per backend appears once.
#[cfg(not(target_arch = "wasm32"))]
async fn physical_adapters(instance: &wgpu::Instance) -> Vec<wgpu::Adapter> {
    let mut adapters = instance.enumerate_adapters(wgpu::Backends::PRIMARY).await;
    adapters.retain(|a| {
        matches!(
            a.get_info().device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        )
    });
    if adapters.iter().any(|a| a.get_info().backend == wgpu::Backend::Vulkan) {
        adapters.retain(|a| a.get_info().backend == wgpu::Backend::Vulkan);
    }
    adapters
}

/// Whether wgpu can hand out any adapter at all on this machine (a Vulkan,
/// Metal, DX12 or WebGPU device, software rasteriser included).
///
/// [`WgpuBackend::new`] panics on a machine with none, which is right for a
/// caller that needs a device but wrong for a test that is only about wgpu: it
/// asks this first and skips by name. A machine whose GPU is reached through
/// another backend (CUDA) has no wgpu adapter and that is not a defect.
#[cfg(not(target_arch = "wasm32"))]
pub fn adapter_available() -> bool {
    let _guard = init_lock();
    pollster::block_on(instance().request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        // Limit bucketing hides an adapter's real limits from untrusted web
        // content; a compute engine sizes its dispatches by them.
        apply_limit_buckets: false,
    }))
    .is_ok()
}

/// Identities of the physical-GPU adapters, in enumeration order - the
/// registry's FALLBACK enumeration for machines where the ash path has no
/// loader/ICD. Where the ash enumeration works it is canonical instead, and
/// this list matches it card-for-card (same ICD order, same identity keys).
#[cfg(not(target_arch = "wasm32"))]
pub fn enumerate_gpus() -> Vec<backend_api::GpuIdentity> {
    let _guard = init_lock();
    pollster::block_on(async {
        let instance = instance();
        let adapters = physical_adapters(instance).await;
        let mut ordinals: std::collections::HashMap<(u32, u32), usize> = std::collections::HashMap::new();
        adapters
            .iter()
            .map(|a| {
                let info = a.get_info();
                let ord = ordinals.entry((info.vendor, info.device)).or_insert(0);
                let id = adapter_identity(a, *ord);
                *ord += 1;
                id
            })
            .collect()
    })
}

fn record_adapter(info: &wgpu::AdapterInfo) {
    let _ = ADAPTER.set(AdapterDesc {
        description: format!("{} ({:?}, {:?})", info.name, info.device_type, info.backend),
        name: info.name.clone(),
        device_type: format!("{:?}", info.device_type),
        backend: format!("{:?}", info.backend),
        // Cpu = a software rasteriser. Unknown adapters are not assumed real.
        software: matches!(info.device_type, wgpu::DeviceType::Cpu),
    });
}

/// Log the selected adapter. Native prints to stderr; wasm has no stderr, so it
/// goes to the browser console.
#[cfg(not(target_arch = "wasm32"))]
fn log_adapter(info: &wgpu::AdapterInfo) {
    record_adapter(info);
    // Several engine instances may be built in one process (the TTS pipeline makes
    // one per component); log the adapter line only once.
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| eprintln!("adapter: {} ({:?}, {:?})", info.name, info.device_type, info.backend));
}
#[cfg(target_arch = "wasm32")]
fn log_adapter(info: &wgpu::AdapterInfo) {
    record_adapter(info);
    web_sys::console::log_1(
        &format!("adapter: {} ({:?}, {:?})", info.name, info.device_type, info.backend).into(),
    );
}

/// Driver pipeline cache persisted per adapter (F2 warm start): pipeline
/// creation on a later process becomes a driver cache hit instead of a shader
/// recompile. Vulkan-only (`Features::PIPELINE_CACHE`); a missing, stale or
/// corrupt blob is IGNORED (wgpu's `fallback: true`), never trusted.
/// No target cfg: on wasm the feature is never present, so `open` returns
/// `None` before any filesystem call.
struct PlCache {
    cache: wgpu::PipelineCache,
        #[cfg_attr(target_arch = "wasm32", allow(dead_code, reason = "a browser never has a pipeline cache to persist"))]
    path: std::path::PathBuf,
}

impl PlCache {
    /// Where cache blobs live: the workspace's one cache directory (`backend_api::cache_dir`). `None` = nowhere to
    /// persist, which simply disables the warm start.
    fn dir() -> Option<std::path::PathBuf> {
        #[cfg(not(target_arch = "wasm32"))]
        return backend_api::cache_dir();
        // A browser has no directory to persist under: no warm start.
        #[cfg(target_arch = "wasm32")]
        None
    }

    /// Open (or freshly create) the persisted cache for this adapter.
    fn open(device: &wgpu::Device, adapter: &wgpu::Adapter, info: &wgpu::AdapterInfo) -> Option<PlCache> {
        if !adapter.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return None;
        }
        // The key encodes adapter identity + driver version, so a driver
        // update invalidates by filename rather than by trusting the blob.
        let key = wgpu::util::pipeline_cache_key(info)?;
        let path = Self::dir()?.join(key);
        let data = std::fs::read(&path).ok();
        // SAFETY: `data` comes from a previous `get_data()` written below;
        // anything else (torn write, foreign file) is covered by fallback.
        let cache = unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("brain-pipeline-cache"),
                data: data.as_deref(),
                fallback: true,
            })
        };
        Some(PlCache { cache, path })
    }

        #[cfg_attr(target_arch = "wasm32", allow(dead_code, reason = "a browser never has a pipeline cache to persist"))]
    /// Persist the current blob (atomic rename so readers never see a torn
    /// write). Best-effort: a read-only filesystem just loses the warm start.
    fn persist(&self) {
        let Some(data) = self.cache.get_data() else { return };
        if let Some(parent) = self.path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp = self.path.with_extension("tmp");
        if std::fs::write(&tmp, &data).is_ok() {
            let _ = std::fs::rename(&tmp, &self.path);
        }
    }
}

/// Ceiling for one bounded GPU wait. Generous - a legitimate prefill dispatch
/// is slow - but finite: `wait_indefinitely()` (the previous value everywhere)
/// made a wedged queue block the process forever rather than error, which is
/// why past hangs (`omni_bench encode-vision`, `gpu_core::roofline`) presented as
/// unkillable instead of as a reported failure. Override with `--gpu-wait-s`.
///
/// One shared parse, in [`backend_api::hardware`], so a backend cannot end up
/// with its own subtly different ladder or (worse) none at all.
#[cfg(not(target_arch = "wasm32"))]
fn gpu_wait_timeout() -> std::time::Duration {
    backend_api::hardware::wait_timeout()
}

/// Bounds a blocking call that can wedge INSIDE the driver and cannot be
/// cancelled once started - device/adapter creation is, at bottom, a
/// synchronous FFI call into the Vulkan loader and ultimately an `ioctl` into
/// a proprietary kernel module.
///
/// [`init_lock`] closes the ordinary case (two devices racing each other), but
/// a lock only guarantees no two holders run at once - it cannot bound how
/// long the driver's OWN teardown of a just-exited holder's device takes
/// before the next one's `vkCreateDevice` is safe, and that residual window
/// reproduced a real hang even with the lock held for the entire critical
/// section. See [`backend_api::hardware::bounded`] for the mechanism and for
/// what it deliberately does not guarantee.
#[cfg(not(target_arch = "wasm32"))]
fn bounded<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    backend_api::hardware::bounded(what, f)
}

/// Detach `kernels` from its caller's borrow so it can cross into
/// [`bounded`]'s spawned thread, which needs a `'static` closure.
#[cfg(not(target_arch = "wasm32"))]
fn owned_kernels(kernels: &[(&str, &str)]) -> Vec<(String, String)> {
    backend_api::hardware::own_kernels(kernels)
}

/// The borrowed shape [`WgpuBackend::new_async`] and friends actually take,
/// rebuilt from [`owned_kernels`]'s output inside the worker thread's own
/// stack frame (never returned across the thread boundary, so the borrow
/// never needs to outlive it).
#[cfg(not(target_arch = "wasm32"))]
fn borrowed_kernels(owned: &[(String, String)]) -> Vec<(&str, &str)> {
    backend_api::hardware::borrow_kernels(owned)
}

/// Copy `T`s out of a mapped buffer's bytes WITHOUT assuming the mapping is
/// aligned for `T`.
///
/// A mapped pointer's alignment is an allocator artifact, not a guarantee: it
/// is the suballocation's offset inside a shared `vkDeviceMemory` block, and
/// `gpu-allocator` picks that from the buffer's own
/// `memoryRequirements.alignment` (as low as 4 here) and from whatever else is
/// live at the time. `bytemuck::cast_slice::<u8, T>` therefore held by luck,
/// and an unrelated change to what a device keeps allocated moved a
/// timestamp-resolve buffer to a 4-mod-8 offset and turned the whole
/// per-kernel profile into a panic mid-run.
///
/// Widening the DESTINATION removes the precondition entirely: `&mut [T]`
/// viewed as bytes is always byte-aligned, the copy is the same `memcpy`, and
/// a ragged tail (`bytes.len()` not a whole number of `T`) is dropped rather
/// than read out of range.
#[cfg(not(target_arch = "wasm32"))]
fn copy_pod_from_bytes<T: bytemuck::Pod + Default>(bytes: &[u8]) -> Vec<T> {
    let n = bytes.len() / std::mem::size_of::<T>();
    let mut out = vec![T::default(); n];
    bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(&bytes[..n * std::mem::size_of::<T>()]);
    out
}

/// Largest read-staging buffer a device keeps pinned between reads.
///
/// The cache exists to amortise page pinning over a LOOP - a denoise step's
/// per-block drain, a decode's per-tile readback - all of which reread the
/// same shape. A one-off readback larger than this is not that, and holding
/// its pages for the process's life would be a host-memory leak in all but
/// name.
#[cfg(not(target_arch = "wasm32"))]
const READ_STAGING_CACHE_MAX: u64 = 512 << 20;

/// The **expensive, shareable** half of a wgpu backend: the instance/adapter/
/// device/queue and every compiled pipeline.
///
/// Split out from [`WgpuBackend`] because building it is what costs seconds (device
/// init plus one shader compile per kernel), and because creating many of them on
/// one physical GPU is actively harmful: several concurrent Vulkan devices on a
/// single card deadlocked the test suite roughly half the time (all threads in
/// futex wait) and made every model activation pay a full device init. One
/// process now builds this once per distinct kernel set and shares it.
/// What this device has been asked to allocate, so an allocation failure can
/// say what it was doing rather than only that it failed.
///
/// A bare "wgpu error: Out of Memory" names neither the buffer nor its size
/// nor how much this device had already taken, which leaves the difference
/// between "this model does not fit" and "one buffer was computed wrong"
/// undecidable from the message. The cost is one relaxed add per buffer
/// CREATION - not per dispatch, and orders of magnitude below the driver
/// allocation it accompanies.
#[derive(Default)]
struct AllocTally {
    /// Bytes requested since this device was built. Not decremented on drop:
    /// the buffers that explain an out-of-memory are the resident ones, and
    /// during a model build nothing has been dropped yet.
    requested: std::sync::atomic::AtomicU64,
    buffers: std::sync::atomic::AtomicU64,
    /// The most recent request, which is the one that failed.
    last: std::sync::Mutex<(String, u64)>,
    /// Bytes in buffers a handle still owns ([`TrackedBuffer`] counts itself in and out), and the most they have been
    /// since the peak was last reset: the device memory telemetry of [`backend_api::MemoryUsage`].
    memory: backend_api::MemoryTally,
}

impl AllocTally {
    fn record(&self, label: &str, bytes: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.requested.fetch_add(bytes, Relaxed);
        self.buffers.fetch_add(1, Relaxed);
        if let Ok(mut last) = self.last.lock() {
            last.0.clear();
            last.0.push_str(label);
            last.1 = bytes;
        }
    }

    fn describe(&self) -> String {
        use std::sync::atomic::Ordering::Relaxed;
        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        let (label, bytes) = match self.last.lock() {
            Ok(l) => (l.0.clone(), l.1),
            Err(e) => {
                let l = e.into_inner();
                (l.0.clone(), l.1)
            }
        };
        let label = if label.is_empty() { "<unlabelled>".to_string() } else { label };
        format!(
            "last allocation requested: {label} ({:.1} MiB); this device has requested {:.1} MiB across {} buffers",
            mib(bytes),
            mib(self.requested.load(Relaxed)),
            self.buffers.load(Relaxed)
        )
    }
}

struct DeviceShared {
    // ManuallyDrop so teardown can control ORDER and LOCKING: everything —
    // pipelines, queue, device - is destroyed inside `drop` under the same lock
    // that guards creation. Dropping a device while its driver worker thread
    // ("[vkps] Update") is still optimising pipelines, or while another thread
    // creates on a sibling device, segfaults this NVIDIA driver.
    device: std::mem::ManuallyDrop<wgpu::Device>,
    queue: std::mem::ManuallyDrop<wgpu::Queue>,
    /// Serialises submission and readback across every handle on this device.
    ///
    /// One device, one lane - the same policy the residency executor applies at
    /// the scheduling layer. Mechanically: this NVIDIA driver's worker threads
    /// ("[vkps] Update") segfault intermittently under concurrent
    /// submit + poll(wait) from many host threads on one device, and many
    /// devices per process instead deadlocks it. Serialising the short
    /// encode/submit/poll critical sections is cheap (production serving drives
    /// the GPU from one scheduler thread anyway) and makes multi-threaded use —
    /// the test suite, multi-model hosts - safe on this driver.
    io: std::sync::Mutex<()>,
    /// The `MAP_READ` staging buffer [`WgpuBackend::read`] copies into, kept
    /// between calls instead of allocated per call.
    ///
    /// Host memory is expensive to ALLOCATE - the driver pins the pages, at a
    /// rate slower than the transfer those pages exist to carry - which is the
    /// same finding that made `Queue::write_buffer`'s upload staging a
    /// recycled buffer rather than a fresh one (see the workspace
    /// `Cargo.toml`'s dependency-override notes). The READ direction had kept
    /// allocating, and it is the direction with no recycler underneath it:
    /// `read` creates the staging buffer itself. Reproduce the before/after
    /// with `crates/gpu-core/tests/it/pcie_handoff.rs`, which times one real
    /// activation in each direction.
    ///
    /// Guarded by the same [`Self::io`] lock every read already takes, so the
    /// buffer is never handed to two readers at once; a read drains before it
    /// returns, so the previous copy into it has always completed.
    #[cfg(not(target_arch = "wasm32"))]
    read_staging: std::sync::Mutex<Option<wgpu::Buffer>>,
    /// How many read-staging buffers this device has ALLOCATED, as opposed to
    /// reused. The observable that keeps the reuse from being silently
    /// reverted: nothing else about a cached buffer is visible from outside,
    /// so without it the only gate on the whole mechanism would be a wall
    /// clock. See [`WgpuBackend::read_staging_allocations`].
    #[cfg(not(target_arch = "wasm32"))]
    read_staging_allocs: std::sync::atomic::AtomicU64,
    /// One slot per registered kernel, compiled on its first use ([`Self::pipeline`]): registering a kernel set costs
    /// nothing per kernel, so a handle that registers a shared catalogue (the op façade's) beside its own kernels pays
    /// only for the ones it dispatches. The CUDA backend has always compiled this way.
    pipelines: Vec<std::sync::OnceLock<wgpu::ComputePipeline>>,
    /// Each kernel's WGSL source (parallel to `pipelines`), kept for its first-use compile.
    sources: Vec<String>,
    /// The shader runtime checks every pipeline of this set is compiled with (`backend_api::checked_kernels` at
    /// registration).
    runtime_checks: wgpu::ShaderRuntimeChecks,
    /// Whether a compile has grown the driver pipeline cache since it was last persisted. The cache is persisted at
    /// teardown and when the process declares it is exiting ([`set_process_exiting`]), whose hard exit never drops a
    /// device, so a later process starts warm without a file write on every first use.
    cache_dirty: std::sync::atomic::AtomicBool,
    /// The error of each kernel that did not compile (parallel to `pipelines`).
    compile_errors: Vec<std::sync::OnceLock<String>>,
    /// Compiles performed, each kernel's at most once.
    compiles: std::sync::atomic::AtomicUsize,
    /// Each kernel's registered name (parallel to `pipelines`), used to LABEL
    /// every bind group this device builds.
    ///
    /// A dispatch names its pipeline by INDEX, so a caller that indexes into a
    /// different kernel list than the one this device was built from binds a
    /// real, valid, wrong pipeline. wgpu catches that only when the arities
    /// happen to disagree, and reports it as a bare "Number of bindings in bind
    /// group descriptor (3) does not match ... layout (5)" against whatever
    /// call site was unlucky - which reads as a bug in that call site's own
    /// kernel. The label puts the kernel wgpu actually resolved into the error
    /// text, so a `bias_add` dispatch failing as `label = 'layernorm'` names
    /// the mismatch instead of hiding it (and labels the bind groups for
    /// RenderDoc/Nsight captures at the same time).
    names: Vec<String>,
    /// Each kernel's declared `@workgroup_size` (parallel to `pipelines`). Almost
    /// every kernel is the engine's default 64; the register-tiled GEMMs use 256.
    /// The dispatch grid must be laid out with the kernel's OWN size, because the
    /// kernel reconstructs its flat invocation id from it.
    wgsizes: Vec<u32>,
    /// What this device can do - computed once from the adapter at construction
    /// and shared by every handle (see `backend_api::DeviceCaps`).
    caps: backend_api::DeviceCaps,
    /// Persisted driver pipeline cache (F2), shared across kernel sets on this
    /// device so `new_like` compilations hit it too. `None` where the feature
    /// is absent (wasm, non-Vulkan) or there is nowhere to persist.
    plcache: Option<std::sync::Arc<PlCache>>,
    /// `--kernel-profile` per-kernel GPU timing (native only, and only when the
    /// adapter has TIMESTAMP_QUERY): `flush_timed` writes a timestamp between
    /// the dispatches of the production single pass where the device allows
    /// timestamps inside passes, and `flush_profiled` falls back to one compute
    /// pass per dispatch where it does not; both accumulate per kernel name.
    /// Pure observability - the non-profiling flush path is untouched.
    #[cfg(not(target_arch = "wasm32"))]
    gpu_profile: Option<GpuProfile>,
        #[cfg_attr(target_arch = "wasm32", allow(dead_code, reason = "read only by native-only code (the profiler, the blocking wait, the submit statistics)"))]
    /// Set by `device.set_device_lost_callback` - read by the bounded wait
    /// helper so a timeout can be reported as "device lost" instead of a bare
    /// "wedged submit" when the driver actually dropped the device out from
    /// under us.
    device_lost: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Whether a `Queue::write_buffer` has happened with no submission since.
    ///
    /// `write_buffer` does not talk to the GPU: wgpu copies the bytes into a
    /// staging buffer it allocates for the call and records a copy into its
    /// pending-writes encoder. Nothing reaches the device - and no staging
    /// buffer can be reclaimed - until a `queue.submit` carries that encoder.
    /// So `flush` has to know that uploads are outstanding even when no
    /// DISPATCH is; see [`WgpuBackend::flush_inner`]. On `DeviceShared` rather
    /// than on the handle because the queue those writes are pending on is
    /// shared, so a flush through any handle must submit them.
    writes_pending: std::sync::atomic::AtomicBool,
    /// `wgpu::AdapterInfo::vendor` (PCI vendor ID, e.g. `0x8086` = Intel).
    /// Read once at adapter query time and carried unchanged through
    /// `new_like` (same physical device, same vendor). Exists solely to gate
    /// [`WgpuBackend::flush_serialized`]'s Intel ANV sliced-binding
    /// workaround to the vendor it was root-caused on.
    vendor_id: u32,
    /// Set by the uncaptured-error handler the moment the device reports a
    /// hard fault (out of memory, an internal driver error). Read by `drop`,
    /// which then LEAKS the device instead of destroying it - see
    /// [`Self::faulted`]'s use there for the abort this prevents.
    faulted: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Stable identity of the physical card this device is bound to (PCI
    /// bus id / Vulkan `deviceUUID` where available, else the
    /// `(vendor:device, ordinal)` fallback key) - see `backend_api::
    /// GpuIdentity`'s own doc for the priority order. Captured once at
    /// construction and carried unchanged through `new_like_device` (same
    /// physical device, same identity). This is what lets a per-device
    /// consumer (`gpu_core::roof`'s cache/persist keying) tell TWO physical
    /// cards on the same backend apart instead of treating every handle on
    /// `"wgpu"` as "whichever device this process saw first" - the exact
    /// limitation `roof.rs` used to carry as an open TODO before this field
    /// existed. wasm has no ash escape hatch to read PCI/UUID off, so this
    /// is native-only; `Backend::identity` stays the safe `None` default on
    /// wasm the same way the trait itself does not declare the method there.
    #[cfg(not(target_arch = "wasm32"))]
    identity: backend_api::GpuIdentity,
    /// Bytes belonging to [`TrackedBuffer`]s that Rust has already dropped
    /// (their last `DeviceBuffer` handle went out of scope) but that
    /// `poll_wait` has not yet proven the GPU is done with - the exact
    /// quantity that silently piles up when a loop allocates and drops a
    /// fresh set of device buffers every iteration without polling in
    /// between (see [`WgpuBackend::poll_wait`]'s own doc: dropping a
    /// `DeviceBuffer` does not itself reclaim VRAM on this backend). Never
    /// grows from a buffer that is kept ALIVE on purpose (e.g. a resident
    /// model's whole weight set) - only from ones actually abandoned - so
    /// [`WgpuBackend::track`]'s threshold check on this counter has no
    /// legitimate reason to ever fire; every time it has, in this engine's
    /// own history, it was a real missing `poll_wait()`. `Arc` so a
    /// [`TrackedBuffer`]'s `Drop` impl can reach it without holding the
    /// whole device alive.
    pending_reclaim_bytes: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// See [`AllocTally`]. An `Arc` because the uncaptured-error handler is
    /// installed on the device BEFORE this struct exists and has to read the
    /// same counters the allocation sites write.
    alloc: std::sync::Arc<AllocTally>,
}

impl DeviceShared {
    /// Compile `kernels` into pipelines on an existing device+queue. Used both
    /// when a device is first created and by [`WgpuBackend::new_like`], which
    /// compiles a *different* kernel set onto the **same** device —
    /// `wgpu::Device` is a cheap Arc-backed handle, so cloning it refers to the
    /// same underlying device, never a second one on the card.
    fn compile(
        device: wgpu::Device,
        queue: wgpu::Queue,
        kernels: &[(&str, &str)],
        want_ts: bool,
        caps: backend_api::DeviceCaps,
        plcache: Option<std::sync::Arc<PlCache>>,
        vendor_id: u32,
        #[cfg(not(target_arch = "wasm32"))] identity: backend_api::GpuIdentity,
        pending_reclaim_bytes: std::sync::Arc<std::sync::atomic::AtomicU64>,
    ) -> DeviceShared {
        let device_lost = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        {
            let flag = device_lost.clone();
            device.set_device_lost_callback(move |reason, msg| {
                flag.store(true, std::sync::atomic::Ordering::SeqCst);
                eprintln!("brain: wgpu device lost ({reason:?}): {msg}");
            });
        }
        // `backend_api::set_checked_kernels` restores wgpu's runtime bounds checks for kernel
        // debugging; the default trusts the kernels - no clamp instruction on
        // every buffer load/store - matching the CPU backend, whose Cranelift
        // JIT has always run with `MemFlags::trusted()`. The safety argument is
        // the same on both backends: every kernel self-bounds on its uniform
        // (`if (idx >= total) return`) and buffer sizes are fixed by the model.
        let runtime_checks = if backend_api::checked_kernels() {
            wgpu::ShaderRuntimeChecks::checked()
        } else {
            wgpu::ShaderRuntimeChecks::unchecked()
        };
        let pipelines = kernels.iter().map(|_| std::sync::OnceLock::new()).collect();
        #[cfg(not(target_arch = "wasm32"))]
        let gpu_profile = if want_ts {
            Some(GpuProfile {
                names: kernels.iter().map(|(n, _)| n.to_string()).collect(),
                period_ns: queue.get_timestamp_period(),
                acc: std::sync::Mutex::new(vec![(0.0, 0); kernels.len()]),
                pending: std::sync::Mutex::new(Vec::new()),
                // Read off the DEVICE, not off a flag threaded down from the
                // adapter: `new_like` compiles a second kernel set onto the same
                // device and must reach the same conclusion.
                //
                // **Killed hypothesis (M6.6)**: gating this off for Intel
                // (vendor 0x8086), on the theory that `flush_timed`'s mid-pass
                // `write_timestamp` calls (with no barrier between them) were
                // the specific thing this workspace's Intel Arc (Meteor Lake,
                // Xe-LPG) iGPU drops writes from - `resolve_ticks`'s
                // `ticks[i]==0` sentinel caught scattered mid-batch instances
                // of that, e.g. 3 of 76 in one GDN-layer pass, root-caused via
                // `qwen35_bench all 128 1`. Routing Intel onto `flush_profiled`
                // instead broke `tests/kernel_timing.rs`'s async-flush
                // contract (`flush_profiled` is a submit+map_async+read PER
                // CHUNK, i.e. fully synchronous - its own doc already says
                // so), AND `flush_profiled` turned out to have the identical
                // class of defect anyway (dispatch 0 of every chunk,
                // deterministically, 8/8 repeated runs). So this device's two
                // timestamp mechanisms are not "one broken, one safe" - both
                // are unreliable on this driver, and only `fold_ticks` (used
                // by both `resolve_ticks` and `flush_profiled`'s own fold, see
                // their comments) actually fixes it, by discarding a corrupted
                // batch rather than folding it, regardless of which mechanism
                // produced it. Left vendor-agnostic, reading the device
                // feature directly, as it always was.
                inside_passes: device
                    .features()
                    .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES),
                unavailable_ticks: std::sync::atomic::AtomicU64::new(0),
                on: std::sync::atomic::AtomicBool::new(
                    backend_api::profile_enabled(),
                ),
            })
        } else {
            None
        };
        #[cfg(target_arch = "wasm32")]
        let _ = want_ts;
        // Record hard device faults before wgpu's default handler panics on
        // them. The panic itself is wanted and unchanged (a lane catches it and
        // fails that one request); what is NOT survivable is destroying the
        // device afterwards - see `Drop`.
        let faulted = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let alloc = std::sync::Arc::new(AllocTally::default());
        {
            let flag = faulted.clone();
            let tally = alloc.clone();
            let lim = device.limits();
            let (max_buffer, max_binding) = (lim.max_buffer_size, lim.max_storage_buffer_binding_size);
            device.on_uncaptured_error(std::sync::Arc::new(move |e: wgpu::Error| {
                flag.store(true, std::sync::atomic::Ordering::SeqCst);
                // wgpu's own message names neither the buffer nor its size,
                // which is the whole of what an out-of-memory needs to be
                // acted on. The panic itself is unchanged - a lane catches it
                // and fails that one request - only what it says is.
                let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
                panic!(
                    "wgpu error: {e}\n  {}\n  device limits: max_buffer_size {:.0} MiB, max_storage_buffer_binding_size {:.0} MiB",
                    tally.describe(),
                    mib(max_buffer),
                    mib(max_binding),
                );
            }));
        }
        DeviceShared {
            device: std::mem::ManuallyDrop::new(device),
            queue: std::mem::ManuallyDrop::new(queue),
            io: std::sync::Mutex::new(()),
            #[cfg(not(target_arch = "wasm32"))]
            read_staging: std::sync::Mutex::new(None),
            #[cfg(not(target_arch = "wasm32"))]
            read_staging_allocs: std::sync::atomic::AtomicU64::new(0),
            pipelines,
            sources: kernels.iter().map(|(_, src)| (*src).to_string()).collect(),
            runtime_checks,
            cache_dirty: std::sync::atomic::AtomicBool::new(false),
            compile_errors: kernels.iter().map(|_| std::sync::OnceLock::new()).collect(),
            compiles: std::sync::atomic::AtomicUsize::new(0),
            names: kernels.iter().map(|(n, _)| (*n).to_string()).collect(),
            wgsizes: backend_api::workgroup_sizes(kernels),
            caps,
            plcache,
            #[cfg(not(target_arch = "wasm32"))]
            gpu_profile,
            device_lost,
            writes_pending: std::sync::atomic::AtomicBool::new(false),
            vendor_id,
            faulted,
            #[cfg(not(target_arch = "wasm32"))]
            identity,
            pending_reclaim_bytes,
            alloc,
        }
    }
}

/// Set once the process has decided to exit - see [`set_process_exiting`].
static PROCESS_EXITING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Declare that the process is shutting down, after which GPU devices are
/// LEAKED rather than destroyed.
///
/// Destroying a Vulkan device is only safe on this NVIDIA driver under
/// conditions `DeviceShared::drop` already works hard to arrange (see its own
/// comment: a device torn down while its driver worker threads are live, or
/// while another thread touches a sibling device, segfaults it). Holding those
/// conditions gets strictly harder the more devices a process has, and at
/// process exit it is also pointless: the kernel driver releases every
/// allocation when the process dies, so destruction buys nothing a moment
/// before that happens anyway.
///
/// This is measured, not defensive: a server that had placed a model across
/// TWO cards reproducibly `SIGSEGV`d on SIGTERM while the identical run
/// restricted to ONE card exited cleanly, and the fault vanished under a
/// debugger's slower thread scheduling - a teardown race, not a logic error.
///
/// Deliberately NOT the default: a device dropped during normal operation (a
/// model evicted, a test's device going out of scope) must still be really
/// destroyed, or a long-running server would leak a card's worth of VRAM per
/// eviction. Only the final teardown is exempt.
pub fn set_process_exiting() {
    PROCESS_EXITING.store(true, std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(target_arch = "wasm32"))]
    persist_pipeline_caches();
}

#[cfg(not(target_arch = "wasm32"))]
/// Persist the pipeline cache of every live, healthy device whose compiles grew it: what a device that is never
/// dropped (an exiting process leaks them, and a hard exit skips every drop) would otherwise lose.
fn persist_pipeline_caches() {
    let devices: Vec<std::sync::Arc<DeviceShared>> = {
        let mut reg = LIVE_DEVICES.lock().unwrap_or_else(|e| e.into_inner());
        reg.retain(|w| w.strong_count() > 0);
        reg.iter().filter_map(std::sync::Weak::upgrade).collect()
    };
    // Declared after `devices`, so released before them: dropping the last handle to a device takes this lock.
    #[cfg(not(target_arch = "wasm32"))]
    let _guard = init_lock();
    for d in devices.iter().filter(|d| !d.faulted.load(std::sync::atomic::Ordering::SeqCst)) {
        d.persist_cache();
    }
}

/// Whether [`set_process_exiting`] has been called.
pub fn process_exiting() -> bool {
    PROCESS_EXITING.load(std::sync::atomic::Ordering::SeqCst)
}

#[cfg(not(target_arch = "wasm32"))]
/// Every [`DeviceShared`] this process has ever constructed, held weakly so
/// registering here never keeps one alive past its real owners. Populated by
/// [`DeviceShared::compile`]; drained by [`drain_all_devices`].
static LIVE_DEVICES: std::sync::Mutex<Vec<std::sync::Weak<DeviceShared>>> = std::sync::Mutex::new(Vec::new());

#[cfg(not(target_arch = "wasm32"))]
fn register_live_device(shared: &std::sync::Arc<DeviceShared>) {
    let mut reg = LIVE_DEVICES.lock().unwrap_or_else(|e| e.into_inner());
    reg.retain(|w| w.strong_count() > 0); // prune dead entries as we go
    reg.push(std::sync::Arc::downgrade(shared));
}

#[cfg(not(target_arch = "wasm32"))]
/// Wait every still-live device this process built idle, each bounded by
/// `timeout` - a one-shot CLI's LAST action before it exits, not a step in
/// normal operation.
///
/// # Why this exists
///
/// A one-shot `brain <arch> <verb>` run (e.g. `brain qwen3vl generate`)
/// SUCCEEDS - the answer is generated and printed - and then segfaults on
/// exit, on a majority of runs, measured over back-to-back real
/// `brain qwen3vl generate --precision int8` calls against a real 8B GGUF
/// checkpoint on two Tesla P40 cards (Vulkan). `gdb` on the faulting process shows
/// the crashing thread has ZERO Rust frames (`?? ()`, its own stack already
/// unreadable) and was spawned exactly when device/adapter caps were
/// queried - a live NVIDIA driver worker thread (the same class
/// `WgpuBackend::new_like_device`'s own doc names: "the NVIDIA driver's
/// worker threads segfault under many concurrent pipeline-set
/// compilations/teardowns on one device"), not a thread this crate owns or
/// can join.
///
/// This is a DIFFERENT hazard from the one [`set_process_exiting`] already
/// fixes for `brain serve`'s shutdown. That one is a Rust-level race: an
/// EXPLICIT `DeviceShared::drop` real-teardown call (`device.destroy()`
/// equivalent) racing a live driver thread, fixed by skipping the explicit
/// teardown and leaking instead. Here there is no explicit teardown at all
/// to skip: a one-shot CLI's resident is cached in a process-lifetime
/// `static` (never dropped, by construction - `static` items are never
/// destructed), and the process already exits through `std::process::exit`
/// (about as abrupt as Rust offers) immediately after printing its answer.
/// Despite neither condition [`set_process_exiting`]'s own doc names as
/// unsafe being present, the crash still reproduces at ~2/3 - so the driver
/// worker thread(s) this device build spawned (pipeline-cache compilation,
/// submission completion) are still doing real work, unrelated to Rust
/// `Drop`, when `exit_group` abruptly kills every thread in the process,
/// and that race is what segfaults. Waiting for the device to report idle
/// FIRST removes the race instead of trying to out-run it.
///
/// Call [`set_process_exiting`] too (before or after - order does not
/// matter, they guard different call sites) so any device that DOES get
/// explicitly dropped after this point still leaks rather than double-faults.
pub fn drain_all_devices(timeout: std::time::Duration) {
    let devices: Vec<std::sync::Arc<DeviceShared>> = {
        let mut reg = LIVE_DEVICES.lock().unwrap_or_else(|e| e.into_inner());
        reg.retain(|w| w.strong_count() > 0);
        reg.iter().filter_map(std::sync::Weak::upgrade).collect()
    };
    for d in devices {
        if let Err(e) = d.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(timeout) }) {
            eprintln!("brain: drain_all_devices: poll did not complete cleanly: {e}");
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl DeviceShared {
    /// Drop the cached read-staging buffer, if any. Idempotent.
    fn release_read_staging(&self) {
        let mut slot = self.read_staging.lock().unwrap_or_else(|e| e.into_inner());
        *slot = None;
    }
}

impl DeviceShared {
    /// Kernel `kind`'s compute pipeline, compiled the first time any handle on this kernel set asks for it; the
    /// error of a kernel whose shader or pipeline does not compile (kept, so every later use reports it again).
    ///
    /// The compile runs under the device lifecycle lock that guards every other pipeline creation and every device
    /// teardown ([`init_lock`]): this NVIDIA driver's worker threads fault under concurrent pipeline creation and
    /// device destruction, on this device or a sibling one. Being process-wide, the lock can hold a first use behind
    /// another device's creation or its bounded teardown drain (`--gpu-wait-s`); a model that must never compile on
    /// its serving path compiles up front (`compile_all`). Concurrent first uses of one kernel compile it once (the
    /// re-check under the lock); a first use never happens under [`Self::io`] (a dispatch's pipeline is resolved
    /// when its step is recorded, before any submission), so the lock order is always lifecycle lock alone.
    ///
    /// A validation error is caught in an error scope around the compile, so a kernel that does not compile is that
    /// kernel's error - not a device fault, which would leak the device at drop.
    fn try_pipeline(&self, kind: usize) -> Result<&wgpu::ComputePipeline, &str> {
        if let Some(p) = self.pipelines[kind].get() {
            return Ok(p);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _guard = init_lock();
        if let Some(p) = self.pipelines[kind].get() {
            return Ok(p);
        }
        if let Some(e) = self.compile_errors[kind].get() {
            return Err(e);
        }
        self.compiles.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let name = self.names[kind].as_str();
        #[cfg(not(target_arch = "wasm32"))]
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        // SAFETY: kernels self-bound on their uniform and contain no
        // unbounded loops (every loop is counted by a uniform field);
        // buffer sizes are fixed by the model - the identical contract
        // the CPU JIT has always relied on with `MemFlags::trusted()`.
        let module = unsafe {
            self.device.create_shader_module_trusted(
                wgpu::ShaderModuleDescriptor { label: Some(name), source: wgpu::ShaderSource::Wgsl(self.sources[kind].as_str().into()) },
                self.runtime_checks,
            )
        };
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: self.plcache.as_ref().map(|p| &p.cache),
        });
        // The scope is this thread's (wgpu's error scopes are thread-local), and a native pop resolves at once.
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(e) = pollster::block_on(scope.pop()) {
            let _ = self.compile_errors[kind].set(format!("kernel '{name}' does not compile: {e}"));
            return Err(self.compile_errors[kind].get().expect("set just above"));
        }
        self.cache_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = self.pipelines[kind].set(pipeline);
        Ok(self.pipelines[kind].get().expect("set just above"))
    }

    /// [`Self::try_pipeline`] for a dispatch: a kernel that does not compile is a broken port, and panics naming it.
    fn pipeline(&self, kind: usize) -> &wgpu::ComputePipeline {
        self.try_pipeline(kind).unwrap_or_else(|e| panic!("wgpu: {e}"))
    }

    #[cfg(not(target_arch = "wasm32"))]
    /// Persist the driver pipeline cache if a compile grew it, so a later process (and a later kernel set on this
    /// device) starts warm. Called under [`init_lock`] (no compile can grow the cache meanwhile) and never on a device
    /// that has reported a hard fault, which nothing touches again.
    fn persist_cache(&self) {
        if self.cache_dirty.swap(false, std::sync::atomic::Ordering::Relaxed) {
            if let Some(p) = &self.plcache {
                p.persist();
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for DeviceShared {
    fn drop(&mut self) {
        // Once the process is on its way out, devices are not torn down either
        // - see [`set_process_exiting`] for the multi-device driver fault this
        // avoids and why destroying them then buys nothing.
        // The cached read-staging buffer is a `wgpu::Buffer`, so it holds the
        // device alive and must go FIRST in every branch below - struct fields
        // are dropped after `Drop::drop` returns, i.e. after the branches that
        // forget the device have already run.
        self.release_read_staging();
        if process_exiting() {
            self.pipelines.clear();
            // SAFETY: drop() runs exactly once; the fields are never used again.
            unsafe {
                std::mem::forget(std::mem::ManuallyDrop::take(&mut self.queue));
                std::mem::forget(std::mem::ManuallyDrop::take(&mut self.device));
            }
            return;
        }
        // A device that has already reported a hard fault is NOT torn down.
        //
        // Destroying it is what turns one failed request into a dead process:
        // an allocation that failed mid-`create_buffer` unwound through wgpu's
        // error handler, leaving the driver-side allocator and wgpu's own
        // resource tracking describing different sets of blocks. Teardown then
        // frees a block twice - observed exactly, on a real 30B load, as
        // `double free or corruption (out)` + SIGABRT during SIGTERM shutdown,
        // long after the request that faulted had already been failed cleanly.
        //
        // Leaking a device at teardown costs nothing the OS will not reclaim
        // moments later; aborting the process loses every OTHER model the
        // server was holding. So: drop the pipelines (owned by us, and safe),
        // then forget the device and queue.
        if self.faulted.load(std::sync::atomic::Ordering::SeqCst) {
            eprintln!("brain: DeviceShared::drop: device reported a hard fault earlier; leaking it rather than destroying inconsistent driver state");
            tracing::error!("device reported a hard fault earlier; leaking it at drop rather than destroying inconsistent driver state");
            self.pipelines.clear();
            // SAFETY: drop() runs exactly once and the fields are never used
            // again. `ManuallyDrop::take` moves the values out so they can be
            // deliberately leaked instead of destroyed.
            unsafe {
                std::mem::forget(std::mem::ManuallyDrop::take(&mut self.queue));
                std::mem::forget(std::mem::ManuallyDrop::take(&mut self.device));
            }
            return;
        }
        // Tear down under the same lock that guards creation, in a safe order:
        // drain the queue, drop the pipelines, then the queue, then the device.
        // Without the drain + serialisation, destroying a device races the
        // driver's background pipeline-optimiser thread and other threads'
        // device-level calls - observed as intermittent SIGSEGV in
        // "[vkps] Update" while the test suite ran concurrently.
        let _guard = init_lock();
        self.persist_cache();
        // Bounded, not `wait_indefinitely()`: teardown must not join a wedged
        // queue forever. Best-effort only -- `drop` cannot propagate an error,
        // so a timeout here is logged and teardown proceeds regardless (the
        // driver-level segfault this drain guards against is a bigger risk
        // than leaking a few pipelines on an already-wedged device).
        match self
            .device
            .poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(gpu_wait_timeout()) })
        {
            Ok(_) => {}
            Err(e) => eprintln!("brain: DeviceShared::drop: poll did not complete cleanly: {e}"),
        }
        self.pipelines.clear();
        // SAFETY: drop() runs exactly once; the fields are never used again.
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.queue);
            std::mem::ManuallyDrop::drop(&mut self.device);
        }
    }
}

#[cfg(target_arch = "wasm32")]
impl Drop for DeviceShared {
    fn drop(&mut self) {
        // SAFETY: drop() runs exactly once; no locking needed on wasm (single
        // threaded) and no driver worker to race.
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.queue);
            std::mem::ManuallyDrop::drop(&mut self.device);
        }
    }
}

/// The wgpu compute device: a handle onto a shared [`DeviceShared`] plus **its
/// own** command stream.
///
/// The command stream stays per handle on purpose. `submit` batches dispatches
/// and `flush` records the whole batch as one compute pass, so two handles that
/// shared a pending list would interleave each other's batches. Sharing the
/// device while keeping the stream private gives one Vulkan device per process
/// *and* unchanged batching semantics for every existing caller.
pub struct WgpuBackend {
    shared: std::sync::Arc<DeviceShared>,
    /// Lazily-accumulated dispatches: `submit` appends its steps here instead of
    /// encoding+submitting immediately, and `flush` records the WHOLE batch into a
    /// single compute pass + one `queue.submit` (on the next read/write/poll). So
    /// a forward's ~130 block dispatches become ONE submission and ONE compute
    /// pass - instead of ~one queue.submit and ~one pass *per block*, each of
    /// which is a GPU pipeline barrier that serialises an integrated GPU.
    /// `Mutex` keeps `WgpuBackend: Sync`; it is only ever locked single-threaded.
    pending: std::sync::Mutex<Vec<WgpuStep>>,
    /// Accumulated `gx * gy` of everything in `pending`, checked against
    /// `backend_api::hardware::max_unsynced_workgroups` on every `submit` to
    /// force a host-synchronised flush before one command buffer grows past
    /// what the driver can preempt. Reset by `flush_inner`, the one place
    /// `pending` is emptied.
    pending_workgroups: std::sync::atomic::AtomicU64,
    /// Whether `--kernel-profile` prints the op-count summary at drop. The
    /// counters themselves are ALWAYS maintained (relaxed atomics, negligible
    /// next to a dispatch) so `Backend::stats` is queryable on every run.
    profile: bool,
    stats_uniform: std::sync::atomic::AtomicU64,
    stats_bg: std::sync::atomic::AtomicU64,
    /// Flushed batches: one per `flush_inner` that reached the queue, however many physical queue submissions the
    /// batch was split into (see `stats_serialized_extra`). This is what `Backend::stats` reports as `submits`, the
    /// property callers budget ("a layer costs a constant number of submits"), independent of the adapter.
    stats_submit: std::sync::atomic::AtomicU64,
        #[cfg_attr(target_arch = "wasm32", allow(dead_code, reason = "read only by native-only code (the profiler, the blocking wait, the submit statistics)"))]
    /// Queue submissions beyond the first that `flush_serialized` issued: it submits each step of a batch on its
    /// own, so a batch of `n` steps costs `n - 1` more than `stats_submit` counts. `queue_submits` adds it back.
    stats_serialized_extra: std::sync::atomic::AtomicU64,
    stats_dispatch: std::sync::atomic::AtomicU64,
        #[cfg_attr(target_arch = "wasm32", allow(dead_code, reason = "read only by native-only code (the profiler, the blocking wait, the submit statistics)"))]
    stats_read: std::sync::atomic::AtomicU64,
    stats_write: std::sync::atomic::AtomicU64,
}

/// A `wgpu::Buffer` that reports its own byte size into the owning
/// device's [`DeviceShared::pending_reclaim_bytes`] the moment Rust drops
/// the LAST reference to it. Every buffer this backend hands out as a
/// [`backend_api::DeviceBuffer`] is one of these, never a bare
/// `wgpu::Buffer` - see [`wbuf`] for why every internal use of a
/// `DeviceBuffer`'s inner buffer goes through this wrapper.
///
/// This is what makes "a streaming loop forgot to call `poll_wait()`
/// between iterations" a structural, always-caught failure instead of a
/// silent multi-gigabyte accumulation that only surfaces as a generic,
/// unlocalized OOM panic hours into a run: see [`WgpuBackend::track`]'s
/// own doc for the check this enables.
pub struct TrackedBuffer {
    buf: wgpu::Buffer,
    pending: std::sync::Arc<std::sync::atomic::AtomicU64>,
    tally: std::sync::Arc<AllocTally>,
}

impl Drop for TrackedBuffer {
    fn drop(&mut self) {
        self.pending.fetch_add(self.buf.size(), std::sync::atomic::Ordering::Relaxed);
        self.tally.memory.sub(self.buf.size());
    }
}

/// Lets a caller that still holds a `TrackedBuffer` directly (rather than
/// through the type-erased `DeviceBuffer`, e.g. this crate's own
/// lower-level tests) pass `&TrackedBuffer` anywhere `&wgpu::Buffer` is
/// expected, via ordinary deref coercion - no behavior here, purely a
/// transparent view onto the wrapped buffer.
impl std::ops::Deref for TrackedBuffer {
    type Target = wgpu::Buffer;
    fn deref(&self) -> &wgpu::Buffer {
        &self.buf
    }
}

/// Extract the underlying `wgpu::Buffer` from a `DeviceBuffer` this
/// backend created - i.e. from a [`TrackedBuffer`], never a bare
/// `wgpu::Buffer` (which is why this downcasts to `TrackedBuffer`, not to
/// `wgpu::Buffer` directly).
fn wbuf(b: &DeviceBuffer) -> &wgpu::Buffer {
    &b.downcast_ref::<TrackedBuffer>().buf
}

impl WgpuBackend {
    // Field shims so the rest of this file (and its tests) keep reading
    // `self.device()` / `self.queue()` / … unchanged.
    #[inline]
    fn device(&self) -> &wgpu::Device { &self.shared.device }
    #[inline]
    fn queue(&self) -> &wgpu::Queue { &self.shared.queue }
    #[inline]
    fn pipeline(&self, kind: usize) -> &wgpu::ComputePipeline { self.shared.pipeline(kind) }
    /// How many kernel compiles this device's kernel set has performed - the observable form of "compilation is lazy,
    /// once per kernel": a kernel set nothing has dispatched from reports 0 however many kernels it registered.
    pub fn compiled_kernel_count(&self) -> usize {
        self.shared.compiles.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether this device has reported a hard fault (out of memory, an internal driver error), after which it is
    /// leaked rather than destroyed at drop. A kernel that fails to compile is not one.
    pub fn device_faulted(&self) -> bool {
        self.shared.faulted.load(std::sync::atomic::Ordering::SeqCst)
    }
    #[inline]
    fn wgsizes(&self) -> &[u32] { &self.shared.wgsizes }
    /// The registered name of pipeline `kind` - see `DeviceShared::names`.
    #[inline]
    fn kernel_name(&self, kind: usize) -> &str { &self.shared.names[kind] }

    /// Bounded equivalent of `device.poll(PollType::wait_indefinitely())`.
    /// wgpu 29 supports a native timeout on `Wait`, so this needs no manual
    /// deadline loop. `what` names the operation in the panic message —
    /// "report which submit wedged", not a bare assertion failure. Does NOT
    /// retry: a caller that wants another attempt asks for one explicitly.
    #[cfg(not(target_arch = "wasm32"))]
    fn poll_wait_bounded(&self, what: &str) {
        let timeout = gpu_wait_timeout();
        match self.device().poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(timeout) }) {
            Ok(_) => {
                // A completed wait proves the GPU has caught up with every
                // submission recorded before it, so wgpu can now genuinely
                // reclaim any `TrackedBuffer` whose last Rust reference
                // already dropped - see `DeviceShared::pending_reclaim_bytes`'s
                // own doc.
                self.shared.pending_reclaim_bytes.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            Err(wgpu::PollError::Timeout) => {
                if self.shared.device_lost.load(std::sync::atomic::Ordering::SeqCst) {
                    panic!("{what}: GPU device lost while waiting for a submit to complete");
                }
                panic!(
                    "{what}: GPU submit did not complete within {timeout:?} \
                     (--gpu-wait-s) -- device likely wedged"
                );
            }
            Err(e) => panic!("{what}: {e}"),
        }
    }
}

/// One timed flush's resolved timestamps, waiting to be read back.
///
/// The GPU has already written the ticks into `staging`; nothing here needs
/// the host until someone asks for a per-kernel table. Holding the query sets
/// and the resolve target alongside it keeps every resource the submission
/// touched alive by an owner this file can point at, rather than relying on
/// the backend's own deferred destruction.
#[cfg(not(target_arch = "wasm32"))]
struct PendingTicks {
    staging: wgpu::Buffer,
    /// Kept only so nothing the submission still references is dropped early.
    _sets: Vec<wgpu::QuerySet>,
    _resolve: wgpu::Buffer,
    /// Pipeline slot of each dispatch, in the order it was recorded: dispatch
    /// `i` cost `ticks[i + 1] - ticks[i]`.
    kinds: Vec<usize>,
}

/// How many timed flushes may sit unresolved before one is forced. Each batch
/// is eight bytes per dispatch plus one, so this bounds the deferral at a
/// trivial amount of device memory while still covering a whole block stack.
#[cfg(not(target_arch = "wasm32"))]
const MAX_PENDING_TICK_BATCHES: usize = 256;

/// A sanity ceiling on a single dispatch's device time, used to detect a
/// corrupted timestamp-query readback rather than fold it into the
/// accumulator as a real (and wildly wrong) number.
///
/// Root-caused on this workspace's Intel Arc (Meteor Lake, Xe-LPG) iGPU via
/// `qwen35_bench`: BOTH `flush_timed`'s mid-pass `write_timestamp` calls AND
/// `flush_profiled`'s per-dispatch begin/end-of-pass writes intermittently
/// resolve a wrong tick pair for one dispatch out of dozens - sometimes an
/// unwritten query reading back as 0 (caught separately, see `ticks[i]==0`
/// below), sometimes a tick that is simply wrong by 3-9 orders of magnitude
/// with NEITHER side reading 0 (a single `scale_row` call folding to
/// 55487 ms, or one `matmul` to 1.16e6 ms, in single-kernel-kind
/// reproductions - this is the actual mechanism behind an earlier session's
/// already-recorded "device timestamps ... ~1.5e15 ms" observation on this
/// same model/hardware, previously left unchased). No real dispatch in this
/// engine's own measured history (all far below this ceiling even for the
/// heaviest real matmuls) comes remotely close to this - a genuine
/// multi-second single dispatch would itself be a separate, worse defect
/// worth its own investigation, not a number to report as this pass's per-
/// kernel time. This ceiling is deliberately generous: it must never reject a real
/// slow dispatch, only the multi-order-of-magnitude driver glitch (M6.6).
pub const IMPLAUSIBLE_DISPATCH_MS: f64 = 2000.0;

#[cfg(not(target_arch = "wasm32"))]
/// Fold one batch's bracketing `ticks` into `acc`, keyed by `kinds[i]` for
/// `ticks[base+i*stride]..ticks[base+i*stride+span]`. Shared by
/// `flush_timed` (`stride=1, span=1, base=0`, ticks[i]/ticks[i+1] bracket
/// dispatch i) and `flush_profiled` (`stride=2, span=1, base=0`, ticks[2i]/
/// ticks[2i+1] bracket dispatch i, from `ComputePassTimestampWrites`).
///
/// Whole-BATCH, not per-entry: one implausible pair in a batch is evidence
/// the timestamp queries for the WHOLE batch cannot be trusted, on the same
/// driver, same submission - a neighbouring entry that happens to look
/// plausible is not proof it is correct, only proof it did not trip this
/// particular ceiling. Discarding only the one bad entry would silently keep
/// folding numbers this box has already shown it cannot vouch for.
///
/// **Killed hypothesis**: routing this box's vendor (Intel) off
/// `flush_timed` and onto `flush_profiled`, on the theory that the mid-pass
/// `write_timestamp` mechanism specifically was the unreliable one. It
/// was not, uniquely - `flush_profiled`'s begin/end-of-pass mechanism turned
/// out to drop dispatch 0's write deterministically (8/8 repeated runs), and
/// routing away from `flush_timed` broke `tests/kernel_timing.rs`'s
/// async-flush contract (`flush_profiled` is fully synchronous per chunk, by
/// its own doc). This function is the actual fix, used by both paths,
/// leaving `inside_passes` reading the device feature exactly as before.
fn fold_ticks(
    acc: &mut [(f64, u64)],
    unavailable: &std::sync::atomic::AtomicU64,
    kinds: &[usize],
    lo: impl Fn(usize) -> u64,
    hi: impl Fn(usize) -> u64,
    period_ns: f32,
) {
    let mut deltas: Vec<(usize, f64)> = Vec::with_capacity(kinds.len());
    for (i, &kind) in kinds.iter().enumerate() {
        let (a, b) = (lo(i), hi(i));
        if a == 0 || b == 0 {
            unavailable.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            eprintln!(
                "brain: timestamp query unavailable (unwritten) for dispatch {i} of {} - discarding this batch's {} pair(s) rather than folding a corrupted delta",
                kinds.len(),
                kinds.len()
            );
            return;
        }
        let dt_ns = b.saturating_sub(a);
        let dt_ms = dt_ns as f64 * period_ns as f64 / 1e6;
        if dt_ms > IMPLAUSIBLE_DISPATCH_MS {
            unavailable.fetch_add(kinds.len() as u64, std::sync::atomic::Ordering::Relaxed);
            eprintln!(
                "brain: implausible device time {dt_ms:.1} ms for one dispatch (kind index {kind}) - discarding this whole {}-dispatch batch's timing as a corrupted timestamp-query readback, not a real number (M6.6)",
                kinds.len()
            );
            return;
        }
        deltas.push((kind, dt_ms));
    }
    for (kind, dt_ms) in deltas {
        let e = &mut acc[kind];
        e.0 += dt_ms;
        e.1 += 1;
    }
}

/// Per-kernel GPU-time accumulator for the `--kernel-profile` timestamp path.
#[cfg(not(target_arch = "wasm32"))]
struct GpuProfile {
    names: Vec<String>,
    /// Nanoseconds per timestamp tick (`Queue::get_timestamp_period`).
    period_ns: f32,
    /// Per-pipeline (total_ms, calls).
    acc: std::sync::Mutex<Vec<(f64, u64)>>,
    /// Timed flushes whose ticks are on the card but not yet in `acc`. See
    /// [`WgpuBackend::resolve_ticks`] for why the readback is deferred at all.
    pending: std::sync::Mutex<Vec<PendingTicks>>,
    /// The device can write timestamps between dispatches INSIDE one compute
    /// pass, so the production single-pass flush can be timed as-is. Read
    /// straight off the device feature - see `Self::compile`'s own comment
    /// for the killed hypothesis of gating this per-vendor (M6.6): both this
    /// path and the `false` fallback (`flush_profiled`) turned out equally
    /// unreliable on this workspace's Intel iGPU, so `fold_ticks` is what
    /// actually protects the accumulator, not this flag.
    inside_passes: bool,
    /// Timestamp pairs `resolve_ticks` discarded because one side never
    /// resolved above 0 (an unwritten query, not a real 0ns device time) -
    /// surfaced by `dump_profile`/`kernel_times` so a corrupted pass reads as
    /// "N samples missing", never as a silently wrong total (M6.6).
    unavailable_ticks: std::sync::atomic::AtomicU64,
    /// Whether flushes currently accumulate timings. Off unless --kernel-profile
    /// asked, or a profiler called `set_kernel_timing(true)`.
    on: std::sync::atomic::AtomicBool,
}

#[cfg(not(target_arch = "wasm32"))]
impl WgpuBackend {
    /// Print the `--kernel-profile` op counts + per-kernel timestamp table now -
    /// what `Drop` prints, callable while a RESIDENT backend is still alive
    /// (a static never drops, so its profile was otherwise unreadable).
    pub fn dump_profile_now(&self) {
        // Same reason as `kernel_times`: a table printed without folding the
        // deferred batches in would be short of the flushes that ran last.
        // This is an EXPLICIT call, so the wait inside is what the caller
        // asked for; `Drop` deliberately does not come through here (see it).
        self.resolve_ticks();
        self.print_profile();
    }

    /// [`Self::dump_profile_now`] without folding the deferred timestamp
    /// batches in first, i.e. without waiting for the device.
    fn print_profile(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.profile {
            eprintln!(
                "=== GPU op counts (--kernel-profile) === uniforms={} bind_groups={} submits={} dispatches={} readbacks={} writes={}",
                self.stats_uniform.load(Relaxed),
                self.stats_bg.load(Relaxed),
                self.stats_submit.load(Relaxed),
                self.stats_dispatch.load(Relaxed),
                self.stats_read.load(Relaxed),
                self.stats_write.load(Relaxed),
            );
        }
        if let Some(p) = &self.shared.gpu_profile {
            let acc = p.acc.lock().unwrap_or_else(|e| e.into_inner());
            let mut rows: Vec<(usize, f64, u64)> =
                acc.iter().enumerate().filter(|(_, (_, c))| *c > 0).map(|(i, (ms, c))| (i, *ms, *c)).collect();
            rows.sort_by(|a, b| b.1.total_cmp(&a.1));
            // Nothing accumulated means timing was never armed on this device:
            // the timestamp buffers are allocated whenever the ADAPTER supports
            // them, so profiling can be switched on at runtime, but accumulating
            // is gated separately. Printing the header anyway put a
            // "--kernel-profile" banner with a negative-zero total into the stderr of
            // every ordinary run, once per device dropped - output that names an
            // env var the run did not set and reports a total of nothing.
            if rows.is_empty() {
                return;
            }
            let total: f64 = rows.iter().map(|r| r.1).sum();
            eprintln!("=== GPU kernel time (--kernel-profile, timestamp queries, total {total:.1} ms) ===");
            for (i, ms, c) in rows {
                eprintln!(
                    "  {:<20} {:8.1} ms  {:5} calls  ({:4.1}%)",
                    p.names[i],
                    ms,
                    c,
                    ms / total.max(1e-9) * 100.0
                );
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for WgpuBackend {
    fn drop(&mut self) {
        // NOT `dump_profile_now`: folding the deferred timestamp batches in
        // means blocking until the queue is idle, and a SHARED handle is
        // dropped on hot paths - `ltxv`'s resident weight window drops the
        // share an evicted block held, once per streamed block - where that
        // wait is a full device stall in the middle of a forward. Measured on
        // the pipelined LTX-2.5 block stack: it put a whole block's device
        // time into the destructor, and the destructor is outside every span
        // the caller times, so it read as the pipelining simply not working.
        //
        // Only the LAST handle waits, because that IS the device going away
        // and there is nothing left to overlap. A share's unresolved batches
        // are not lost: they stay on the shared device for whoever reads the
        // table next.
        if std::sync::Arc::strong_count(&self.shared) == 1 {
            self.resolve_ticks();
        }
        self.print_profile();
    }
}

impl WgpuBackend {
    /// Initialise the device and compile `kernels` (name, WGSL source) into
    /// pipelines indexed by their position in the slice.
    ///
    /// Native blocking entry: wraps the async core in `pollster::block_on` so
    /// the existing synchronous call sites (CLI, training, tests) are unchanged.
    /// On wasm the browser has no blocking executor, so use `new_async` instead.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(kernels: &[(&str, &str)]) -> WgpuBackend {
        let _guard = init_lock();
        let owned = owned_kernels(kernels);
        bounded("WgpuBackend::new (device/adapter creation)", move || {
            pollster::block_on(WgpuBackend::new_async(&borrowed_kernels(&owned)))
        })
    }

    /// Blocking [`Self::new_software_async`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_software(kernels: &[(&str, &str)]) -> Result<WgpuBackend, String> {
        let _guard = init_lock();
        let owned = owned_kernels(kernels);
        bounded("WgpuBackend::new_software (device/adapter creation)", move || {
            pollster::block_on(WgpuBackend::new_software_async(&borrowed_kernels(&owned)))
        })
    }

    /// Build on a **software** Vulkan adapter (lavapipe, llvmpipe): the first
    /// adapter whose device type is `Cpu`. The explicit, opt-in counterpart of
    /// [`Self::new_on_async`], which by design never returns one. It exists to
    /// validate GPU kernels (workgroup barriers included) on a machine whose
    /// cards are unavailable; it is slow and its timings are not GPU numbers,
    /// which is why [`AdapterDesc::software`] is true for it. An error names
    /// what was enumerated, so a missing ICD is not mistaken for a bug.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn new_software_async(kernels: &[(&str, &str)]) -> Result<WgpuBackend, String> {
        let instance = instance();
        let adapters = instance.enumerate_adapters(wgpu::Backends::PRIMARY).await;
        let found: Vec<String> = adapters.iter().map(|a| format!("{} ({:?})", a.get_info().name, a.get_info().device_type)).collect();
        let Some(adapter) = adapters.iter().find(|a| a.get_info().device_type == wgpu::DeviceType::Cpu) else {
            return Err(format!("no software Vulkan adapter was found among {found:?} (is a lavapipe ICD on VK_ICD_FILENAMES?)"));
        };
        let identity = adapter_identity(adapter, 0);
        Ok(Self::from_adapter(adapter, kernels, identity).await)
    }

    /// A second handle onto **this** backend's device: same instance, adapter,
    /// queue and compiled pipelines, but its own command stream.
    ///
    /// Explicit on purpose. Building a device costs seconds and several
    /// concurrent devices on one card are hostile to the driver, so callers that
    /// need more than one handle - a serving process running several models, a
    /// test binary - should create the device once and share it. Making that a
    /// hidden process-global cache would be less code at the call site but would
    /// tie every `Gpu` in the process together invisibly, and make "how many
    /// devices exist" unanswerable from the code.
    ///
    /// The command stream stays per handle: `submit` batches dispatches and
    /// `flush` records the batch as one compute pass, so two handles sharing a
    /// pending list would interleave each other's batches.
    /// A backend for a **different kernel set** on **this same device**: clones
    /// the (Arc-backed) `wgpu::Device`/`Queue` handles and compiles the new
    /// pipelines onto them. This is what lets one process hold every model's
    /// pipelines on a single device instead of one device per model —
    /// many concurrent devices on one card is what deadlocked the suite.
    pub fn new_like_device(&self, kernels: &[(&str, &str)]) -> WgpuBackend {
        // Serialised like `new`: pipeline creation is a device-level operation,
        // and the NVIDIA driver's worker threads segfault under many concurrent
        // pipeline-set compilations/teardowns on one device.
        #[cfg(not(target_arch = "wasm32"))]
        let _guard = init_lock();
        let profile_on = backend_api::profile_enabled();
        #[cfg(not(target_arch = "wasm32"))]
        let want_ts = self.shared.gpu_profile.is_some();
        #[cfg(target_arch = "wasm32")]
        let want_ts = false;
        let shared = std::sync::Arc::new(DeviceShared::compile(
            (*self.shared.device).clone(),
            (*self.shared.queue).clone(),
            kernels,
            want_ts,
            self.shared.caps.clone(),
            self.shared.plcache.clone(),
            self.shared.vendor_id,
            #[cfg(not(target_arch = "wasm32"))]
            self.shared.identity.clone(),
            // Same physical device, same real VRAM budget - a different
            // kernel set's `WgpuBackend` on this device must count against
            // and be caught by the SAME pending-reclaim debt, not start a
            // fresh counter that would hide the other kernel set's leaks.
            self.shared.pending_reclaim_bytes.clone(),
        ));
        #[cfg(not(target_arch = "wasm32"))]
        register_live_device(&shared);
        WgpuBackend::from_shared(shared, profile_on)
    }

    pub fn share_device(&self) -> WgpuBackend {
        WgpuBackend::from_shared(self.shared.clone(), self.profile)
    }

    /// Blocking `count` backends on distinct physical cards (see [`new_multi_async`]).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_multi(kernels: &[(&str, &str)], count: usize) -> Vec<WgpuBackend> {
        let _guard = init_lock();
        let owned = owned_kernels(kernels);
        bounded("WgpuBackend::new_multi (device/adapter creation)", move || {
            pollster::block_on(WgpuBackend::new_multi_async(&borrowed_kernels(&owned), count))
        })
    }

    /// Async device init + pipeline compile. This is the portable core used on
    /// both targets: native wraps it in `pollster::block_on` (see `new`), wasm
    /// awaits it from the wasm-bindgen entry point.
    ///
    /// Card selection does NOT happen here: the canonical device registry
    /// (`gpu_core::devices`) resolves placement and calls [`Self::new_on`]. This
    /// path takes wgpu's high-performance default - the software-rasteriser
    /// fallback on GPU-less boxes, and the only path that exists on wasm.
    pub async fn new_async(kernels: &[(&str, &str)]) -> WgpuBackend {
        let instance = instance();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .expect("no suitable GPU adapter found");
        // Ordinal 0: this path (wgpu's own HighPerformance pick, never an
        // identity-matched enumeration) does not know its position among
        // same-(vendor,device) twins. That only degrades the LAST-RESORT
        // tiebreaker key in `GpuIdentity` - `same_device` prefers UUID, then
        // PCI bus, both unaffected - so the identity built here is exact on
        // any card that reports either, and only ambiguous between identical
        // twin cards with neither, on this specific entry point.
        #[cfg(not(target_arch = "wasm32"))]
        let identity = adapter_identity(&adapter, 0);
        Self::from_adapter(
            &adapter,
            kernels,
            #[cfg(not(target_arch = "wasm32"))]
            identity,
        )
        .await
    }

    /// Blocking [`Self::new_on_async`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_on(kernels: &[(&str, &str)], target: &backend_api::GpuIdentity) -> WgpuBackend {
        let _guard = init_lock();
        let owned = owned_kernels(kernels);
        let target = target.clone();
        bounded("WgpuBackend::new_on (device/adapter creation)", move || {
            pollster::block_on(WgpuBackend::new_on_async(&borrowed_kernels(&owned), &target))
        })
    }

    /// Build on the specific physical card `target`, matched by identity
    /// (UUID → PCI → (vendor:device, ordinal)) against a fresh enumeration.
    /// Identity matching is what makes concurrent/repeated builds land on the
    /// intended card even when wgpu reorders its adapter list between
    /// enumerations (observed on the 2×P40 box).
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn new_on_async(kernels: &[(&str, &str)], target: &backend_api::GpuIdentity) -> WgpuBackend {
        tracing::trace!(name = %target.name, pci = ?target.pci_bus, "opening device");
        let instance = instance();
        let adapters = physical_adapters(instance).await;
        let mut ordinals: std::collections::HashMap<(u32, u32), usize> = std::collections::HashMap::new();
        for a in &adapters {
            let info = a.get_info();
            let ord = ordinals.entry((info.vendor, info.device)).or_insert(0);
            let id = adapter_identity(a, *ord);
            *ord += 1;
            if target.same_device(&id) {
                tracing::debug!(name = %target.name, pci = ?target.pci_bus, enumerated = adapters.len(), "matched the requested physical card");
                return Self::from_adapter(a, kernels, id).await;
            }
        }
        // ZERO adapters is a different failure from "none of them matched", and
        // only the second one is a placement error. When wgpu enumerates
        // nothing at all there is no other card this could land on by mistake,
        // so the identity check has nothing left to protect - and
        // `request_adapter` is a DIFFERENT wgpu path from `enumerate_adapters`
        // (it asks the backends to pick rather than listing them), which is
        // worth trying before declaring the machine GPU-less.
        //
        // This is not hypothetical, and for a long time it was not
        // understood: a process would build several devices on a card and
        // then stop being able to see that card at all. The cause is now
        // known and fixed - repeatedly creating and destroying Vulkan
        // instances made the loader unload and reload the ICD until it
        // stopped resolving `vkCreateInstance` (see [`instance`]) - so this
        // branch should no longer be reachable on a machine that has cards.
        // It stays because falling back is still a better answer than
        // panicking, and because it is exactly right on a genuinely GPU-less
        // machine. What it must never do is stay quiet: the adapter it lands
        // on may be a software rasteriser, which computes correct answers
        // slowly right up until an allocation exceeds its smaller limits.
        if adapters.is_empty() {
            eprintln!(
                "brain: wgpu enumerated 0 adapters while looking for {:?} (pci {:?}); \
                 falling back to wgpu's own adapter request",
                target.name, target.pci_bus
            );
            tracing::error!(name = %target.name, pci = ?target.pci_bus, "wgpu enumerated 0 adapters; falling back to wgpu's own adapter request (may be a software rasteriser)");
            return Self::new_async(kernels).await;
        }
        tracing::error!(
            name = %target.name, pci = ?target.pci_bus, enumerated = adapters.len(),
            found = ?adapters.iter().map(|a| a.get_info().name).collect::<Vec<_>>(),
            "requested physical GPU not found among the enumerated adapters"
        );
        panic!(
            "physical GPU {:?} (pci {:?}) not found among {} wgpu adapter(s): {:?}",
            target.name,
            target.pci_bus,
            adapters.len(),
            adapters.iter().map(|a| a.get_info().name).collect::<Vec<_>>()
        );
    }

    /// Create `count` backends on DISTINCT physical cards from ONE adapter
    /// enumeration (Vulkan discrete GPUs, in enumerated order). This is the
    /// reliable multi-GPU path: two separate `new_async` calls each re-enumerate
    /// and wgpu can reorder the list, landing a second in-process device back on
    /// card 0 (observed on the 2×P40 box). A single enumeration guarantees
    /// `adapters[i]` → distinct physical card.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn new_multi_async(kernels: &[(&str, &str)], count: usize) -> Vec<WgpuBackend> {
        let instance = instance();
        let mut adapters = physical_adapters(instance).await;
        adapters.retain(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu);
        assert!(adapters.len() >= count, "need {count} discrete GPUs, found {}", adapters.len());
        let mut out = Vec::with_capacity(count);
        // Same per-(vendor,device) ordinal counting as `enumerate_gpus`, over
        // this SAME single enumeration - so the identity built here matches
        // what a caller comparing against `enumerate_gpus`' own list sees.
        let mut ordinals: std::collections::HashMap<(u32, u32), usize> = std::collections::HashMap::new();
        for a in adapters.iter().take(count) {
            let info = a.get_info();
            let ord = ordinals.entry((info.vendor, info.device)).or_insert(0);
            let identity = adapter_identity(a, *ord);
            *ord += 1;
            out.push(Self::from_adapter(a, kernels, identity).await);
        }
        out
    }

    /// Build a backend from an already-selected adapter (shared by [`new_async`],
    /// [`new_on_async`], and [`new_multi_async`]). `identity` is the caller's
    /// own already-computed [`backend_api::GpuIdentity`] for this exact
    /// adapter (each caller enumerates/matches its own way; recomputing it a
    /// second time in here would risk a different ordinal than the one the
    /// caller actually selected by).
    async fn from_adapter(
        adapter: &wgpu::Adapter,
        kernels: &[(&str, &str)],
        #[cfg(not(target_arch = "wasm32"))] identity: backend_api::GpuIdentity,
    ) -> WgpuBackend {
        let info = adapter.get_info();
        log_adapter(&info);

        // downlevel defaults => broad compatibility (incl. sm_61 / Pascal); bump
        // the storage-buffer count to 8 (LayerNorm-dgamma and attention use up to 5).
        let mut limits = wgpu::Limits::downlevel_defaults();
        limits.max_storage_buffers_per_shader_stage = 8;
        // Raise the buffer/binding SIZE caps to whatever this adapter actually
        // supports. The downlevel defaults cap at 256MB buffer / 128MB binding,
        // which on a big-VRAM card (e.g. 24GB P40) needlessly rejects large
        // batches even with plenty of free memory. Requesting the adapter's own
        // reported maxima is always valid, and on WebGPU it stays whatever the
        // browser allows.
        let adapter_limits = adapter.limits();
        limits.max_buffer_size = adapter_limits.max_buffer_size;
        limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
        // The weight-tiled conv stages an output channel's weights in workgroup
        // memory (up to 32 KiB); the downlevel default caps that at 16 KiB, so
        // request whatever the adapter actually supports.
        limits.max_compute_workgroup_storage_size = adapter_limits.max_compute_workgroup_storage_size;
        // --kernel-profile: per-kernel GPU timing wants timestamp queries. Opt-in
        // and adapter-gated, so the default request stays feature-empty (the
        // portability invariant) and profiling degrades to op counts where the
        // feature is absent (WebGPU, old drivers).
        let profile_on = backend_api::profile_enabled();
        // Timestamps are requested whenever the adapter has them, not only under
        // --kernel-profile: `Backend::set_kernel_timing` lets a profiler turn
        // per-kernel DEVICE timing on at runtime, and it must not require the
        // process to have been started with an env var. Requesting an unused
        // feature costs nothing; ACCUMULATING is what is gated (see `timing`).
        let want_ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let mut required_features =
            if want_ts { wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() };
        // The one that matters for honest attribution: writing timestamps
        // BETWEEN dispatches inside a single compute pass. Without it the only
        // way to time a dispatch is to give it its own pass, which changes the
        // execution being measured - so its numbers are not the production
        // pass's numbers.
        let want_ts_inside =
            want_ts && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
        if want_ts_inside {
            required_features |= wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
        }
        // Persisted pipeline cache (F2 warm start) - request where present;
        // absent (WebGPU, non-Vulkan) the engine just stays cold-start.
        if adapter.features().contains(wgpu::Features::PIPELINE_CACHE) {
            required_features |= wgpu::Features::PIPELINE_CACHE;
        }
        // B11: native f16 COMPUTE (`enable f16;` - real f16 registers, a
        // DIFFERENT thing from the B4/B5 storage-tier `#w=bf16`/`#w=f16`
        // decode, which needs no device feature at all) is a genuine WGSL
        // language extension, gated on `wgpu::Features::SHADER_F16`.
        // Requested wherever the adapter reports it - a no-op everywhere
        // else, `required_features` simply doesn't grow. This is ONLY the
        // availability half: whether native f16 is ever WORTH USING
        // (`NumericSupport.f16`, below) is a separate, measured decision -
        // see `f16_worth_enabling` and `crates/backend-wgpu/tests/
        // native_f16.rs` - never assumed from availability alone (Pascal
        // exposes f16 at 1/64 rate; "exists" is not "fast").
        if adapter.features().contains(wgpu::Features::SHADER_F16) {
            required_features |= wgpu::Features::SHADER_F16;
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("brain-device"),
                required_features,
                required_limits: limits,
                // MemoryUsage (tight suballocation) not Performance (large blocks):
                // a large resident model has hundreds of medium weight buffers, and
                // Performance's big blocks waste ~2× (12 GB → 23 GB, OOMs a P40).
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                trace: wgpu::Trace::Off,
            })
            .await
            .expect("request_device failed");

        #[cfg(not(target_arch = "wasm32"))]
        {
            use std::sync::atomic::{AtomicBool, Ordering};
            static LIMITS_PRINTED: AtomicBool = AtomicBool::new(false);
            if !LIMITS_PRINTED.swap(true, Ordering::Relaxed) {
                let l = device.limits();
                let mib = |b: u64| b / (1024 * 1024);
                eprintln!(
                    "limits: max_buffer_size {} MiB, max_storage_buffer_binding_size {} MiB \
                     (adapter caps: {} / {} MiB)",
                    mib(l.max_buffer_size),
                    mib(l.max_storage_buffer_binding_size),
                    mib(adapter_limits.max_buffer_size),
                    mib(adapter_limits.max_storage_buffer_binding_size),
                );
            }
        }

        // `set_checked_kernels` restores wgpu's injected per-access bounds
        // clamps (the debugging default). Otherwise shaders compile TRUSTED —
        // no clamp instruction on every buffer load/store - matching the CPU
        // backend, whose Cranelift JIT has always run with
        // `MemFlags::trusted()` and no bounds checks anywhere. The safety
        // argument is the same on both backends: every kernel self-bounds on
        // its uniform (`if (idx >= total) return`), and buffer sizes are fixed
        // by the model at build time. The conv inner loops do ~1 load per
        // 2-3 FMAs, so the removed clamps are directly measurable.
        let caps = Self::query_caps(adapter, &info, &device);
        let plcache = PlCache::open(&device, adapter, &info).map(std::sync::Arc::new);
        let shared = std::sync::Arc::new(DeviceShared::compile(
            device,
            queue,
            kernels,
            want_ts,
            caps,
            plcache,
            info.vendor,
            #[cfg(not(target_arch = "wasm32"))]
            identity,
            std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        ));
        #[cfg(not(target_arch = "wasm32"))]
        register_live_device(&shared);
        WgpuBackend::from_shared(shared, profile_on)
    }

    /// The measured margin native f16 compute must clear before
    /// [`f16_worth_enabling`] will say yes - a real speedup, not merely "not
    /// slower". Two dispatches of the identical shape on the same idle
    /// device can already differ by several percent from scheduling jitter,
    /// driver warm-up, and clock ramp; without a real margin a coin-flip
    /// ratio around `1.0` would flip `NumericSupport.f16` on the strength of
    /// noise, and once `true` it silently becomes THE default every future
    /// caller inherits (per this program's own repeated finding: a
    /// capability flag is trusted, never re-verified, at every call site
    /// downstream). `1.2` is comfortably outside that noise band on this
    /// repo's own probes (`gpu_core::roof`'s `best_of` sees run-to-run variance
    /// far smaller than that on a warmed, idle device) while still being a
    /// modest bar - a genuinely-fast native path should clear it easily; a
    /// device where f16 is merely "not worse" (decode-bound, or throttled to
    /// near fp32 rate) correctly stays on the fp32 default.
    ///
    /// M8.1: the canonical value moved to
    /// [`backend_api::arch::FAST_TIER_MIN_SPEEDUP`] (also `f64`, for exactly
    /// this reason - see that constant's own doc comment for the `f32`-cast
    /// precision trap a first version of this line fell into) - "measured,
    /// not marketed" is a property of the tier system itself, not of this
    /// one backend's f16 gate. This constant stays (same name, same public
    /// API `native_f16.rs` already depends on) but is now defined FROM that
    /// one with no cast at all, so the two margins can never independently
    /// drift apart.
    pub const F16_COMPUTE_MIN_SPEEDUP: f64 = backend_api::arch::FAST_TIER_MIN_SPEEDUP;

    /// The roofline gate (B11): `NumericSupport.f16` may become `true` ONLY
    /// if a REAL measurement shows native f16 compute beats fp32 by at least
    /// [`F16_COMPUTE_MIN_SPEEDUP`] on THIS device - never from feature
    /// availability alone (`supports_shader_f16`/`wgpu::Features::
    /// SHADER_F16` only says the arithmetic COMPILES and RUNS, not that it
    /// is fast; Pascal's f16 is exposed at 1/64 rate, exactly the trap this
    /// gate exists to refuse). `false`/non-finite/non-positive inputs (an
    /// aborted or nonsensical measurement) always fail closed - the same
    /// "unmeasured means don't enable" contract `gpu_core::roof::ensure`
    /// applies to its own probes.
    ///
    /// Pure function over already-measured times, deliberately: the actual
    /// timing (calibrated dispatch count, `poll_wait`-bracketed, best-of-N)
    /// is a REAL hardware measurement that belongs in a test/caller that can
    /// run it for real and report the honest number - this function is only
    /// the (fast, unit-testable, no GPU needed) decision logic layered on
    /// top, so the threshold policy can be checked against synthetic
    /// fast/slow/equal cases without needing a live device.
    pub fn f16_worth_enabling(f32_secs: f64, f16_secs: f64) -> bool {
        f32_secs.is_finite()
            && f16_secs.is_finite()
            && f32_secs > 0.0
            && f16_secs > 0.0
            && f32_secs / f16_secs >= Self::F16_COMPUTE_MIN_SPEEDUP
    }

    /// Fill [`backend_api::DeviceCaps`] from what wgpu can actually report.
    /// Unknowable values stay `None`/false - never assumed present.
    fn query_caps(
        adapter: &wgpu::Adapter,
        info: &wgpu::AdapterInfo,
        device: &wgpu::Device,
    ) -> backend_api::DeviceCaps {
        use backend_api::arch::{ArchDesc, TierLevel, TierSupport};
        use backend_api::{DType, DeviceCaps, DeviceClass};
        #[cfg(target_arch = "wasm32")]
        let class = {
            let _ = info;
            DeviceClass::Browser
        };
        #[cfg(not(target_arch = "wasm32"))]
        let class = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => DeviceClass::DiscreteGpu,
            wgpu::DeviceType::IntegratedGpu => DeviceClass::IntegratedGpu,
            // A software rasteriser executes on host cores; a selector must
            // size for cores, not for thousands of GPU lanes.
            wgpu::DeviceType::Cpu => DeviceClass::Cpu,
            // Unknown/virtual: the conservative middle - no discrete-GPU tile
            // assumptions; unified memory is decided separately (below), so
            // this does NOT assume zero-copy.
            _ => DeviceClass::IntegratedGpu,
        };
        // Zero-copy is only claimed for device types known to share the host's
        // memory; unknown types stay false.
        #[cfg(not(target_arch = "wasm32"))]
        let unified = matches!(
            info.device_type,
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu
        );
        #[cfg(target_arch = "wasm32")]
        let unified = false;
        let l = device.limits();
        // Subgroup width is only meaningful when the SUBGROUP feature exists;
        // 0 means the adapter reports none.
        let subgroup_size = (adapter.features().contains(wgpu::Features::SUBGROUP)
            && info.subgroup_min_size > 0)
            .then_some(info.subgroup_min_size);

        // M8.1: `I8`/`Q4`/`Q4K`/`Q8K` are `Emulated`, never `Native` - this
        // is the fix for the conflation `NumericSupport::int8_dot` used to
        // hide. `dot4I8Packed` is core WGSL: naga lowers it to hardware DP4A
        // where the driver has it, else a polyfill - the packed-int8 kernels
        // execute either way and the 4x weight-byte saving holds regardless,
        // but "executes" is not "runs on dedicated hardware", and wgpu has
        // no way to query which one actually happened (unlike
        // `backend-vulkan`'s real `shaderIntegerDotProduct` query) - so
        // every wgpu target reports the honest, weaker claim.
        let mut arch = ArchDesc::default();
        for dt in [DType::I8, DType::Q4, DType::Q4K, DType::Q8K] {
            arch.set_tier(dt, TierSupport { level: TierLevel::Emulated, ..Default::default() });
        }
        // Storage-tier bf16/f16: the `#w=bf16`/`#w=f16` kernel variants
        // (`kernels::template::dtype_variant`) decode packed bf16/f16 words
        // to f32 with plain integer/bitcast WGSL - core WGSL, no device
        // feature required, so both genuinely run on every wgpu target
        // (this backend), not a measured-rate claim like `is_fast` below
        // (that means FAST compute, which this is not - the decode still
        // computes in fp32; f16's decode is a real magic-multiply exponent
        // re-bias, still just integer/bitcast arithmetic, no device
        // feature).
        arch.set_tier(DType::BF16, TierSupport { level: TierLevel::Storage, ..Default::default() });
        // F16 (M8.2): `Native` when this adapter was actually granted
        // `wgpu::Features::SHADER_F16` (real narrow-register arithmetic on
        // dedicated hardware - established by a real device query, matching
        // `backend-vulkan`'s own `Native`-for-DP4A precedent), else the
        // storage-only decode-to-f32 tier every wgpu target has regardless.
        // `Native` here is deliberately NOT a speed claim - Pascal-class
        // hardware can expose the extension at 1/64 rate - only that a real
        // f16 ALU exists, so `arch.executes(F16)` can un-gate the roofline
        // probe (`gpu_core::roof::measure`) from its old "never runs because
        // nothing ever proves it fast enough to run it" circularity; `is_fast`
        // still requires a real measurement, exactly as before.
        let f16_level = if adapter.features().contains(wgpu::Features::SHADER_F16) { TierLevel::Native } else { TierLevel::Storage };
        arch.set_tier(DType::F16, TierSupport { level: f16_level, ..Default::default() });
        // Exposed-f16 is not fast-f16 (Pascal: 1/64 rate). B11 built the
        // actual measurement (`f16_worth_enabling`, the real
        // native-f16-vs-f32 roofline comparison in
        // `crates/backend-wgpu/tests/it/native_f16.rs`) but deliberately does
        // NOT call it here: `query_caps` runs on every device construction,
        // and a roofline-grade timing measurement (calibrated dispatches,
        // `poll_wait`-bracketed, the same discipline `gpu_core::roof` uses)
        // does not belong on that hot path - `gpu_core::roof` itself only
        // measures lazily, on first `ensure()`, cached per adapter, for the
        // exact same reason. So `speedup_vs_f32` stays `None` here (which
        // `ArchDesc::is_fast` reads as "not fast", never as a guess); a
        // caller that wants the real answer for THIS hardware calls
        // `f16_worth_enabling` with a real measurement, same as the
        // roofline probe's own "cheap to query, expensive to measure, so
        // query the cache and measure lazily" split. On this sandbox's real
        // adapter (Intel Arc iGPU, MTL) that measurement showed native f16
        // beating fp32 across every repeated run, comfortably clearing the
        // gate - so this stays the safe, structural default here, not a
        // claim that f16 loses on this hardware.

        DeviceCaps {
            class,
            compute_units: None, // wgpu exposes no SM/CU count
            max_workgroup_size: l.max_compute_invocations_per_workgroup,
            workgroup_mem_bytes: l.max_compute_workgroup_storage_size,
            workgroup_mem_opt_in_bytes: l.max_compute_workgroup_storage_size,
            subgroup_size,
            unified_memory: unified,
            workgroup_reductions: true, // real barrier semantics on every wgpu target
            // Neither roof is reported by any API. `gpu_core::roof` measures
            // both once per adapter and fills them in; until it runs they stay
            // `None` so a consumer cannot mistake a guess for a measurement.
            peak_bandwidth_gbs: None,
            peak_gflops: None,
            // `fp8_storage` (M8.6) is not one of `ArchDesc`'s modelled tiers:
            // the portable FP8 decode kernels (`matmul_gemv_f8e4m3`/
            // `matmul_gemv_f8e5m2`) are plain `select`/`bitcast` WGSL - core
            // WGSL, no device feature, same reasoning `numeric_view()`
            // already applies to `bf16_storage`/`f16_storage` (this is NOT
            // the native tensor-core FP8 tier - that needs Hopper+/Blackwell
            // hardware and is out of scope, see `NumericSupport::
            // fp8_storage`'s own doc). Set directly here rather than
            // threading a new tier through `ArchDesc` for one orthogonal
            // flag.
            //
            // `f16_storage: true` (M8.2) overrides `numeric_view()`'s own
            // narrower answer, deliberately: that view's `f16_storage` is an
            // EXACT match on `TierLevel::Storage` (by design - see its own
            // doc comment, preserving `backend-vulkan`'s legacy quirk of
            // reporting `Native` there while never having set
            // `f16_storage`), but wgpu's storage-tier decode
            // (`dtype_variant`'s plain bitcast WGSL) runs on EVERY wgpu
            // target regardless of which tier this adapter's F16 landed at
            // (`Storage` without `SHADER_F16`, `Native` with it, as of this
            // same milestone's fix a few lines above) - unlike Vulkan, wgpu's
            // storage decode was never conditional on the compute tier, so
            // narrowing it here would be a real regression, not fidelity to
            // any legacy quirk this backend ever had.
            numeric: NumericSupport { fp8_storage: true, f16_storage: true, ..arch.numeric_view() },
            arch,
        }
    }

    /// A fresh handle (own command stream) onto an already-built device.
    fn from_shared(shared: std::sync::Arc<DeviceShared>, profile: bool) -> WgpuBackend {
        use std::sync::atomic::AtomicU64;
        WgpuBackend {
            shared,
            pending: std::sync::Mutex::new(Vec::new()),
            pending_workgroups: AtomicU64::new(0),
            profile,
            stats_uniform: AtomicU64::new(0),
            stats_bg: AtomicU64::new(0),
            stats_submit: AtomicU64::new(0),
            stats_serialized_extra: AtomicU64::new(0),
            stats_dispatch: AtomicU64::new(0),
            stats_read: AtomicU64::new(0),
            stats_write: AtomicU64::new(0),
        }
    }

    /// The largest storage binding this device was granted, in bytes. Inherent
    /// so the wasm facade, which holds this backend concretely, reads it too.
    pub fn max_storage_binding_bytes(&self) -> u64 {
        self.device().limits().max_storage_buffer_binding_size
    }

    /// The largest single buffer this device was granted, in bytes: the
    /// adapter's own maximum (`from_adapter` requests it), never a constant.
    pub fn max_buffer_bytes(&self) -> u64 {
        self.device().limits().max_buffer_size
    }

    /// Record all pending dispatches into ONE compute pass and submit. Idempotent.
    /// wgpu inserts the necessary inter-dispatch barriers within the pass, so the
    /// per-block read-after-write dependencies are preserved.
    fn flush(&self) {
        let _io = self.shared.io.lock().unwrap_or_else(|e| e.into_inner());
        self.flush_inner();
    }

    /// Give EACH pending dispatch its own compute pass, its own
    /// `queue.submit`, AND a blocking `device.poll(Wait)` before the next one
    /// is even recorded -- instead of recording the whole batch into ONE
    /// compute pass and ONE `queue.submit` and relying on wgpu's in-pass
    /// hazard tracking to insert whatever barrier a read-after-write on a
    /// shared storage buffer needs.
    ///
    /// # Why this exists: a confirmed Intel ANV driver bug, not a guess
    ///
    /// `crates/backend-vulkan` root-caused (with the Khronos validation
    /// layers proving the *kernels and synchronization are spec-correct* --
    /// see `git log -1 --grep 'sliced-binding corruption'`) that the Intel
    /// ANV Vulkan driver does not reliably make a prior dispatch's writes
    /// visible across a **non-zero-offset ("sliced") storage buffer
    /// binding** via an in-command-buffer compute-compute pipeline barrier,
    /// even with `ALL_COMMANDS` stage/access masks -- but a queue
    /// submit+fence boundary IS honoured. That backend works around it by
    /// serializing any flush batch containing a sliced dispatch, gated to
    /// the Intel vendor ID so every other driver keeps the fast single-pass
    /// path.
    ///
    /// `backend-wgpu` has the identical shape of bug: `step_sliced` also
    /// binds storage buffers at a non-zero `wgpu::BufferBinding::offset`
    /// (`crates/model/src/block.rs::chunked_bidir_fwd`'s per-query-chunk
    /// scores matmul and context-apply both do, at every chunk past the
    /// first), wgpu's own compute-pass hazard tracker inserts a
    /// textbook-correct barrier for it (verified by reading
    /// `wgpu-core-29.0.4/src/track/{mod,buffer}.rs` -- `STORAGE_READ_WRITE`
    /// is never in `ordered_uses_mask`, so a barrier is requested before
    /// every dispatch that touches such a buffer), and wgpu-hal's Vulkan
    /// backend converts that into a spec-correct `vkCmdPipelineBarrier`
    /// (`wgpu-hal-29.0.4/src/vulkan/{command,conv}.rs`) -- all of which is
    /// exactly the pattern backend-vulkan's validation-layer run already
    /// showed the driver itself defeats. This is the same GPU (Intel Arc
    /// iGPU) behind the same Mesa ANV driver as backend-vulkan's find, so
    /// [`Self::flush_inner`] applies the identical workaround: any batch
    /// that both runs on an Intel adapter AND contains a sliced dispatch is
    /// serialized here instead of single-pass flushed.
    ///
    /// Every step pays a full device round-trip here, which is orders of magnitude
    /// slower than the production single-pass flush -- correctness over
    /// speed for the batches this actually triggers on (large-vocab tiled
    /// paths, `sam1`'s chunked relative-position attention), which is rare
    /// next to the steady-state dispatch count.
    #[cfg(not(target_arch = "wasm32"))]
    fn flush_serialized(&self, steps: &[WgpuStep]) {
        // One batch, however many queue submissions it is split into: `stats().submits` is the caller's budget and
        // must not depend on whether this adapter needs the workaround. The physical count is `queue_submits`.
        self.stats_submit.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.stats_serialized_extra.fetch_add(steps.len().saturating_sub(1) as u64, std::sync::atomic::Ordering::Relaxed);
        for (kind, bg, gx, gy, _sliced) in steps {
            let mut enc = self
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });
                pass.set_pipeline(self.pipeline(*kind));
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*gx, *gy, 1);
            }
            self.queue().submit(Some(enc.finish()));
            self.poll_wait_bounded("flush_serialized (Intel ANV sliced-binding workaround)");
        }
    }

    /// [`Self::flush`] body, with the device's io lock already held.
    fn flush_inner(&self) {
        use std::sync::atomic::Ordering::AcqRel;
        let steps: Vec<WgpuStep> = std::mem::take(&mut *self.pending.lock().unwrap_or_else(|e| e.into_inner()));
        // `pending` is now empty - keep the accumulated-size counter in sync
        // with it, or the valve in `submit` would fire on every later submit.
        self.pending_workgroups.store(0, std::sync::atomic::Ordering::Relaxed);
        // Every path below ends in a `queue.submit`, which carries wgpu's
        // pending-writes encoder along with the dispatches, so any outstanding
        // host write is submitted by it. Claim the flag up front either way.
        let writes_pending = self.shared.writes_pending.swap(false, AcqRel);
        if steps.is_empty() {
            // No dispatches - but uploads are work too, and unsubmitted ones
            // are not free. `Queue::write_buffer` only copies into a staging
            // buffer wgpu allocates for the call and records a copy; nothing
            // reaches the device, and no staging buffer can be reclaimed,
            // until a submission carries it. Returning early here meant an
            // upload-only phase - a model load, this repo's largest upload
            // workload by far - never submitted at all, so it held every
            // staging buffer it had ever allocated live simultaneously, and
            // the driver held the pinned host pages behind each of them.
            // Measured through `crates/gpu-core/tests/it/vram_overhead.rs` with
            // the Vulkan staging allocator traced underneath: all 1536 staging
            // buffers of a 1 GiB chunked upload were created before the first
            // was released.
            if writes_pending {
                self.queue().submit(None);
                self.stats_submit.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            const VENDOR_INTEL: u32 = 0x8086;
            let vendor_needs_serial = self.shared.vendor_id == VENDOR_INTEL;
            if vendor_needs_serial && steps.iter().any(|s| s.4) {
                self.flush_serialized(&steps);
                return;
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(p) = &self.shared.gpu_profile {
            if p.on.load(std::sync::atomic::Ordering::Relaxed) {
                // Prefer the SINGLE-PASS timed flush: same pass structure as
                // production, so the per-kernel times and the whole-pass time
                // describe one execution. Fall back to a pass per dispatch only
                // where the device cannot write timestamps inside a pass.
                if p.inside_passes {
                    self.flush_timed(&steps);
                } else {
                    self.flush_profiled(&steps);
                }
                self.stats_submit.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return;
            }
        }
        let mut enc = self
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            for (kind, bg, gx, gy, _sliced) in &steps {
                pass.set_pipeline(self.pipeline(*kind));
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*gx, *gy, 1);
            }
        }
        self.queue().submit(Some(enc.finish()));
        self.stats_submit.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// The production flush, TIMED: **one compute pass**, exactly as
    /// `flush_inner` builds it, with a timestamp written between every dispatch.
    ///
    /// This is the honest per-kernel time source. The alternative
    /// ([`Self::flush_profiled`]) gives each dispatch its own pass to get
    /// begin/end timestamps, which changes the execution being measured - wgpu
    /// inserts barriers between passes, so a dispatch that would have overlapped
    /// its neighbour no longer does, and the totals are not the production
    /// pass's totals (measured: a "GPU time" total several times the wall time
    /// of the pass it claimed to describe).
    ///
    /// Here the pass structure is untouched. `n + 1` timestamps bracket `n`
    /// dispatches, so dispatch `i` costs `t[i+1] - t[i]`. Query sets cap out
    /// well below a large graph's dispatch count, so the timestamps are spread
    /// over several sets - all written inside the SAME pass, which is legal;
    /// only `resolve_query_set` has to wait until the pass closes. Each set
    /// repeats its predecessor's final timestamp as its own first, so a chunk
    /// boundary does not lose a dispatch.
    ///
    /// The readback of those ticks is DEFERRED ([`Self::resolve_ticks`]), and
    /// that is not a micro-optimisation. Mapping the resolve target means
    /// blocking until the submission completes, so a flush that read its own
    /// ticks back was a full device round trip per flush - i.e. this
    /// instrument imposed the very per-flush drain that a caller overlapping
    /// host work with device work is trying to remove, and therefore could not
    /// measure such a caller at all. The ticks are written by the GPU into a
    /// buffer that nothing else touches, so reading them later reports the
    /// identical numbers.
    ///
    /// Requires `TIMESTAMP_QUERY_INSIDE_PASSES`.
    #[cfg(not(target_arch = "wasm32"))]
    fn flush_timed(&self, steps: &[WgpuStep]) {
        let p = self.shared.gpu_profile.as_ref().unwrap();
        // Timestamps needed: one before each dispatch plus one after the last.
        const PER_SET: usize = 4096;
        let n = steps.len();
        let nsets = (n + 1).div_ceil(PER_SET).max(1);
        let sets: Vec<wgpu::QuerySet> = (0..nsets)
            .map(|c| {
                let count = ((n + 1) - c * PER_SET).min(PER_SET) as u32;
                self.device().create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("brain-timed"),
                    ty: wgpu::QueryType::Timestamp,
                    count,
                })
            })
            .collect();

        let mut enc =
            self.device().create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            for (i, (kind, bg, gx, gy, _sliced)) in steps.iter().enumerate() {
                pass.write_timestamp(&sets[i / PER_SET], (i % PER_SET) as u32);
                pass.set_pipeline(self.pipeline(*kind));
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*gx, *gy, 1);
            }
            pass.write_timestamp(&sets[n / PER_SET], (n % PER_SET) as u32);
        }

        let counts: Vec<u32> = (0..nsets)
            .map(|c| (((n + 1) - c * PER_SET).min(PER_SET)) as u32)
            .collect();
        let total_q: u32 = counts.iter().sum();
        let bytes = total_q as u64 * 8;
        let resolve = self.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("brain-timed-resolve"),
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("brain-timed-staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut off = 0u64;
        for (c, set) in sets.iter().enumerate() {
            enc.resolve_query_set(set, 0..counts[c], &resolve, off);
            off += counts[c] as u64 * 8;
        }
        enc.copy_buffer_to_buffer(&resolve, 0, &staging, 0, bytes);
        self.queue().submit(Some(enc.finish()));

        let batch = PendingTicks { staging, _sets: sets, _resolve: resolve, kinds: steps.iter().map(|(kind, ..)| *kind).collect() };
        let full = {
            let mut pend = p.pending.lock().unwrap_or_else(|e| e.into_inner());
            pend.push(batch);
            pend.len() >= MAX_PENDING_TICK_BATCHES
        };
        if full {
            self.resolve_ticks();
        }
    }

    /// Fold every deferred timed flush's ticks into the per-kernel accumulator.
    ///
    /// This BLOCKS until the queue is idle - there is no other way to map the
    /// buffer the ticks live in - so it is called only where that is what the
    /// caller wants: before a deliberate read of the accumulator
    /// (`kernel_times`, `dump_profile_now`), when the deferral queue reaches
    /// its cap, and from `Drop` only for the handle that is taking the device
    /// down with it. Never from a flush that is meant to return.
    ///
    /// One `poll` covers every batch, because the ticks of the OLDEST batch are
    /// ready no later than those of the newest and a single wait for the most
    /// recent submission establishes both.
    #[cfg(not(target_arch = "wasm32"))]
    fn resolve_ticks(&self) {
        let Some(p) = &self.shared.gpu_profile else { return };
        let batches: Vec<PendingTicks> = std::mem::take(&mut *p.pending.lock().unwrap_or_else(|e| e.into_inner()));
        if batches.is_empty() {
            return;
        }
        let before_unavailable = p.unavailable_ticks.load(std::sync::atomic::Ordering::Relaxed);
        let waits: Vec<_> = batches
            .iter()
            .map(|b| {
                let (tx, rx) = std::sync::mpsc::channel();
                b.staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                    // A dropped receiver (the caller already unwound past
                    // `rx.recv_timeout`, e.g. because `poll_wait_bounded` just
                    // panicked with "device lost") must never itself become a
                    // panic HERE: this closure can be invoked by wgpu-core
                    // synchronously out of `Buffer::unmap`/`drop`, i.e. while
                    // the FIRST panic is still unwinding -- a second panic
                    // during an active unwind is an unconditional process abort
                    // (no catch_unwind can save it), which would silently
                    // defeat `crates/residency/src/executor.rs::lane_loop`'s
                    // own panic isolation.
                    let _ = tx.send(r);
                });
                rx
            })
            .collect();
        // Deliberately NOT `poll_wait_bounded`: this runs from `Drop`, and a
        // second panic during an unwind aborts the process outright. A
        // per-kernel table is never worth that, so a device that will not
        // complete costs an incomplete profile and says so, rather than the
        // run.
        if self
            .device()
            .poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(gpu_wait_timeout()) })
            .is_err()
        {
            eprintln!("brain: timestamp readback did not complete; the per-kernel profile is missing its last flushes");
            return;
        }
        let mut acc = p.acc.lock().unwrap_or_else(|e| e.into_inner());
        for (b, rx) in batches.iter().zip(waits) {
            if rx.recv_timeout(std::time::Duration::from_secs(5)).is_err() {
                eprintln!("brain: a timestamp map_async callback did not fire after a completed poll; the per-kernel profile is incomplete");
                return;
            }
            // Flatten the per-set resolves back into one timeline. Set `c`
            // occupies `[c*PER_SET, c*PER_SET + counts[c])` of the flattened
            // buffer, which is exactly index `i` of the timeline, so no
            // re-mapping is needed.
            {
                let slice = b.staging.slice(..);
                let view = slice.get_mapped_range().expect("timestamp readback: the staging buffer just mapped");
                // COPIED out, not cast in place. A mapped pointer's alignment
                // is an allocator artifact, not a guarantee: it is the
                // suballocation's offset inside a shared `vkDeviceMemory`
                // block, and gpu-allocator picks that from the buffer's own
                // `memoryRequirements.alignment` (4 here) and from whatever
                // else is live at the time. Casting `&[u8]` to `&[u64]`
                // therefore held only by luck, and an unrelated change to what
                // this device keeps allocated moved the offset to 4-mod-8 and
                // turned the whole per-kernel profile into a panic. Widening
                // the DESTINATION instead (`&mut [u64]` viewed as bytes) is
                // alignment-safe by construction and copies the same bytes.
                let ticks = copy_pod_from_bytes::<u64>(&view);
                // `flush_timed`'s single compute-pass path issues one
                // `write_timestamp` per dispatch with no barrier between
                // them; on this workspace's Intel ANV/Mesa iGPU that
                // intermittently resolves a wrong tick pair for one dispatch
                // out of dozens - root-caused via `qwen35_bench all`, see
                // `fold_ticks`'s own doc for the full story (including the
                // killed hypothesis of routing Intel off this path entirely).
                // `fold_ticks` is the actual fix, shared with `flush_profiled`
                // below for whichever driver hits the same class of bug there
                // too (M6.6, `kernel-performance.md`).
                fold_ticks(&mut acc, &p.unavailable_ticks, &b.kinds, |i| ticks[i], |i| ticks[i + 1], p.period_ns);
            }
            b.staging.unmap();
        }
        let skipped = p.unavailable_ticks.load(std::sync::atomic::Ordering::Relaxed) - before_unavailable;
        if skipped > 0 {
            eprintln!(
                "brain: {skipped} timestamp reading(s) unavailable/implausible this resolve - discarded rather than folded as a corrupted delta, so the per-kernel profile is undercounting by that many calls (see fold_ticks's own comment)"
            );
        }
    }

    /// The `--kernel-profile` timestamp flush: one compute pass PER dispatch, each
    /// bracketed by begin/end timestamps, resolved and read back synchronously,
    /// accumulated per kernel. Slower than the production single-pass flush (the
    /// readback stalls the queue once per flush) but numerically identical —
    /// same pipelines, same bind groups, same order; wgpu barriers between
    /// passes preserve the read-after-write dependencies exactly like within
    /// one pass.
    #[cfg(not(target_arch = "wasm32"))]
    fn flush_profiled(&self, steps: &[WgpuStep]) {
        let p = self.shared.gpu_profile.as_ref().unwrap();
        // Chunked to stay comfortably under the per-query-set limit (8192).
        for chunk in steps.chunks(2048) {
            let n = chunk.len() as u32;
            // On this workspace's Intel ANV/Mesa iGPU, dispatch 0's own
            // begin-of-pass write in THIS chunk's `QuerySet` consistently
            // resolves as unwritten (`fold_ticks`'s `ticks[i]==0` guard below
            // catches it every single time, never dispatch 1+ - confirmed
            // over 5 repeated `qwen35_bench all` runs). **Killed hypothesis**:
            // a disposable warm-up pass writing a throwaway query index
            // BEFORE the real per-dispatch loop, on the theory that "the
            // first write in this submission" was the unreliable one - it
            // was not: the failure stayed pinned to real dispatch 0 even
            // with the warm-up pass first, so whatever this driver does
            // wrong is not "first write in the command buffer", and no
            // further guess was spent chasing the exact mechanism. The
            // `fold_ticks` whole-batch discard below is the actual fix: it
            // has caught every one of these across every run, so this device's
            // per-kernel breakdown is honestly "unavailable" rather than
            // silently wrong (M6.6, `kernel-performance.md`).
            let qs = self.device().create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("brain-profile"),
                ty: wgpu::QueryType::Timestamp,
                count: 2 * n,
            });
            let bytes = (2 * n * 8) as u64;
            let resolve = self.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("brain-profile-resolve"),
                size: bytes,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = self.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("brain-profile-staging"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self.device().create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            for (i, (kind, bg, gx, gy, _sliced)) in chunk.iter().enumerate() {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: &qs,
                        beginning_of_pass_write_index: Some(2 * i as u32),
                        end_of_pass_write_index: Some(2 * i as u32 + 1),
                    }),
                });
                pass.set_pipeline(self.pipeline(*kind));
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*gx, *gy, 1);
            }
            enc.resolve_query_set(&qs, 0..2 * n, &resolve, 0);
            enc.copy_buffer_to_buffer(&resolve, 0, &staging, 0, bytes);
            self.queue().submit(Some(enc.finish()));

            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
            // A dropped receiver (the caller already unwound past `rx.recv_timeout`,
            // e.g. because `poll_wait_bounded` just panicked with "device lost")
            // must never itself become a panic HERE: this closure can be invoked
            // by wgpu-core synchronously out of `Buffer::unmap`/`drop`, i.e. while
            // the FIRST panic is still unwinding -- a second panic during an
            // active unwind is an unconditional process abort (no catch_unwind
            // can save it), which would silently defeat
            // `crates/residency/src/executor.rs::lane_loop`'s own panic isolation.
            let _ = tx.send(r);
        });
            self.poll_wait_bounded("profile readback");
            rx.recv_timeout(std::time::Duration::from_secs(5))
                .unwrap_or_else(|_| panic!("profile readback: map_async callback did not fire after a completed poll"))
                .unwrap();
            // Widen the DESTINATION rather than cast the mapped bytes - a
            // mapped pointer's alignment is an allocator artifact, see
            // `resolve_ticks`.
            let view = slice.get_mapped_range().expect("profile readback: the staging buffer just mapped");
            let ticks = copy_pod_from_bytes::<u64>(&view);
            drop(view);
            staging.unmap();

            let mut acc = p.acc.lock().unwrap_or_else(|e| e.into_inner());
            // Same `fold_ticks` backstop `resolve_ticks` uses - see its own
            // doc. Root-caused via `qwen35_bench`: even this per-dispatch
            // begin/end-of-pass mechanism (the standard `TIMESTAMP_QUERY`
            // API, not `flush_timed`'s mid-pass writes) intermittently
            // resolved an implausible delta for one dispatch on this
            // workspace's Intel iGPU, with neither side reading exactly 0 -
            // the reason `fold_ticks` also carries an implausible-magnitude
            // check, not only the unwritten-query one (M6.6).
            let kinds: Vec<usize> = chunk.iter().map(|(kind, ..)| *kind).collect();
            let before = p.unavailable_ticks.load(std::sync::atomic::Ordering::Relaxed);
            fold_ticks(&mut acc, &p.unavailable_ticks, &kinds, |i| ticks[2 * i], |i| ticks[2 * i + 1], p.period_ns);
            let skipped = p.unavailable_ticks.load(std::sync::atomic::Ordering::Relaxed) - before;
            if skipped > 0 {
                eprintln!(
                    "brain: {skipped} timestamp reading(s) unavailable/implausible this profiled flush - discarded rather than folded as a corrupted delta (see fold_ticks's own comment)"
                );
            }
        }
    }

    /// Wrap a freshly created buffer for [`TrackedBuffer`]'s own drop-time
    /// accounting, first refusing to hand out ANY new buffer if too much
    /// previously-dropped memory is still unreclaimed.
    ///
    /// The threshold is this device's own `max_buffer_size` - the size of
    /// the single largest buffer it can allocate at all - rather than an
    /// arbitrary constant: once as much memory as the biggest possible ONE
    /// buffer is sitting dropped-but-unreclaimed, a caller has almost
    /// certainly forgotten to poll, on any hardware this runs on, and the
    /// alternative is exactly the failure mode this exists to prevent - a
    /// loop that silently accumulates gigabytes of abandoned buffers until
    /// a real allocation fails with a generic, unlocalized "wgpu error: Out
    /// of Memory" hours into a run (see [`Self::pending_reclaim_bytes`]'s
    /// own doc for the real incidents this reproduces).
    ///
    /// `backend_api::hardware::set_reclaim_ceiling` overrides the threshold (bytes) - the only
    /// way to cross it without allocating gigabytes, which is what
    /// `gpu_core::transient`'s own regression tests need. Production never
    /// sets it; see `backend_api::hardware::reclaim_ceiling`.
    fn track(&self, buf: wgpu::Buffer) -> TrackedBuffer {
        let pending = self.shared.pending_reclaim_bytes.load(std::sync::atomic::Ordering::Relaxed);
        let ceiling = self.reclaim_ceiling();
        assert!(
            pending <= ceiling,
            "brain gpu: {pending} bytes of device buffers were dropped without an intervening \
             poll_wait() (more than this device's own single-buffer ceiling of {ceiling} bytes). \
             A loop that allocates fresh device buffers every iteration must reclaim them once \
             per iteration - not only after the whole loop. Do NOT hand-write `poll_wait()` into \
             the loop body: polling before the iteration's object is dropped reclaims nothing. \
             Build the object through `gpu_core::Transient` (or wrap the body in \
             `gpu_core::reclaiming`), which drops first and polls after."
        );
        self.shared.alloc.memory.add(buf.size());
        TrackedBuffer { buf, pending: self.shared.pending_reclaim_bytes.clone(), tally: self.shared.alloc.clone() }
    }

    /// The [`Self::track`] threshold: this device's own single-buffer ceiling
    /// unless `backend_api::hardware::set_reclaim_ceiling` overrides it (tests only - see
    /// `backend_api::hardware::reclaim_ceiling`, which does the one parse and
    /// resolves it once per process, so this stays a plain load per
    /// allocation).
    #[cfg(not(target_arch = "wasm32"))]
    fn reclaim_ceiling(&self) -> u64 {
        backend_api::hardware::reclaim_ceiling(self.device().limits().max_buffer_size)
    }

    /// [`Self::reclaim_ceiling`] in the browser, where `backend_api::hardware`
    /// (a native-only module: it is about process-level device serialisation)
    /// does not exist and there is no environment to read.
    #[cfg(target_arch = "wasm32")]
    fn reclaim_ceiling(&self) -> u64 {
        self.device().limits().max_buffer_size
    }

    pub fn storage(&self, n: u64) -> TrackedBuffer {
        self.shared.alloc.record("storage", (n * 4).max(4));
        let buf = self.device().create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n * 4).max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.track(buf)
    }

    pub fn storage_init(&self, name: &str, data: &[f32]) -> TrackedBuffer {
        self.shared.alloc.record(name, (data.len() * 4) as u64);
        let buf = self.device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(name),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        self.track(buf)
    }

    pub fn buffer(&self, label: &str, size: u64, usage: BufUsage) -> TrackedBuffer {
        self.shared.alloc.record(label, size);
        let mut u = wgpu::BufferUsages::empty();
        if usage.contains(BufUsage::STORAGE) {
            u |= wgpu::BufferUsages::STORAGE;
        }
        if usage.contains(BufUsage::COPY_DST) {
            u |= wgpu::BufferUsages::COPY_DST;
        }
        if usage.contains(BufUsage::COPY_SRC) {
            u |= wgpu::BufferUsages::COPY_SRC;
        }
        if usage.contains(BufUsage::UNIFORM) {
            u |= wgpu::BufferUsages::UNIFORM;
        }
        let buf = self.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: u,
            mapped_at_creation: false,
        });
        self.track(buf)
    }

    fn uniform(&self, data: &[u32]) -> wgpu::Buffer {
        self.stats_uniform.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut bytes: Vec<u8> = bytemuck::cast_slice(data).to_vec();
        while !bytes.len().is_multiple_of(16) {
            bytes.push(0);
        }
        self.device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: &bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }

    /// A writable uniform buffer sized for `len` u32s (16-byte aligned), to be
    /// updated later via `write`. Lets a caller build a dispatch once and reuse
    /// its bind group across many submits, changing only the uniform contents —
    /// avoiding the per-dispatch buffer/bind-group churn that otherwise exhausts
    /// the GPU memory aperture in long training loops.
    pub fn uniform_dynamic(&self, len: usize) -> TrackedBuffer {
        let size = ((len * 4).div_ceil(16) * 16).max(16) as u64;
        let buf = self.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.track(buf)
    }

    /// Build one dispatch around an already-allocated uniform buffer: bind group
    /// 0 = [ubuf, buffers...], grid = ceil(threads/64). The bind group keeps
    /// `ubuf` and `bufs` alive for the lifetime of the returned `WgpuStep`.
    pub fn step_buf(&self, kind: usize, ubuf: &wgpu::Buffer, bufs: &[&wgpu::Buffer], threads: u32) -> WgpuStep {
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: ubuf.as_entire_binding(),
        }];
        for (i, b) in bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: (i + 1) as u32,
                resource: b.as_entire_binding(),
            });
        }
        let layout = self.pipeline(kind).get_bind_group_layout(0);
        let bg = self.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(self.kernel_name(kind)),
            layout: &layout,
            entries: &entries,
        });
        self.stats_bg.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (gx, gy) = backend_api::grid_ws(threads, self.wgsizes()[kind]);
        (kind, bg, gx, gy, false)
    }

    /// Build one dispatch with a fresh single-use uniform buffer. Convenient for
    /// one-shot work; for hot loops prefer `uniform_dynamic` + `step_buf` so the
    /// uniform/bind group are allocated once and reused.
    pub fn step(&self, kind: usize, bufs: &[&wgpu::Buffer], params: &[u32], threads: u32) -> WgpuStep {
        self.step_buf(kind, &self.uniform(params), bufs, threads)
    }

    /// Like [`step`](Self::step) but each storage buffer binds a sub-range
    /// `(word_offset, word_len)` (`word_len == 0` => to the end). This keeps a
    /// single binding within `max_storage_buffer_binding_size` (e.g. tiling a
    /// >128MB embedding into vocab slices). Offsets must satisfy the adapter's
    /// > `min_storage_buffer_offset_alignment` (256B); row-aligned tiles do.
    pub fn step_sliced(&self, kind: usize, bufs: &[&wgpu::Buffer], offsets: &[(u64, u64)], params: &[u32], threads: u32) -> WgpuStep {
        backend_api::check_binding_offsets(self.kernel_name(kind), offsets);
        let ubuf = self.uniform(params);
        let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }];
        // A non-zero word offset makes this dispatch `sliced` -- see
        // `flush_serialized`'s doc comment for why that has to be tracked.
        let sliced = offsets.iter().any(|&(off_w, _)| off_w != 0);
        for (i, b) in bufs.iter().enumerate() {
            let (off_w, len_w) = offsets[i];
            let resource = if off_w == 0 && len_w == 0 {
                b.as_entire_binding()
            } else {
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: b,
                    offset: off_w * 4,
                    size: if len_w == 0 { None } else { std::num::NonZeroU64::new(len_w * 4) },
                })
            };
            entries.push(wgpu::BindGroupEntry { binding: (i + 1) as u32, resource });
        }
        let layout = self.pipeline(kind).get_bind_group_layout(0);
        let bg = self.device().create_bind_group(&wgpu::BindGroupDescriptor { label: Some(self.kernel_name(kind)), layout: &layout, entries: &entries });
        self.stats_bg.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (gx, gy) = backend_api::grid_ws(threads, self.wgsizes()[kind]);
        (kind, bg, gx, gy, sliced)
    }

    /// Clear the given buffers, then run all steps as a compute pass. The work is
    /// RECORDED into a lazily-accumulated command encoder (one per forward) and
    /// only sent to the GPU on the next read/write/poll - so a whole forward's
    /// dispatches coalesce into a single `queue.submit` instead of one per call.
    /// wgpu inserts the inter-dispatch barriers within and across the passes.
    pub fn submit(&self, clears: &[&wgpu::Buffer], steps: &[WgpuStep]) {
        // Clears can't go inside a compute pass: flush the accumulated dispatches
        // (so they run before the clear) then clear in a transfer submission. In
        // the eval/inference path there are no clears, so everything accumulates
        // into a single pass flushed at the terminal readback.
        if !clears.is_empty() {
            self.flush();
            let mut enc = self
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            for c in clears {
                enc.clear_buffer(c, 0, None);
            }
            self.queue().submit(Some(enc.finish()));
        }
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).extend(steps.iter().cloned());
        self.stats_dispatch
            .fetch_add(steps.len() as u64, std::sync::atomic::Ordering::Relaxed);

        // The same safety valve `backend_vulkan::VulkanBackend::submit` has
        // carried since M6.9, for the identical architectural reason:
        // accumulating is right, accumulating WITHOUT a bound is not. A
        // caller that never calls `read`/`poll_wait`/`flush` between submits
        // grows one unbounded command buffer, and a prefill is exactly that
        // caller - it feeds a whole prompt through with a single readback at
        // the end, so the batch grows with the PROMPT until the driver can no
        // longer preempt it in time and resets the engine, invalidating every
        // resource on it.
        //
        // Bounded by accumulated dispatch SIZE, not count: dispatch cost
        // varies by orders of magnitude, so a count is not a proxy for
        // duration (one naive `matmul` dispatch measured ~3.3 real seconds at
        // a real `d_model`), and a count low enough to catch that would break
        // the opposite contract that hundreds of tiny dispatches still cost
        // one flush. See `backend_api::hardware::max_unsynced_workgroups` for
        // the full derivation and the measured numbers.
        //
        // `flush` then `poll_wait`: flush alone only submits, so without the
        // wait a caller could still queue submissions faster than the device
        // retires them. Mirrors the Vulkan valve's own `flush(); drain();`.
        //
        // The `pending` guard is dropped before both: `write` takes `io` and
        // THEN `pending`, so taking them in the other order here would be a
        // lock-order inversion between two paths a caller can hit
        // concurrently.
        #[cfg(not(target_arch = "wasm32"))]
        {
            let added: u64 = steps.iter().map(|s| u64::from(s.2) * u64::from(s.3)).sum();
            let before = self
                .pending_workgroups
                .fetch_add(added, std::sync::atomic::Ordering::Relaxed);
            if before + added >= backend_api::hardware::max_unsynced_workgroups() {
                self.flush();
                self.poll_wait();
            }
        }
    }

    pub fn write(&self, buf: &wgpu::Buffer, data: &[u32]) {
        // Flush pending compute first so a host write never races ahead of
        // dispatches recorded before it (queue order: prior compute, then write).
        // One io hold across both, so another handle's submit cannot interleave.
        let _io = self.shared.io.lock().unwrap_or_else(|e| e.into_inner());
        self.flush_inner();
        self.queue().write_buffer(buf, 0, bytemuck::cast_slice(data));
        self.shared.writes_pending.store(true, std::sync::atomic::Ordering::Release);
        self.stats_write.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// [`Self::write`] at a byte offset of `offset_words * 4` - see the
    /// `Backend::write_at` doc for why a caller streaming a large tensor should
    /// call this in bounded chunks rather than `write` once for the whole thing.
    pub fn write_at(&self, buf: &wgpu::Buffer, offset_words: u64, data: &[u32]) {
        let _io = self.shared.io.lock().unwrap_or_else(|e| e.into_inner());
        self.flush_inner();
        self.queue().write_buffer(buf, offset_words * 4, bytemuck::cast_slice(data));
        self.shared.writes_pending.store(true, std::sync::atomic::Ordering::Release);
        self.stats_write.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Block until all submitted GPU work has completed, letting wgpu reclaim the
    /// transient per-submit resources (command buffers and `write_buffer` staging
    /// memory) that accrue otherwise. A long training loop that only submits —
    /// never reads back - never triggers this reclaim, so those transients pile
    /// up in the GPU memory aperture until an allocation fails mid-run (on
    /// integrated GPUs the aperture is small, ~355 MiB). Call once per step to
    /// bound the in-flight transient memory to a single iteration.
    ///
    /// Native only: the browser drives the device via its event loop, so there is
    /// no blocking poll to call there.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn poll_wait(&self) {
        self.flush();
        self.poll_wait_bounded("poll_wait");
    }

    /// [`Self::poll_wait`], but give up after `timeout` instead of blocking
    /// forever. `wgpu::PollType::Wait`'s own `timeout` field does the actual
    /// bounding - this is safe to call (unlike a hypothetical bounded wait on
    /// the Vulkan backend) because a `PollError::Timeout` here does not
    /// invalidate anything: wgpu still owns and tracks every resource's real
    /// completion state internally regardless of whether this call waited
    /// long enough to observe it, so nothing needs to be "recycled" by the
    /// caller the way `backend-vulkan`'s transient uniforms/descriptor sets
    /// do. See [`backend_api::Backend::poll_wait_timeout`]'s doc for the
    /// caller contract (still treat `false` as "don't trust precise timing
    /// from this call," even though reuse itself remains safe).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn poll_wait_timeout(&self, timeout: std::time::Duration) -> bool {
        self.flush();
        match self.device().poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(timeout) }) {
            Ok(_) => {
                // Same reclaim-point reasoning as `poll_wait_bounded`.
                self.shared.pending_reclaim_bytes.store(0, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Err(wgpu::PollError::Timeout) => false,
            Err(e) => panic!("device.poll failed: {e}"),
        }
    }

    /// Whether THIS device was actually granted `wgpu::Features::SHADER_F16`
    /// (B11) - i.e. whether `enable f16;`/native f16 arithmetic compiles here
    /// at all. Distinct from `caps().numeric.f16`, which stays governed by
    /// [`f16_worth_enabling`]'s measured gate: a device can grant the feature
    /// (native f16 compiles and runs) while still measuring SLOWER than fp32
    /// (Pascal's 1/64 rate is the canonical example), in which case this
    /// returns `true` but `numeric.f16` correctly stays `false`. A caller
    /// that wants to know "can I even try native f16 here" (e.g. a test
    /// deciding whether to skip) asks this method, never `caps()`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn supports_shader_f16(&self) -> bool {
        self.device().features().contains(wgpu::Features::SHADER_F16)
    }

    /// Copy a device buffer into a MAP_READ staging buffer and return its
    /// contents as f32. Native only: it blocks on `device.poll(wait)` + an mpsc
    /// recv, which is impossible in a browser. Wasm uses `read_async`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read(&self, buf: &wgpu::Buffer, n: usize) -> Vec<f32> {
        self.stats_read.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _io = self.shared.io.lock().unwrap_or_else(|e| e.into_inner());
        // A zero-length read moves nothing, and every step below (a zero-size
        // copy, a zero-size map) is a validation error rather than a no-op.
        if n == 0 {
            return Vec::new();
        }
        self.flush_inner(); // ensure all recorded compute is queued before the copy
        let want = (n * 4) as u64;
        let staging = self.acquire_read_staging(buf, n);
        // `0..want`, never `..`: a REUSED buffer is at least as large as this
        // read needs and usually larger, and mapping bytes the copy did not
        // write would hand the caller the previous read's tail.
        let slice = staging.slice(0..want);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            // A dropped receiver (the caller already unwound past `rx.recv_timeout`,
            // e.g. because `poll_wait_bounded` just panicked with "device lost")
            // must never itself become a panic HERE: this closure can be invoked
            // by wgpu-core synchronously out of `Buffer::unmap`/`drop`, i.e. while
            // the FIRST panic is still unwinding -- a second panic during an
            // active unwind is an unconditional process abort (no catch_unwind
            // can save it), which would silently defeat
            // `crates/residency/src/executor.rs::lane_loop`'s own panic isolation.
            let _ = tx.send(r);
        });
        self.poll_wait_bounded("buffer read");
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .unwrap_or_else(|_| panic!("buffer read: map_async callback did not fire after a completed poll"))
            .unwrap();
        // Copied into an `&mut [f32]` viewed as bytes rather than cast from
        // `&[u8]`: see `resolve_ticks` for why a mapped pointer's alignment
        // cannot be assumed. Same bytes, same cost, no alignment precondition.
        let out = copy_pod_from_bytes::<f32>(&slice.get_mapped_range().expect("buffer read: the staging buffer just mapped"));
        staging.unmap();
        self.retain_read_staging(staging);
        out
    }

    /// Async buffer readback for wasm: awaits the map callback rather than
    /// blocking the thread. In the browser the device's work is driven by the
    /// event loop, so no `device.poll(wait)` is needed -- yielding back to the
    /// JS executor lets the GPU complete and fire the callback.
    #[cfg(target_arch = "wasm32")]
    pub async fn read_async(&self, buf: &wgpu::Buffer, n: usize) -> Vec<f32> {
        self.flush();
        let staging = self.read_staging(buf, n);
        let slice = staging.slice(..);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        // Schedule the mapping callbacks; on the WebGPU backend this is a no-op
        // beyond servicing the queue, the actual completion arrives via the
        // browser event loop while we await the oneshot.
        let _ = self.device().poll(wgpu::PollType::Poll);
        rx.await.expect("map_async channel dropped").expect("buffer map failed");
        // See `read` / `resolve_ticks`: the destination is widened rather
        // than the mapped bytes cast, so no alignment is assumed.
        let view = slice.get_mapped_range().expect("buffer read: the staging buffer just mapped");
        let n_out = view.len() / 4;
        let mut out = vec![0f32; n_out];
        bytemuck::cast_slice_mut::<f32, u8>(&mut out).copy_from_slice(&view[..n_out * 4]);
        drop(view);
        staging.unmap();
        out
    }

    /// How many `MAP_READ` staging buffers this device has allocated for
    /// readbacks so far - the counter that separates "reused" from
    /// "re-allocated", which is otherwise invisible from outside.
    ///
    /// Pinning host pages is the expensive half of a readback (measured:
    /// `crates/gpu-core/tests/it/pcie_handoff.rs`), so a loop that reads one
    /// shape repeatedly must move this counter exactly once.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_staging_allocations(&self) -> u64 {
        self.shared.read_staging_allocs.load(std::sync::atomic::Ordering::Relaxed)
    }


    /// [`Self::read`]'s staging buffer, reusing this device's cached one when
    /// it is big enough - see [`DeviceShared::read_staging`] for why.
    ///
    /// A reused buffer is *at least* `n * 4` bytes and may be much larger; the
    /// caller maps only the range this read wrote.
    #[cfg(not(target_arch = "wasm32"))]
    fn acquire_read_staging(&self, buf: &wgpu::Buffer, n: usize) -> wgpu::Buffer {
        let want = (n * 4) as u64;
        let cached = {
            let mut slot = self.shared.read_staging.lock().unwrap_or_else(|e| e.into_inner());
            match slot.take() {
                Some(b) if b.size() >= want => Some(b),
                // Too small: dropped, and the fresh one below (sized to this
                // read) becomes the cache. Growing rather than keeping both is
                // what makes a loop over one shape pin its pages exactly once.
                _ => None,
            }
        };
        let staging = cached.unwrap_or_else(|| {
            self.shared.read_staging_allocs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.device().create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: want.max(4),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let mut enc = self
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, want);
        self.queue().submit(Some(enc.finish()));
        staging
    }

    /// Hand a just-unmapped staging buffer back to this device's cache.
    ///
    /// Bounded: a one-off giant readback must not leave its pages pinned for
    /// the process's life, so anything past [`READ_STAGING_CACHE_MAX`] is
    /// dropped instead.
    #[cfg(not(target_arch = "wasm32"))]
    fn retain_read_staging(&self, staging: wgpu::Buffer) {
        if staging.size() > READ_STAGING_CACHE_MAX {
            return;
        }
        let mut slot = self.shared.read_staging.lock().unwrap_or_else(|e| e.into_inner());
        // Keep the LARGER of the two: a device that alternates a big read with
        // a small one must not re-pin the big buffer on every big read.
        if slot.as_ref().map(|b| b.size() < staging.size()).unwrap_or(true) {
            *slot = Some(staging);
        }
    }

    /// Shared staging-buffer copy used by `read_async` (wasm), which has no
    /// cache: a browser has no page-pinning cost to amortise and no blocking
    /// `io` lock to serialise readers behind.
    #[cfg(target_arch = "wasm32")]
    fn read_staging(&self, buf: &wgpu::Buffer, n: usize) -> wgpu::Buffer {
        let staging = self.device().create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, (n * 4) as u64);
        self.queue().submit(Some(enc.finish()));
        staging
    }
}

// Neutral-handle bridge: downcast the opaque `DeviceBuffer`/`Step` back to
// `wgpu::Buffer`/`WgpuStep` and delegate to the inherent methods. Inherent
// methods take resolution priority, so `WgpuBackend::method(self, …)` is
// unambiguous.

#[cfg(not(target_arch = "wasm32"))]
/// Weak handle onto a [`DeviceShared`] - see `backend_api::Backend::downgrade`.
/// Holds no strong count, so the device still dies with its last real handle.
struct WeakWgpu(std::sync::Weak<DeviceShared>);

#[cfg(not(target_arch = "wasm32"))]
impl backend_api::WeakBackend for WeakWgpu {
    fn upgrade(&self) -> Option<Box<dyn Backend>> {
        let shared = self.0.upgrade()?;
        let profile_on = backend_api::profile_enabled();
        Some(Box::new(WgpuBackend::from_shared(shared, profile_on)))
    }
}

impl Backend for WgpuBackend {
    fn compile_all(&self) -> Result<(), String> {
        let failed: Vec<String> = (0..self.shared.pipelines.len()).filter_map(|k| self.shared.try_pipeline(k).err().map(str::to_string)).collect();
        if failed.is_empty() {
            Ok(())
        } else {
            Err(failed.join("; "))
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn kind(&self) -> &'static str {
        "wgpu"
    }
    fn caps(&self) -> backend_api::DeviceCaps {
        self.shared.caps.clone()
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn identity(&self) -> Option<backend_api::GpuIdentity> {
        Some(self.shared.identity.clone())
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn dump_profile(&self) {
        self.dump_profile_now()
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn supports_native_f16(&self) -> bool {
        self.supports_shader_f16()
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn set_kernel_timing(&self, on: bool) -> bool {
        match &self.shared.gpu_profile {
            Some(p) => {
                p.on.store(on, std::sync::atomic::Ordering::Relaxed);
                true
            }
            None => false,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn kernel_times(&self) -> Option<Vec<(String, f64, u64)>> {
        // Deferred batches are part of the answer, so fold them in FIRST (a
        // no-op when this backend has no profile at all). Without it a caller
        // polling per forward would read a table missing whatever the last
        // flushes measured, and the per-call DIFFERENCE such a caller computes
        // would be attributed to the wrong call.
        self.resolve_ticks();
        let p = self.shared.gpu_profile.as_ref()?;
        let acc = p.acc.lock().unwrap_or_else(|e| e.into_inner());
        Some(
            acc.iter()
                .enumerate()
                .filter(|(_, (_, calls))| *calls > 0)
                .map(|(i, (ms, calls))| (p.names[i].clone(), *ms, *calls))
                .collect(),
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn reset_kernel_times(&self) {
        if let Some(p) = &self.shared.gpu_profile {
            // Unresolved batches measured work that happened BEFORE the reset,
            // so they are dropped with the totals rather than folded into the
            // fresh window they do not belong to.
            p.pending.lock().unwrap_or_else(|e| e.into_inner()).clear();
            p.acc.lock().unwrap_or_else(|e| e.into_inner()).iter_mut().for_each(|e| *e = (0.0, 0));
            p.unavailable_ticks.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn queue_submits(&self) -> u64 {
        use std::sync::atomic::Ordering::Relaxed;
        self.stats_submit.load(Relaxed) + self.stats_serialized_extra.load(Relaxed)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn stats(&self) -> Option<backend_api::DeviceStats> {
        use std::sync::atomic::Ordering::Relaxed;
        Some(backend_api::DeviceStats {
            submits: self.stats_submit.load(Relaxed),
            dispatches: self.stats_dispatch.load(Relaxed),
            readbacks: self.stats_read.load(Relaxed),
            bind_groups: self.stats_bg.load(Relaxed),
            uniform_allocs: self.stats_uniform.load(Relaxed),
            writes: self.stats_write.load(Relaxed),
        })
    }
    // Forward the device's real limit; without this override the trait default
    // (a fixed ~2 GiB) silently misreports the card - too small for a big-VRAM
    // card, too LARGE for a downlevel device, where an oversized binding is a
    // validation error at dispatch. (Native trait only; the wasm trait variant
    // has no such method.)
    #[cfg(not(target_arch = "wasm32"))]
    fn max_storage_binding_bytes(&self) -> u64 {
        WgpuBackend::max_storage_binding_bytes(self)
    }
    // The other, larger ceiling: the biggest single allocation the driver
    // accepts. Read from the same `device.limits()` the adapter granted at
    // request time (`from_adapter` asks for the adapter's own maxima), so this
    // is the real number for THIS card, never a constant.
    #[cfg(not(target_arch = "wasm32"))]
    fn max_buffer_bytes(&self) -> u64 {
        WgpuBackend::max_buffer_bytes(self)
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn share(&self) -> Option<Box<dyn Backend>> {
        Some(Box::new(self.share_device()))
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn new_like(&self, kernels: &[(&str, &str)]) -> Option<Box<dyn Backend>> {
        Some(Box::new(self.new_like_device(kernels)))
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn downgrade(&self) -> Option<Box<dyn backend_api::WeakBackend>> {
        Some(Box::new(WeakWgpu(std::sync::Arc::downgrade(&self.shared))))
    }
    fn storage(&self, n: u64) -> DeviceBuffer {
        DeviceBuffer::new(WgpuBackend::storage(self, n))
    }
    fn storage_init(&self, name: &str, data: &[f32]) -> DeviceBuffer {
        DeviceBuffer::new(WgpuBackend::storage_init(self, name, data))
    }
    fn buffer(&self, label: &str, size: u64, usage: BufUsage) -> DeviceBuffer {
        DeviceBuffer::new(WgpuBackend::buffer(self, label, size, usage))
    }
    fn uniform_dynamic(&self, len: usize) -> DeviceBuffer {
        DeviceBuffer::new(WgpuBackend::uniform_dynamic(self, len))
    }
    fn write(&self, buf: &DeviceBuffer, data: &[u32]) {
        WgpuBackend::write(self, wbuf(buf), data)
    }
    fn write_at(&self, buf: &DeviceBuffer, offset_words: u64, data: &[u32]) {
        WgpuBackend::write_at(self, wbuf(buf), offset_words, data)
    }
    fn step(&self, kind: usize, bufs: &[&DeviceBuffer], params: &[u32], threads: u32) -> Step {
        let bs: Vec<&wgpu::Buffer> = bufs.iter().map(|b| wbuf(b)).collect();
        Step::new(WgpuBackend::step(self, kind, &bs, params, threads))
    }
    fn step_sliced(&self, kind: usize, bufs: &[&DeviceBuffer], offsets: &[(u64, u64)], params: &[u32], threads: u32) -> Step {
        let bs: Vec<&wgpu::Buffer> = bufs.iter().map(|b| wbuf(b)).collect();
        Step::new(WgpuBackend::step_sliced(self, kind, &bs, offsets, params, threads))
    }
    fn step_buf(&self, kind: usize, ubuf: &DeviceBuffer, bufs: &[&DeviceBuffer], threads: u32) -> Step {
        let bs: Vec<&wgpu::Buffer> = bufs.iter().map(|b| wbuf(b)).collect();
        Step::new(WgpuBackend::step_buf(self, kind, wbuf(ubuf), &bs, threads))
    }
    fn submit(&self, clears: &[&DeviceBuffer], steps: &[Step]) {
        let cs: Vec<&wgpu::Buffer> = clears.iter().map(|b| wbuf(b)).collect();
        let ss: Vec<WgpuStep> = steps.iter().map(|s| s.downcast_ref::<WgpuStep>().clone()).collect();
        WgpuBackend::submit(self, &cs, &ss);
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn read(&self, buf: &DeviceBuffer, n: usize) -> Vec<f32> {
        WgpuBackend::read(self, wbuf(buf), n)
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn poll_wait(&self) {
        WgpuBackend::poll_wait(self)
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn poll_wait_timeout(&self, timeout: std::time::Duration) -> bool {
        WgpuBackend::poll_wait_timeout(self, timeout)
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn flush(&self) {
        // Submit the accumulated compute pass; no wait - the point is overlap.
        WgpuBackend::flush(self);
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn pending_reclaim_bytes(&self) -> u64 {
        self.shared.pending_reclaim_bytes.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(target_arch = "wasm32"))]
    /// The device's live buffers, plus those dropped and awaiting reclaim (still allocated until the next poll).
    fn memory_usage(&self) -> Option<backend_api::MemoryUsage> {
        Some(self.shared.alloc.memory.usage(self.shared.pending_reclaim_bytes.load(std::sync::atomic::Ordering::Relaxed)))
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn reset_memory_peak(&self) {
        self.shared.alloc.memory.reset_peak();
    }
}

/// Async read-back keyed by the neutral [`DeviceBuffer`] handle (wasm facade).
/// Keeps `wgpu::Buffer` knowledge inside this crate so `brain-gpu-core` needs no
/// direct wgpu dependency on wasm.
#[cfg(target_arch = "wasm32")]
impl WgpuBackend {
    pub async fn read_async_buf(&self, buf: &DeviceBuffer, n: usize) -> Vec<f32> {
        self.read_async(wbuf(buf), n).await
    }
}

/// Register this backend under `"wgpu"` so the facade can build it by name.
#[cfg(not(target_arch = "wasm32"))]
pub fn register() {
    backend_api::register_backend("wgpu", |kernels| Ok(Box::new(WgpuBackend::new(kernels))));
}

/// What this crate still owns about device-init concurrency: the WIRING.
///
/// The mechanisms themselves (exclusion, re-entrancy, the bound, the
/// `--gpu-wait-s` ladder) are gated where they now live, in
/// `backend_api::hardware`'s own tests. What can only be checked here is that
/// this backend is actually plugged into them, because a future refactor
/// re-introducing a crate-private lock would leave every one of those tests
/// green while silently un-fixing the hang they were written for.
#[cfg(all(test, not(target_arch = "wasm32")))]
mod gpu_lock_tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    /// [`super::init_lock`] must be the SAME shared lock every other backend
    /// takes, not a private one that happens to have the same shape. Held
    /// here through this crate's own accessor and contended from another
    /// thread through the shared one: if the two ever diverge, the contender
    /// acquires immediately and this fails.
    #[test]
    fn init_lock_is_the_shared_lock() {
        let _held = super::init_lock();
        let taken = Arc::new(AtomicBool::new(false));
        let taken_writer = taken.clone();
        let other = std::thread::spawn(move || {
            let _g = backend_api::hardware::device_init_lock();
            taken_writer.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(Duration::from_millis(100));
        let raced = taken.load(Ordering::SeqCst);
        drop(_held);
        other.join().unwrap();
        assert!(!raced, "backend-wgpu's init_lock did not exclude a holder of backend_api::hardware's lock - they are not the same lock");
    }

    /// [`super::bounded`] must report a wedge rather than hang, at whatever
    /// `--gpu-wait-s` resolves to. Checks the wiring, not the mechanism:
    /// with a bound that has already elapsed, a call that never returns must
    /// still come back.
    #[test]
    #[should_panic(expected = "exceeded")]
    fn bounded_reports_a_named_timeout_instead_of_hanging_forever() {
        // Deliberately not `super::bounded`: that would spend the real
        // 30s default. Same code path, explicit bound.
        backend_api::hardware::bounded_for("test op", Duration::from_millis(50), || {
            std::thread::sleep(Duration::from_secs(3600));
        });
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod mapped_copy_tests {
    /// A mapped buffer's bytes must be readable at ANY alignment.
    ///
    /// This is the property a real run lost: casting `&[u8]` to `&[u64]`
    /// requires an 8-aligned source, a mapped pointer is only ever as aligned
    /// as the allocator happened to place the suballocation, and the whole
    /// per-kernel profile panicked mid-run the first time an unrelated change
    /// to the device's live allocations moved that offset. Gated here on a
    /// deliberately MISALIGNED source, which no device is needed to produce.
    #[test]
    fn pods_copy_out_of_bytes_at_every_source_alignment() {
        let want: Vec<u64> = (0..37u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
        // One backing buffer with 8 bytes of slack, so the payload can start
        // at every offset 0..8 - including the 4-mod-8 one that broke the real
        // run, and the odd ones a cast could never accept.
        let mut backing = vec![0u8; want.len() * 8 + 8];
        for off in 0..8usize {
            let bytes = bytemuck::cast_slice::<u64, u8>(&want);
            backing[off..off + bytes.len()].copy_from_slice(bytes);
            let got = super::copy_pod_from_bytes::<u64>(&backing[off..off + bytes.len()]);
            assert_eq!(got, want, "u64 copy-out failed at source offset {off}");
        }
        // ...and the f32 direction the readback path itself takes.
        let wf: Vec<f32> = (0..29).map(|i| i as f32 * 0.5 - 3.0).collect();
        let fb = bytemuck::cast_slice::<f32, u8>(&wf);
        let mut backing = vec![0u8; fb.len() + 4];
        for off in 0..4usize {
            backing[off..off + fb.len()].copy_from_slice(fb);
            assert_eq!(super::copy_pod_from_bytes::<f32>(&backing[off..off + fb.len()]), wf, "f32 copy-out failed at source offset {off}");
        }
    }

    /// A ragged tail is dropped, not read past. `resolve_ticks` divides a byte
    /// length by 8 and a readback divides by 4; a length that is not a whole
    /// number of elements must truncate rather than panic or over-read.
    #[test]
    fn a_ragged_byte_length_truncates_to_whole_elements() {
        let bytes = vec![0u8; 8 * 3 + 5];
        assert_eq!(super::copy_pod_from_bytes::<u64>(&bytes).len(), 3);
        assert_eq!(super::copy_pod_from_bytes::<f32>(&bytes).len(), 7);
        assert!(super::copy_pod_from_bytes::<u64>(&[]).is_empty());
    }
}

#[cfg(test)]
mod instance_flag_tests {
    use super::*;
    use backend_api::GpuValidation;

    #[test]
    fn the_instance_validates_only_when_asked_to() {
        assert_eq!(instance_flags(GpuValidation::default()), wgpu::InstanceFlags::empty());
        assert_eq!(instance_flags(GpuValidation::Layers), wgpu::InstanceFlags::debugging());
        assert_eq!(instance_flags(GpuValidation::GpuAssisted), wgpu::InstanceFlags::debugging());
    }
}
