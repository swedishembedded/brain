// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! NVRTC - compile CUDA C++ text to a cubin at run time, and cache the result.
//!
//! Swedish Embedded AB implements runtime kernel compilation pipelines for its
//! clients, cache keys included. If your team needs expertise in shipping a
//! JIT-compiled compute path that stays reproducible across driver and toolkit
//! upgrades, you can procure our services by sending an email to
//! info@swedishembedded.com.
//!
//! # Why this is optional, and loaded at run time
//!
//! `libnvrtc` ships with the CUDA **toolkit**, not with the driver, so a box
//! that can run CUDA cannot necessarily compile it. The normal deployment path
//! for the catalogue is therefore an ahead-of-time cubin; NVRTC is the
//! development path, and its absence is an ordinary `Err` naming the missing
//! library rather than a link failure at process start.
//!
//! # The cache key
//!
//! Everything that can change the emitted machine code takes part in the key:
//! the source text, the target it is compiled FOR (compute capability and the
//! arch-specific suffix), the NVRTC version doing the compiling, the exact
//! compile flags, the specialization macros, the launch ABI version and the
//! entry point name. Miss any of those and a stale cubin is served for a different
//! question - which, for a compute kernel, means wrong numbers rather than a
//! crash. The file is published with `rename(2)` so a concurrent reader sees
//! either the old entry or the complete new one, never a half-written cubin.

use std::ffi::{c_char, c_int, c_void, CString};
use std::path::PathBuf;

/// `nvrtcResult`; 0 is `NVRTC_SUCCESS`.
type NvrtcResult = c_int;
/// `nvrtcProgram`, an opaque handle.
type NvrtcProgram = *mut c_void;

const NVRTC_SUCCESS: NvrtcResult = 0;

/// The SONAMEs tried, in order. A major version is part of the SONAME, not a
/// statement about hardware: NVRTC's ABI is versioned with the toolkit, and a
/// box may have any one of them installed. `libnvrtc.so` (the unversioned
/// development symlink) comes last because it belongs to the `-dev` package
/// and may be absent on a machine that has the runtime.
const SONAMES: &[&str] = &["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11", "libnvrtc.so"];

static LIBRARY: std::sync::RwLock<Option<String>> = std::sync::RwLock::new(None);

/// Name an exact NVRTC library to load instead of searching (a path or a SONAME): the way to pin one toolkit when several
/// are installed; the CLI's `--nvrtc`. NVRTC is loaded once, at the first compile, so the application sets this before
/// it opens a CUDA device. Never read from the environment.
pub fn set_library(lib: Option<String>) {
    *LIBRARY.write().unwrap_or_else(std::sync::PoisonError::into_inner) = lib;
}
static SEARCH_ROOTS: std::sync::RwLock<Vec<PathBuf>> = std::sync::RwLock::new(Vec::new());

/// Directories whose `cuda*` subdirectories hold a CUDA toolkit to look in when none is named and the loader finds none
/// (the CLI gives brain's data directory, so one toolkit linked there serves every machine that shares it). Set before a
/// CUDA device is opened; never read from the environment.
pub fn set_search_roots(roots: Vec<PathBuf>) {
    *SEARCH_ROOTS.write().unwrap_or_else(std::sync::PoisonError::into_inner) = roots;
}

/// The toolkit root whose `lib64`/`lib` hold NVRTC, the same variable the CUDA
/// toolchain itself uses.
const ENV_CUDA_PATH: &str = "CUDA_PATH";

/// Every library name to try loading, in order: the explicit override alone if
/// there is one; otherwise the toolkit root's `lib64` then `lib`, then the bare
/// SONAMEs for the system loader (`LD_LIBRARY_PATH`, the loader's cache), then the
/// places a toolkit is found when nobody named one ([`discovered_dirs`]). A toolkit
/// the user installed without root is found by its root, not by whatever the
/// loader's cache happens to hold.
fn candidate_libraries(explicit: Option<&str>, cuda_path: Option<&str>, discovered: &[PathBuf]) -> Vec<String> {
    if let Some(lib) = explicit.filter(|l| !l.is_empty()) {
        return vec![lib.to_string()];
    }
    search(SONAMES, cuda_path, discovered)
}

/// Every path or SONAME to try for a toolkit library whose SONAMEs are
/// `sonames`, in the order NVRTC's own search uses (an explicit [`set_library`]
/// pin is NVRTC-specific and not applied).
pub(crate) fn toolkit_library_candidates(sonames: &[&str]) -> Vec<String> {
    let cuda_path = std::env::var(ENV_CUDA_PATH).ok();
    search(sonames, cuda_path.as_deref(), &discovered_dirs())
}

fn search(sonames: &[&str], cuda_path: Option<&str>, discovered: &[PathBuf]) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(root) = cuda_path.filter(|r| !r.is_empty()) {
        for dir in ["lib64", "lib"] {
            out.extend(sonames.iter().map(|s| format!("{root}/{dir}/{s}")));
        }
    }
    out.extend(sonames.iter().map(|s| s.to_string()));
    for dir in discovered {
        out.extend(sonames.iter().map(|s| dir.join(s).to_string_lossy().into_owned()));
    }
    out
}

/// Where a toolkit's libraries are looked for on a machine where none was named and the loader finds none:
/// the `cuda*` toolkits under the roots the application gave ([`set_search_roots`]: brain's data directory, so one
/// toolkit placed or linked there is found on every machine that shares the directory, as the nodes of a cluster with a
/// shared home do, with no per-node setting). A system install is the loader's to find. Newest toolkit first.
fn discovered_dirs() -> Vec<PathBuf> {
    let given = SEARCH_ROOTS.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    discovered_under(&given)
}

/// [`discovered_dirs`] over given directories, each holding `cuda*` toolkits. Only directories that exist are returned.
fn discovered_under(given: &[PathBuf]) -> Vec<PathBuf> {
    fn children(dir: &std::path::Path, keep: impl Fn(&str) -> bool) -> Vec<PathBuf> {
        let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| keep(&e.file_name().to_string_lossy()))
            .map(|e| e.path())
            .collect();
        found.sort_by(|a, b| b.cmp(a)); // cuda-13.0 before cuda-12.4 before cuda
        found
    }
    let toolkit = |name: &str| name == "cuda" || name.starts_with("cuda-");
    let mut out = Vec::new();
    for root in given {
        for toolkit_dir in children(root, toolkit) {
            for sub in ["lib64", "lib"] {
                out.push(toolkit_dir.join(sub));
            }
        }
    }
    out.retain(|d| d.is_dir());
    out
}

/// Where a pip-installed `nvidia-cuda-nvrtc` wheel puts the library, for a machine with no toolkit: the wheel's
/// `nvidia/cuda_nvrtc/lib` under the user site directories (`~/.local/lib/python3.*/site-packages`), under a
/// `pip install --target ~/.local/lib/nvrtc` tree, then under the system ones (`/usr/local/lib/python3.*` and
/// `/usr/lib/python3*`, `dist-packages` or `site-packages`). Searched after every other place, so an installed toolkit
/// wins; found by listing directories, without running Python.
fn pip_nvrtc_dirs() -> Vec<PathBuf> {
    let system = [PathBuf::from("/usr/local/lib"), PathBuf::from("/usr/lib")];
    pip_nvrtc_dirs_under(std::env::home_dir().as_deref(), &system)
}

/// [`pip_nvrtc_dirs`] for a home directory and the system `lib` prefixes, newest Python first within each; only
/// directories that exist.
fn pip_nvrtc_dirs_under(home: Option<&std::path::Path>, system: &[PathBuf]) -> Vec<PathBuf> {
    const WHEEL_LIB: &str = "nvidia/cuda_nvrtc/lib";
    let pythons = |lib: &std::path::Path, sites: &[&str]| -> Vec<PathBuf> {
        let mut found: Vec<PathBuf> = std::fs::read_dir(lib)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with("python3"))
            .flat_map(|e| sites.iter().map(move |site| e.path().join(site).join(WHEEL_LIB)))
            .collect();
        // python3.12 before python3.10 before python3: numeric on the minor version, not lexical
        found.sort_by_key(|p| {
            let minor = p.components().find_map(|c| c.as_os_str().to_str()?.strip_prefix("python3.")?.parse::<u32>().ok());
            std::cmp::Reverse(minor)
        });
        found
    };
    let mut out = Vec::new();
    if let Some(home) = home {
        out.extend(pythons(&home.join(".local/lib"), &["site-packages"]));
        out.push(home.join(".local/lib/nvrtc").join(WHEEL_LIB));
    }
    for lib in system {
        out.extend(pythons(lib, &["dist-packages", "site-packages"]));
    }
    out.retain(|d| d.is_dir());
    out
}

struct Nvrtc {
    _lib: libloading::Library,
    version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> NvrtcResult,
    create_program: unsafe extern "C" fn(
        *mut NvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> NvrtcResult,
    destroy_program: unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult,
    compile_program: unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult,
    get_program_log_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    get_program_log: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    get_cubin_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    get_cubin: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    get_ptx_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    get_ptx: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
}

// A mapped library plus bare `extern "C"` pointers; NVRTC compilations are
// independent and the library is immutable after load.
unsafe impl Send for Nvrtc {}
unsafe impl Sync for Nvrtc {}

static NVRTC: std::sync::OnceLock<Result<Nvrtc, String>> = std::sync::OnceLock::new();
static LOADED_FROM: std::sync::RwLock<Option<String>> = std::sync::RwLock::new(None);

/// The library NVRTC was loaded from (a path, or a SONAME the system loader resolved), loading it if it has not been;
/// `Err` names every place tried. What a diagnostic reports as the compiler in use.
pub fn library() -> Result<String, String> {
    nvrtc().map_err(str::to_string)?;
    Ok(LOADED_FROM.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone().unwrap_or_default())
}

fn nvrtc() -> Result<&'static Nvrtc, &'static str> {
    match NVRTC.get_or_init(load) {
        Ok(n) => Ok(n),
        Err(e) => Err(e.as_str()),
    }
}

fn load() -> Result<Nvrtc, String> {
    let mut tried = Vec::new();
    let explicit = LIBRARY.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    let cuda_path = std::env::var(ENV_CUDA_PATH).ok();
    let mut dirs = discovered_dirs();
    dirs.extend(pip_nvrtc_dirs());
    for soname in &candidate_libraries(explicit.as_deref(), cuda_path.as_deref(), &dirs) {
        // SAFETY: loading a shared object runs its initialisers; NVRTC's are
        // the ordinary CUDA toolkit ones.
        let lib = match unsafe { libloading::Library::new(soname) } {
            Ok(l) => l,
            Err(e) => {
                tried.push(format!("{soname}: {e}"));
                continue;
            }
        };
        // SAFETY: every name below is resolved at the signature `nvrtc.h`
        // declares for it, and the pointers live as long as `lib`, which the
        // returned struct owns.
        let built = unsafe {
            (|| -> Result<Nvrtc, String> {
                Ok(Nvrtc {
                    version: sym(&lib, b"nvrtcVersion\0")?,
                    create_program: sym(&lib, b"nvrtcCreateProgram\0")?,
                    destroy_program: sym(&lib, b"nvrtcDestroyProgram\0")?,
                    compile_program: sym(&lib, b"nvrtcCompileProgram\0")?,
                    get_program_log_size: sym(&lib, b"nvrtcGetProgramLogSize\0")?,
                    get_program_log: sym(&lib, b"nvrtcGetProgramLog\0")?,
                    // Cubin rather than PTX: a cubin is final machine code for
                    // the capability it names, so the driver does no second
                    // compilation at module load and cannot disagree with what
                    // was cached.
                    get_cubin_size: sym(&lib, b"nvrtcGetCUBINSize\0")?,
                    get_cubin: sym(&lib, b"nvrtcGetCUBIN\0")?,
                    // PTX is the portable fallback an ahead-of-time build
                    // keeps for devices newer than every cubin it shipped.
                    get_ptx_size: sym(&lib, b"nvrtcGetPTXSize\0")?,
                    get_ptx: sym(&lib, b"nvrtcGetPTX\0")?,
                    _lib: lib,
                })
            })()
        };
        match built {
            Ok(n) => {
                tracing::info!("NVRTC loaded from {soname}");
                *LOADED_FROM.write().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(soname.clone());
                return Ok(n);
            }
            Err(e) => tried.push(format!("{soname}: {e}")),
        }
    }
    Err(format!(
        "no usable NVRTC ({}); install the `nvidia-cuda-nvrtc-cu12` wheel with pip, put a CUDA toolkit where brain looks (a \
         directory `cuda*` with `lib64` under brain's data directory), point CUDA_PATH at one, or name the library with --nvrtc",
        tried.join("; ")
    ))
}

/// # Safety
/// `T` must be the exact ABI signature `nvrtc.h` declares for `name`.
unsafe fn sym<T: Copy>(lib: &libloading::Library, name: &[u8]) -> Result<T, String> {
    lib.get::<T>(name)
        .map(|s| *s)
        .map_err(|e| format!("no {}: {e}", String::from_utf8_lossy(&name[..name.len() - 1])))
}

/// `(major, minor)` of the loaded NVRTC, part of every cache key.
pub fn version() -> Result<(u32, u32), String> {
    let n = nvrtc().map_err(str::to_string)?;
    let (mut ma, mut mi) = (0, 0);
    // SAFETY: both are valid out-parameters for the duration of the call.
    let rc = unsafe { (n.version)(&mut ma, &mut mi) };
    if rc != NVRTC_SUCCESS {
        return Err(format!("nvrtcVersion failed with {rc}"));
    }
    Ok((ma.max(0) as u32, mi.max(0) as u32))
}

/// A compute capability as `(major, minor)`.
pub type Cc = (u32, u32);

/// The version of the contract between a compiled kernel and the code that
/// launches it: argument order and widths, how bound lengths and the uniform
/// block follow the pointers. A cubin compiled under one contract and launched
/// under another reads its arguments from the wrong slots, so the version is
/// part of every cache key and every ahead-of-time manifest. Bump it whenever
/// that contract changes.
pub const CUBIN_ABI_VERSION: u32 = 1;

pub use backend_api::ArchFeatures;

/// The machine-code target of one compilation: a real architecture (`sm_`),
/// with or without the arch-specific suffix.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Target {
    pub cc: Cc,
    /// Compile for `sm_<cc>a`.
    pub arch_specific: bool,
}

impl Target {
    /// The plain, forward-compatible-within-a-major target for `cc`.
    pub const fn plain(cc: Cc) -> Target {
        Target { cc, arch_specific: false }
    }

    /// The target for a device of capability `cc` and a kernel declaring
    /// `features`, under NVRTC `nvrtc`.
    pub fn resolve(cc: Cc, features: ArchFeatures, nvrtc: (u32, u32)) -> Result<Target, String> {
        let available = arch_specific_available(cc, nvrtc);
        match features {
            ArchFeatures::Portable => Ok(Target::plain(cc)),
            ArchFeatures::Preferred => Ok(Target { cc, arch_specific: available }),
            ArchFeatures::Required if available => Ok(Target { cc, arch_specific: true }),
            ArchFeatures::Required => Err(format!(
                "the kernel needs arch-specific code (sm_{}{}a) and compute capability {}.{} with NVRTC {}.{} cannot provide it",
                cc.0, cc.1, cc.0, cc.1, nvrtc.0, nvrtc.1
            )),
        }
    }

    /// The architecture name NVRTC and the manifest use: `sm_90`, `sm_90a`.
    pub fn name(&self) -> String {
        format!("sm_{}{}{}", self.cc.0, self.cc.1, if self.arch_specific { "a" } else { "" })
    }
}

/// Whether `sm_<cc>a` exists, and whether NVRTC `nvrtc` can emit it.
///
/// The suffix is defined per architecture by NVIDIA (Hopper from CUDA 12.0,
/// Blackwell from 12.8, its later parts from 12.9), so this is a table of
/// when each was introduced, not a rule about the numbers. A capability not
/// listed has no arch-specific variant as far as this crate knows, which makes
/// it fall back to the plain target - the safe direction.
pub fn arch_specific_available(cc: Cc, nvrtc: (u32, u32)) -> bool {
    arch_specific_since(cc).is_some_and(|since| nvrtc >= since)
}

/// The first NVRTC version that can emit `sm_<cc>a`, or `None` where the
/// architecture has no arch-specific variant at all. Independent of the
/// toolkit installed - an ahead-of-time cubin built elsewhere can be loaded
/// without one.
pub fn arch_specific_since(cc: Cc) -> Option<(u32, u32)> {
    const INTRODUCED: &[(Cc, (u32, u32))] =
        &[((9, 0), (12, 0)), ((10, 0), (12, 8)), ((12, 0), (12, 8)), ((10, 1), (12, 8)), ((10, 3), (12, 9)), ((12, 1), (12, 9))];
    INTRODUCED.iter().find(|(c, _)| *c == cc).map(|(_, since)| *since)
}

/// The compile flags the generated tier is built with, for a queried compute
/// capability.
///
/// `--fmad=false` is not a tuning choice: NVRTC contracts `a*b + c` into a
/// single fused multiply-add by default, which rounds ONCE where the portable
/// reference rounds twice. The cross-backend agreement this project asserts is
/// absolute (maxabs), so a "better" answer is still a failure, and a
/// contracted accumulation drifts further the longer the reduction.
pub fn flags(target: &Target, defines: &[(&str, &str)]) -> Vec<String> {
    flags_for_arch(&target.name(), defines)
}

/// [`flags`] for an architecture NAME: `sm_90a` for a cubin, `compute_61` for
/// the PTX an ahead-of-time build keeps as its portable fallback.
pub fn flags_for_arch(arch: &str, defines: &[(&str, &str)]) -> Vec<String> {
    let mut f = vec![
        // A cubin is built for a real architecture (`sm_`): exactly the
        // capability the device reported, which is read back at run time and
        // never assumed. Only the PTX fallback names a virtual one.
        format!("--gpu-architecture={arch}"),
        "--fmad=false".to_string(),
    ];
    // Pascal's global loads skip L1 unless ptxas is told to cache them, and a GEMV's activation rows, read once per
    // weight row, then come from L2 every time. Volta and later cache global loads in L1 by default, so this asks
    // Pascal for what every later architecture does anyway. Only a cubin goes through ptxas here; a PTX image is
    // compiled by the driver when it loads.
    if arch.strip_prefix("sm_").is_some_and(|cc| cc.starts_with('6')) {
        f.push("--ptxas-options=--def-load-cache=ca".to_string());
    }
    f.extend(defines.iter().map(|(k, v)| format!("-D{k}={v}")));
    f
}

/// Compile `src` to a cubin for `target`, with `defines` as `-DNAME=VALUE`.
///
/// The NVRTC log is included in the error, because a generated kernel's
/// compile failure is a defect in the generator and the line it names is the
/// only way back to the IR that produced it.
pub fn compile(src: &str, target: &Target, defines: &[(&str, &str)]) -> Result<Vec<u8>, String> {
    compile_image(src, &target.name(), defines, Image::Cubin)
}

/// Compile `src` to PTX for the virtual architecture `compute_<cc>`. The text
/// is returned NUL-terminated, which is the form `cuModuleLoadData` takes for
/// a PTX image.
pub fn compile_ptx(src: &str, cc: Cc, defines: &[(&str, &str)]) -> Result<Vec<u8>, String> {
    compile_image(src, &format!("compute_{}{}", cc.0, cc.1), defines, Image::Ptx)
}

#[derive(Clone, Copy)]
enum Image {
    Cubin,
    Ptx,
}

fn compile_image(src: &str, arch: &str, defines: &[(&str, &str)], image: Image) -> Result<Vec<u8>, String> {
    let n = nvrtc().map_err(str::to_string)?;
    let csrc = CString::new(src).map_err(|_| "source contains a NUL byte".to_string())?;
    let name = CString::new("brain-generated.cu").unwrap();

    let mut prog: NvrtcProgram = std::ptr::null_mut();
    // SAFETY: `csrc`/`name` outlive the call; no headers are supplied, which
    // is why the emitted source may not contain an `#include`.
    let rc = unsafe {
        (n.create_program)(&mut prog, csrc.as_ptr(), name.as_ptr(), 0, std::ptr::null(), std::ptr::null())
    };
    if rc != NVRTC_SUCCESS {
        return Err(format!("nvrtcCreateProgram failed with {rc}"));
    }
    // From here on every exit must destroy the program.
    let result = compile_loaded(n, prog, arch, defines, image);
    // SAFETY: `prog` was created above and is destroyed exactly once.
    unsafe {
        (n.destroy_program)(&mut prog);
    }
    result
}

fn compile_loaded(n: &Nvrtc, prog: NvrtcProgram, arch: &str, defines: &[(&str, &str)], image: Image) -> Result<Vec<u8>, String> {
    let opts: Vec<CString> = flags_for_arch(arch, defines).into_iter().map(|f| CString::new(f).unwrap()).collect();
    let ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
    // SAFETY: `ptrs` names `opts.len()` valid NUL-terminated strings that
    // outlive the call.
    let rc = unsafe { (n.compile_program)(prog, ptrs.len() as c_int, ptrs.as_ptr()) };

    let log = program_log(n, prog);
    if rc != NVRTC_SUCCESS {
        return Err(format!("nvrtcCompileProgram for {arch} failed with {rc}:\n{log}"));
    }
    if !log.trim().is_empty() {
        tracing::warn!("NVRTC diagnostics for a generated kernel:\n{log}");
    }

    let (size_fn, get_fn, what) = match image {
        Image::Cubin => (n.get_cubin_size, n.get_cubin, "CUBIN"),
        Image::Ptx => (n.get_ptx_size, n.get_ptx, "PTX"),
    };
    let mut size = 0usize;
    // SAFETY: `size` is a valid out-parameter.
    let rc = unsafe { size_fn(prog, &mut size) };
    if rc != NVRTC_SUCCESS {
        return Err(format!("nvrtcGet{what}Size failed with {rc}"));
    }
    let mut bytes = vec![0u8; size];
    // SAFETY: `bytes` is writable for exactly `size` bytes, which is what
    // NVRTC just reported it needs.
    let rc = unsafe { get_fn(prog, bytes.as_mut_ptr() as *mut c_char) };
    if rc != NVRTC_SUCCESS {
        return Err(format!("nvrtcGet{what} failed with {rc}"));
    }
    Ok(bytes)
}

fn program_log(n: &Nvrtc, prog: NvrtcProgram) -> String {
    let mut size = 0usize;
    // SAFETY: valid out-parameter; a program that failed to compile still has
    // a log.
    if unsafe { (n.get_program_log_size)(prog, &mut size) } != NVRTC_SUCCESS || size <= 1 {
        return String::new();
    }
    let mut buf = vec![0u8; size];
    // SAFETY: `buf` is writable for the size NVRTC just asked for.
    if unsafe { (n.get_program_log)(prog, buf.as_mut_ptr() as *mut c_char) } != NVRTC_SUCCESS {
        return String::new();
    }
    while buf.last() == Some(&0) {
        buf.pop();
    }
    String::from_utf8_lossy(&buf).into_owned()
}

/// The cache key for one compilation: hex sha256 over every input that can
/// change the output.
pub fn cache_key(src: &str, entry: &str, target: &Target, nvrtc_version: (u32, u32), defines: &[(&str, &str)]) -> String {
    cache_key_with_abi(src, entry, target, nvrtc_version, defines, CUBIN_ABI_VERSION)
}

/// [`cache_key`] under an explicit launch ABI version - the seam that lets a
/// test show the version is part of the key.
pub fn cache_key_with_abi(
    src: &str,
    entry: &str,
    target: &Target,
    nvrtc_version: (u32, u32),
    defines: &[(&str, &str)],
    abi: u32,
) -> String {
    use sha2::{Digest, Sha256};
    // The set of macros is the question, not the order they were listed in.
    let mut sorted = defines.to_vec();
    sorted.sort_unstable();
    let mut h = Sha256::new();
    // Each field is length-prefixed so no two different tuples can hash the
    // same byte stream by concatenating differently.
    for field in [
        src.as_bytes(),
        entry.as_bytes(),
        target.name().as_bytes(),
        format!("nvrtc{}.{}", nvrtc_version.0, nvrtc_version.1).as_bytes(),
        flags(target, &sorted).join(" ").as_bytes(),
        format!("abi{abi}").as_bytes(),
    ] {
        h.update((field.len() as u64).to_le_bytes());
        h.update(field);
    }
    hex::encode(h.finalize())
}

/// Where a cubin for `key` lives, or `None` when there is nowhere to persist.
pub fn cache_path(key: &str) -> Option<PathBuf> {
    backend_api::cache_dir().map(|d| d.join("cuda-cubin").join(format!("{key}.cubin")))
}

/// Read a cached cubin, if one was published for this key.
pub fn cache_load(key: &str) -> Option<Vec<u8>> {
    let p = cache_path(key)?;
    let bytes = std::fs::read(p).ok()?;
    // A zero-length file is not a cubin. It would mean a writer was
    // interrupted in a way the rename below is supposed to make impossible, so
    // treat it as a miss rather than handing an empty module to the driver.
    (!bytes.is_empty()).then_some(bytes)
}

/// Publish a cubin for `key`. Best effort: a read-only or full filesystem
/// costs a recompile, never a failure.
pub fn cache_store(key: &str, cubin: &[u8]) {
    let Some(path) = cache_path(key) else { return };
    let Some(dir) = path.parent() else { return };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    // Unique temp name: two processes compiling the same kernel concurrently
    // must not write the same file, or a reader could observe a torn one. The
    // rename then publishes atomically, and whichever lands last wins with
    // byte-identical content.
    let tmp = dir.join(format!(".{key}.{}.tmp", std::process::id()));
    if std::fs::write(&tmp, cubin).is_ok() && std::fs::rename(&tmp, &path).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(src: &str, entry: &str, cc: Cc, nvrtc: (u32, u32)) -> String {
        cache_key(src, entry, &Target::plain(cc), nvrtc, &[])
    }

    /// Every input that can change the compiled output must change the key.
    /// A key that ignores one of them serves machine code compiled for a
    /// different question, which for a kernel means wrong numbers.
    #[test]
    fn the_cache_key_separates_every_input_that_changes_the_output() {
        let base = key("a", "k", (6, 1), (12, 2));
        assert_ne!(base, key("b", "k", (6, 1), (12, 2)), "source");
        assert_ne!(base, key("a", "j", (6, 1), (12, 2)), "entry name");
        assert_ne!(base, key("a", "k", (7, 0), (12, 2)), "compute capability");
        assert_ne!(base, key("a", "k", (6, 1), (12, 3)), "NVRTC version");
        assert_eq!(base, key("a", "k", (6, 1), (12, 2)), "and is stable");
    }

    /// `sm_90` and `sm_90a` are different machine code for the same device:
    /// the arch-specific one carries instructions the plain one cannot encode.
    #[test]
    fn the_cache_key_separates_the_arch_suffix_the_specialization_and_the_abi() {
        let t90 = Target::plain((9, 0));
        let t90a = Target { cc: (9, 0), arch_specific: true };
        let base = cache_key("a", "k", &t90, (12, 9), &[]);
        assert_ne!(base, cache_key("a", "k", &t90a, (12, 9), &[]), "arch suffix");
        assert_ne!(base, cache_key("a", "k", &t90, (12, 9), &[("TILE", "64")]), "specialization");
        assert_ne!(
            cache_key("a", "k", &t90, (12, 9), &[("TILE", "64")]),
            cache_key("a", "k", &t90, (12, 9), &[("TILE", "128")]),
            "specialization value"
        );
        assert_eq!(
            cache_key("a", "k", &t90, (12, 9), &[("A", "1"), ("B", "2")]),
            cache_key("a", "k", &t90, (12, 9), &[("B", "2"), ("A", "1")]),
            "the order specializations are listed in is not part of the question"
        );
        assert_eq!(base, cache_key_with_abi("a", "k", &t90, (12, 9), &[], CUBIN_ABI_VERSION), "the live ABI is the default");
        assert_ne!(base, cache_key_with_abi("a", "k", &t90, (12, 9), &[], CUBIN_ABI_VERSION + 1), "launch ABI version");
    }

    /// Length-prefixing, not concatenation: `("ab","c")` and `("a","bc")` are
    /// different compilations and must be different keys.
    #[test]
    fn the_cache_key_cannot_be_confused_by_a_shifted_field_boundary() {
        assert_ne!(key("ab", "c", (6, 1), (12, 2)), key("a", "bc", (6, 1), (12, 2)));
    }

    /// The arch-specific target is chosen from the queried capability and the
    /// toolkit, never assumed: Hopper gets `sm_90a` when asked and able, every
    /// other device the plain name, and a kernel that REQUIRES the suffix is
    /// refused where it cannot be had instead of being compiled into an error.
    #[test]
    fn the_arch_specific_target_is_chosen_from_capability_and_toolkit() {
        let name = |cc, f, v| Target::resolve(cc, f, v).map(|t| t.name());
        assert_eq!(name((9, 0), ArchFeatures::Portable, (12, 9)).unwrap(), "sm_90");
        assert_eq!(name((9, 0), ArchFeatures::Preferred, (12, 9)).unwrap(), "sm_90a");
        assert_eq!(name((9, 0), ArchFeatures::Required, (13, 0)).unwrap(), "sm_90a");
        // Preferred degrades to the plain name where the suffix does not exist.
        assert_eq!(name((8, 0), ArchFeatures::Preferred, (12, 9)).unwrap(), "sm_80");
        assert_eq!(name((8, 9), ArchFeatures::Preferred, (13, 0)).unwrap(), "sm_89");
        // A toolkit that predates the suffix cannot emit it.
        assert_eq!(name((9, 0), ArchFeatures::Preferred, (11, 8)).unwrap(), "sm_90");
        // Required is a refusal, with the reason, never a silent downgrade.
        let e = name((8, 6), ArchFeatures::Required, (12, 9)).unwrap_err();
        assert!(e.contains("8.6") && e.contains("arch-specific"), "{e}");
        let e = name((9, 0), ArchFeatures::Required, (11, 8)).unwrap_err();
        assert!(e.contains("11.8"), "{e}");
    }

    /// Arch-specific code runs on exactly the capability it names, so `sm_90a`
    /// is not offered for a 9.x device that is not 9.0, and the Blackwell
    /// suffixes need a toolkit that knows them.
    #[test]
    fn the_arch_suffix_exists_only_where_the_toolkit_and_architecture_define_it() {
        assert!(arch_specific_available((9, 0), (12, 0)));
        assert!(!arch_specific_available((9, 1), (13, 0)));
        assert!(!arch_specific_available((9, 0), (11, 8)));
        assert!(arch_specific_available((10, 0), (12, 8)));
        assert!(!arch_specific_available((10, 0), (12, 4)));
        assert!(arch_specific_available((12, 0), (13, 0)));
        assert!(!arch_specific_available((7, 5), (13, 0)));
    }

    /// A CUDA 13 toolkit installs `libnvrtc.so.13`, and nothing links the
    /// unversioned development symlink for it, so the major version must be a
    /// candidate in its own right.
    #[test]
    fn every_supported_toolkit_major_is_a_candidate_soname() {
        let c = candidate_libraries(None, None, &[]);
        for major in ["13", "12", "11"] {
            assert!(c.iter().any(|l| l == &format!("libnvrtc.so.{major}")), "{major}: {c:?}");
        }
    }

    /// An explicit override is the only candidate: asking for one library and
    /// silently getting another would make a toolkit pin meaningless.
    #[test]
    fn an_explicit_override_is_the_only_candidate() {
        assert_eq!(candidate_libraries(Some("pinned/libnvrtc.so.12"), Some("toolkit"), &[PathBuf::from("found")]), ["pinned/libnvrtc.so.12"]);
    }

    /// A toolkit root is searched before the system loader, `lib64` before
    /// `lib`, so a user-owned toolkit wins over whatever the loader finds first.
    #[test]
    fn a_toolkit_root_is_searched_before_the_system_loader() {
        let c = candidate_libraries(None, Some("toolkit"), &[]);
        let at = |needle: &str| c.iter().position(|l| l == needle).unwrap_or_else(|| panic!("{needle} missing from {c:?}"));
        assert!(at("toolkit/lib64/libnvrtc.so.13") < at("toolkit/lib/libnvrtc.so.13"));
        assert!(at("toolkit/lib/libnvrtc.so") < at("libnvrtc.so.13"));
        assert_eq!(c.last().map(String::as_str), Some("libnvrtc.so"));
    }

    /// A toolkit nobody named is found where one is usually put, after the loader has had its turn, so a machine's own
    /// installation wins over a guess and a machine with none still finds the one in brain's data directory.
    #[test]
    fn a_toolkit_nobody_named_is_found_in_the_directories_the_application_gave() {
        let dir = std::env::temp_dir().join(format!("brain-cuda-discovery-{}", std::process::id()));
        let data = dir.join("data/brain");
        for d in [
            data.join("cuda-13.0.2/lib64"),
            data.join("cuda-12.4/lib64"),
            data.join("cuda-12.9/lib64"),
            data.join("cuda-12.9/lib"),
            data.join("not-cuda/lib64"),
        ] {
            std::fs::create_dir_all(d).unwrap();
        }
        let found = discovered_under(std::slice::from_ref(&data));
        let at = |needle: &PathBuf| found.iter().position(|d| d == needle).unwrap_or_else(|| panic!("{needle:?} missing from {found:?}"));
        assert!(at(&data.join("cuda-13.0.2/lib64")) < at(&data.join("cuda-12.9/lib64")), "the newer toolkit comes first: {found:?}");
        assert!(at(&data.join("cuda-12.9/lib64")) < at(&data.join("cuda-12.4/lib64")), "{found:?}");
        assert!(at(&data.join("cuda-12.9/lib64")) < at(&data.join("cuda-12.9/lib")), "lib64 before lib: {found:?}");
        assert!(!found.iter().any(|d| d.starts_with(data.join("not-cuda"))), "{found:?}");
        assert!(!found.contains(&data.join("cuda-12.4/lib")), "a directory that does not exist is not searched: {found:?}");
        let c = candidate_libraries(None, None, &found);
        let loader = c.iter().position(|l| l == "libnvrtc.so.13").unwrap();
        let first_found = c.iter().position(|l| l.starts_with(&*data.to_string_lossy())).unwrap();
        assert!(loader < first_found, "the loader is asked before a guess: {c:?}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A pip-installed NVRTC wheel is found with no configuration: user site directories newest Python first, then the
    /// `--target` tree, then the system site directories; only directories that exist, and only after every other place,
    /// so a toolkit the machine has wins.
    #[test]
    fn a_pip_installed_nvrtc_is_found_after_every_other_place() {
        let tmp = brain_testutil::Scratch::dir("nvrtc-pip");
        let (home, usr_local, usr) = (tmp.path().join("home"), tmp.path().join("usr/local/lib"), tmp.path().join("usr/lib"));
        let wheel = "nvidia/cuda_nvrtc/lib";
        for d in [
            home.join(".local/lib/python3.10/site-packages").join(wheel),
            home.join(".local/lib/python3.12/site-packages").join(wheel),
            home.join(".local/lib/nvrtc").join(wheel),
            usr_local.join("python3.11/dist-packages").join(wheel),
            usr.join("python3/dist-packages").join(wheel),
            usr.join("python3.12/site-packages/numpy"),
        ] {
            std::fs::create_dir_all(d).unwrap();
        }
        let found = pip_nvrtc_dirs_under(Some(&home), &[usr_local.clone(), usr.clone()]);
        assert_eq!(
            found,
            [
                home.join(".local/lib/python3.12/site-packages").join(wheel),
                home.join(".local/lib/python3.10/site-packages").join(wheel),
                home.join(".local/lib/nvrtc").join(wheel),
                usr_local.join("python3.11/dist-packages").join(wheel),
                usr.join("python3/dist-packages").join(wheel),
            ]
        );
        assert!(pip_nvrtc_dirs_under(None, &[tmp.path().join("absent")]).is_empty());
        let data = PathBuf::from("data/cuda-12.9/lib64");
        let c = candidate_libraries(None, None, &[data.clone(), found[0].clone()]);
        let at = |prefix: &std::path::Path| c.iter().position(|l| l.starts_with(&*prefix.to_string_lossy())).unwrap();
        let loader = c.iter().position(|l| l == "libnvrtc.so.12").unwrap();
        assert!(loader < at(&data) && at(&data) < at(&found[0]), "loader, then brain's data directory, then the wheel: {c:?}");
        assert_eq!(candidate_libraries(Some("pinned"), None, &found), ["pinned"], "--nvrtc keeps priority");
    }

    /// The flags are part of the contract, not an implementation detail: the
    /// tier's numerical agreement depends on contraction being off.
    #[test]
    fn contraction_is_disabled_and_the_architecture_is_the_queried_one() {
        let f = flags(&Target::plain((7, 5)), &[]);
        assert!(f.iter().any(|o| o == "--fmad=false"), "{f:?}");
        assert!(f.iter().any(|o| o == "--gpu-architecture=sm_75"), "{f:?}");
        let f = flags(&Target { cc: (9, 0), arch_specific: true }, &[("TILE", "64")]);
        assert!(f.iter().any(|o| o == "--gpu-architecture=sm_90a"), "{f:?}");
        assert!(f.iter().any(|o| o == "-DTILE=64"), "{f:?}");
    }

    /// A Pascal cubin is asked to cache global loads in L1, as every later architecture does by default; later
    /// architectures and PTX images (compiled by the driver, not ptxas) are not given the option.
    #[test]
    fn pascal_caches_global_loads_in_l1() {
        const CA: &str = "--ptxas-options=--def-load-cache=ca";
        for arch in ["sm_61", "sm_60"] {
            assert!(flags_for_arch(arch, &[]).iter().any(|o| o == CA), "{arch}");
        }
        for arch in ["sm_75", "sm_90a", "compute_61"] {
            assert!(!flags_for_arch(arch, &[]).iter().any(|o| o == CA), "{arch}");
        }
    }
}
