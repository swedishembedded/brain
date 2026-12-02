// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `--limit-vram-total` / `--limit-ram-total` at the one allocation
//! chokepoint: `Gpu::{storage,storage_init,buffer,uniform_dynamic}`.
//!
//! Two properties, and the second is the load-bearing one:
//!
//! 1. An allocation that would cross the ceiling is refused CLEANLY - a named
//!    error naming the flag - instead of OOMing the driver or the box.
//! 2. A run under a GENEROUS (non-binding) ceiling is **bit-identical** to a
//!    run with no ceiling at all. A limit that silently changed a computed
//!    number - by throttling, by rounding a size, by taking a different code
//!    path - would be a far worse bug than the OOM it prevents.
//!
//! `memauth::limits()` resolves ONCE per process (a `OnceLock`, same shape and
//! same rationale as `ambient_compute_set`), so each ceiling under test needs
//! its own fresh process: this file re-execs itself as a subprocess per case,
//! exactly like `device_grammar.rs`; the child publishes its own ceiling.
//!
//! Everything runs on the CPU backend on purpose. The ceiling lives in the
//! facade, above the backend dispatch, so it behaves identically on every
//! backend - and a test that needs no driver, no card and no
//! `MOE_SKIP_GPU_TESTS` escape hatch is one that actually runs in the fast
//! lane, where a regression gets caught.

use std::process::Command;

const KERNELS: &[(&str, &str)] = &[("add2", kernels::ADD2)];

/// Re-run this test binary in a child process with the given environment,
/// executing only the named `#[ignore]`d helper below. Returns its stdout;
/// panics with the child's full output if it failed.
fn child(helper: &str, env: &[(&str, &str)]) -> String {
    let exe = std::env::current_exe().expect("current_exe");
    let mut cmd = Command::new(exe);
    // The binary holds every module's tests: name the helper by its full path.
    cmd.args(["--exact", &format!("{}::{helper}", module_path!().trim_start_matches("it::")), "--ignored", "--nocapture", "--test-threads=1"]);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("spawn subprocess");
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "child {helper} {env:?} exited {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}", out.status.code());
    stdout
}

/// Pull `MARKER=...` out of a child's stdout. `--nocapture` puts libtest's own
/// progress prefix on the same line as the first thing the test writes, so
/// search for the substring rather than a line prefix.
fn marker(stdout: &str, name: &str) -> String {
    let needle = format!("{name}=");
    stdout
        .lines()
        .find_map(|l| l.split_once(&needle).map(|(_, rest)| rest.trim().to_string()))
        .unwrap_or_else(|| panic!("child never printed {needle}; stdout:\n{stdout}"))
}

/// An allocation past the ceiling is refused, and the refusal names the flag.
#[brain_testutil::test]
fn an_allocation_over_the_ceiling_is_refused_cleanly() {
    let out = child("ceiling_denies_an_oversized_allocation", &[]);
    assert_eq!(marker(&out, "SMALL_OK"), "true");
    assert_eq!(marker(&out, "BIG_DENIED"), "true");
    assert!(marker(&out, "MESSAGE").contains("--limit-ram-total"), "the panic must name the flag to raise");
}

/// The regression gate: a generous ceiling must not perturb a single bit of a
/// real computation, nor the number of allocations it takes to get there.
#[brain_testutil::test]
fn a_generous_ceiling_is_bit_identical_to_no_ceiling() {
    let free = child("compute_and_print_a_digest_without_a_ceiling", &[]);
    let limited = child("compute_and_print_a_digest_under_a_generous_ceiling", &[]);
    assert_eq!(marker(&free, "DIGEST"), marker(&limited, "DIGEST"), "a non-binding ceiling changed the computed result");
    assert_eq!(marker(&free, "RESULT"), marker(&limited, "RESULT"), "a non-binding ceiling changed the computed result");
    assert_eq!(marker(&free, "CHARGED"), "0", "with no ceiling nothing may be charged at all");
    assert_ne!(marker(&limited, "CHARGED"), "0", "under a ceiling the same allocations must actually be accounted");
}

/// With no ceiling set, no authority is built, nothing is probed and nothing
/// is charged - the path is exactly what it was before this feature existed.
#[brain_testutil::test]
fn no_ceiling_set_is_a_true_no_op() {
    let out = child("report_the_unset_state", &[]);
    assert_eq!(marker(&out, "ENFORCING"), "false");
    assert_eq!(marker(&out, "AUTHORITY"), "none");
    assert_eq!(marker(&out, "CHARGED"), "0");
}

/// Measuring a device's kernel choices leaves no charge behind. The tuner
/// builds its synthetic problems on the handle it tunes, gigabytes of them,
/// and drops them before the handle is returned; a charge lives as long as its
/// handle, so the sweep's charges stayed on the model's handle for good. A
/// Qwen3-0.6B inference build then reported 26 GiB charged on a start with no
/// stored table and 2.6 GiB on the next, and under a real ceiling the cold
/// start was refused memory it never held. A fresh cache directory makes this
/// start the cold one.
#[brain_testutil::test]
fn a_measured_kernel_choice_leaves_no_charge_on_its_handle() {
    let cache = std::env::temp_dir().join(format!("brain-memory-limit-tune-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache);
    std::fs::create_dir_all(&cache).expect("scratch cache directory");
    let out = child("build_a_tuned_handle", &[("XDG_CACHE_HOME", cache.to_str().expect("utf-8 path"))]);
    let _ = std::fs::remove_dir_all(&cache);
    if marker(&out, "MEASURED") != "true" {
        brain_testutil::skip_unavailable("no device here offers a kernel slot with several native candidates to measure");
        return;
    }
    assert_eq!(marker(&out, "CHARGED"), "0", "the tuning sweep's buffers are gone, so its charges must be too");
    assert_eq!(marker(&out, "LEDGER"), "0", "the process-wide ledger must not keep the sweep's bytes either");
}

// ---- child helpers (run only as subprocesses of the tests above) -----------

#[brain_testutil::test]
#[ignore = "child process helper, driven by an_allocation_over_the_ceiling_is_refused_cleanly"]
fn ceiling_denies_an_oversized_allocation() {
    publish_ceiling(None, Some(64 << 20));
    let gpu = gpu_core::Gpu::new_cpu(KERNELS);
    // 1 MiB (262144 f32 words) against a 64 MiB ceiling: fits.
    println!("SMALL_OK={}", gpu.try_storage(256 * 1024).is_ok());
    // 512 MiB: cannot fit the whole ceiling, ever.
    let denied = gpu.try_storage(128 * 1024 * 1024);
    println!("BIG_DENIED={}", denied.is_err());
    // The infallible facade method keeps its existing shape - it panics, the
    // way the backends themselves do on a failed allocation - but with a
    // message an operator can act on instead of a driver abort.
    let msg = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| gpu.buffer("big", 512 << 20, gpu_core::BufUsage::STORAGE | gpu_core::BufUsage::COPY_DST)))
        .err()
        .map(|e| e.downcast_ref::<String>().cloned().unwrap_or_else(|| "<non-string panic>".to_string()))
        .unwrap_or_else(|| "<did not panic>".to_string());
    println!("MESSAGE={}", msg.replace('\n', " "));
}

/// A real multi-kernel computation over many allocations, reduced to one
/// digest so the parent can compare two processes bit-for-bit.
#[brain_testutil::test]
#[ignore = "child process helper, driven by a_generous_ceiling_is_bit_identical_to_no_ceiling"]
fn compute_and_print_a_digest_without_a_ceiling() {
    print_a_digest();
}

#[brain_testutil::test]
#[ignore = "child process helper, driven by a_generous_ceiling_is_bit_identical_to_no_ceiling"]
fn compute_and_print_a_digest_under_a_generous_ceiling() {
    publish_ceiling(Some(64 << 30), Some(64 << 30));
    print_a_digest();
}

/// Publish this process's ceilings before any `Gpu` exists. Child helpers call it first.
fn publish_ceiling(vram_total: Option<u64>, ram_total: Option<u64>) {
    memauth::publish_limits(memauth::Limits { vram_total, ram_total, coherent_tier: false });
}

fn print_a_digest() {
    const N: usize = 4096;
    let gpu = gpu_core::Gpu::new_cpu(KERNELS);
    let a: Vec<f32> = (0..N).map(|i| (i as f32) * 0.5 - 7.0).collect();
    let mut acc = gpu.storage_init("acc", &a);
    for round in 0..16 {
        let b: Vec<f32> = (0..N).map(|i| ((i + round) as f32) * 0.125).collect();
        let rhs = gpu.storage_init("rhs", &b);
        let out = gpu.storage(N as u64);
        let step = gpu.step(0, &[&acc, &rhs, &out], &[N as u32], N as u32);
        gpu.submit(&[], &[step]);
        acc = out;
    }
    let result = gpu.read(&acc, N);
    // Digest the RAW BITS, not a rounded float: a bit-identity claim must be
    // checked on bits.
    let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
    for v in &result {
        digest ^= v.to_bits() as u64;
        digest = digest.wrapping_mul(0x100_0000_01b3);
    }
    println!("DIGEST={digest:016x}");
    println!("RESULT={:?}", &result[..4]);
    println!("CHARGED={}", gpu.charged_bytes());
}

#[brain_testutil::test]
#[ignore = "child process helper, driven by no_ceiling_set_is_a_true_no_op"]
fn report_the_unset_state() {
    let gpu = gpu_core::Gpu::new_cpu(KERNELS);
    let _b = gpu.storage(1024);
    println!("ENFORCING={}", memauth::enforcing());
    println!("AUTHORITY={}", if memauth::authority().is_some() { "some" } else { "none" });
    println!("CHARGED={}", gpu.charged_bytes());
}

#[brain_testutil::test]
#[ignore = "child process helper, driven by a_measured_kernel_choice_leaves_no_charge_on_its_handle"]
fn build_a_tuned_handle() {
    publish_ceiling(Some(64 << 30), Some(64 << 30));
    let gpu = gpu_core::Gpu::new(&[("matmul_i8_gemv", kernels::MATMUL_I8_GEMV)]);
    println!("MEASURED={}", gpu_core::native_selection_report().contains("measured now"));
    println!("CHARGED={}", gpu.charged_bytes());
    let ledger: u64 = memauth::authority().expect("ceiling published by the parent").snapshot().iter().map(|p| p.charged).sum();
    println!("LEDGER={ledger}");
}
