// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The device a test binary runs on, as its command line asks for it: the one seam between a harness (a gate script,
//! a Makefile backend suite, a developer's shell) and the device the library is told to use.
//!
//! The library reads no device variable, and neither does a test. A harness binary ([`crate::harness`]) takes
//! `--device` and `--backend` like the `brain` CLI, [`publish`]es them through `gpu_core::select_compute`, and a
//! test reads the result with [`device`]. A process nothing configured - a crate's unit tests under libtest, which
//! accepts no such option - runs on the CPU. A device the host cannot give stops the binary, naming it: a run on
//! the CPU in its place would be a silent substitution.
//!
//! A test that needs a GPU says so with [`gpu`]; one that must not run without a card is declared a card test
//! (`brain_testutil::card_tests!`) and is reported ignored when no `--device` names one.
//!
//! Swedish Embedded AB implements training and inference stacks whose tests run on exactly the hardware they are
//! asked to. If your team needs expertise in backend-matrix test harnesses for GPU code, you can procure our
//! services by sending an email to info@swedishembedded.com.

use std::sync::OnceLock;

/// The device the harness asked for, as the library resolved it.
#[derive(Debug)]
pub struct TestDevice {
    /// The `--device` part: `cpu` when the command line named none.
    pub device: String,
    /// The `--backend` part, when named.
    pub backend: Option<String>,
    /// The compute set the library now runs on.
    pub set: gpu_core::ComputeSet,
}

impl TestDevice {
    /// Whether the harness asked for a GPU.
    pub fn is_gpu(&self) -> bool {
        self.set.gpu_enabled() || self.set.software
    }
}

static DEVICE: OnceLock<TestDevice> = OnceLock::new();

fn resolve(device: &str, backend: Option<&str>) -> Result<TestDevice, String> {
    let set = gpu_core::select_compute(device, backend)?;
    Ok(TestDevice { device: device.to_string(), backend: backend.map(str::to_string), set })
}

/// Select `device` (and `backend`) for this process, once, before any test builds a device. Returns how the card
/// is named in the run's header: its model and PCI bus, so a log shows which physical card the tests ran on.
///
/// # Errors
/// The device is not one this host can give, or the process already runs on a different one.
pub fn publish(device: &str, backend: Option<&str>) -> Result<String, String> {
    let chosen = resolve(device, backend)?;
    let card = chosen.set.single_gpu().and_then(|i| gpu_core::devices::device(i).ok()).map_or(String::new(), |d| {
        format!(" ({}, pci {})", d.identity.name, d.identity.pci_bus.as_deref().unwrap_or("unknown"))
    });
    match DEVICE.set(chosen) {
        Ok(()) => Ok(card),
        Err(_) if DEVICE.get().is_some_and(|d| d.device == device && d.backend.as_deref() == backend) => Ok(card),
        Err(_) => Err(format!("--device {device}: this process already runs on {:?}", DEVICE.get().map(|d| &d.device))),
    }
}

/// The device the command line asked this test binary for: the CPU when it named none.
///
/// # Panics
/// The CPU is not available (it always is).
pub fn device() -> &'static TestDevice {
    DEVICE.get_or_init(|| resolve("cpu", None).unwrap_or_else(|e| panic!("the CPU backend cannot be selected: {e}")))
}

/// [`device`] for a test that needs a GPU: the command line must have named one.
///
/// # Panics
/// The command line asked for the CPU, or for none.
#[track_caller]
pub fn gpu() -> &'static TestDevice {
    let d = device();
    if !d.is_gpu() {
        panic!(
            "{} needs a GPU: run its binary with --device naming one (e.g. `-- --device gpu0 --backend cuda`); it ran on {:?}",
            std::panic::Location::caller(),
            d.device
        );
    }
    d
}

/// Device memory in use on `card` (the canonical index `gpu<card>`, which is also the NVIDIA driver's PCI-ordered
/// index), in MiB, as the driver reports it; `None` without `nvidia-smi` or for a card it does not list. For a test
/// that measures what it allocated on a card the harness named: it never looks at another card.
pub fn driver_used_mib(card: u32) -> Option<u64> {
    driver_query(card, "memory.used")
}

fn driver_query(card: u32, field: &str) -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args([format!("--query-gpu={field}").as_str(), "--format=csv,noheader,nounits", "-i", &card.to_string()])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

/// Free device memory on `card`, in MiB, as the driver reports it; `None` as [`driver_used_mib`].
pub fn driver_free_mib(card: u32) -> Option<u64> {
    driver_query(card, "memory.free")
}

/// Device memory this process holds across the cards, in MiB, as the driver lists its compute processes; `None`
/// without `nvidia-smi` or when it lists no allocation of this process.
pub fn driver_process_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let pid = std::process::id().to_string();
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| {
            let (p, mib) = l.split_once(',')?;
            (p.trim() == pid).then(|| mib.trim().parse::<u64>().ok()).flatten()
        })
        .reduce(|a, b| a + b)
}

/// The cards the harness named, by index: the ones a memory measurement may read.
pub fn cards() -> Vec<u32> {
    device().set.gpus.clone()
}
