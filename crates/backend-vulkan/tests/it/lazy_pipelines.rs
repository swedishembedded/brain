// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Registering a kernel set builds no pipeline: a kernel's pipeline is created the first time a dispatch of it is
//! recorded, once, however many threads reach it first. Every shader is still translated and validated when the set
//! is registered, so a device that cannot run one of brain's kernels refuses the whole set at construction - the
//! failure `gpu_core::Gpu` falls back to wgpu on.

use backend_vulkan::VulkanBackend;

/// Not WGSL.
const BROKEN: &str = "fn main( {";

fn backend(kernels: &[(&str, &str)]) -> Option<VulkanBackend> {
    match VulkanBackend::try_new(kernels) {
        Ok(b) => Some(b),
        Err(e) => {
            brain_testutil::skip_unavailable(&format!("no Vulkan device: {e}"));
            None
        }
    }
}

fn add2(be: &VulkanBackend, n: usize) -> Vec<f32> {
    let (a, one, out) = (be.storage_init("a", &vec![1.5; n]), be.storage_init("one", &vec![2.0; n]), be.storage(n as u64));
    let step = be.step(1, &[&a, &one, &out], &[n as u32], n as u32);
    be.submit(&[], &[step]);
    be.read(&out, n)
}

#[test]
fn a_pipeline_is_created_on_its_first_dispatch_and_only_then() {
    let Some(be) = backend(&[("axpy", kernels::AXPY), ("add2", kernels::ADD2)]) else { return };
    assert_eq!(be.compiled_kernel_count(), 0, "registering the kernel set created a pipeline");
    assert!(add2(&be, 100).iter().all(|&v| v == 3.5));
    assert_eq!(be.compiled_kernel_count(), 1, "only the dispatched kernel is compiled");
    assert!(add2(&be, 100).iter().all(|&v| v == 3.5));
    assert_eq!(be.compiled_kernel_count(), 1, "a second dispatch recompiled");
}

#[test]
fn concurrent_first_dispatches_compile_once_and_agree() {
    let Some(be) = backend(&[("axpy", kernels::AXPY), ("add2", kernels::ADD2)]) else { return };
    let start = std::sync::Barrier::new(8);
    let results: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let (be, start) = (&be, &start);
                scope.spawn(move || {
                    start.wait();
                    add2(be, 100)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("dispatch thread")).collect()
    });
    assert!(results.iter().all(|r| r.iter().all(|&v| v == 3.5)));
    assert_eq!(be.compiled_kernel_count(), 1, "concurrent first dispatches compiled the pipeline more than once");
}

/// The fallback guarantee: a kernel the shader translator rejects fails the construction, naming it, rather than a
/// dispatch later on a device the process has already committed to.
#[test]
fn a_kernel_the_translator_rejects_fails_construction_by_name() {
    if VulkanBackend::try_new(&[]).is_err() {
        return brain_testutil::skip_unavailable("no Vulkan device");
    }
    let Err(e) = VulkanBackend::try_new(&[("add2", kernels::ADD2), ("broken", BROKEN)]) else {
        panic!("a set with an untranslatable kernel was accepted");
    };
    assert!(e.contains("broken"), "the error does not name the kernel: {e}");
}

#[test]
fn compiling_the_whole_set_creates_every_pipeline_once() {
    let Some(be) = backend(&[("axpy", kernels::AXPY), ("add2", kernels::ADD2)]) else { return };
    backend_api::Backend::compile_all(&be).expect("both kernels compile");
    assert_eq!(be.compiled_kernel_count(), 2);
    assert!(add2(&be, 100).iter().all(|&v| v == 3.5));
    assert_eq!(be.compiled_kernel_count(), 2, "a dispatch after compile_all recompiled");
}
