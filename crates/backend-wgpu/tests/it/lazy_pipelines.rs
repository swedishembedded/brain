// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Registering a kernel set compiles no pipeline: a kernel's pipeline is built the first time a dispatch of it is
//! recorded, once, however many threads reach it first. What makes a handle that registers a shared catalogue (the op
//! façade's) beside its own kernels cost only the kernels it dispatches; a regression to eager compilation is
//! invisible except as a slow start.

use backend_api::{Backend, BufUsage};
use backend_wgpu::WgpuBackend;

use crate::common;

fn filled(b: &WgpuBackend, v: f32, n: usize) -> backend_api::DeviceBuffer {
    let buf = Backend::buffer(b, "x", (n * 4) as u64, BufUsage::STORAGE | BufUsage::COPY_DST | BufUsage::COPY_SRC);
    Backend::write_at(b, &buf, 0, &vec![v.to_bits(); n]);
    buf
}

fn add2(b: &WgpuBackend, x: &backend_api::DeviceBuffer, y: &backend_api::DeviceBuffer, n: usize) -> Vec<f32> {
    let out = filled(b, 0.0, n);
    let step = Backend::step(b, 1, &[x, y, &out], &[n as u32], n as u32);
    Backend::submit(b, &[], &[step]);
    Backend::read(b, &out, n)
}

#[test]
fn a_pipeline_is_compiled_on_its_first_dispatch_and_only_then() {
    let Some(b) = common::backend(&[("axpy", kernels::AXPY), ("add2", kernels::ADD2)]) else { return };
    assert_eq!(b.compiled_kernel_count(), 0, "registering the kernel set compiled a pipeline");
    let (x, y) = (filled(&b, 1.5, 100), filled(&b, 2.0, 100));
    assert!(add2(&b, &x, &y, 100).iter().all(|&v| v == 3.5));
    assert_eq!(b.compiled_kernel_count(), 1, "only the dispatched kernel is compiled");
    assert!(add2(&b, &x, &y, 100).iter().all(|&v| v == 3.5));
    assert_eq!(b.compiled_kernel_count(), 1, "a second dispatch recompiled");
}

/// Not WGSL: registering it must still succeed, and only using it fails.
const BROKEN: &str = "fn main( {";

/// A kernel whose shader does not compile fails its first use by name, as a compile error: the device is not marked
/// faulted (which would leak it at teardown) and keeps serving every other kernel.
#[test]
fn a_kernel_that_does_not_compile_fails_by_name_and_leaves_the_device_healthy() {
    let Some(b) = common::backend(&[("axpy", kernels::AXPY), ("add2", kernels::ADD2), ("broken", BROKEN)]) else { return };
    let (x, y) = (filled(&b, 1.5, 100), filled(&b, 2.0, 100));
    let out = filled(&b, 0.0, 100);
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Backend::step(&b, 2, &[&x, &y, &out], &[100], 100)));
    let msg = failed.err().map(|p| p.downcast_ref::<String>().cloned().unwrap_or_default()).expect("a broken kernel dispatched");
    assert!(msg.contains("broken"), "the failure does not name the kernel: {msg}");
    assert!(!b.device_faulted(), "a shader compile error marked the device faulted");
    assert!(add2(&b, &x, &y, 100).iter().all(|&v| v == 3.5), "the device stopped serving after a compile error");
}

#[test]
fn concurrent_first_dispatches_compile_once_and_agree() {
    let Some(b) = common::backend(&[("axpy", kernels::AXPY), ("add2", kernels::ADD2)]) else { return };
    let (x, y) = (filled(&b, 1.5, 100), filled(&b, 2.0, 100));
    let start = std::sync::Barrier::new(8);
    let results: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let (b, x, y, start) = (&b, &x, &y, &start);
                scope.spawn(move || {
                    start.wait();
                    add2(b, x, y, 100)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("dispatch thread")).collect()
    });
    assert!(results.iter().all(|r| r.iter().all(|&v| v == 3.5)));
    assert_eq!(b.compiled_kernel_count(), 1, "concurrent first dispatches compiled the pipeline more than once");
}

#[test]
fn compiling_the_whole_set_names_the_kernel_that_does_not_compile() {
    let Some(b) = common::backend(&[("add2", kernels::ADD2), ("broken", BROKEN)]) else { return };
    let err = Backend::compile_all(&b).expect_err("a broken kernel compiled");
    assert!(err.contains("broken"), "the error does not name the kernel: {err}");
    assert_eq!(b.compiled_kernel_count(), 2, "compile_all compiles every kernel once");
    Backend::compile_all(&b).expect_err("the failure is kept");
    assert_eq!(b.compiled_kernel_count(), 2, "a failed kernel is not recompiled");
    assert!(!b.device_faulted());
}
