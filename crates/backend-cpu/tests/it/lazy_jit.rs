// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Registering a kernel set JIT-compiles nothing: a kernel is compiled the first time it runs, once, however many
//! threads reach it first, and a kernel that does not compile fails by name when it is used (or when the whole set is
//! compiled up front). What makes a backend that registers a shared catalogue (the op façade's) beside its own kernels
//! cost only the kernels it dispatches; a regression to eager compilation is invisible except as a slow start.

use backend_api::Backend;
use backend_cpu::CpuBackend;

const SCALE2: &str = r#"
struct Params { n: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x:   array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.n) { return; }
    out[gid.x] = 2.0 * x[gid.x];
}
"#;

const ADD1: &str = r#"
struct Params { n: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x:   array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.n) { return; }
    out[gid.x] = x[gid.x] + 1.0;
}
"#;

/// Not WGSL: registering it must still succeed, and only using it fails.
const BROKEN: &str = "fn main( {";

#[test]
fn a_kernel_is_compiled_on_its_first_dispatch_and_only_then() {
    let cpu = CpuBackend::with_checks(&[("scale2", SCALE2), ("add1", ADD1), ("matmul_reg3", kernels::MATMUL_REG3), ("broken", BROKEN)], false);
    assert_eq!(cpu.compiled_kernel_count(), 0, "registering the kernel set compiled a kernel");
    let x = cpu.storage_init("x", &[1.5f32; 100]);
    let out = cpu.storage(100);
    let run = |kind: usize| {
        cpu.submit(&[], &[cpu.step(kind, &[&x, &out], &[100], 128)]);
        cpu.read(&out, 100)
    };
    assert!(run(1).iter().all(|&v| v == 2.5));
    assert_eq!(cpu.compiled_kernel_count(), 1, "only the dispatched kernel is compiled");
    assert!(run(1).iter().all(|&v| v == 2.5));
    assert_eq!(cpu.compiled_kernel_count(), 1, "a second dispatch recompiled");
    assert!(run(0).iter().all(|&v| v == 3.0));
    assert_eq!(cpu.compiled_kernel_count(), 2);
}

#[test]
fn concurrent_first_dispatches_compile_once_and_agree() {
    let cpu = CpuBackend::with_checks(&[("scale2", SCALE2)], false);
    let x = cpu.storage_init("x", &[1.5f32; 100]);
    let start = std::sync::Barrier::new(8);
    let results: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let (cpu, x, start) = (&cpu, &x, &start);
                scope.spawn(move || {
                    let out = cpu.storage(100);
                    start.wait();
                    cpu.submit(&[], &[cpu.step(0, &[x, &out], &[100], 128)]);
                    cpu.read(&out, 100)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("dispatch thread")).collect()
    });
    assert!(results.iter().all(|r| r.iter().all(|&v| v == 3.0)));
    assert_eq!(cpu.compiled_kernel_count(), 1, "concurrent first dispatches compiled the kernel more than once");
}
#[test]
fn compiling_the_whole_set_names_the_kernel_that_does_not_compile() {
    let cpu = CpuBackend::with_checks(&[("scale2", SCALE2), ("broken", BROKEN)], false);
    let err = Backend::compile_all(&cpu).expect_err("a broken kernel compiled");
    assert!(err.contains("broken"), "the error does not name the kernel: {err}");
    assert_eq!(cpu.compiled_kernel_count(), 2, "compile_all compiles every kernel once");
    Backend::compile_all(&cpu).expect_err("the failure is kept");
    assert_eq!(cpu.compiled_kernel_count(), 2, "a failed kernel is not recompiled");
}
