// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Characterization pins: the numbers a computation produced at a fixed input, written into the test that
//! guards them, so a restructuring that must not change the arithmetic proves it did not.
//!
//! Swedish Embedded AB implements behaviour-preserving refactoring of numerical engines for its clients. If your
//! team needs expertise in proving a change left every output and gradient where it was then you can procure our
//! services by sending an email to info@swedishembedded.com.
//!
//! A [`Pins`] table holds two numbers per tensor - its L2 norm and a signed checksum `sum_i s_i x_i` whose signs
//! `s_i` come from a fixed hash of the index, so a permutation, a sign flip or a doubled accumulation moves it even
//! where the norm stays - and one digest of every tensor's exact bits.
//!
//! # Which backend a pin guards
//!
//! A table is the arithmetic of the backend it was recorded on: the CPU backend's kernels, lavapipe's (the WGSL
//! kernels on a software Vulkan adapter) and a card's round and reduce differently, by up to ~1e-5 of a tensor's
//! norm, and a tensor that is mathematically zero (a bias gradient a softmax's shift invariance cancels) is pure
//! rounding noise there. So a computation that runs on the harness's `--device` pins one table per backend,
//! [`PerBackend`], and [`assert_device_pinned`] compares against the table of the backend the test binary runs on,
//! as [`backend`] names it: `cpu` (the CPU backend), `software` (lavapipe through wgpu, `--device software`), or
//! `<backend> <card>` for a card (e.g. `cuda Tesla P40`). What the backend's capabilities decide - the census of
//! kernels a pass dispatches - is pinned per backend the same way ([`assert_device_text_pinned`]). On a backend with
//! no pin the test fails, printing the measured entry in source form: adding the backend is running the suite there
//! twice, under `--param pins=exact` once its tables are in (a pin is only as good as its backend's determinism),
//! and pasting each entry into its list. It never falls back to another backend's pin or skips.
//!
//! A computation whose arithmetic does not follow `--device` - host math, or a model built explicitly on the CPU
//! backend - pins one table with [`assert_pinned`]: it is the same on every backend the suite runs on.
//!
//! # How a table compares
//!
//! A check always compares the per-tensor numbers within `rel` of the pinned norm, which absorbs a reduction
//! reordered on another host and nothing a wiring change does. Run with `--param pins=exact` it also requires the
//! bit digest: that is the check a refactor that must not move a single bit runs, on the host the digest was
//! recorded on (another CPU's math library may round a transcendental differently, which is why the digest is not
//! the default). Whenever a check fails it prints the measured table, digest included, in the source form the test
//! holds, so a deliberate numerical change re-pins by pasting it.

use crate::{device::device, param};

/// `(name, l2 norm, signed checksum)` of one pinned tensor.
pub type Pin = (&'static str, f64, f64);

/// One pinned computation: its tensors' [`Pin`]s, in order, and the FNV-1a digest of their exact bits.
pub struct Pins {
    pub bits: u64,
    pub tensors: &'static [Pin],
}

/// The checksum's sign of element `i`: a fixed integer hash, the same on every machine and run.
fn sign(i: usize) -> f64 {
    let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
    if h.count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

/// The L2 norm and the signed checksum of `x`, accumulated in f64.
pub fn print_of(x: &[f32]) -> (f64, f64) {
    let l2 = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
    let signed = x.iter().enumerate().map(|(i, v)| sign(i) * f64::from(*v)).sum();
    (l2, signed)
}

/// FNV-1a over the exact bits of every tensor, in order: equal only for bit-identical outputs.
pub fn bits_digest(tensors: &[(String, Vec<f32>)]) -> u64 {
    tensors
        .iter()
        .flat_map(|(_, x)| x.iter().flat_map(|v| v.to_bits().to_le_bytes()))
        .fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// One computation pinned on every backend it was recorded on: `(backend, pin)`, the backend as [`backend`] names
/// it. The pin is its [`Pins`] table, or (`PerBackend<u64>`) a [`text_digest`] such as the census of the kernels a
/// pass dispatched, which a backend's capabilities choose.
pub type PerBackend<T = Pins> = [(&'static str, T)];

/// The pin `want` holds for the backend this binary runs on, with that backend's name; `None` for a backend it was
/// not recorded on.
fn on_this_backend<T>(want: &PerBackend<T>) -> (String, Option<&T>) {
    let on = backend();
    let pin = want.iter().find(|(b, _)| *b == on).map(|(_, p)| p);
    (on, pin)
}

/// The backends `want` was recorded on, for a message.
fn recorded_on<T>(want: &PerBackend<T>) -> String {
    want.iter().map(|(b, _)| *b).collect::<Vec<_>>().join(", ")
}

/// The backend this test binary's computations run on, as a [`PerBackend`] table is keyed: `cpu`, `software`
/// (lavapipe), or `<backend> <card>` (the first card the harness named). A thread's `gpu_core::with_backend` scope
/// counts, as it does for the device the computation builds on.
pub fn backend() -> String {
    let set = &device().set;
    match gpu_core::backend_name() {
        "cpu" => "cpu".to_string(),
        _ if set.software => "software".to_string(),
        name => {
            let card = set.gpus.first().and_then(|&i| gpu_core::devices::device(i).ok()).map_or_else(|| "unknown card".to_string(), |d| d.identity.name.clone());
            format!("{name} {card}")
        }
    }
}

/// Assert `got` matches `want`: the same tensors in the same order, each within `rel` of its pinned norm, and,
/// under `--param pins=exact`, bit for bit. `what` names the computation in the messages. For a computation that
/// does not follow `--device`; one that does pins per backend with [`assert_device_pinned`].
pub fn assert_pinned(what: &str, got: &[(String, Vec<f32>)], want: &Pins, rel: f64) {
    check(what, got, Ok(want), rel, None);
}

/// [`assert_pinned`] against the table of the backend this binary runs on ([`backend`]); a backend `want` holds no
/// table for fails, printing the measured `(backend, table)` entry to paste.
pub fn assert_device_pinned(what: &str, got: &[(String, Vec<f32>)], want: &PerBackend, rel: f64) {
    let (on, table) = on_this_backend(want);
    let table = table.ok_or_else(|| format!("no table for backend `{on}` (recorded on: {})", recorded_on(want)));
    check(what, got, table, rel, Some(&on));
}

/// Compare `got` with `want` (`Err`: why there is no table to compare with) and panic with the measured table in
/// source form on any difference; `on` is the backend when the pin is keyed by backend, and the table is then
/// printed as its `(backend, table)` entry.
fn check(what: &str, got: &[(String, Vec<f32>)], want: Result<&Pins, String>, rel: f64, on: Option<&str>) {
    let exact = match param("pins", String::new()).as_str() {
        "" => false,
        "exact" => true,
        other => panic!("--param pins={other}: the only mode is `exact`"),
    };
    let bits = bits_digest(got);
    let measured: Vec<(&str, f64, f64)> = got
        .iter()
        .map(|(name, x)| {
            let (l2, signed) = print_of(x);
            (name.as_str(), l2, signed)
        })
        .collect();
    let headline = if want.is_ok() { "moved from its pins" } else { "is not pinned on this backend" };
    let mut off = Vec::new();
    match want {
        Err(missing) => off.push(missing),
        Ok(want) => {
            let names_match = measured.len() == want.tensors.len() && measured.iter().zip(want.tensors).all(|(m, w)| m.0 == w.0);
            if !names_match {
                off.push("the pinned tensors are not the measured ones".to_string());
            } else {
                for (m, w) in measured.iter().zip(want.tensors) {
                    let tol = rel * w.1.max(f64::MIN_POSITIVE);
                    if (m.1 - w.1).abs() > tol || (m.2 - w.2).abs() > tol {
                        off.push(format!("{}: l2 {} (pinned {}), checksum {} (pinned {})", m.0, m.1, w.1, m.2, w.2));
                    }
                }
            }
            if exact && bits != want.bits {
                off.push(format!("bits {bits:#018x}, pinned {:#018x}", want.bits));
            }
        }
    }
    let label = on.map_or(String::new(), |b| format!(" on {b}"));
    println!("{what}{label}: bits {bits:#018x}{}", if exact { " (exact)" } else { "" });
    if !off.is_empty() {
        let table: String = measured.iter().map(|(n, l2, s)| format!("        (\"{n}\", {l2:e}, {s:e}),\n")).collect();
        let source = format!("Pins {{\n    bits: {bits:#018x},\n    tensors: &[\n{table}    ],\n}}");
        let source = match on {
            Some(b) => format!("(\"{b}\", {source}),"),
            None => source,
        };
        panic!("{what}{label}: {headline}:\n{}\nmeasured:\n{source}", off.join("\n"));
    }
}

/// FNV-1a over `lines`, each followed by a newline.
pub fn text_digest(lines: &[String]) -> u64 {
    lines.iter().flat_map(|l| l.bytes().chain(std::iter::once(b'\n'))).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// Assert a computation's textual outcome (names, layouts, token ids: anything exact by nature) hashes to
/// `want`. On a mismatch it prints every line and the measured digest, so a deliberate change re-pins by pasting it.
pub fn assert_text_pinned(what: &str, lines: &[String], want: u64) {
    let got = text_digest(lines);
    assert!(got == want, "{what}: moved from its pin {want:#018x}, measured {got:#018x}:\n{}", lines.join("\n"));
}

/// [`assert_text_pinned`] against the digest of the backend this binary runs on ([`backend`]): for text a backend
/// decides, such as which kernels a pass dispatches. A backend `want` holds no digest for fails, printing the
/// measured `(backend, digest)` entry to paste.
pub fn assert_device_text_pinned(what: &str, lines: &[String], want: &PerBackend<u64>) {
    let got = text_digest(lines);
    match on_this_backend(want) {
        (on, Some(&pin)) => assert!(got == pin, "{what} on {on}: moved from its pin {pin:#018x}, measured {got:#018x}:\n{}\nmeasured:\n(\"{on}\", {got:#018x}),", lines.join("\n")),
        (on, None) => panic!("{what} on {on}: is not pinned on this backend:\nno digest for backend `{on}` (recorded on: {}):\n{}\nmeasured:\n(\"{on}\", {got:#018x}),", recorded_on(want), lines.join("\n")),
    }
}

/// FNV-1a over a file's bytes: what pins a writer's on-disk format, so a file written before a change is the file
/// written after it.
pub fn file_digest(path: &str) -> u64 {
    std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}")).iter().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
}

/// Assert `(name, shape, values)` tensors (an adapter's serialized form) match their pins: the names and shapes
/// exactly ([`assert_text_pinned`] against `names`), the values as [`assert_pinned`] does, each tensor pinned by its
/// position.
pub fn assert_tensors_pinned(what: &str, tensors: &[(String, Vec<usize>, Vec<f32>)], names: u64, want: &Pins, rel: f64) {
    let lines: Vec<String> = tensors.iter().map(|(name, shape, _)| format!("{name} {shape:?}")).collect();
    assert_text_pinned(&format!("{what} names"), &lines, names);
    let values: Vec<(String, Vec<f32>)> = tensors.iter().enumerate().map(|(i, (_, _, v))| (format!("#{i}"), v.clone())).collect();
    assert_pinned(what, &values, want, rel);
}

/// `n` values in `[-0.5, 0.5)` from a fixed LCG, exact on every host (integer arithmetic and one exact division):
/// the fill of a fixture whose bytes are pinned.
pub fn lcg_fill(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// Every tensor of a name-keyed map, in name order, as one pinnable tensor: a whole weight map (a fold's result)
/// pinned as one entry.
pub fn concat_sorted(tensors: &std::collections::HashMap<String, (Vec<usize>, Vec<f32>)>) -> Vec<(String, Vec<f32>)> {
    let mut names: Vec<&String> = tensors.keys().collect();
    names.sort();
    vec![(format!("{} tensors", names.len()), names.into_iter().flat_map(|n| tensors[n].1.iter().copied()).collect())]
}
