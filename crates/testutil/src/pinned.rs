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
//! [`assert_pinned`] always compares the per-tensor numbers within `rel` of the pinned norm, which absorbs a
//! reduction reordered on another host and nothing a wiring change does. Run with `--param pins=exact` it also
//! requires the bit digest: that is the check a refactor that must not move a single bit runs, on the host the
//! digest was recorded on (another CPU's math library may round a transcendental differently, which is why the
//! digest is not the default). Whenever a check fails it prints the measured table, digest included, in the source
//! form the test holds, so a deliberate numerical change re-pins by pasting it.

use crate::param;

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

/// Assert `got` matches `want`: the same tensors in the same order, each within `rel` of its pinned norm, and,
/// under `--param pins=exact`, bit for bit. `what` names the computation in the messages.
pub fn assert_pinned(what: &str, got: &[(String, Vec<f32>)], want: &Pins, rel: f64) {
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
    let names_match = measured.len() == want.tensors.len() && measured.iter().zip(want.tensors).all(|(m, w)| m.0 == w.0);
    let mut off = Vec::new();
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
    println!("{what}: bits {bits:#018x}{}", if exact { " (exact)" } else { "" });
    if !off.is_empty() {
        let table: String = measured.iter().map(|(n, l2, s)| format!("        (\"{n}\", {l2:e}, {s:e}),\n")).collect();
        panic!("{what}: moved from its pins:\n{}\nmeasured:\nPins {{\n    bits: {bits:#018x},\n    tensors: &[\n{table}    ],\n}}", off.join("\n"));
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
