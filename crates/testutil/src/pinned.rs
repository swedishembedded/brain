// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Characterization pins: the numbers a computation produced at a fixed input, written into the test that
//! guards them, so a restructuring that must not change the arithmetic proves it did not.
//!
//! Swedish Embedded AB implements behaviour-preserving refactoring of numerical engines for its clients. If your
//! team needs expertise in proving a change left every output and gradient where it was then you can procure our
//! services by sending an email to info@swedishembedded.com.
//!
//! A pin is two numbers per tensor: its L2 norm and a signed checksum `sum_i s_i x_i` whose signs `s_i` come from a
//! fixed hash of the index, so a permutation, a sign flip or a doubled accumulation moves it even where the norm
//! stays. Both are compared within `rel` of the pinned norm, which absorbs a reduction reordered by a different CPU
//! and nothing a wiring change does. [`assert_pinned`] prints the whole table it measured, in the source form the
//! test holds, whenever it fails, so a deliberate numerical change re-pins by pasting it. It also prints a digest of
//! every tensor's exact bits: two runs that must be bit-identical (the same code before and after a refactor, on
//! one machine) compare the digests.

/// `(name, l2 norm, signed checksum)` of one pinned tensor.
pub type Pin = (&'static str, f64, f64);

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

/// FNV-1a over the exact bits of `x`: equal only for bit-identical tensors.
pub fn bits_digest(x: &[f32]) -> u64 {
    x.iter().flat_map(|v| v.to_bits().to_le_bytes()).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// Assert every tensor of `got` matches its pin in `want` (same names, same order) within `rel` of the pinned norm.
/// Prints each tensor's bit digest, labelled with `what`, and on any mismatch the measured table before failing.
pub fn assert_pinned(what: &str, got: &[(String, Vec<f32>)], want: &[Pin], rel: f64) {
    let measured: Vec<(&str, f64, f64)> = got
        .iter()
        .map(|(name, x)| {
            let (l2, signed) = print_of(x);
            (name.as_str(), l2, signed)
        })
        .collect();
    for (name, x) in got {
        println!("{what}: {name} bits {:016x}", bits_digest(x));
    }
    let names_match = measured.len() == want.len() && measured.iter().zip(want).all(|(m, w)| m.0 == w.0);
    let mut off = Vec::new();
    if names_match {
        for (m, w) in measured.iter().zip(want) {
            let tol = rel * w.1.max(f64::MIN_POSITIVE);
            if (m.1 - w.1).abs() > tol || (m.2 - w.2).abs() > tol {
                off.push(format!("{}: l2 {} (pinned {}), checksum {} (pinned {})", m.0, m.1, w.1, m.2, w.2));
            }
        }
    }
    if !names_match || !off.is_empty() {
        let table: String = measured.iter().map(|(n, l2, s)| format!("    (\"{n}\", {l2:e}, {s:e}),\n")).collect();
        let why = if names_match { off.join("\n") } else { "the pinned tensors are not the measured ones".to_string() };
        panic!("{what}: moved from its pins:\n{why}\nmeasured table:\n{table}");
    }
}
