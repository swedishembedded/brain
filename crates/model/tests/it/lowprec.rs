// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training neural networks in FP8 and FP4 without losing track of what
// the reduced precision does to the result for its clients. If your team needs expertise in low-precision training
// numerics, stochastic rounding and block-scaled formats then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: emulated low-precision training numerics (`model::hostmath::lowp`, `model::lowprec`).
//!
//! * Nearest rounding lands every element on the closest value of its format's grid (each grid decoded here from its
//!   bit layout, independently of the implementation), ties to an even mantissa; E4M3 and MXFP4 agree bit for bit
//!   with the existing inference fake-quants of the same rule.
//! * Every decoded value is within half a grid step (nearest) or one step (stochastic) of its input, the step taken on
//!   the block's grid with the block scale derived here in f64.
//! * Stochastic rounding is unbiased: over 16384 seeds the mean of every element is within 0.05 of a grid step of the
//!   input (Hoeffding: a deviation that large has probability at most 2 exp(-2 * 16384 * 0.05^2) < 1e-35 per element),
//!   while nearest rounding of the same inputs is not.
//! * The Walsh-Hadamard rotation is the Sylvester matrix over sqrt(n), orthonormal with or without random signs, and
//!   two operands rotated with one seed along their contraction axis keep their product.
//! * `train_qdq_fp8_mxfp4_nvfp4.wgsl` and `hadamard_rows.wgsl` equal the host references bit for bit on the selected
//!   backend, over row-major and transposed (column) views.
//! * Each GEMM pass quantizes its own operands along its own contraction axis and leaves the other passes alone; the
//!   error of every pass is inside the Frobenius bound its operand errors imply.
//! * A small network trained with the emulated FP8 and NVFP4 recipes learns what the f32 run learns, and every report
//!   of the numerics says "emulated", never "native".
//! * On the device, each pass of an emulated linear ([`GemmPrecision::forward_steps`], `dgrad_steps`, `wgrad_steps`)
//!   computes the host emulation of that pass: the staged operands are the host's bit for bit, so the products differ
//!   only by f32 summation order (bounded by `2 k eps sum |a b|` per element); an f32 pass records nothing.

use data::rng::{random_seed, Lcg};
use gpu_core::Gpu;
use model::hostmath::lowp::{hadamard, train_qdq, train_qdq_rows, LowFormat, Rounding, Strided};
use model::hostmath::{fp4_ue8m0_qdq, linear_rows, mxfp8_qdq};
use model::lowprec::{hadamard_step, qdq_step, EmulatedScratch, GemmPrecision, LowPrecisionPolicy, Pass, KERNELS};

/// Every finite non-negative value of a grid, decoded from `exp_bits`/`man_bits` with exponent bias `bias`; `skip_top`
/// drops the all-ones exponent field (E5M2's infinities and NaNs) and `skip_last` the single top code (E4M3's NaN).
fn decode_grid(exp_bits: u32, man_bits: u32, bias: i32, skip_top: bool, skip_last: bool) -> Vec<f64> {
    let mut v = Vec::new();
    for e in 0..(1u32 << exp_bits) {
        if skip_top && e == (1 << exp_bits) - 1 {
            continue;
        }
        for m in 0..(1u32 << man_bits) {
            if skip_last && e == (1 << exp_bits) - 1 && m == (1 << man_bits) - 1 {
                continue;
            }
            let frac = m as f64 / (1u32 << man_bits) as f64;
            v.push(if e == 0 { frac * 2f64.powi(1 - bias) } else { (1.0 + frac) * 2f64.powi(e as i32 - bias) });
        }
    }
    v
}

fn grid_values(format: LowFormat) -> Vec<f64> {
    match format {
        LowFormat::Fp8E4m3 => decode_grid(4, 3, 7, false, true),
        LowFormat::Fp8E5m2 => decode_grid(5, 2, 15, true, false),
        LowFormat::Mxfp4 | LowFormat::Nvfp4 => decode_grid(2, 1, 1, false, false),
    }
}

/// The grid value nearest `a`, ties to the even code (the even index in the sorted list is the even mantissa).
fn nearest_on(values: &[f64], a: f64) -> f64 {
    let i = values.partition_point(|&v| v <= a).saturating_sub(1);
    if i + 1 >= values.len() {
        return values[i];
    }
    let (lo, hi) = (values[i], values[i + 1]);
    match (a - lo).partial_cmp(&(hi - a)).unwrap() {
        std::cmp::Ordering::Less => lo,
        std::cmp::Ordering::Greater => hi,
        std::cmp::Ordering::Equal => {
            if i % 2 == 0 {
                lo
            } else {
                hi
            }
        }
    }
}

/// The f64 block scale (and, for NVFP4, the row scale times the block scale) every element of block `b` of `row` is
/// divided by, derived from the format's rule without the implementation: the smallest power of two holding the
/// block maximum, or NVFP4's power of two per row times the smallest E4M3 value holding the block maximum over six.
fn block_scale(format: LowFormat, row: &[f32], b: usize) -> Option<f64> {
    let block = format.block();
    let bmax = row[b * block..(b + 1) * block].iter().fold(0f64, |m, v| m.max(v.abs() as f64));
    let pow2_above = |v: f64| 2f64.powi(v.log2().ceil() as i32);
    match format {
        LowFormat::Nvfp4 => {
            let rowmax = row.iter().fold(0f64, |m, v| m.max(v.abs() as f64));
            let t = pow2_above(rowmax / 2688.0);
            let need = bmax / t / 6.0;
            let s = grid_values(LowFormat::Fp8E4m3).into_iter().find(|&v| v >= need)?;
            (s > 0.0).then_some(s * t)
        }
        _ => (bmax > 0.0).then(|| pow2_above(bmax / grid_values(format).last().copied().unwrap())),
    }
}

/// Rows spanning magnitudes 1e-4 .. 1e4 with heavy outliers, a zero block and exact ties.
fn operand(rng: &mut Lcg, rows: usize, k: usize) -> Vec<f32> {
    let mut x = Vec::with_capacity(rows * k);
    for r in 0..rows {
        let scale = 10f32.powf(rng.unit() * 8.0 - 4.0);
        let mut row: Vec<f32> = (0..k).map(|_| rng.signed() * scale).collect();
        match r % 4 {
            0 => row[rng.next_u32() as usize % k] = 500.0 * scale,
            1 => row[..32].iter_mut().for_each(|v| *v = 0.0),
            _ => {}
        }
        x.extend(row);
    }
    x
}

#[brain_testutil::test]
fn nearest_rounding_lands_on_the_closest_grid_value_ties_to_even() {
    let mut rng = Lcg::new(random_seed());
    for format in LowFormat::ALL {
        let values = grid_values(format);
        let fmax = *values.last().unwrap() as f32;
        // One block whose maximum is the format maximum (UE8M0 scale 1); NVFP4 needs its row maximum at 2688 * 1 in
        // the first block and a block maximum of 6 (E4M3 scale 1) in the second, which is the one checked.
        let block = format.block();
        let mut probes: Vec<f32> = values.iter().map(|&v| v as f32).collect();
        probes.extend(values.windows(2).map(|w| ((w[0] + w[1]) / 2.0) as f32));
        probes.extend((0..512).map(|_| rng.unit() * fmax));
        for chunk in probes.chunks(block - 1) {
            let (lead, checked) = match format {
                LowFormat::Nvfp4 => (vec![2688.0f32; block], block),
                _ => (Vec::new(), 0),
            };
            let mut row = lead;
            row.push(fmax);
            row.extend_from_slice(chunk);
            row.resize(row.len().next_multiple_of(block), 0.0);
            let k = row.len();
            let q = train_qdq_rows(&row, k, format, Rounding::Nearest);
            for (i, (&x, &y)) in row.iter().zip(&q).enumerate().skip(checked) {
                assert_eq!(y as f64, nearest_on(&values, x as f64), "{format:?}: {x} (element {i})");
            }
        }
    }
    let x = operand(&mut rng, 16, 128);
    assert_eq!(train_qdq_rows(&x, 128, LowFormat::Fp8E4m3, Rounding::Nearest), mxfp8_qdq(&x, 128), "E4M3 nearest is MXFP8's rule");
    assert_eq!(train_qdq_rows(&x, 128, LowFormat::Mxfp4, Rounding::Nearest), fp4_ue8m0_qdq(&x, 128), "MXFP4 nearest is the UE8M0 E2M1 rule");
}

#[brain_testutil::test]
fn every_decoded_value_is_within_its_rounding_step_of_the_input() {
    // seed: fixed inputs, so no block maximum over six can sit within one f32 rounding of an E4M3 value, where this
    // test's exact f64 block scale and the implementation's correctly rounded one could pick neighbouring scales
    let mut rng = Lcg::new(0x5eed_b21c);
    let seed = rng.next_u64();
    let k = 128;
    let x = operand(&mut rng, 24, k);
    for format in LowFormat::ALL {
        let grid = format.grid();
        for (rounding, steps) in [(Rounding::Nearest, 0.5), (Rounding::Stochastic { seed }, 1.0)] {
            let q = train_qdq_rows(&x, k, format, rounding);
            for (r, row) in x.chunks(k).enumerate() {
                for b in 0..k / format.block() {
                    let scale = block_scale(format, row, b);
                    for c in b * format.block()..(b + 1) * format.block() {
                        let (xv, qv) = (row[c] as f64, q[r * k + c] as f64);
                        let Some(scale) = scale else {
                            assert_eq!(qv, 0.0, "{format:?} {rounding:?}: an all-zero block decodes to zero");
                            continue;
                        };
                        let a = (xv.abs() / scale).min(grid.max as f64);
                        let (_, ulp) = grid.bracket(a as f32);
                        let bound = steps * ulp as f64 * scale * (1.0 + 1e-6);
                        assert!((qv - xv).abs() <= bound, "{format:?} {rounding:?}: {xv} -> {qv}, off by more than {steps} step(s) ({bound:e})");
                        assert!(qv == 0.0 || qv.signum() == xv.signum(), "{format:?}: the sign of {xv} is kept");
                    }
                }
            }
        }
    }
}

#[brain_testutil::test]
fn stochastic_rounding_is_unbiased_and_nearest_is_not() {
    const SEEDS: u64 = 16384;
    // seed: fixed inputs so the statistical bound is evaluated on one stated sample
    let mut rng = Lcg::new(0x5eed_b21a);
    for format in LowFormat::ALL {
        let block = format.block();
        let grid = format.grid();
        let fmax = grid.max;
        // A block at scale 1 (NVFP4: second block, after a block that sets the row scale to 1).
        let lead: Vec<f32> = if format == LowFormat::Nvfp4 { std::iter::once(2688.0).chain(std::iter::repeat_n(0.0, block - 1)).collect() } else { Vec::new() };
        let mut row = lead.clone();
        row.push(if format == LowFormat::Nvfp4 { 6.0 } else { fmax });
        row.extend((1..block).map(|_| rng.signed() * fmax * rng.unit().powi(3)));
        let k = row.len();
        let mut sum = vec![0f64; k];
        for s in 0..SEEDS {
            let q = train_qdq_rows(&row, k, format, Rounding::Stochastic { seed: s.wrapping_mul(0x9e37_79b9_7f4a_7c15) });
            for (c, (&x, &y)) in row.iter().zip(&q).enumerate().skip(lead.len()) {
                let (lo, ulp) = grid.bracket(x.abs());
                let lo = lo.copysign(x);
                let hi = (x.abs() / ulp).floor() * ulp + ulp;
                assert!(y == lo || y == hi.copysign(x) || (x.abs() / ulp).fract() == 0.0 && y == x, "{format:?}: {x} rounded to {y}, not a neighbour");
                sum[c] += y as f64;
            }
        }
        let nearest = train_qdq_rows(&row, k, format, Rounding::Nearest);
        let mut nearest_biased = 0;
        for c in lead.len()..k {
            let x = row[c] as f64;
            let (_, ulp) = grid.bracket(row[c].abs());
            let mean = sum[c] / SEEDS as f64;
            assert!((mean - x).abs() <= 0.05 * ulp as f64, "{format:?}: element {x}: stochastic mean {mean} is biased by more than 0.05 steps");
            nearest_biased += ((nearest[c] as f64 - x).abs() > 0.05 * ulp as f64) as usize;
        }
        assert!(nearest_biased > block / 4, "{format:?}: nearest rounding of the same inputs should be biased on most of them ({nearest_biased})");
    }
}

#[brain_testutil::test]
fn hadamard_is_the_orthonormal_sylvester_rotation_and_keeps_a_rotated_product() {
    // H_4 / 2 in Sylvester order.
    let h4 = [[1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0], [1.0, -1.0, -1.0, 1.0]];
    let mut rng = Lcg::new(random_seed());
    let x: Vec<f32> = rng.vec_scaled(4, 1.0);
    let mut y = vec![0f32; 4];
    hadamard(&x, Strided::rows(1, 4), 4, None, &mut y);
    for (i, row) in h4.iter().enumerate() {
        let want: f64 = row.iter().zip(&x).map(|(h, &v)| h * v as f64).sum::<f64>() / 2.0;
        assert!((y[i] as f64 - want).abs() < 1e-6, "H_4 row {i}: {} vs {want}", y[i]);
    }
    // Orthonormal with random signs: norms and inner products are kept; a product over the rotated axis is kept.
    let (m, n, k) = (64usize, 8usize, 12usize);
    let seed = rng.next_u64();
    let a: Vec<f32> = rng.vec_scaled(m * n, 1.0);
    let b: Vec<f32> = rng.vec_scaled(m * k, 1.0);
    for block in [2usize, 16, 64] {
        let (mut ra, mut rb) = (vec![0f32; a.len()], vec![0f32; b.len()]);
        // Rotate along m: the columns of a ([m, n]) and of b ([m, k]).
        hadamard(&a, Strided::columns(n, m), block, Some(seed), &mut ra);
        hadamard(&b, Strided::columns(k, m), block, Some(seed), &mut rb);
        let norm = |v: &[f32]| v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        assert!((norm(&ra) - norm(&a)).abs() <= 1e-5 * norm(&a), "block {block}: the rotation keeps the norm");
        for i in 0..n {
            for j in 0..k {
                let exact: f64 = (0..m).map(|t| a[t * n + i] as f64 * b[t * k + j] as f64).sum();
                let rotated: f64 = (0..m).map(|t| ra[t * n + i] as f64 * rb[t * k + j] as f64).sum();
                assert!((exact - rotated).abs() <= 1e-5 * m as f64, "block {block}: (a^T b)[{i},{j}] {exact} vs rotated {rotated}");
            }
        }
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[brain_testutil::test]
fn the_kernels_equal_the_host_references_bit_for_bit() {
    let g: Gpu = gpu_core::testgpu::dev(&KERNELS);
    let mut rng = Lcg::new(random_seed());
    let (rows, k) = (64usize, 96usize);
    let x = operand(&mut rng, rows, k);
    let xb = g.storage_init("x", &x);
    let seed = rng.next_u64();
    // Row-major [rows, k], and the rows of its transpose (its 96 columns of 64 values).
    for view in [Strided::rows(rows, k), Strided::columns(k, rows)] {
        for format in LowFormat::ALL {
            if !view.k.is_multiple_of(format.block()) {
                continue;
            }
            for rounding in [Rounding::Nearest, Rounding::Stochastic { seed }] {
                let out = g.storage(x.len() as u64);
                g.submit(&[], &[qdq_step(&g, &xb, &out, view, format, rounding).unwrap()]);
                let mut want = vec![0f32; x.len()];
                train_qdq(&x, view, format, rounding, &mut want);
                assert_eq!(bits(&g.read(&out, x.len())), bits(&want), "{format:?} {rounding:?} {view:?}");
            }
        }
        for (block, signs) in [(8usize, None), (32, Some(seed)), (8, Some(seed ^ 1))] {
            if !view.k.is_multiple_of(block) {
                continue;
            }
            let out = g.storage(x.len() as u64);
            g.submit(&[], &[hadamard_step(&g, &xb, &out, view, block, signs).unwrap()]);
            let mut want = vec![0f32; x.len()];
            hadamard(&x, view, block, signs, &mut want);
            assert_eq!(bits(&g.read(&out, x.len())), bits(&want), "hadamard {block} {signs:?} {view:?}");
        }
    }
    let out = g.storage(x.len() as u64);
    assert!(qdq_step(&g, &xb, &out, Strided::rows(rows * 4, 24), LowFormat::Fp8E4m3, Rounding::Nearest).is_err(), "rows that are not whole blocks are refused");
}

fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..cols * rows).map(|i| x[(i % rows) * cols + i / rows]).collect()
}

/// `||a b^T||` relative to the f64 product, and the Frobenius bound `(ea + eb + ea eb) ||a|| ||b||` its operand
/// errors imply (plus f32 accumulation).
#[allow(clippy::too_many_arguments)]
fn frobenius_check(label: &str, got: &[f32], a: &[f32], aq: &[f32], b: &[f32], bq: &[f32], rows: usize, inner: usize, cols: usize) {
    let norm = |v: &[f32]| v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let diff = |p: &[f32], q: &[f32]| p.iter().zip(q).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum::<f64>().sqrt();
    let mut err = 0f64;
    for r in 0..rows {
        for c in 0..cols {
            let exact: f64 = (0..inner).map(|i| a[r * inner + i] as f64 * b[c * inner + i] as f64).sum();
            err += (got[r * cols + c] as f64 - exact).powi(2);
        }
    }
    let (ea, eb) = (diff(aq, a) / norm(a), diff(bq, b) / norm(b));
    let bound = (ea + eb + ea * eb + inner as f64 * 1.2e-7) * norm(a) * norm(b);
    assert!(err.sqrt() <= bound, "{label}: error {:e} above the Frobenius bound {bound:e} (operand errors {ea:e}, {eb:e})", err.sqrt());
}

#[brain_testutil::test]
fn each_pass_quantizes_its_own_operands_along_its_contraction_axis() {
    let mut rng = Lcg::new(random_seed());
    let (m, n, k) = (64usize, 32usize, 96usize);
    let x: Vec<f32> = rng.vec_scaled(m * k, 1.0);
    let w: Vec<f32> = rng.vec_scaled(n * k, 0.2);
    let dy: Vec<f32> = rng.vec_scaled(m * n, 0.01);
    let seed = rng.next_u64();
    let f32_run = GemmPrecision::default();
    let (y0, dx0, dw0) = (f32_run.forward(&x, &w, m, n, k, seed).unwrap(), f32_run.dgrad(&dy, &w, m, n, k, seed).unwrap(), f32_run.wgrad(&dy, &x, m, n, k, seed).unwrap());
    for format in LowFormat::ALL {
        for pass in Pass::ALL {
            let spec = format!("{}:{}", pass.name(), format.name());
            let p = GemmPrecision::parse(&spec).unwrap();
            let (y, dx, dw) = (p.forward(&x, &w, m, n, k, seed).unwrap(), p.dgrad(&dy, &w, m, n, k, seed).unwrap(), p.wgrad(&dy, &x, m, n, k, seed).unwrap());
            // The other two passes are untouched; this one is the f32 product of its operands quantized along its own
            // contraction axis (rows of the operands as the pass contracts them, built here by explicit transposes).
            let near = |v: &[f32], width: usize| train_qdq_rows(v, width, format, Rounding::Nearest);
            match pass {
                Pass::Forward => {
                    assert_eq!((&dx, &dw), (&dx0, &dw0), "{spec}: dgrad and wgrad stay f32");
                    let (xq, wq) = (near(&x, k), near(&w, k));
                    assert_eq!(y, linear_rows(&xq, &wq, m, k, n), "{spec}: x and W quantized along k");
                    frobenius_check(&spec, &y, &x, &xq, &w, &wq, m, k, n);
                }
                Pass::Dgrad => {
                    assert_eq!((&y, &dw), (&y0, &dw0), "{spec}: forward and wgrad stay f32");
                    let wt = transpose(&w, n, k);
                    let (dyq, wtq) = (near(&dy, n), near(&wt, n));
                    assert_eq!(dx, linear_rows(&dyq, &wtq, m, n, k), "{spec}: dy and W quantized along n");
                    frobenius_check(&spec, &dx, &dy, &dyq, &wt, &wtq, m, n, k);
                }
                Pass::Wgrad => {
                    assert_eq!((&y, &dx), (&y0, &dx0), "{spec}: forward and dgrad stay f32");
                    let (dyt, xt) = (transpose(&dy, m, n), transpose(&x, m, k));
                    let (dytq, xtq) = (near(&dyt, m), near(&xt, m));
                    assert_eq!(dw, linear_rows(&dytq, &xtq, n, m, k), "{spec}: dy and x quantized along m");
                    frobenius_check(&spec, &dw, &dyt, &dytq, &xt, &xtq, n, m, k);
                }
            }
        }
    }
    assert!(GemmPrecision::parse("fwd:nvfp4").unwrap().forward(&x, &w, m, n, 24, seed).is_err(), "a contraction that is not whole blocks is refused");
}

#[brain_testutil::test]
fn the_policy_grammar_resolves_per_layer_and_reports_emulation() {
    let spec = "fwd:e4m3/dgrad:e5m2+sr/wgrad:nvfp4+sr+rht16";
    let p = GemmPrecision::parse(spec).unwrap();
    assert_eq!(p.spec(), spec);
    assert_eq!(GemmPrecision::parse("all:mxfp4/dgrad:f32").unwrap().spec(), "fwd:mxfp4/wgrad:mxfp4");
    assert!(GemmPrecision::parse("fwd:e4m3+sr").is_err(), "the forward has no gradient operand to round stochastically");
    assert!(GemmPrecision::parse("wgrad:fp6").is_err());
    assert!(GemmPrecision::parse("wgrad:nvfp4+rht12").is_err());
    let report = p.describe();
    assert!(report.contains("emulated") && !report.contains("native"), "{report}");

    let precision = model::TrainPrecision::parse(&format!("gemm={spec},gemm@lm_head=off")).unwrap();
    let policy: &LowPrecisionPolicy = precision.gemm.as_ref().unwrap();
    assert_eq!(policy.resolve("layers.3.mlp.down"), p);
    assert!(policy.resolve("lm_head").is_f32());
    let lines = policy.report(&["layers.0.attn.q", "lm_head"]);
    assert!(lines.contains("layers.0.attn.q: fwd e4m3") && lines.contains("emulated") && lines.contains("lm_head: f32 GEMMs"), "{lines}");
    assert!(!precision.is_default());
    let support = model::TrainPrecisionSupport { model: "any", state: model::StateSupport::Any, resident: true, layer_streamed: true, f32_streamed: true, projected_gradients: true, emulated_gemm: false };
    let refusal = support.check(&precision).unwrap_err();
    assert!(refusal.contains("any") && refusal.contains("'gemm'"), "{refusal}");
}

/// `got` equals `want` up to f32 summation order: per element within `2 inner eps sum_i |a_i b_i|`, the textbook
/// bound on two orderings of an `inner`-term f32 sum, plus one rounding of the accumulated result on each side (the
/// operands `a` `[rows, inner]` and `b` `[cols, inner]` are the staged, already rounded ones, so nothing else may
/// differ).
#[allow(clippy::too_many_arguments)]
fn same_product(label: &str, got: &[f32], want: &[f32], a: &[f32], b: &[f32], rows: usize, inner: usize, cols: usize) {
    for r in 0..rows {
        for c in 0..cols {
            let mass: f64 = (0..inner).map(|i| (a[r * inner + i] as f64 * b[c * inner + i] as f64).abs()).sum();
            let (g, w) = (got[r * cols + c] as f64, want[r * cols + c] as f64);
            // Plus one rounding on each side of the value an accumulating pass adds onto (the device's add into the
            // output, the host's add of the same start value).
            let bound = 2.0 * inner as f64 * f32::EPSILON as f64 * mass + f32::EPSILON as f64 * (g.abs() + w.abs()) + f32::MIN_POSITIVE as f64;
            assert!((g - w).abs() <= bound, "{label}: [{r}, {c}] device {g} vs host {w}, beyond {bound:e}");
        }
    }
}

#[brain_testutil::test]
fn the_device_passes_of_an_emulated_linear_compute_the_host_emulation() {
    let list: &'static [(&str, &str)] = Box::leak(model::ops::training_kernel_list().iter().copied().chain(KERNELS).collect::<Vec<_>>().into_boxed_slice());
    let ops = model::ops::Ops::new(gpu_core::testgpu::dev(list)).expect("Ops::new");
    let g = ops.gpu();
    let mut rng = Lcg::new(random_seed());
    let (m, n, k) = (64usize, 32usize, 96usize);
    let x: Vec<f32> = rng.vec_scaled(m * k, 1.0);
    let w: Vec<f32> = rng.vec_scaled(n * k, 0.2);
    let dy: Vec<f32> = rng.vec_scaled(m * n, 0.01);
    let (xb, wb, dyb) = (g.storage_init("x", &x), g.storage_init("w", &w), g.storage_init("dy", &dy));
    let scratch = EmulatedScratch::new(g, m, n, k);
    let seed = rng.next_u64();
    for spec in ["fwd:e4m3/dgrad:e5m2+sr/wgrad:e5m2+sr", "all:nvfp4/dgrad:nvfp4+sr+rht16/wgrad:nvfp4+sr+rht16", "fwd:mxfp4+had32/wgrad:mxfp4+sr"] {
        let p = GemmPrecision::parse(spec).unwrap();
        let run = |record: &dyn Fn(&mut Vec<gpu_core::Step>, &gpu_core::DeviceBuffer) -> bool, words: usize, seeded: &[f32]| -> Option<Vec<f32>> {
            let out = g.storage_init("out", seeded);
            let mut s = Vec::new();
            if !record(&mut s, &out) {
                assert!(s.is_empty(), "{spec}: an f32 pass records nothing");
                return None;
            }
            g.submit(&[], &s);
            Some(g.read(&out, words))
        };
        let y = run(&|s, out| p.forward_steps(&ops, s, &scratch, &xb, &wb, out, (m, n, k), seed).unwrap(), m * n, &vec![0.0; m * n]);
        // dgrad accumulates onto what dx held, wgrad always accumulates: both start from a known non-zero value.
        let dx = run(&|s, out| p.dgrad_steps(&ops, s, &scratch, &dyb, &wb, out, (m, n, k), true, seed).unwrap(), m * k, &vec![0.5; m * k]);
        let dw = run(&|s, out| p.wgrad_steps(&ops, s, &scratch, &dyb, &xb, out, (m, n, k), seed).unwrap(), n * k, &vec![0.25; n * k]);
        let staged = |pass: Pass, a: (&[f32], Strided, bool), b: (&[f32], Strided, bool)| p.staged_operands(pass, a, b, seed).unwrap();
        match (p.forward, y) {
            (Some(_), Some(y)) => {
                let (xq, wq) = staged(Pass::Forward, (&x, Strided::rows(m, k), false), (&w, Strided::rows(n, k), false));
                same_product(&format!("{spec} fwd"), &y, &p.forward(&x, &w, m, n, k, seed).unwrap(), &xq, &wq, m, k, n);
            }
            (None, None) => {}
            (want, got) => panic!("{spec}: forward {want:?} recorded {}", got.is_some()),
        }
        match (p.dgrad, dx) {
            (Some(_), Some(dx)) => {
                let (dyq, wtq) = staged(Pass::Dgrad, (&dy, Strided::rows(m, n), true), (&w, Strided::columns(k, n), false));
                let want: Vec<f32> = p.dgrad(&dy, &w, m, n, k, seed).unwrap().iter().map(|v| v + 0.5).collect();
                same_product(&format!("{spec} dgrad"), &dx, &want, &dyq, &wtq, m, n, k);
            }
            (None, None) => {}
            (want, got) => panic!("{spec}: dgrad {want:?} recorded {}", got.is_some()),
        }
        match (p.wgrad, dw) {
            (Some(_), Some(dw)) => {
                let (dytq, xtq) = staged(Pass::Wgrad, (&dy, Strided::columns(n, m), true), (&x, Strided::columns(k, m), false));
                let want: Vec<f32> = p.wgrad(&dy, &x, m, n, k, seed).unwrap().iter().map(|v| v + 0.25).collect();
                same_product(&format!("{spec} wgrad"), &dw, &want, &dytq, &xtq, n, m, k);
            }
            (None, None) => {}
            (want, got) => panic!("{spec}: wgrad {want:?} recorded {}", got.is_some()),
        }
    }
    let mut s = Vec::new();
    assert!(GemmPrecision::parse("fwd:nvfp4").unwrap().forward_steps(&ops, &mut s, &scratch, &xb, &wb, &dyb, (m, n, 24), seed).is_err(), "a contraction that is not whole blocks is refused");
}

/// A two-layer ReLU network `y = W2 relu(W1 x)` fitted to a fixed random teacher by SGD on the mean squared error,
/// every GEMM through `numerics`; the final loss.
fn train_mlp(numerics: &GemmPrecision, steps: usize) -> (f64, f64) {
    let (batch, din, hidden, dout) = (64usize, 32usize, 64usize, 32usize);
    // seed: the teacher, the inputs and the initial weights are one fixed problem every recipe is compared on
    let mut rng = Lcg::new(0x5eed_b21b);
    let teacher1: Vec<f32> = rng.vec_scaled(hidden * din, 0.3);
    let teacher2: Vec<f32> = rng.vec_scaled(dout * hidden, 0.3);
    let mut w1: Vec<f32> = rng.vec_scaled(hidden * din, 0.3);
    let mut w2: Vec<f32> = rng.vec_scaled(dout * hidden, 0.3);
    let relu = |v: Vec<f32>| v.into_iter().map(|x| x.max(0.0)).collect::<Vec<_>>();
    let data: Vec<(Vec<f32>, Vec<f32>)> = (0..8)
        .map(|_| {
            let x: Vec<f32> = rng.vec_scaled(batch * din, 1.0);
            let y = linear_rows(&relu(linear_rows(&x, &teacher1, batch, din, hidden)), &teacher2, batch, hidden, dout);
            (x, y)
        })
        .collect();
    let lr = 0.1f32;
    let mse = |p: &[f32], t: &[f32]| p.iter().zip(t).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum::<f64>() / p.len() as f64;
    let eval = |w1: &[f32], w2: &[f32]| data.iter().map(|(x, t)| mse(&linear_rows(&relu(linear_rows(x, w1, batch, din, hidden)), w2, batch, hidden, dout), t)).sum::<f64>() / data.len() as f64;
    let initial = eval(&w1, &w2);
    for step in 0..steps {
        let (x, t) = &data[step % data.len()];
        let seed = (step as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let pre = numerics.forward(x, &w1, batch, hidden, din, seed).unwrap();
        let h = relu(pre.clone());
        let y = numerics.forward(&h, &w2, batch, dout, hidden, seed ^ 1).unwrap();
        let dy: Vec<f32> = y.iter().zip(t).map(|(&a, &b)| 2.0 * (a - b) / (batch * dout) as f32).collect();
        let dw2 = numerics.wgrad(&dy, &h, batch, dout, hidden, seed ^ 1).unwrap();
        let dh = numerics.dgrad(&dy, &w2, batch, dout, hidden, seed ^ 1).unwrap();
        let dpre: Vec<f32> = dh.iter().zip(&pre).map(|(&g, &p)| if p > 0.0 { g } else { 0.0 }).collect();
        let dw1 = numerics.wgrad(&dpre, x, batch, hidden, din, seed).unwrap();
        w1.iter_mut().zip(&dw1).for_each(|(w, g)| *w -= lr * g);
        w2.iter_mut().zip(&dw2).for_each(|(w, g)| *w -= lr * g);
    }
    (initial, eval(&w1, &w2))
}

/// Acceptance: an emulated recipe keeps at least 90% (FP8) / 75% (NVFP4) of the loss reduction the f32 run achieves on
/// the same problem in the same steps.
#[brain_testutil::test]
fn emulated_fp8_and_nvfp4_recipes_learn_what_f32_learns() {
    let steps = 400;
    let (initial, f32_loss) = train_mlp(&GemmPrecision::default(), steps);
    assert!(f32_loss < 0.5 * initial, "the f32 reference learns the teacher: {initial} -> {f32_loss}");
    for (spec, keep) in [("fwd:e4m3/dgrad:e5m2+sr/wgrad:e5m2+sr", 0.9), ("all:nvfp4/dgrad:nvfp4+sr/wgrad:nvfp4+sr+rht16", 0.75)] {
        let (_, loss) = train_mlp(&GemmPrecision::parse(spec).unwrap(), steps);
        let kept = (initial - loss) / (initial - f32_loss);
        eprintln!("{spec}: loss {initial:.5} -> {loss:.5} (f32 {f32_loss:.5}), {:.1}% of the f32 reduction", kept * 100.0);
        assert!(kept >= keep, "{spec}: kept {:.1}% of the f32 loss reduction, below {:.0}%", kept * 100.0, keep * 100.0);
    }
}
