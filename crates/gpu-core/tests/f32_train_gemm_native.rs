// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The gate for the fp32 training GEMMs under `gpu_core::Fp32Gemm::Fma`: the forward product (`matmul`,
//! `matmul_reg3`), its input gradient (`matmul_dx_reg`) and the accumulating weight gradient (`matmul_dw_reg`) as a
//! CUDA device runs them when a trainer asks for fused multiply-adds.
//!
//! Swedish Embedded AB implements fine-tuning stacks that keep a whole GPU busy on the small products of adapter
//! training. If your team needs expertise in GEMM kernel selection for skinny LoRA shapes, you can procure our
//! services by sending an email to info@swedishembedded.com.
//!
//! There is no WGSL twin to match bits against: every product is held to an f64 oracle within the fp32 summation
//! bound `(len + 2) * eps * sum |terms|`, must be bit-identical across two launches, and the launch the selector
//! picks must fill the card (as many blocks as the device has multiprocessors) whenever the output is large enough to
//! be cut that fine. The reference arithmetic stays bit-identical to the WGSL tier (`tests/f32_reg_native.rs`).

use gpu_core::provider::library::{GemmPath, GemmPrecision, LibraryGemmProvider};
use gpu_core::{Dispatch, Fp32Gemm, Gpu};

const KERNELS: &[(&str, &str)] = &[
    ("matmul", kernels::MATMUL),
    ("matmul_reg3", kernels::MATMUL_REG3),
    ("matmul_dx_reg", kernels::MATMUL_DX_REG),
    ("matmul_dw_reg", kernels::MATMUL_DW_REG),
];
const K_PLAIN: usize = 0;
const K_FWD: usize = 1;
const K_DX: usize = 2;
const K_DW: usize = 3;
/// A binding window starts on the device's storage-offset alignment (256 bytes).
const WINDOW_ALIGN_WORDS: u64 = 64;
/// Written around every window so an out-of-window write shows.
const SENTINEL: u32 = 0x7fc0_dead;

/// A CUDA device on which the training handle runs the fused-multiply-add kernels.
fn device() -> Option<Gpu> {
    let gpu = gpu_core::testgpu::dev(KERNELS).share();
    if gpu.kind() != "cuda" {
        brain_testutil::skip_unavailable("the fp32 fused-multiply-add training GEMMs need a CUDA device");
        return None;
    }
    gpu.set_fp32_gemm(Fp32Gemm::Fma);
    assert!(gpu.offers_fp32_fma(), "a CUDA device compiles the fused-multiply-add training GEMMs");
    Some(gpu)
}

fn values(len: usize, seed: u64) -> Vec<f32> {
    let mut r = data::rng::Lcg::new(seed);
    (0..len).map(|_| (r.next_u32() % 20_001) as f32 / 10_000.0 - 1.0).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A buffer with `lead` sentinel words before the window and a few after.
struct Windowed {
    buf: backend_api::DeviceBuffer,
    lead: u64,
    len: usize,
    total: usize,
}

impl Windowed {
    fn new(gpu: &Gpu, words: &[u32], lead: u64) -> Windowed {
        let total = words.len() + lead as usize + 7;
        let buf = gpu.storage(total as u64);
        gpu.write(&buf, &vec![SENTINEL; total]);
        gpu.write_at(&buf, lead, words);
        Windowed { buf, lead, len: words.len(), total }
    }
    fn range(&self) -> (u64, u64) {
        (self.lead, self.len as u64)
    }
    /// The window's values, after asserting nothing outside it changed.
    fn read(&self, gpu: &Gpu, what: &str) -> Vec<u32> {
        let all: Vec<u32> = gpu.read(&self.buf, self.total).iter().map(|f| f.to_bits()).collect();
        let (lo, hi) = (self.lead as usize, self.lead as usize + self.len);
        assert!(all[..lo].iter().chain(&all[hi..]).all(|&v| v == SENTINEL), "{what}: wrote outside its window");
        all[lo..hi].to_vec()
    }
}

/// One product of `kind`: a GEMM `out[i, j] (+)= sum_c a(i, c) * b(c, j)` with the oracle's operand access.
#[derive(Clone, Copy, Debug)]
enum Product {
    /// `out[m, n] = x[m, k] . W[n, k]^T`, params `[m, k, n]`, through `kind`.
    Forward(usize),
    /// `out[m, k] (+)= dy[m, n] . W[n, k]`, params `[m, k, n, accumulate]`.
    Dx { accumulate: bool },
    /// `out[n, k] += dy[m, n]^T . x[m, k]`, params `[m, k, n]`.
    Dw,
}

struct Case {
    product: Product,
    m: usize,
    k: usize,
    n: usize,
    lead: u64,
}

impl Case {
    fn kind(&self) -> usize {
        match self.product {
            Product::Forward(kind) => kind,
            Product::Dx { .. } => K_DX,
            Product::Dw => K_DW,
        }
    }
    fn params(&self) -> Vec<u32> {
        let mut p = vec![self.m as u32, self.k as u32, self.n as u32];
        if let Product::Dx { accumulate } = self.product {
            p.push(u32::from(accumulate));
        }
        p
    }
    /// Lengths of the two operands and of the output.
    fn lens(&self) -> (usize, usize, usize) {
        let (m, k, n) = (self.m, self.k, self.n);
        match self.product {
            Product::Forward(_) => (m * k, n * k, m * n),
            Product::Dx { .. } => (m * n, n * k, m * k),
            Product::Dw => (m * n, m * k, n * k),
        }
    }
    /// `(output rows, output cols, contraction length)` and the operand element at `(i, c)` / `(c, j)`.
    fn terms(&self, a: &[f32], b: &[f32], i: usize, j: usize, c: usize) -> f64 {
        let (k, n) = (self.k, self.n);
        let (x, y) = match self.product {
            Product::Forward(_) => (a[i * k + c], b[j * k + c]),
            Product::Dx { .. } => (a[i * n + c], b[c * k + j]),
            Product::Dw => (a[c * n + i], b[c * k + j]),
        };
        f64::from(x) * f64::from(y)
    }
    fn shape(&self) -> (usize, usize, usize) {
        match self.product {
            Product::Forward(_) => (self.m, self.n, self.k),
            Product::Dx { .. } => (self.m, self.k, self.n),
            Product::Dw => (self.n, self.k, self.m),
        }
    }
}

/// Run `case` once on `gpu`; the operands, the prior output contents and the result.
fn run(gpu: &Gpu, case: &Case) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<u32>) {
    let seed = (case.m * 131 + case.k * 7 + case.n) as u64;
    let (la, lb, lo) = case.lens();
    let (a, b, prior) = (values(la, seed + 1), values(lb, seed + 2), values(lo, seed + 3));
    let (wa, wb) = (Windowed::new(gpu, &bits(&a), case.lead), Windowed::new(gpu, &bits(&b), case.lead));
    let out = Windowed::new(gpu, &bits(&prior), case.lead);
    let (rows, cols, _) = case.shape();
    // The WGSL dispatch geometry only sizes the fallback; a native launch derives its own.
    let grid = Dispatch::Workgroups((rows.div_ceil(128) * cols.div_ceil(128)) as u32);
    let step = gpu.dispatch_sliced(case.kind(), &[&wa.buf, &wb.buf, &out.buf], &[wa.range(), wb.range(), out.range()], &case.params(), grid);
    gpu.submit(&[], &[step]);
    gpu.poll_wait();
    let got = out.read(gpu, &format!("{:?} {}x{}x{}", case.product, case.m, case.k, case.n));
    (a, b, prior, got)
}

fn check(gpu: &Gpu, case: Case) {
    let (a, b, prior, got) = run(gpu, &case);
    let (rows, cols, len) = case.shape();
    let eps = f64::from(f32::EPSILON);
    let accumulates = matches!(case.product, Product::Dw | Product::Dx { accumulate: true });
    for i in 0..rows {
        for j in 0..cols {
            let (mut want, mut mag) = (0f64, 0f64);
            for c in 0..len {
                let t = case.terms(&a, &b, i, j, c);
                want += t;
                mag += t.abs();
            }
            let p = f64::from(prior[i * cols + j]);
            if accumulates {
                want += p;
            }
            let v = f64::from(f32::from_bits(got[i * cols + j]));
            let bound = (len as f64 + 2.0) * eps * mag + if accumulates { eps * (p.abs() + want.abs()) } else { 0.0 } + 1e-30;
            assert!(
                (v - want).abs() <= bound,
                "{:?} m={} k={} n={}: [{i},{j}] got {v} want {want} (|delta| {:.3e} > bound {bound:.3e})",
                case.product,
                case.m,
                case.k,
                case.n,
                (v - want).abs()
            );
        }
    }
    // Launch independence: the same inputs on the same handle give the same bits.
    let (.., again) = run(gpu, &case);
    assert_eq!(got, again, "{:?} m={} k={} n={}: two launches differ", case.product, case.m, case.k, case.n);
}

/// The products a LoRA step of a 1024-wide model over 235 rows launches, a base projection at the same rows, ragged
/// edges and big squares.
fn every_product() -> Vec<Case> {
    let mut cases = Vec::new();
    let mut add = |product, (m, k, n): (usize, usize, usize), lead| cases.push(Case { product, m, k, n, lead });
    for lead in [0u64, WINDOW_ALIGN_WORDS] {
        // x @ A^T (contraction 1024, output 235 x 16) and mid @ B^T (contraction 16, output 235 x 1024).
        add(Product::Forward(K_FWD), (235, 1024, 16), lead);
        add(Product::Forward(K_PLAIN), (235, 1024, 16), lead);
        add(Product::Forward(K_FWD), (235, 16, 1024), lead);
        // dmid @ A (contraction 16) and a base input gradient (contraction 1024), assigned and accumulated.
        for accumulate in [false, true] {
            add(Product::Dx { accumulate }, (235, 1024, 16), lead);
            add(Product::Dx { accumulate }, (235, 1024, 1024), lead);
        }
        // dA += dmid^T x and dB += dY^T mid.
        add(Product::Dw, (235, 1024, 16), lead);
        add(Product::Dw, (235, 16, 1024), lead);
        // Ragged and degenerate edges.
        for (m, k, n) in [(1, 1, 1), (37, 13, 5), (129, 70, 33), (1, 300, 130)] {
            add(Product::Forward(K_FWD), (m, k, n), lead);
            add(Product::Dx { accumulate: true }, (m, k, n), lead);
            add(Product::Dw, (m, k, n), lead);
        }
    }
    // Big squares: the 128 x 128 tile fills the card.
    add(Product::Forward(K_FWD), (1024, 1024, 1024), 0);
    add(Product::Dx { accumulate: false }, (1024, 1024, 1024), 0);
    add(Product::Dw, (1024, 1024, 1024), 0);
    cases
}

fn training_products_agree_with_an_f64_oracle_and_are_deterministic() {
    let Some(gpu) = device() else { return };
    for case in every_product() {
        check(&gpu, case);
    }
}

/// The units the selector must fill: the multiprocessors of the device.
fn units(gpu: &Gpu) -> u32 {
    gpu.caps().compute_units.expect("a CUDA device reports its multiprocessors")
}

fn few_tile_shapes_launch_a_grid_that_fills_the_card() {
    let Some(gpu) = device() else { return };
    let units = units(&gpu);
    // (slot, caller params): each is a product whose 128 x 128 tile grid is at most a few blocks.
    let starved: [(usize, &[u32]); 8] = [
        (K_FWD, &[235, 1024, 16]),
        (K_PLAIN, &[235, 1024, 16]),
        (K_FWD, &[235, 16, 1024]),
        (K_DX, &[235, 1024, 16, 1]),
        (K_DX, &[235, 1024, 1024, 0]),
        (K_DW, &[235, 1024, 16]),
        (K_DW, &[235, 16, 1024]),
        (K_FWD, &[100, 1024, 512]),
    ];
    for (kind, params) in starved {
        let (kernel, blocks) = gpu.native_launch_for(kind, params).unwrap_or_else(|| panic!("{params:?} on slot {kind} keeps the WGSL tier"));
        assert!(blocks >= units, "{params:?} on slot {kind}: {kernel} launches {blocks} blocks on a {units}-multiprocessor device");
        assert!(!kernel.ends_with("_reg"), "{params:?} on slot {kind} runs the reference kernel {kernel}");
    }
    // Large outputs keep the 128 x 128 fused-multiply-add tile.
    for (kind, params, want) in [
        (K_FWD, &[1024u32, 1024, 1024][..], "matmul_f32_fma"),
        (K_PLAIN, &[1024, 1024, 1024], "matmul_f32_fma"),
        (K_DX, &[1024, 1024, 1024, 0], "matmul_f32_dx_fma"),
        (K_DW, &[1024, 1024, 1024], "matmul_f32_dw_fma"),
    ] {
        assert_eq!(gpu.native_launch_for(kind, params).map(|(k, _)| k), Some(want), "{params:?} on slot {kind}");
    }
}

fn the_reference_arithmetic_keeps_the_bit_exact_kernels() {
    let gpu = gpu_core::testgpu::dev(KERNELS).share();
    if gpu.kind() != "cuda" {
        brain_testutil::skip_unavailable("the native fp32 GEMMs need a CUDA device");
        return;
    }
    assert_eq!(gpu.fp32_gemm(), Fp32Gemm::Reference, "a handle starts on the reference arithmetic");
    for (kind, params, want) in [
        (K_FWD, &[235u32, 1024, 16][..], "matmul_f32_reg"),
        (K_PLAIN, &[235, 1024, 16], "matmul_f32_reg"),
        (K_DX, &[235, 1024, 16, 1], "matmul_f32_dx_reg"),
        (K_DW, &[235, 1024, 16], "matmul_f32_dw_reg"),
    ] {
        assert_eq!(gpu.native_launch_for(kind, params).map(|(k, _)| k), Some(want), "{params:?} on slot {kind}");
    }
    // The choice belongs to the handle, and handles made from it afterwards inherit it.
    gpu.set_fp32_gemm(Fp32Gemm::Fma);
    assert_eq!(gpu.share().fp32_gemm(), Fp32Gemm::Fma);
    gpu.set_fp32_gemm(Fp32Gemm::Reference);
    assert_eq!(gpu.share().fp32_gemm(), Fp32Gemm::Reference);
}

/// The provider a training build asks for names the arithmetic its handle then runs: the fused path with a reason on
/// a CUDA device without tensor cores (and the handle on [`Fp32Gemm::Fma`]), the reference tier pinned back to the
/// bit-exact kernels on the same handle, and serving never leaving them.
fn the_training_provider_names_the_arithmetic_its_handle_runs() {
    let gpu = gpu_core::testgpu::dev(KERNELS).share();
    if gpu.kind() != "cuda" {
        brain_testutil::skip_unavailable("the fp32 training GEMMs need a CUDA device");
        return;
    }
    let auto = LibraryGemmProvider::for_training(&gpu, GemmPrecision::Auto);
    match auto.path() {
        GemmPath::Fp32Fma { reason } => {
            assert!(!reason.is_empty());
            assert_eq!((gpu.fp32_gemm(), auto.fp32_arithmetic()), (Fp32Gemm::Fma, Fp32Gemm::Fma));
            assert_eq!(gpu.share().fp32_gemm(), Fp32Gemm::Fma, "handles shared afterwards run the same arithmetic");
        }
        other => {
            assert_eq!(other, &GemmPath::Bf16TensorCore, "a device with the library takes the tensor cores");
            assert_eq!(gpu.fp32_gemm(), Fp32Gemm::Reference);
        }
    }
    let pinned = LibraryGemmProvider::for_training(&gpu, GemmPrecision::Fp32Reference);
    assert!(matches!(pinned.path(), GemmPath::Fp32Kernels { .. }));
    assert_eq!((gpu.fp32_gemm(), pinned.fp32_arithmetic()), (Fp32Gemm::Reference, Fp32Gemm::Reference));
    let serving = LibraryGemmProvider::for_gpu(&gpu, GemmPrecision::Auto);
    assert!(!matches!(serving.path(), GemmPath::Fp32Fma { .. }), "serving keeps the bit-exact kernels");
    assert_eq!(serving.fp32_arithmetic(), Fp32Gemm::Reference);
}

gpu_core::card_tests!(
    the_training_provider_names_the_arithmetic_its_handle_runs,
    training_products_agree_with_an_f64_oracle_and_are_deterministic,
    few_tile_shapes_launch_a_grid_that_fills_the_card,
    the_reference_arithmetic_keeps_the_bit_exact_kernels,
);
