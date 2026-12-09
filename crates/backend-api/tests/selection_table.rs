// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for keeping hardware-aware kernel selection correct while it is refactored
// for its clients. If your team needs expertise in kernel dispatch policy across CPU, GPU and accelerator backends then
// you can procure our services by sending an email to info@swedishembedded.com.

//! The kernel-selection decision table: every pure selection answer of `backend_api::select`, evaluated over a finite
//! domain that straddles every threshold the policy states, recorded in `selection_table.golden`.
//!
//! The domain is the cross product of every [`Op`], every [`DType`], the row/width/depth values in [`ROWS`],
//! [`COLS`] and [`DEPTHS`] (each threshold the policy names, one below it and one above it - [`the_domain_straddles_every_threshold`]
//! holds that), and every device the policy can tell apart: `workgroup_reductions` on and off, each numeric
//! capability alone plus none and all of them, a compute capability absent, below the int8 tensor-core floor and at
//! it, and the two workgroup limits one either side of their thresholds. `DeviceCaps` fields the policy never reads
//! (class, compute units, subgroup size, bandwidth) are held at the portable baseline.
//!
//! A golden row is one function over one `(op, dtype)`: the cell count, a 64-bit digest of every cell's answer
//! in domain order, and how many cells gave each distinct answer. The digest makes the check cell-for-cell; the
//! histogram says what moved when it fails. A failing row is a selection change: intended, it is re-recorded from the
//! printed live row in the same commit that makes it; otherwise it is the regression this table exists to catch.

use backend_api::select::{self, KernelVariant, Op, OpShape};
use backend_api::{DType, DeviceCaps, DeviceClass, NumericSupport};

/// Every operator, in declaration order. [`op_index`] is an exhaustive match, so a new [`Op`] fails to compile until
/// it is listed here and its rows are recorded.
const OPS: [Op; 31] = [
    Op::MatMul,
    Op::RmsNorm,
    Op::LayerNorm,
    Op::ArgMaxRow,
    Op::GradNorm,
    Op::AdamWQ8,
    Op::MaxAbsRow,
    Op::Conv1d,
    Op::ConvTranspose1d,
    Op::Softmax,
    Op::AttnBwdDScores,
    Op::DepthAttention,
    Op::RouterGate,
    Op::VqAssign,
    Op::SparseAttention,
    Op::HcMixes,
    Op::FlashAttentionExt,
    Op::PagedAttention,
    Op::MoeExpertLinear,
    Op::Conv2d,
    Op::PagedAttentionFused,
    Op::GatedDeltaChunkLoop,
    Op::BatchNormReduce,
    Op::Elementwise,
    Op::FlashAttention,
    Op::Conv3d,
    Op::Conv2dBackward,
    Op::Embed,
    Op::MatMulDx,
    Op::MatMulDw,
    Op::LoraBankProject,
];

fn op_index(op: Op) -> usize {
    match op {
        Op::MatMul => 0,
        Op::RmsNorm => 1,
        Op::LayerNorm => 2,
        Op::ArgMaxRow => 3,
        Op::GradNorm => 4,
        Op::AdamWQ8 => 5,
        Op::MaxAbsRow => 6,
        Op::Conv1d => 7,
        Op::ConvTranspose1d => 8,
        Op::Softmax => 9,
        Op::AttnBwdDScores => 10,
        Op::DepthAttention => 11,
        Op::RouterGate => 12,
        Op::VqAssign => 13,
        Op::SparseAttention => 14,
        Op::HcMixes => 15,
        Op::FlashAttentionExt => 16,
        Op::PagedAttention => 17,
        Op::MoeExpertLinear => 18,
        Op::Conv2d => 19,
        Op::PagedAttentionFused => 20,
        Op::GatedDeltaChunkLoop => 21,
        Op::BatchNormReduce => 22,
        Op::Elementwise => 23,
        Op::FlashAttention => 24,
        Op::Conv3d => 25,
        Op::Conv2dBackward => 26,
        Op::Embed => 27,
        Op::MatMulDx => 28,
        Op::MatMulDw => 29,
        Op::LoraBankProject => 30,
    }
}

/// Row counts (`OpShape::m`).
const ROWS: &[u32] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513];
/// Output widths (`OpShape::n`): channel counts, vocabularies and head widths among them.
const COLS: &[u32] = &[0, 1, 3, 4, 5, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129, 255, 256, 257, 511, 512, 513, 2047, 2048, 2049, 4095, 4096, 4097];
/// Reduction depths (`OpShape::k`); the fused paged attention reads it as its decode flag.
const DEPTHS: &[u32] = &[0, 1, 2, 255, 256, 257];
/// Compute capabilities: none reported, below the int8 tensor-core floor, at it, above it.
const CCS: &[Option<(u32, u32)>] = &[None, Some((7, 5)), Some((8, 0)), Some((9, 0))];
const WORKGROUP_SIZES: &[u32] = &[255, 256];
const WORKGROUP_MEM: &[u32] = &[select::FLASH_EXT_TILE_WORKGROUP_BYTES - 1, select::FLASH_EXT_TILE_WORKGROUP_BYTES];

/// The numeric capability profiles: the floor, each capability alone, and all of them.
fn numeric_profiles() -> Vec<NumericSupport> {
    let base = NumericSupport::BASELINE;
    vec![
        base,
        NumericSupport { int8_dot: true, ..base },
        NumericSupport { f16: true, ..base },
        NumericSupport { bf16: true, ..base },
        NumericSupport { f16_storage: true, ..base },
        NumericSupport { bf16_storage: true, ..base },
        NumericSupport { fp8_storage: true, ..base },
        NumericSupport { int8_dot: true, f16: true, bf16: true, f16_storage: true, bf16_storage: true, fp8_storage: true, coop_matrix: true, ..base },
    ]
}

/// Every device of the domain, in a fixed order.
fn devices() -> Vec<DeviceCaps> {
    let mut out = Vec::new();
    for reductions in [false, true] {
        for numeric in numeric_profiles() {
            for &cc in CCS {
                for &wg in WORKGROUP_SIZES {
                    for &mem in WORKGROUP_MEM {
                        let mut caps = DeviceCaps::portable_baseline(DeviceClass::DiscreteGpu);
                        caps.workgroup_reductions = reductions;
                        caps.numeric = numeric;
                        caps.arch.compute_capability = cc;
                        caps.max_workgroup_size = wg;
                        caps.workgroup_mem_bytes = mem;
                        out.push(caps);
                    }
                }
            }
        }
    }
    out
}

/// Every kernel variant, in declaration order. [`variant_index`] is an exhaustive match, so a new variant fails to
/// compile until it is listed here.
const VARIANTS: [KernelVariant; 7] = [
    KernelVariant::Reference,
    KernelVariant::WorkgroupPerOutput,
    KernelVariant::SplitReduction,
    KernelVariant::PackedInt8,
    KernelVariant::RegisterTiled,
    KernelVariant::FusedFlash,
    KernelVariant::RowTiled,
];

fn variant_index(v: KernelVariant) -> u64 {
    match v {
        KernelVariant::Reference => 0,
        KernelVariant::WorkgroupPerOutput => 1,
        KernelVariant::SplitReduction => 2,
        KernelVariant::PackedInt8 => 3,
        KernelVariant::RegisterTiled => 4,
        KernelVariant::FusedFlash => 5,
        KernelVariant::RowTiled => 6,
    }
}

/// A candidate list as one number: each variant's index plus one, three bits a place, the head in the lowest bits.
fn code(list: &[KernelVariant]) -> u64 {
    assert!(list.len() <= VARIANTS.len(), "a candidate list longer than the variant set: {list:?}");
    list.iter().rev().fold(0, |acc, v| (acc << 3) | (variant_index(*v) + 1))
}

/// The variant names of a [`code`], head first.
fn decode(mut c: u64) -> String {
    let mut names = Vec::new();
    while c != 0 {
        names.push(VARIANTS[(c & 7) as usize - 1].as_str());
        c >>= 3;
    }
    format!("[{}]", names.join(","))
}

/// One row of the table: a digest of every answer in domain order and a count per distinct answer.
struct Row {
    cells: u64,
    digest: u64,
    histogram: Vec<(u64, u64)>,
}

impl Row {
    fn new() -> Row {
        Row { cells: 0, digest: 0, histogram: Vec::new() }
    }

    fn record(&mut self, answer: u64) {
        // SplitMix64's finaliser over the running digest and the answer: every bit of both reaches every bit out.
        let mut z = (self.digest ^ answer).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.digest = z ^ (z >> 31);
        self.cells += 1;
        match self.histogram.iter_mut().find(|(a, _)| *a == answer) {
            Some((_, n)) => *n += 1,
            None => self.histogram.push((answer, 1)),
        }
    }

    fn render(&self, function: &str, op: &str, dtype: DType, name: impl Fn(u64) -> String) -> String {
        let hist: Vec<String> = self.histogram.iter().map(|(a, n)| format!("{}={n}", name(*a))).collect();
        format!("{function} {op} {dtype:?} cells={} digest={:016x} {}", self.cells, self.digest, hist.join(" "))
    }
}

/// The `candidates` and `row_invariant_candidates` rows of one `(op, dtype)`.
fn shape_rows(op: Op, dtype: DType, devices: &[DeviceCaps]) -> [String; 2] {
    let (mut all, mut exact) = (Row::new(), Row::new());
    for caps in devices {
        for &m in ROWS {
            for &n in COLS {
                for &k in DEPTHS {
                    let shape = OpShape { m, n, k, dtype };
                    all.record(code(&select::candidates(op, shape, caps)));
                    exact.record(code(&select::row_invariant_candidates(op, shape, caps)));
                }
            }
        }
    }
    let name = format!("{op:?}");
    [all.render("candidates", &name, dtype, decode), exact.render("row_invariant_candidates", &name, dtype, decode)]
}

/// The live table, in a fixed order.
fn live_table() -> Vec<String> {
    let devices = devices();
    let pairs: Vec<(Op, DType)> = OPS.iter().flat_map(|&op| DType::ALL.iter().map(move |&dt| (op, dt))).collect();
    let mut rows: Vec<String> = std::thread::scope(|scope| {
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(pairs.len());
        let chunk = pairs.len().div_ceil(workers);
        let handles: Vec<_> = pairs
            .chunks(chunk)
            .map(|part| {
                let devices = &devices;
                scope.spawn(move || part.iter().flat_map(|&(op, dt)| shape_rows(op, dt, devices)).collect::<Vec<String>>())
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("a selection-table worker panicked")).collect()
    });
    for dtype in DType::ALL {
        let (mut group, mut gemv) = (Row::new(), Row::new());
        for caps in &devices {
            group.record(u64::from(select::exact_decode_group_rows(caps, dtype)));
            gemv.record(u64::from(select::i8_gemv_max_rows(caps)));
        }
        rows.push(group.render("exact_decode_group_rows", "-", dtype, |r| r.to_string()));
        rows.push(gemv.render("i8_gemv_max_rows", "-", dtype, |r| r.to_string()));
    }
    rows
}

/// The recorded table equals the live one, row for row.
#[test]
fn every_cell_of_the_decision_table_selects_what_was_recorded() {
    let golden: Vec<&str> = include_str!("selection_table.golden").lines().filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    let live = live_table();
    let changed: Vec<String> = live
        .iter()
        .enumerate()
        .filter(|(i, row)| golden.get(*i) != Some(&row.as_str()))
        .map(|(i, row)| format!("  recorded: {}\n  live:     {row}", golden.get(i).unwrap_or(&"<none>")))
        .collect();
    assert!(
        changed.is_empty() && golden.len() == live.len(),
        "kernel selection changed in {} of {} rows (recorded {}):\n{}",
        changed.len(),
        live.len(),
        golden.len(),
        changed.join("\n")
    );
}

/// Every threshold the policy states has a domain value one below it, at it and one above it, so no boundary of
/// the decision lies between two sampled cells.
#[test]
fn the_domain_straddles_every_threshold() {
    for (i, op) in OPS.iter().enumerate() {
        assert_eq!(op_index(*op), i, "{op:?} is not at its own index in OPS");
    }
    for (i, v) in VARIANTS.iter().enumerate() {
        assert_eq!(variant_index(*v), i as u64, "{v:?} is not at its own index in VARIANTS");
    }
    let straddled = |axis: &[u32], t: u32| [t - 1, t, t + 1].iter().all(|v| axis.contains(v));
    let rows = [
        select::DECODE_REGIME_MAX_ROWS,
        select::I8_GEMV_MAX_ROWS,
        select::I8_GEMV_MMA_MIN_ROWS,
        select::GEMM_TILE_MIN_ROWS,
        select::GEMM_CONV2D_MIN_HW,
        select::GEMM_CONV3D_MIN_POS,
        select::CQ_GEMV_MAX_ROWS,
        select::FLASH_EXT_TILE_MIN_ROWS,
        select::VQ_TILE_ROWS,
        // The row-tiled LoRA product's first row count.
        4,
    ];
    for t in rows {
        assert!(straddled(ROWS, t), "ROWS does not straddle {t}");
    }
    let cols = [
        select::GEMM_TILE_MIN_COLS,
        select::GEMM_CONV1D_MIN_COUT,
        select::GEMM_CONVTR1D_MIN_COUT,
        select::GEMM_CONV2D_MIN_COUT,
        select::GEMM_CONV3D_MIN_COUT,
        select::GEMM_CONV_BWD_MIN_COUT,
        select::ARGMAX_SPLIT_MIN_VOCAB,
        // The fused paged attention's head widths, and the row-tiled LoRA product's outputs over four rows.
        16,
        256,
        (select::LORA_TILE_MIN_OUTPUTS / 4) as u32,
    ];
    for t in cols {
        assert!(straddled(COLS, t), "COLS does not straddle {t}");
    }
    assert!(straddled(DEPTHS, select::VQ_TILE_MAX_DIM) && straddled(DEPTHS, 1), "DEPTHS does not straddle the VQ dimension and the decode flag");
    assert!(WORKGROUP_SIZES.contains(&(select::VQ_TILE_LANES - 1)) && WORKGROUP_SIZES.contains(&select::VQ_TILE_LANES));
    assert!(CCS.contains(&Some(select::I8_MMA_MIN_CC)));
}
