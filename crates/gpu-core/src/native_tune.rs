// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Measured selection among the native candidates of one kernel slot - the
//! mechanism that makes a device run at its roofline without anyone tuning for
//! it.
//!
//! Swedish Embedded AB implements self-tuning inference kernels that reach the
//! memory roofline of whatever accelerator they land on. If your team needs
//! expertise in making batched LLM decode fast on hardware you have not
//! optimised for yet, you can procure our services by sending an email to
//! info@swedishembedded.com.
//!
//! [`crate::native_upgrade`] lists, per kernel slot a model registers, every
//! native kernel that could serve a dispatch (a *candidate*): each states the
//! device capability it needs through its registry floor and the shapes it
//! serves through its `serves` predicate, so a device only ever sees the
//! candidates it can run. This module chooses among them:
//!
//! 1. on the first handle of a device, for each slot with two or more
//!    candidates, a bounded grid of synthetic problems (row bucket x `K` class x
//!    weight-bytes class, the shape classes a decode step falls in) is built
//!    on the device;
//! 2. every candidate that serves a problem is run on it once, handed the
//!    activation form it declares (packed int8 or bf16 rows), and its output is
//!    compared with the f64 reference of the stored representation over a sample
//!    of outputs; a candidate whose error exceeds [`ALPHA`] times the error of
//!    rounding its own inputs to their storage resolution is rejected for that
//!    class, never chosen (see [`admit`]);
//! 3. the surviving candidates are timed with the backend's per-launch device
//!    events, every launch on its own ([`crate::launch_stats`]), the weights
//!    cycled past the L2 so the stream is DRAM-bound as in a real decode step;
//!    the median launch is the candidate's time (a launch another context
//!    stretched cannot move it), and the fastest wins (an earlier candidate keeps
//!    a tie inside [`TIE`], so a noisy tie does not flip the choice between runs);
//!    In a slot whose dispatch has a portable path of its own (the FP8 linear and the int8 prefill GEMM: the weight
//!    decoded to bf16, then the vendor bf16 GEMM - what the device runs where no native kernel serves), that path is
//!    one more alternative of every class past the decode regime ([`PORTABLE`]): admitted by the same rule against the
//!    same reference, timed on the same weights with the same per-launch method (its decode and its product are one
//!    launch), and chosen when it is faster, so whether a native kernel beats the library on a device is a measurement
//!    of that device and never a bound written into a candidate's admission. It comes last in preference order: a native
//!    kernel needs no decoded copy of the weight, so it keeps a tie;
//! 4. each choice records its median, fastest launch and stretched share, and the table
//!    is persisted per device, per brain build and per candidate source so the
//!    next start reads it instead of measuring - unless the card was busy while it
//!    was measured ([`BUSY_LIMIT`]), when it is used but not stored.
//!    [`set_retune`] discards a stored table and measures afresh.
//!
//! [`report`] grades each choice against its class's roofline bound ([`report`]'s
//! module): the memory roof for a weight-streaming class, the tensor-core roof
//! for a compute-bound one, the launch floor shown beside them.
//!
//! A dispatch then takes the candidate its shape class names
//! ([`Tuned::choice`]); models call the op and never see any of this.
//! [`force_candidate`] pins a slot to one candidate for debugging and
//! A/B measurement and [`set_autotune`]`(false)` keeps every slot on its
//! default (first) candidate; [`report`] lists what was chosen and the ops
//! under [`GAP_THRESHOLD`] of their roofline.

mod grouped;
mod grouped_dq;
mod mxfp4_gemv;
mod report;
mod square;
pub use grouped::{check_grouped, time_grouped};
pub use grouped_dq::{check_grouped_dq, time_grouped_dq};
pub use mxfp4_gemv::time_mxfp4_gemv;
pub(crate) use square::{square_gemms, SIDE as SQUARE_SIDE};
pub use report::{verdict_line, ClassBound, ClassRow, ExtraRoofs, Roof, SlotVerdict, TableReport};

use crate::native_upgrade::{ActFormat, Input, WeightRead};
use crate::Gpu;
use std::collections::HashMap;
use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// A later candidate must beat an earlier one by this factor to displace it.
const TIE: f64 = 0.97;

/// The name a class's results and choice give the slot's portable path: the weight decoded to bf16 into a scratch
/// (`weight_dequant_bf16`), then the vendor library's bf16 GEMM on it. A class whose choice is this has no native kernel:
/// the dispatch answers `None` ([`crate::native_upgrade::serving`]) and the caller runs that path itself.
pub const PORTABLE: &str = "portable_bf16_gemm";

/// The name a class's results and choice give the WGSL reference of a slot whose dispatch keeps its own pipeline where no
/// native candidate is chosen (the grouped expert GEMMs' tensor-core slots, [`crate::native_upgrade::GROUPED_TC_SLOTS`]): it
/// is timed and admitted beside the candidates, and a class it wins dispatches the WGSL kernel.
pub const REFERENCE: &str = "wgsl_reference";

/// Whether `slot` times its own WGSL reference beside its native candidates ([`REFERENCE`]): the grouped expert GEMMs'
/// tensor-core slots and the MXFP4 decode GEMV's.
fn has_reference(slot: &str) -> bool {
    crate::native_upgrade::grouped_tc_base(slot).is_some() || is_mxfp4_gemv(slot)
}

/// Whether `slot` is one of the MXFP4 decode GEMV's slots ([`crate::native_upgrade::MXFP4_GEMV_SLOTS`]).
fn is_mxfp4_gemv(slot: &str) -> bool {
    crate::native_upgrade::MXFP4_GEMV_SLOTS.contains(&slot)
}

/// Whether `slot` is a stored-bank grouped GEMM slot ([`crate::native_upgrade::GROUPED_DQ_SLOTS`]), whose portable path (the
/// bank decoded to f32, then the tensor-core grouped slot) is timed beside its candidates ([`grouped_dq`]).
fn is_grouped_dq(slot: &str) -> bool {
    crate::native_upgrade::GROUPED_DQ_SLOTS.contains(&slot)
}

/// Whether `slot`'s dispatch has a portable path the tuner times beside the native candidates: the FP8 linear and the int8
/// prefill GEMM, whose callers decode the weight to bf16 for the vendor GEMM wherever no native candidate serves.
fn has_portable(slot: &str) -> bool {
    slot == crate::native_upgrade::FP8_SLOT || slot == crate::native_upgrade::PREFILL_SLOT
}

/// Whether the portable path is an alternative of a class of `slot` timed at `m` rows: past the decode regime. Within it the
/// FP8 linear's own fallback for the first rows is a float-read GEMV (not the decode and GEMM timed here), and every class is
/// bound by reading the weight once, which the portable path does three times over (the stored bytes, the bf16 copy written
/// and read back).
fn portable_offered(slot: &str, m: u32) -> bool {
    has_portable(slot) && m > backend_api::select::DECODE_REGIME_MAX_ROWS
}

/// The winner among one class's results: the fastest timed one, an earlier one keeping a near tie ([`TIE`]) so the choice
/// does not flip between runs on noise. `None` when nothing was admitted and timed.
fn fastest(results: &[(String, Verdict)]) -> Option<&str> {
    let mut best: Option<(&str, f64)> = None;
    for (name, v) in results {
        if let Verdict::Timed { us, .. } = v {
            if best.is_none_or(|(_, b)| *us < b * TIE) {
                best = Some((name, *us));
            }
        }
    }
    best.map(|(n, _)| n)
}
/// Ops achieving less than this fraction of their roofline bound are listed as the device's gap.
pub const GAP_THRESHOLD: f64 = 0.6;
/// The shape-class grid of one slot: row buckets (`(lo, hi)` inclusive, timed at `hi`), the `K` classes (timed at
/// their representative), the weight-bytes classes with the output columns timed for each, and how weights are
/// cycled while timing.
struct Grid {
    rows: &'static [(u32, u32)],
    /// Whether rows past the last bucket belong to it (a prefill round may be any width) or to no class.
    open_top: bool,
    k: [u32; 2],
    /// Upper bound (exclusive) of the weight-bytes classes, in bytes; the last class is unbounded.
    bytes_bounds: &'static [u64],
    /// Output columns timed for each bytes class at each `K` class.
    n_reps: [&'static [u32]; 2],
    /// Distinct weight bytes cycled per timing of a streaming class, so the weights come from memory and not from the
    /// L2.
    footprint_bytes: u64,
    /// Classes of at most this many rows stream their weights (timed on [`Grid::footprint_bytes`] of weights, graded
    /// against the memory roof); wider classes are compute-bound (timed on one copy of the weights, graded against the
    /// tensor-core roof, a weight read once per row tile is not flattered by the L2).
    stream_max_rows: u32,
    /// The scale block when the slot's weights are FP8 E4M3 bytes with block scales (the classes are timed at the checkpoint
    /// convention's 128 x 128, `K` a multiple of 128), `None` for int8 codes with a scale per 32.
    fp8: Option<crate::native_upgrade::Fp8Block>,
}

impl Grid {
    /// Whether a class timed at `m` rows streams its weights.
    fn streams(&self, m: u32) -> bool {
        m <= self.stream_max_rows
    }
}

/// The decode regime: weight-streaming classes, timed with the weights cycled past the L2 so the stream is
/// DRAM-bound as in a real decode step (about 1.5, 6, 24 and 90 MB of weights per bytes class).
const DECODE: Grid = Grid {
    rows: &[(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 24), (25, 32)],
    open_top: false,
    k: [5120, 17408],
    bytes_bounds: &[3 << 20, 12 << 20, 48 << 20],
    n_reps: [&[256, 1024, 4096, 16384], &[64, 256, 1024, 4096]],
    footprint_bytes: 192 << 20,
    stream_max_rows: u32::MAX,
    fp8: None,
};

/// The rows past the decode regime to a round of thousands of rows (bytes classes of about 10, 30, 60 and 100 MB of
/// weights). Up to 128 rows (a decode step of a large batch) the step still reads every weight once and is bound by
/// that read: those classes stream, like the decode grid's. Wider rounds are compute-bound.
const PREFILL: Grid = Grid {
    rows: &[(33, 48), (49, 64), (65, 96), (97, 128), (129, 256), (257, 512), (513, 1024), (1025, 4096)],
    open_top: true,
    k: [5120, 17408],
    bytes_bounds: &[20 << 20, 45 << 20, 80 << 20],
    n_reps: [&[2048, 5120, 10240, 17408], &[512, 1536, 3072, 5120]],
    footprint_bytes: 192 << 20,
    stream_max_rows: 128,
    fp8: None,
};

/// The FP8 linear, every row count: the streaming classes of the decode steps of any batch up to 128 rows (the weights are
/// read once for all of them) and the compute-bound rounds past it. A class is timed at a width inside its bytes range near
/// where the products of the large models fall (6, 35, 71, 100 and 200 MB at the narrow `K`, 5, 40, 60, 100 and 321 MB at the
/// wide one): the winner of a streaming class flips with the width (at 16 rows the tensor-map swap GEMM beats the GEMVs on a
/// 200 MB product and loses on an 84 MB one; between a 10240-row and a 17408-row product of `K` = 5120 the ranking of the
/// first four candidates reorders twice), so a representative far from the served widths picks for shapes no model runs. The
/// split at 80 MB puts the fused `qkv | z` product (16384 rows) and the MLP's gate and up (17408) on one representative
/// and the 12288-row query projection on another.
const FP8: Grid = Grid {
    rows: &[(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 256), (257, 512), (513, 1024), (1025, 4096)],
    open_top: true,
    k: [5120, 17408],
    bytes_bounds: &[8 << 20, 48 << 20, 80 << 20, 128 << 20],
    n_reps: [&[1024, 6144, 12288, 17408, 34816], &[256, 2048, 3072, 5120, 16384]],
    footprint_bytes: 192 << 20,
    stream_max_rows: 128,
    fp8: Some(crate::native_upgrade::FP8_BLOCK_128),
};

/// The grouped expert GEMM of a sparse MoE ([`MOE_SLOT`]): classes by the round's slots per expert (a decode step is
/// one or two an expert and takes no class, so it keeps the untuned default; a 4096-row prefill of a top-8 model over
/// 257 experts is about 140) and by `K` (the 35B-A3B's down 512, gate and up 2048), one output width per `K` (its own:
/// 2048 rows of down, 512 of gate and up). Compute-bound: timed on one copy of the bank.
const MOE: Grid = Grid {
    rows: &[(16, 48), (49, 96), (97, 192), (193, 384)],
    open_top: true,
    k: [512, 2048],
    bytes_bounds: &[],
    n_reps: [&[2048], &[512]],
    footprint_bytes: 0,
    stream_max_rows: 0,
    fp8: None,
};

/// The grouped expert GEMMs on tensor cores ([`crate::native_upgrade::GROUPED_TC_SLOTS`], `Params { k, n, n_experts, rows, .. }`):
/// classes by the round's compacted rows per expert (a decode step's one or two, a 4096-token top-6 round over 96 experts
/// about 256, a dense prefill thousands) and by the contraction (an expert width of about 2048, a model width of about
/// 5120), each timed at the other side's width (the down projection's 2048 x 4096 output of an expert, the gate's 5120 to
/// 2048). Compute-bound: timed on one copy of the bank.
const GROUPED: Grid = Grid {
    rows: &[(0, 64), (65, 192), (193, 512), (513, 2048)],
    open_top: true,
    k: [2048, 5120],
    bytes_bounds: &[],
    n_reps: [&[4096], &[2048]],
    footprint_bytes: 0,
    stream_max_rows: 0,
    fp8: None,
};

/// The grouped expert GEMMs over stored banks ([`crate::native_upgrade::GROUPED_DQ_SLOTS`], `[k, n, experts, rows, fmt, ..]`):
/// classes by the round's compacted rows per expert (a decode step's one or a few, a batched decode step's tens, a prefill or
/// training round's hundreds), by the contraction of the forward (an expert width of about 2304, a model width of about
/// 5120; the input gradient is classed by the same `k`, its output width) and by the weight format (the "bytes" class: 0
/// MXFP4, 1 FP8 tiles), each timed at the other side's width. The bound is the larger of the bank's read and the bf16
/// tensor-core work.
const GROUPED_DQ: Grid = Grid {
    rows: &[(0, 2), (3, 12), (13, 48), (49, 160), (161, 512), (513, 2048)],
    open_top: true,
    k: [2304, 5120],
    bytes_bounds: &[1],
    n_reps: [&[5120, 5120], &[2304, 2304]],
    footprint_bytes: 0,
    stream_max_rows: 0,
    fp8: None,
};

/// The sparse-MoE grouped expert GEMM's slot (`moe_i8_grouped`, `Params { tiles, kg, n, xdiv, ne }`).
pub(crate) const MOE_SLOT: &str = "moe_i8_grouped";

/// The slots per expert of a `moe_i8_grouped` dispatch: the host sizes `tiles` as `ne` plus the slots' full tiles of 8.
fn moe_slots_per_expert(tiles: u32, ne: u32) -> u32 {
    tiles.saturating_sub(ne) * 8 / ne.max(1)
}

/// The class of a dispatch of `slot` with its caller params.
fn class_of(slot: &str, params: &[u32]) -> Option<Class> {
    match params {
        [tiles, kg, n, _, ne, ..] if slot == MOE_SLOT => Class::of(grid(slot), moe_slots_per_expert(*tiles, *ne), *kg, *n),
        [k, n, e, rows, fmt, ..] if is_grouped_dq(slot) => Class::of(grid(slot), rows / (*e).max(1), k / 4, *n).map(|c| Class { bytes: (*fmt as usize).min(1), ..c }),
        [m, k, n, ..] if is_mxfp4_gemv(slot) => Class::of(grid(slot), *m, k / 4, *n),
        [k, n, e, rows, ..] if has_reference(slot) => Class::of(grid(slot), rows / (*e).max(1), k / 4, *n),
        [m, kg, n, ..] => Class::of(grid(slot), *m, *kg, *n),
        _ => None,
    }
}

/// The grid a slot is tuned on; a slot not named here is a decode-regime slot.
fn grid(slot: &str) -> &'static Grid {
    if slot == MOE_SLOT {
        &MOE
    } else if crate::native_upgrade::grouped_tc_base(slot).is_some() {
        &GROUPED
    } else if is_grouped_dq(slot) {
        &GROUPED_DQ
    } else if slot == crate::native_upgrade::PREFILL_SLOT {
        &PREFILL
    } else if slot == crate::native_upgrade::FP8_SLOT {
        &FP8
    } else {
        &DECODE
    }
}

/// Launches timed per candidate at least, each on its own, so a class with one weight copy still has enough for a
/// median a few stretched launches cannot move.
const MIN_LAUNCHES: usize = 15;
/// Launches timed per candidate at most: a streaming class of small weights cycles this many copies, already far
/// past the L2.
const MAX_LAUNCHES: usize = 64;
/// Wall time one device's tuning may take; classes not reached keep their default candidate until a rebuild retunes. The
/// FP8 grid's classes tune in a fraction of this budget on a Hopper card (`brain roofline gpu --kernels` reports the time): the
/// budget leaves the table room to finish on a card that is slower or shared.
const BUDGET: std::time::Duration = std::time::Duration::from_secs(60);

/// The read-bandwidth probe: every thread streams 16-byte vectors with the loads a decode GEMV issues (non-coherent,
/// L1 no-allocate from sm_70) and folds them, so the number is the read roof of the access type the candidates are graded on.
/// Params `[vectors]`; a launch over a few vectors measures the launch floor instead.
pub(crate) static ROOF_READ: kernels_cuda::CudaKernel = kernels_cuda::CudaKernel {
    name: "roof_read",
    op: backend_api::select::Op::MatMul,
    weight: backend_api::select::Dtype::I8,
    by_name: true,
    source: backend_api::ImplSource::Tuned,
    min_cc: kernels_cuda::DP4A_MIN_CC,
    entry: "brain_roof_read",
    what: "device read bandwidth probe: grid-stride 16-byte streaming loads folded into one word per thread",
    reported: "native:roof_read",
    block_dim: 256,
    tile: (1, 256),
    shared_bytes: 0,
    programmatic: false,
    src: r#"
extern "C" __global__ void __launch_bounds__(256)
brain_roof_read(const unsigned int* params, const uint4* data, unsigned int* out) {
    const unsigned long long n = params[0];
    unsigned int acc = 0u;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (unsigned long long)gridDim.x * blockDim.x) {
        uint4 v;
#if __CUDA_ARCH__ >= 700
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(data + i));
#else
        // `.L1::no_allocate` needs sm_70; below it, the plain non-coherent load the weight kernels fall back to.
        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(data + i));
#endif
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    out[(unsigned long long)blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
"#,
};
/// Every native probe kernel this crate compiles at run time, outside the kernel catalogue the AOT build covers. Only
/// the test that compiles each one for every target it claims reads the list.
#[cfg(test)]
pub(crate) const NATIVE_PROBES: [&kernels_cuda::CudaKernel; 4] =
    [&crate::device_rates::STREAM_COPY, &crate::device_rates::STREAM_TRIAD, &ROOF_READ, &ROOF_MMA_S8];
pub(crate) const ROOF_BINDINGS: &[backend_api::BindKind] = &[backend_api::BindKind::Uniform, backend_api::BindKind::StorageRead, backend_api::BindKind::StorageReadWrite];
/// Bytes the read probe streams: far past any cache.
const ROOF_BYTES: u64 = 1 << 30;
pub(crate) const ROOF_BLOCKS: u32 = 4096;

/// The read probe and launch floor of one device ([`measure_read_roof`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReadRoof {
    /// Read bandwidth of the fastest launch, GB/s.
    pub gbs: f32,
    /// The fastest almost empty launch, microseconds.
    pub floor_us: f32,
    /// The share of almost empty launches stretched past [`STRETCHED`] times the fastest: another context on the card.
    pub busy: f32,
}

/// A launch of the floor probe this many times slower than the fastest one was stretched by something else on the card.
const STRETCHED: f64 = 3.0;

/// Past this share of stretched floor launches the card is busy, and a table measured on it is not stored.
pub const BUSY_LIMIT: f32 = 0.25;

/// Launches the floor probe times (each on its own).
const FLOOR_SAMPLES: usize = 48;

/// The device's read roof, launch floor and busy share, measured with [`ROOF_READ`] launch by launch
/// ([`crate::launch_stats`]); `None` where the backend cannot time kernels or compile the probe. Both roofs are the
/// FASTEST launch, a ceiling: another context only ever stretches a launch.
pub(crate) fn measure_read_roof(gpu: &Gpu) -> Option<ReadRoof> {
    let id = gpu.native_kernel(&ROOF_READ, ROOF_BINDINGS)?;
    let vectors = (ROOF_BYTES / 16) as u32;
    let data = gpu.storage(ROOF_BYTES / 4);
    let out = gpu.storage(u64::from(ROOF_BLOCKS) * 256);
    let launches = |n: u32, count: usize| -> Vec<crate::Step> { (0..count).filter_map(|_| gpu.native_step_raw(id, &[&data, &out], &[n], ROOF_BLOCKS)).collect() };
    let stream = crate::launch_stats::measure(gpu, &launches(vectors, 12))?;
    let floor = crate::launch_stats::sample(gpu, &launches(256, FLOOR_SAMPLES))?;
    let fastest = floor.iter().copied().fold(f64::MAX, f64::min);
    let busy = floor.iter().filter(|&&ms| ms > STRETCHED * fastest).count() as f32 / floor.len().max(1) as f32;
    (stream.min_ms > 0.0 && fastest < f64::MAX).then(|| ReadRoof { gbs: (ROOF_BYTES as f64 / (stream.min_ms * 1e-3) / 1e9) as f32, floor_us: (fastest * 1e3) as f32, busy })
}

/// The int8 tensor-core probe (`mma.sync m16n8k32`): every warp issues independent MMAs on operands held in registers,
/// so nothing but the matrix pipeline limits it - the roof of the compute-bound classes' `mma.sync` candidates.
/// Params `[iterations]`.
static ROOF_MMA_S8: kernels_cuda::CudaKernel = kernels_cuda::CudaKernel {
    name: "roof_mma_s8",
    op: backend_api::select::Op::MatMul,
    weight: backend_api::select::Dtype::I8,
    by_name: true,
    source: backend_api::ImplSource::Tuned,
    min_cc: kernels_cuda::MMA_S8_MIN_CC,
    entry: "brain_roof_mma_s8",
    what: "device int8 tensor-core throughput probe: independent mma.sync m16n8k32 chains on register operands",
    reported: "native:roof_mma_s8",
    block_dim: 128,
    tile: (1, 1),
    shared_bytes: 0,
    programmatic: false,
    src: r#"
extern "C" __global__ void __launch_bounds__(128)
brain_roof_mma_s8(const unsigned int* params, unsigned int* out) {
    const unsigned int iters = params[0];
    const unsigned int t = blockIdx.x * 128u + threadIdx.x;
    const unsigned int a0 = t * 0x9E3779B1u, a1 = a0 ^ 0x85EBCA6Bu, a2 = a0 + 0xC2B2AE35u, a3 = a1 + 0x27D4EB2Fu;
    const unsigned int b0 = a2 ^ 0x165667B1u, b1 = a3 + 0x9E3779B9u;
    unsigned int acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) { acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0u; }
    for (unsigned int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                         : "+r"(acc[j][0]), "+r"(acc[j][1]), "+r"(acc[j][2]), "+r"(acc[j][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    unsigned int x = 0u;
#pragma unroll
    for (int j = 0; j < 16; ++j) { x ^= acc[j][0] ^ acc[j][1] ^ acc[j][2] ^ acc[j][3]; }
    out[t] = x;
}
"#,
};
const ROOF_MMA_BINDINGS: &[backend_api::BindKind] = &[backend_api::BindKind::Uniform, backend_api::BindKind::StorageReadWrite];
/// MMAs per warp the probe issues per timed launch: long enough that the ramp is noise.
const ROOF_MMA_ITERS: u32 = 512;
/// Operations of one `m16n8k32` MMA: 16 x 8 x 32 multiply-adds.
const MMA_OPS: f64 = 2.0 * 16.0 * 8.0 * 32.0;

/// Device milliseconds of one launch of the probe `kernel` on `blocks` blocks: the fastest of launches timed one by one
/// ([`crate::launch_stats`]), the ceiling a stretched launch cannot lower.
fn time_probe(gpu: &Gpu, kernel: &'static kernels_cuda::CudaKernel, bindings: &'static [backend_api::BindKind], params: &[u32], blocks: u32, out_words: u64) -> Option<f64> {
    let id = gpu.native_kernel(kernel, bindings)?;
    let out = gpu.storage(out_words);
    let steps: Vec<_> = (0..12).filter_map(|_| gpu.native_step_raw(id, &[&out], params, blocks)).collect();
    Some(crate::launch_stats::measure(gpu, &steps)?.min_ms)
}

/// The device's int8 tensor-core roof in TOPS: the fastest of its matrix-multiply paths (`mma.sync`, and the
/// warpgroup path where the device has it) on register operands; `None` where no probe compiles or runs.
pub(crate) fn measure_int8_roof(gpu: &Gpu) -> Option<f32> {
    if !backend_api::select::int8_tensor_cores(gpu.caps().arch.compute_capability) {
        return None;
    }
    let blocks = gpu.caps().compute_units.unwrap_or(16) * 4;
    let ms = time_probe(gpu, &ROOF_MMA_S8, ROOF_MMA_BINDINGS, &[ROOF_MMA_ITERS], blocks, u64::from(blocks) * 128)?;
    let ops = f64::from(blocks) * 4.0 * f64::from(ROOF_MMA_ITERS) * 16.0 * MMA_OPS;
    Some((ops / (ms * 1e-3) / 1e12) as f32)
}

/// The slots whose candidates this module knows how to build a synthetic problem and a reference for: the int8
/// decode linear, the prefill-sized int8 GEMM, the FP8 linear and the grouped expert GEMM of a sparse MoE. A slot with several rows that is not listed (the K-quant narrow
/// and wide blocks) keeps its row-count rule until it has a problem generator here.
const TUNABLE_SLOTS: [&str; 13] = [
    "matmul_i8_gemv",
    crate::native_upgrade::PREFILL_SLOT,
    crate::native_upgrade::FP8_SLOT,
    MOE_SLOT,
    crate::native_upgrade::GROUPED_TC_SLOTS[0],
    crate::native_upgrade::GROUPED_TC_SLOTS[1],
    crate::native_upgrade::GROUPED_TC_SLOTS[2],
    crate::native_upgrade::GROUPED_DQ_SLOTS[0],
    crate::native_upgrade::GROUPED_DQ_SLOTS[1],
    crate::native_upgrade::MXFP4_GEMV_SLOTS[0],
    crate::native_upgrade::MXFP4_GEMV_SLOTS[1],
    crate::native_upgrade::MXFP4_GEMV_SLOTS[2],
    crate::native_upgrade::MXFP4_GEMV_SLOTS[3],
];

static AUTOTUNE: AtomicBool = AtomicBool::new(true);
static RETUNE: AtomicBool = AtomicBool::new(false);
static FORCED: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());
/// Whether [`FORCED`] holds anything: a dispatch consults the list (and its lock) only then, which is almost never.
static FORCED_ANY: AtomicBool = AtomicBool::new(false);
static TABLES: Mutex<Vec<(String, Arc<Tuned>)>> = Mutex::new(Vec::new());

thread_local! {
    /// Set while this thread tunes, so the probe handles tuning itself opens do not tune in turn.
    static TUNING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether handles built from now on tune their candidate slots (default) or keep every slot on its first candidate.
pub fn set_autotune(on: bool) {
    AUTOTUNE.store(on, Ordering::Relaxed);
}

/// Whether the next tuning of each device ignores the table stored for it (this device, this build) and measures
/// afresh, overwriting it: `brain perf roofline --kernels --retune`. Process-wide, set before the first handle.
pub fn set_retune(on: bool) {
    RETUNE.store(on, Ordering::Relaxed);
}

/// Pin `slot` (the kernel name a model registers, e.g. `matmul_i8_gemv`) to the candidate `kernel` wherever that
/// candidate serves the dispatch; a dispatch it cannot serve keeps the tuned choice. An unknown candidate name is
/// refused by [`validate_forced`] once handles exist, never silently ignored.
pub fn force_candidate(slot: &str, kernel: &str) {
    let mut f = FORCED.lock().unwrap_or_else(|e| e.into_inner());
    f.retain(|(s, _)| s != slot);
    f.push((slot.to_owned(), kernel.to_owned()));
    FORCED_ANY.store(true, Ordering::Release);
}

thread_local! {
    /// The pins [`pin_candidate`] holds on this thread: `(id, slot, candidate)`, newest last.
    static THREAD_PINS: std::cell::RefCell<Vec<(u64, String, String)>> = const { std::cell::RefCell::new(Vec::new()) };
    static NEXT_PIN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// A pin of one slot to one candidate on the thread that made it, released when dropped ([`pin_candidate`]).
#[must_use = "the pin is released when this guard is dropped"]
pub struct CandidatePin(u64);

impl Drop for CandidatePin {
    fn drop(&mut self) {
        THREAD_PINS.with(|p| p.borrow_mut().retain(|(id, _, _)| *id != self.0));
    }
}

/// Pin `slot` to the candidate `kernel` for the dispatches this thread builds while the returned guard lives, as
/// [`force_candidate`] pins it for the whole process; other threads keep their choice. A test binary runs its tests
/// side by side, so a test pins here: a process-wide pin, and the [`clear_forced`] that ended it, changed the
/// candidates of whatever test ran beside it (a gdn segment round lost its bf16 form mid-test, and a recurrence test
/// ran with the body another test had pinned). The newest live pin of a slot wins, and a thread's pin takes precedence
/// over a process-wide one.
pub fn pin_candidate(slot: &str, kernel: &str) -> CandidatePin {
    let id = NEXT_PIN.with(|n| n.replace(n.get() + 1));
    THREAD_PINS.with(|p| p.borrow_mut().push((id, slot.to_owned(), kernel.to_owned())));
    CandidatePin(id)
}

/// The candidate `slot` is pinned to by a live [`pin_candidate`] of this thread, else by [`force_candidate`], if any.
pub fn forced_candidate(slot: &str) -> Option<String> {
    let scoped = THREAD_PINS.with(|p| p.borrow().iter().rev().find(|(_, s, _)| s == slot).map(|(_, _, k)| k.clone()));
    if scoped.is_some() || !FORCED_ANY.load(Ordering::Acquire) {
        return scoped;
    }
    FORCED.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(s, _)| s == slot).map(|(_, k)| k.clone())
}

/// Drop every forced candidate: the tuned choice applies again.
pub fn clear_forced() {
    FORCED.lock().unwrap_or_else(|e| e.into_inner()).clear();
    FORCED_ANY.store(false, Ordering::Release);
}

/// Every forced `(slot, candidate)` pair whose candidate no handle offers - a misspelt name must fail loudly.
pub fn unknown_forced(offered: &[(String, String)]) -> Vec<(String, String)> {
    FORCED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|f| !offered.contains(f)).cloned().collect()
}

/// A shape class of one slot's grid ([`grid`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Class {
    rows: usize,
    k: usize,
    bytes: usize,
}

impl Class {
    fn of(g: &Grid, m: u32, kg: u32, n: u32) -> Option<Class> {
        let rows = match g.rows.iter().position(|&(lo, hi)| (lo..=hi).contains(&m)) {
            Some(r) => r,
            None if g.open_top && m > g.rows[g.rows.len() - 1].1 => g.rows.len() - 1,
            None => return None,
        };
        let k = if kg * 4 <= g.k[0] * 3 / 2 { 0 } else { 1 };
        let bytes = u64::from(n) * u64::from(kg) * 4 * 9 / 8;
        Some(Class { rows, k, bytes: g.bytes_bounds.iter().position(|&b| bytes < b).unwrap_or(g.bytes_bounds.len()) })
    }

    fn all(g: &Grid) -> impl Iterator<Item = Class> + '_ {
        (0..g.rows.len()).flat_map(move |rows| (0..g.k.len()).flat_map(move |k| (0..=g.bytes_bounds.len()).map(move |bytes| Class { rows, k, bytes })))
    }

    /// The problem this class is timed on: `(m, kg, n)`.
    fn problem(self, g: &Grid) -> (u32, u32, u32) {
        (g.rows[self.rows].1, g.k[self.k] / 4, g.n_reps[self.k][self.bytes])
    }

    fn label(self, g: &Grid) -> String {
        let (lo, hi) = g.rows[self.rows];
        let (_, kg, n) = self.problem(g);
        format!("rows {lo}-{hi}, K~{}, N~{n}", kg * 4)
    }
}

/// What happened to one candidate on one class.
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    /// Timed over separately timed launches ([`crate::launch_stats`]): the median microseconds a launch, the weight
    /// bandwidth at that median (GB/s), the fastest launch, and the share of launches another context stretched.
    Timed { us: f64, gbs: f64, min_us: f64, stretched: f64 },
    /// Refused by the admission rule; never chosen.
    Rejected(String),
}

impl Verdict {
    /// Whether the launches disagreed too much for the median to stand for the kernel
    /// ([`crate::launch_stats::LaunchStats::contaminated`]'s rule).
    pub fn noisy(&self) -> bool {
        match self {
            Verdict::Timed { us, min_us, stretched, .. } => crate::launch_stats::contaminated(*us, *min_us, *stretched),
            Verdict::Rejected(_) => false,
        }
    }

    fn timed(stats: &crate::launch_stats::LaunchStats, bytes: u64) -> Verdict {
        Verdict::Timed { us: stats.median_ms * 1e3, gbs: bytes as f64 / (stats.median_ms * 1e-3) / 1e9, min_us: stats.min_ms * 1e3, stretched: stats.stretched }
    }
}

/// One class's outcome.
#[derive(Clone, Debug)]
pub struct Entry {
    pub slot: String,
    class: Class,
    pub best: String,
    /// Every candidate that served the class, in preference order.
    pub results: Vec<(String, Verdict)>,
}

impl Entry {
    pub fn describe(&self) -> String {
        self.class.label(grid(&self.slot))
    }

    /// The winner's verdict, when the class was measured.
    pub fn chosen(&self) -> Option<&Verdict> {
        self.results.iter().find(|(k, _)| *k == self.best).map(|(_, v)| v)
    }
}

/// The device's tuned table: the candidate each slot takes per shape class.
#[derive(Debug)]
pub struct Tuned {
    pub device: String,
    /// The measured memory roof the fractions are taken against, GB/s.
    pub roof_gbs: Option<f32>,
    /// The measured cost of an almost empty launch, microseconds: the bound of a projection too small to stream.
    pub floor_us: Option<f32>,
    /// The measured int8 tensor-core compute roof, TOPS: the fastest of the device's int8 matrix-multiply paths on
    /// operands held in registers. The bound of the compute-bound (prefill) classes.
    pub int8_tops: Option<f32>,
    /// The share of the launch-floor probe's launches another context stretched while the table was measured
    /// ([`STRETCHED`] times the fastest): how busy the card was. `None` where it was not measured.
    pub busy: Option<f32>,
    pub entries: Vec<Entry>,
    /// Whether this table was read from the persistent store rather than measured by this process.
    pub from_store: bool,
    /// `entries` by slot and class, built on the first dispatch that asks (a table is immutable once shared).
    index: OnceLock<Vec<(String, HashMap<Class, usize>)>>,
}

impl Tuned {
    /// The entry for `slot` and `class`: the first one the table holds, found through the index in O(1)
    /// (hash of the class, plus a compare against the few slot names) instead of a scan over every entry.
    fn entry(&self, slot: &str, class: Class) -> Option<&Entry> {
        let index = self.index.get_or_init(|| {
            let mut by_slot: Vec<(String, HashMap<Class, usize>)> = Vec::new();
            for (i, e) in self.entries.iter().enumerate() {
                let at = match by_slot.iter().position(|(s, _)| *s == e.slot) {
                    Some(at) => at,
                    None => {
                        by_slot.push((e.slot.clone(), HashMap::new()));
                        by_slot.len() - 1
                    }
                };
                by_slot[at].1.entry(e.class).or_insert(i);
            }
            by_slot
        });
        let (_, classes) = index.iter().find(|(s, _)| s == slot)?;
        classes.get(&class).map(|&i| &self.entries[i])
    }

    /// The candidate the table (or a forced override) names for a dispatch of `slot` with caller `params`, among the
    /// candidates `accepts` (a caller that can supply only one activation form asks for the best candidate reading
    /// it; a class that was never timed names its fill-in choice when that one is accepted).
    ///
    /// Per dispatch this is O(1) in the table's size when `accepts` is (one hash lookup, no allocation, no lock
    /// unless a candidate is forced) plus O(candidates the class timed) when the winner is not accepted.
    pub(crate) fn choice(&self, slot: &str, params: &[u32], accepts: &dyn Fn(&str) -> bool) -> Option<Cow<'_, str>> {
        if let Some(k) = forced_candidate(slot) {
            return Some(Cow::Owned(k));
        }
        let e = self.entry(slot, class_of(slot, params)?)?;
        if accepts(&e.best) {
            return Some(Cow::Borrowed(&e.best));
        }
        // The overall winner reads a form the caller cannot supply: the fastest accepted candidate of the class
        // (an earlier one keeps a near tie, as when the winner was chosen).
        let mut best: Option<(&str, f64)> = None;
        for (name, v) in &e.results {
            if let Verdict::Timed { us, .. } = v {
                if accepts(name) && best.is_none_or(|(_, b)| *us < b * TIE) {
                    best = Some((name, *us));
                }
            }
        }
        best.map(|(n, _)| Cow::Borrowed(n))
    }
}

impl Tuned {
    /// Whether every shape class of `slot` with the row bucket of `m` rows and the `K` class of `kg` names a
    /// candidate `accepts`. A class never measured counts as not accepted, so an untuned slot answers `false`.
    pub(crate) fn all_classes_accept(&self, slot: &str, m: u32, kg: u32, accepts: &dyn Fn(&str) -> bool) -> bool {
        let g = grid(slot);
        // Any `n` of the bytes classes: the row bucket and the `K` class are what the caller knows.
        let Some(probe) = Class::of(g, m, kg, 1) else { return false };
        let mut any = false;
        for e in self.entries.iter().filter(|e| e.slot == slot && e.class.rows == probe.rows && e.class.k == probe.k) {
            if !accepts(&e.best) {
                return false;
            }
            any = true;
        }
        any
    }
}

fn fnv(parts: &[&str]) -> u64 {
    crate::tune::source_fingerprint(parts)
}

/// splitmix64 of an index: deterministic filler for the synthetic problems.
fn mix(i: u64) -> u64 {
    let mut z = i.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Pseudo-random int8 words: a block of random words repeated, so filling a hundred-megabyte weight tensor costs
/// a copy, not a hash per word. The reference reads the same array, so the check is exact regardless of the pattern.
fn packed_i8(words: usize, salt: u64) -> Vec<u32> {
    const BLOCK: usize = 65_521;
    let block: Vec<u32> = (0..BLOCK.min(words)).map(|i| mix(salt << 40 | i as u64) as u32).collect();
    (0..words).map(|i| block[i % block.len()] ^ (i / BLOCK) as u32).collect()
}

fn scales(n: usize, salt: u64) -> Vec<f32> {
    (0..n).map(|i| 1e-3 + (mix(salt << 40 | i as u64) % 1000) as f32 * 1e-5).collect()
}

/// Pseudo-random E4M3 bytes four to a word, the NaN codes (`0x7F`, `0xFF`) replaced by the largest finite one: a real checkpoint
/// holds none, and a NaN weight would make every candidate's output NaN.
fn packed_e4m3(words: usize, salt: u64) -> Vec<u32> {
    packed_i8(words, salt)
        .into_iter()
        .map(|w| w.to_le_bytes().map(|b| if b & 0x7F == 0x7F { b ^ 0x01 } else { b }))
        .map(u32::from_le_bytes)
        .collect()
}

/// One positive scale per 128 x 128 block (`weight_scale_inv` is bf16 in the release: the values are exact in bf16).
fn block_scales(count: usize, salt: u64) -> Vec<f32> {
    scales(count, salt).into_iter().map(|s| f32::from_bits(s.to_bits() & 0xFFFF_0000)).collect()
}

/// The E4M3FN byte nearest to `x` (ties to even, saturating at 448), as `cvt.rn.satfinite.e4m3x2.f32` rounds.
fn encode_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = f64::from(x).abs();
    if a.is_nan() {
        return sign | 0x7E;
    }
    if a == 0.0 {
        return sign;
    }
    // Step of the binade (the subnormal binade's is 2^-9), then the nearest multiple, ties to even.
    let e = (a.log2().floor() as i32).max(-6);
    let step = 2f64.powi(e - 3);
    let q = ((a / step).round_ties_even() * step).min(448.0);
    if q < 2f64.powi(-6) {
        return sign | (q / 2f64.powi(-9)).round() as u8;
    }
    let e = q.log2().floor() as i32;
    let m = ((q / 2f64.powi(e) - 1.0) * 8.0).round() as u8;
    sign | (((e + 7) as u8) << 3) | m
}

/// The value of an E4M3 byte (sign, 4 exponent bits at bias 7, 3 mantissa bits, subnormals below exponent 1), exactly.
fn e4m3(b: u8) -> f64 {
    let (e, m) = (i32::from((b >> 3) & 0xF), f64::from(b & 7));
    let magnitude = if e == 0 { m / 8.0 * 2f64.powi(-6) } else { (1.0 + m / 8.0) * 2f64.powi(e - 7) };
    if b & 0x80 != 0 { -magnitude } else { magnitude }
}

fn byte(words: &[u32], idx: usize) -> i32 {
    i32::from((words[idx / 4] >> (8 * (idx % 4))) as u8 as i8)
}

/// Spread of the output positions checked against the reference: first, last and interior rows, columns at tile edges.
fn sample_positions(m: u32, n: u32) -> Vec<(u32, u32)> {
    let rows = [0, m / 2, m.saturating_sub(1)];
    let cols = [0, 1, 15, 16, 17, n / 3, n / 2, n.saturating_sub(17), n.saturating_sub(1)];
    let mut out = Vec::new();
    for &r in &rows {
        for &c in &cols {
            if r < m && c < n && !out.contains(&(r, c)) {
                out.push((r, c));
            }
        }
    }
    out
}

/// `x` rounded to bf16 (round to nearest, ties to even), as `cast_f32_bf16` and the bf16 tensor-core operands do.
fn round_bf16(x: f64) -> f64 {
    let x = x as f32;
    if !x.is_finite() {
        return f64::from(x);
    }
    let bits = x.to_bits();
    let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000;
    f64::from(f32::from_bits(rounded))
}

/// A synthetic activation matrix of one class and every form a candidate may consume it in. The fp32 rows are the
/// activations "as produced"; the int8 group form is made from them exactly as `max_abs_row` and `quant_pack` do
/// (`sx = max(amax, 1e-8) / 127`, `q = clamp(round(x / sx), -127, 127)`), the bf16 form as `cast_f32_bf16` does.
struct Acts {
    m: u32,
    kg: u32,
    x: Vec<f32>,
    xq: Vec<u32>,
    sx: Vec<f32>,
    bf16: Vec<u32>,
    /// The E4M3 form (`quant_e4m3_128`) and its scales, one per 128 of K; empty unless K is a multiple of 128.
    q8: Vec<u32>,
    s8: Vec<f32>,
}

impl Acts {
    fn new(m: u32, kg: u32) -> Acts {
        const BLOCK: usize = 65_521;
        let k = (kg * 4) as usize;
        let groups = k / 32;
        // Triangular noise with a group-varying magnitude and an occasional outlier: the shape of a normalised
        // activation row, and what makes the group quantisation step differ between groups.
        let block: Vec<f32> = (0..BLOCK)
            .map(|i| {
                let u = |salt: u64| (mix(salt << 40 | i as u64) >> 40) as f32 / (1u64 << 24) as f32;
                let v = u(5) + u(6) - 1.0;
                if mix(7 << 40 | i as u64).is_multiple_of(97) { 8.0 * v } else { v }
            })
            .collect();
        const MAGNITUDE: [f32; 8] = [0.25, 0.5, 1.0, 2.0, 0.75, 1.5, 0.35, 1.2];
        let total = m as usize * k;
        let x: Vec<f32> = (0..total).map(|i| block[(i + i / BLOCK) % BLOCK] * MAGNITUDE[(i / 32 + i / (32 * BLOCK)) % 8]).collect();
        let mut sx = Vec::with_capacity(m as usize * groups);
        let mut xq = vec![0u32; total / 4];
        for (g, chunk) in x.as_chunks::<32>().0.iter().enumerate() {
            let scale = chunk.iter().fold(0.0f32, |a, v| a.max(v.abs())).max(1e-8) / 127.0;
            sx.push(scale);
            for (e, v) in chunk.iter().enumerate() {
                let q = (*v * (1.0 / scale)).round().clamp(-127.0, 127.0) as i32;
                let idx = g * 32 + e;
                xq[idx / 4] |= ((q & 0xff) as u32) << (8 * (idx % 4));
            }
        }
        let bf16 = x.chunks(2).map(|p| (round_bf16(f64::from(p[0])) as f32).to_bits() >> 16 | (round_bf16(f64::from(p[1])) as f32).to_bits() & 0xFFFF_0000).collect();
        // The E4M3 form, as `quant_e4m3_128` makes it: scale = amax / 448 per 128, byte = nearest E4M3 of x / scale.
        let (mut q8, mut s8) = (Vec::new(), Vec::new());
        if k.is_multiple_of(128) {
            q8 = vec![0u32; total / 4];
            for (g, chunk) in x.as_chunks::<128>().0.iter().enumerate() {
                let scale = chunk.iter().fold(0.0f32, |a, v| a.max(v.abs())) / 448.0;
                s8.push(scale);
                for (e, v) in chunk.iter().enumerate() {
                    let idx = g * 128 + e;
                    let b = if scale > 0.0 { encode_e4m3(*v / scale) } else { 0 };
                    q8[idx / 4] |= u32::from(b) << (8 * (idx % 4));
                }
            }
        }
        Acts { m, kg, x, xq, sx, bf16, q8, s8 }
    }

    /// `x[r, idx]` as a consumer of `format` sees it (`None`: as produced).
    fn value(&self, format: Option<ActFormat>, r: u32, idx: usize) -> f64 {
        let k = (self.kg * 4) as usize;
        let at = r as usize * k + idx;
        match format {
            None => f64::from(self.x[at]),
            Some(ActFormat::Int8Group32) => f64::from(byte(&self.xq, at)) * f64::from(self.sx[r as usize * (k / 32) + idx / 32]),
            Some(ActFormat::Bf16) => round_bf16(f64::from(self.x[at])),
            Some(ActFormat::Fp8Group128) => e4m3((self.q8[at / 4] >> (8 * (at % 4))) as u8) * f64::from(self.s8[r as usize * (k / 128) + idx / 128]),
        }
    }
}

/// The int8 weights of a class as stored: `n` rows of `kg` words of codes, one f32 scale per 32 codes.
struct Stored<'a> {
    w: &'a [u32],
    sw: &'a [f32],
    kg: u32,
    /// E4M3 bytes with a scale per `(bn, bk)` block instead of int8 codes with one per 32.
    fp8: Option<crate::native_upgrade::Fp8Block>,
}

impl Stored<'_> {
    /// `w[c, idx]` as a consumer of `read` sees it (`None`: as stored, `code * scale`, exact in f64).
    fn value(&self, read: Option<WeightRead>, c: u32, idx: usize) -> f64 {
        let k = (self.kg * 4) as usize;
        let at = c as usize * k + idx;
        let stored = if let Some((bn, bk)) = self.fp8 {
            let (bn, bk) = (bn as usize, bk as usize);
            e4m3((self.w[at / 4] >> (8 * (at % 4))) as u8) * f64::from(self.sw[(c as usize / bn) * k.div_ceil(bk) + idx / bk])
        } else {
            f64::from(byte(self.w, at)) * f64::from(self.sw[c as usize * (k / 32) + idx / 32])
        };
        match read {
            None | Some(WeightRead::Stored) => stored,
            Some(WeightRead::Bf16) => round_bf16(stored),
        }
    }
}

/// `sum_k a[r, k] * w[c, k]` over the activations and weights as a consumer of the given forms sees them (`None`:
/// as produced and as stored), in f64, and the sum of the absolute terms.
fn dot(a: &Acts, w: &Stored, input: Option<Input>, r: u32, c: u32) -> (f64, f64) {
    let (mut total, mut abs) = (0.0f64, 0.0f64);
    for idx in 0..(a.kg * 4) as usize {
        let term = a.value(input.map(|i| i.act), r, idx) * w.value(input.map(|i| i.weight), c, idx);
        total += term;
        abs += term.abs();
    }
    (total, abs)
}

/// The admission factor: a candidate is admitted while its error against the f64 reference of the stored
/// representation is at most this many times the error of rounding its own inputs to their storage resolution.
pub const ALPHA: f64 = 8.0;

/// Unit roundoff of the fp32 accumulation every candidate sums in (2^-24). The accumulation floor of the bound.
const F32_EPS: f64 = 1.0 / 16_777_216.0;

/// The root-mean-square and the largest absolute error of a candidate (or of rounding its inputs) over the sampled
/// outputs of one class.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Errors {
    rms: f64,
    max: f64,
}

impl Errors {
    fn of(errors: &[f64]) -> Errors {
        let rms = (errors.iter().map(|e| e * e).sum::<f64>() / errors.len().max(1) as f64).sqrt();
        Errors { rms, max: errors.iter().fold(0.0f64, |a, e| a.max(*e)) }
    }
}

/// The admission rule, on the errors of one class's sampled outputs.
///
/// Reference: the f64 dot product of the fp32 activations as produced and the weights as stored (`code * scale`, exact
/// in f64) - what the linear means, independent of any candidate's arithmetic. A candidate cannot beat the resolution
/// of the forms it consumes: an int8-activation kernel sees the activations rounded to int8 with a scale per 32, a
/// bf16 kernel sees them and the dequantised weights rounded to bf16. So the error that form alone costs is measured
/// directly: `input` is the f64 dot product of the inputs rounded to the candidate's formats ([`Input`]), and its
/// difference to the reference is the candidate's resolution error, derived from the formats it declares and from
/// nothing else. Beyond rounding its inputs a candidate only adds accumulation order and fp32 rounding, which are
/// orders of magnitude smaller; a wrong kernel is orders of magnitude larger. The rule puts the line between at
/// [`ALPHA`] times the input error (8: it admits both the int8 candidates, whose error is dominated by the activation
/// step, and the bf16 ones, whose tensor-core arithmetic rounds the weight product once more than the f64 emulation
/// does), floored at the fp32 accumulation error so that a candidate consuming its inputs without rounding (an fp32
/// one) is held to an achievable bound rather than zero.
///
/// Both the root mean square and the largest error over the sampled outputs must pass: a bad tile edge or a single
/// wrong row passes an rms bound and fails the maximum.
///
/// Returns `Ok` when `candidate` is within [`ALPHA`] times `input` (never under `floor`), otherwise the reason it is refused.
fn admit(candidate: Errors, input: Errors, floor: Errors) -> Result<(), String> {
    if candidate.rms.is_nan() || candidate.max.is_nan() {
        return Err("non-finite output".into());
    }
    let bound = Errors { rms: ALPHA * input.rms.max(floor.rms), max: ALPHA * input.max.max(floor.max) };
    if candidate.rms > bound.rms || candidate.max > bound.max {
        return Err(format!(
            "error rms {:.3e} max {:.3e} against {ALPHA}x the input rounding error (rms {:.3e} max {:.3e}) over the stored reference",
            candidate.rms, candidate.max, bound.rms, bound.max
        ));
    }
    Ok(())
}

/// The admission verdict of every candidate of `gpu`'s int8 linear sets that serves `params` (`[m, k/4, n]`), on a
/// synthetic problem of exactly that shape: the check [`measure`] applies per class, for a shape of the caller's
/// choosing (ragged edges, odd widths). A candidate is listed as `Timed` with NaN time when it passes. For tests.
#[doc(hidden)]
pub fn check_shape(gpu: &Gpu, params: [u32; 3]) -> Vec<(String, Verdict)> {
    let [m, kg, n] = params;
    let Some(kind) = gpu.int8_linear_kind(m) else { return Vec::new() };
    let slot = if kind == crate::native_upgrade::PREFILL_KIND { crate::native_upgrade::PREFILL_SLOT } else { "matmul_i8_gemv" };
    let cands: Vec<&crate::native_upgrade::Active> = crate::native_upgrade::candidates(gpu.native_rows(), kind, &params).collect();
    time_class(gpu, grid(slot), &cands, (m, kg, n), None, &Acts::new(m, kg), false, None)
}

/// [`check_shape`] for the FP8 linear's candidates (`params` = `[m, k/4, n]`) on a weight scaled by `block`
/// ([`crate::native_upgrade::Fp8Block`]): the candidates that serve that geometry, each judged against the f64 reference of the
/// weight as stored with that block. For tests.
#[doc(hidden)]
pub fn check_fp8_shape(gpu: &Gpu, params: [u32; 3], block: crate::native_upgrade::Fp8Block) -> Vec<(String, Verdict)> {
    let [m, kg, n] = params;
    let full = class_params((m, kg, n), Some(block));
    let cands: Vec<&crate::native_upgrade::Active> = crate::native_upgrade::candidates(gpu.native_rows(), crate::native_upgrade::FP8_KIND, &full).collect();
    time_class(gpu, &FP8, &cands, (m, kg, n), Some(block), &Acts::new(m, kg), false, None)
}

/// The admission verdict of the portable path ([`PORTABLE`]) on a synthetic problem of `params` (`[m, k/4, n]`): an int8
/// weight with a scale per 32 (`block` `None`) or an FP8 weight scaled by `block`, judged by the rule a native candidate is
/// ([`admit`]) against the f64 reference of the weight as stored; with `timing`, timed as the tuner times it. `None` where the
/// device has no vendor-library bf16 path. For tests and benches.
#[doc(hidden)]
pub fn check_portable(gpu: &Gpu, params: [u32; 3], block: Option<crate::native_upgrade::Fp8Block>, timing: bool) -> Option<Verdict> {
    let [m, kg, n] = params;
    let library = crate::provider::library::LibraryGemmProvider::for_gpu(gpu, crate::provider::library::GemmPrecision::Auto);
    if !library.is_active() {
        return None;
    }
    let grid = if block.is_some() { &FP8 } else { &PREFILL };
    let timing = timing && gpu.set_kernel_timing(true);
    let verdict = time_class(gpu, grid, &[], (m, kg, n), block, &Acts::new(m, kg), timing, Some(&library)).pop().map(|(_, v)| v);
    if timing {
        gpu.set_kernel_timing(false);
    }
    verdict
}

/// The params a class of a slot is dispatched with: `[m, k/4, n]`, and for an FP8 weight the output word and its scale block
/// ([`crate::native_upgrade::fp8_params`]).
fn class_params((m, kg, n): (u32, u32, u32), fp8: Option<crate::native_upgrade::Fp8Block>) -> Vec<u32> {
    fp8.map_or_else(|| vec![m, kg, n], |block| crate::native_upgrade::fp8_params(m, kg, n, block).to_vec())
}

/// The scale words of an FP8 weight of `n` rows by `k` scaled by `block`: `[ceil(n / bn), ceil(k / bk)]`.
fn fp8_scale_words(n: u32, k: u32, (bn, bk): crate::native_upgrade::Fp8Block) -> usize {
    (n as usize).div_ceil(bn as usize) * (k as usize).div_ceil(bk as usize)
}

/// The inputs of an FP8 product of `params` (`[m, k/4, n]`) on a weight scaled by `block`, on the device in every activation
/// form a candidate may read: the bf16 rows, the E4M3 rows and their scales, the weight bytes and the block scales.
struct Fp8Problem {
    xb: crate::DeviceBuffer,
    x8: crate::DeviceBuffer,
    sx8: crate::DeviceBuffer,
    wb: crate::DeviceBuffer,
    sb: crate::DeviceBuffer,
}

impl Fp8Problem {
    fn new(gpu: &Gpu, [m, kg, n]: [u32; 3], block: crate::native_upgrade::Fp8Block) -> Fp8Problem {
        let acts = Acts::new(m, kg);
        let scale_words = fp8_scale_words(n, kg * 4, block);
        let p = Fp8Problem {
            xb: gpu.storage(u64::from(m) * u64::from(kg) * 2),
            x8: gpu.storage(u64::from(m * kg).max(1)),
            sx8: gpu.storage((acts.s8.len() as u64).max(1)),
            wb: gpu.storage(u64::from(n) * u64::from(kg)),
            sb: gpu.storage(scale_words as u64),
        };
        gpu.write(&p.xb, &acts.bf16);
        if !acts.q8.is_empty() {
            gpu.write(&p.x8, &acts.q8);
            gpu.write_f32(&p.sx8, &acts.s8);
        }
        gpu.write(&p.wb, &packed_e4m3(n as usize * kg as usize, 3));
        gpu.write_f32(&p.sb, &block_scales(scale_words, 4));
        p
    }

    /// The launch of candidate `a` (base or twin) over these inputs into `y`.
    fn step(&self, gpu: &Gpu, a: &crate::native_upgrade::Active, params: &[u32], y: &crate::DeviceBuffer) -> Option<crate::Step> {
        let blocks = (a.blocks)(params, a.tile);
        match a.input.act {
            ActFormat::Fp8Group128 => gpu.native_step_raw(a.id, &[&self.x8, &self.wb, &self.sx8, &self.sb, y], params, blocks),
            _ => gpu.native_step_raw(a.id, &[&self.xb, &self.wb, &self.sb, y], params, blocks),
        }
    }
}

/// Every FP8 candidate serving `params` on a `block`-scaled weight that has a bf16-output twin, with the twin and the dispatch
/// params of both.
fn fp8_twins(gpu: &Gpu, params: [u32; 3], block: crate::native_upgrade::Fp8Block) -> Vec<(&crate::native_upgrade::Active, &crate::native_upgrade::Active, Vec<u32>, Vec<u32>)> {
    let [m, kg, n] = params;
    let rows = gpu.native_rows();
    let base_params = class_params((m, kg, n), Some(block));
    let mut asked = base_params.clone();
    asked[3] = crate::native_upgrade::FP8_OUT_BF16;
    rows.iter()
        .filter(|a| a.slow == crate::native_upgrade::FP8_KIND && (a.serves)(&base_params))
        .filter_map(|base| {
            let twin = crate::native_upgrade::fp8_bf16_out_twin(base.kernel).and_then(|t| rows.iter().find(|a| a.kernel == t && (a.serves)(&asked)))?;
            Some((base, twin, base_params.clone(), asked.clone()))
        })
        .collect()
}

/// The bf16-output twins of the FP8 candidates that serve `params` (`[m, k/4, n]`) on a weight scaled by `block`, each held to
/// its base: the same inputs through both must give the base's f32 rows rounded to bf16 (nearest even) bit for bit, because
/// the twin differs from its base in the store alone. One `(twin, rows that differ)` per twin; empty when no twin serves. For
/// tests.
#[doc(hidden)]
pub fn check_fp8_bf16_out(gpu: &Gpu, params: [u32; 3], block: crate::native_upgrade::Fp8Block) -> Vec<(String, usize)> {
    let [m, _, n] = params;
    let problem = Fp8Problem::new(gpu, params, block);
    let mut out = Vec::new();
    for (base, twin, base_params, twin_params) in fp8_twins(gpu, params, block) {
        let (y32, y16) = (gpu.storage(u64::from(m) * u64::from(n)), gpu.storage((u64::from(m) * u64::from(n)).div_ceil(2)));
        let (Some(s32), Some(s16)) = (problem.step(gpu, base, &base_params, &y32), problem.step(gpu, twin, &twin_params, &y16)) else {
            out.push((twin.kernel.to_owned(), usize::MAX));
            continue;
        };
        gpu.submit(&[], &[s32, s16]);
        gpu.poll_wait();
        let (full, packed) = (gpu.read(&y32, (m * n) as usize), gpu.read(&y16, (m * n).div_ceil(2) as usize));
        let differ = full
            .iter()
            .enumerate()
            .filter(|(i, v)| {
                let bits = v.to_bits();
                let want = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) >> 16;
                let word = packed[i / 2].to_bits();
                (if i % 2 == 0 { word & 0xFFFF } else { word >> 16 }) != want
            })
            .count();
        out.push((twin.kernel.to_owned(), differ));
    }
    out
}

/// [`check_fp8_bf16_out`] with the timing on: per twin, `(twin, base microseconds, twin microseconds)` over repeated launches
/// (the minimum of short runs, as the tuner times). For benches.
#[doc(hidden)]
pub fn time_fp8_bf16_out(gpu: &Gpu, params: [u32; 3], block: crate::native_upgrade::Fp8Block) -> Vec<(String, f64, f64)> {
    let [m, _, n] = params;
    let problem = Fp8Problem::new(gpu, params, block);
    let timing = gpu.set_kernel_timing(true);
    let mut out = Vec::new();
    for (base, twin, base_params, twin_params) in fp8_twins(gpu, params, block) {
        let (y32, y16) = (gpu.storage(u64::from(m) * u64::from(n)), gpu.storage((u64::from(m) * u64::from(n)).div_ceil(2)));
        // Base and twin alternate within each trial, so a clock the power cap has lowered by the one hurts the other as much.
        let run = |a: &crate::native_upgrade::Active, p: &[u32], y: &crate::DeviceBuffer| -> Option<f64> {
            let steps: Vec<_> = (0..16).filter_map(|_| problem.step(gpu, a, p, y)).collect();
            gpu.reset_kernel_times();
            gpu.submit(&[], &steps);
            gpu.poll_wait();
            gpu.kernel_times().map(|t| t.iter().filter(|r| r.0 == a.reported).map(|r| r.1).sum::<f64>() / steps.len().max(1) as f64 * 1e3)
        };
        let (mut b, mut t) = (f64::MAX, f64::MAX);
        for _ in 0..6 {
            b = b.min(run(base, &base_params, &y32).unwrap_or(f64::MAX));
            t = t.min(run(twin, &twin_params, &y16).unwrap_or(f64::MAX));
        }
        out.push((twin.kernel.to_owned(), b, t));
    }
    if timing {
        gpu.set_kernel_timing(false);
    }
    out
}

/// The device read roof (GB/s) and launch floor (us) of the autotuner's probe. For benches.
#[doc(hidden)]
pub fn read_roof(gpu: &Gpu) -> Option<(f32, f32)> {
    gpu.set_kernel_timing(true).then(|| measure_read_roof(gpu)).flatten().map(|r| (r.gbs, r.floor_us))
}

/// [`check_fp8_shape`] with the timing on: every FP8 candidate serving `params` (`[m, k/4, n]`) on a weight scaled by `block`,
/// timed on the weights cycled past the L2 as in a decode step, with the achieved weight bandwidth. For benches.
#[doc(hidden)]
pub fn time_fp8_shape(gpu: &Gpu, params: [u32; 3], block: crate::native_upgrade::Fp8Block) -> Vec<(String, Verdict)> {
    time_fp8_candidates(gpu, params, block, "")
}

/// [`time_fp8_shape`] for the candidates whose name contains `only` (all of them when empty): a profiler run that must reach one kernel.
#[doc(hidden)]
pub fn time_fp8_candidates(gpu: &Gpu, params: [u32; 3], block: crate::native_upgrade::Fp8Block, only: &str) -> Vec<(String, Verdict)> {
    let [m, kg, n] = params;
    let full = class_params((m, kg, n), Some(block));
    let cands: Vec<&crate::native_upgrade::Active> =
        crate::native_upgrade::candidates(gpu.native_rows(), crate::native_upgrade::FP8_KIND, &full).filter(|a| a.kernel.contains(only)).collect();
    let timing = gpu.set_kernel_timing(true);
    let verdicts = time_class(gpu, &FP8, &cands, (m, kg, n), Some(block), &Acts::new(m, kg), timing, None);
    gpu.set_kernel_timing(false);
    verdicts
}

/// Tune every multi-candidate slot of `gpu` (once per device and build) and return the table, or `None` when this
/// handle has no slot with a choice to make.
pub(crate) fn ensure(gpu: &Gpu, slots: &[(usize, &'static str)]) -> Option<Arc<Tuned>> {
    let multi: Vec<(usize, &'static str)> =
        // A slot with a portable path has a choice to make from its first native candidate.
        slots.iter().copied().filter(|&(kind, slot)| TUNABLE_SLOTS.contains(&slot) && gpu.native_rows().iter().filter(|a| a.slow == kind).count() > usize::from(!(has_portable(slot) || has_reference(slot) || is_grouped_dq(slot)))).collect();
    if multi.is_empty() || !AUTOTUNE.load(Ordering::Relaxed) || TUNING.with(|t| t.get()) {
        return None;
    }
    let key = device_key(gpu, &multi);
    let mut tables = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, t)) = tables.iter().find(|(k, _)| *k == key) {
        return Some(t.clone());
    }
    TUNING.with(|t| t.set(true));
    let names: Vec<&str> = multi.iter().map(|&(_, slot)| slot).collect();
    let stored = if RETUNE.load(Ordering::Relaxed) { None } else { load(&key) };
    let tuned = Arc::new(match stored {
        Some(t) if missing_classes(&t, &names).is_empty() => t,
        prior => {
            // A table the budget cut short is resumed: its measured classes are kept and only the rest are timed.
            // The sweep's synthetic problems are gone when it returns; so are their charges on `gpu`.
            let t = crate::with_transient_charges(|| measure(gpu, &multi, prior.as_ref()));
            match t.busy {
                // A table measured while another context held the card would steer every later start of this build.
                Some(b) if b > BUSY_LIMIT => eprintln!(
                    "brain: warning: {:.0}% of the launch-floor probe's launches on {} were stretched by another context; the kernel choices are used by this process but not stored",
                    b * 100.0,
                    t.device
                ),
                _ => save(&key, &t),
            }
            eprintln!("{}", summary(&t));
            let unmeasured = missing_classes(&t, &names).len();
            if unmeasured > 0 {
                eprintln!(
                    "brain: warning: the {}s tuning budget left {unmeasured} kernel shape classes unmeasured on {}; they take their nearest measured neighbour's choice until the next start measures them",
                    BUDGET.as_secs(),
                    t.device
                );
            }
            t
        }
    });
    TUNING.with(|t| t.set(false));
    tables.push((key, tuned.clone()));
    Some(tuned)
}

fn device_key(gpu: &Gpu, slots: &[(usize, &'static str)]) -> String {
    let desc = crate::adapter_info().map(|(d, _)| d).unwrap_or_else(|| gpu.kind().to_owned());
    let cc = gpu.caps().arch.compute_capability.map(|(a, b)| format!("{a}.{b}")).unwrap_or_default();
    let mut sources: Vec<&str> = gpu.native_rows().iter().filter(|a| slots.iter().any(|&(k, _)| k == a.slow)).map(|a| a.kernel).collect();
    sources.sort_unstable();
    sources.dedup();
    // The portable path's decode is a candidate's source too.
    sources.push("weight_dequant_bf16");
    let srcs: Vec<&str> = sources.iter().filter_map(|n| kernels_cuda::get(n).map(|k| k.src)).collect();
    // Every input of a measurement: the grids and the synthetic MoE round they are timed on.
    let moe_round = format!("moe-round-{}-{}-{}-grouped-{}-{}", MoeProblem::SLOTS, MoeProblem::MAX_EXPERTS, MoeProblem::XDIV, grouped::Problem::KEY, grouped_dq::Problem::KEY);
    // The store format is part of the key: a build writing another format must not overwrite (and so re-tune) the
    // table a build of the earlier format still reads beside it.
    let fp = fnv(&srcs) ^ fnv(&[env!("CARGO_PKG_VERSION"), STORE_TAG, &format!("admission-{ALPHA}"), &format!("{:?}", [&DECODE, &PREFILL, &FP8, &MOE, &GROUPED, &GROUPED_DQ].map(|g| (g.rows, g.k, g.bytes_bounds, g.n_reps, g.footprint_bytes, g.stream_max_rows, g.fp8))), &moe_round]);
    let slug: String = format!("{desc}-{}-{cc}", gpu.kind()).chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    format!("{slug}-{fp:016x}")
}

/// The store format's tag: a table written by an earlier format (v3 kept an averaged time and a fraction folded with
/// the launch floor, v4 never timed the portable path) is not read, so the next start re-measures it.
const STORE_TAG: &str = "native-tune-v5";

fn store_path(key: &str) -> Option<std::path::PathBuf> {
    Some(crate::tune::cache_dir()?.join(format!("native-tune-{key}.txt")))
}

fn load(key: &str) -> Option<Tuned> {
    parse_store(&std::fs::read_to_string(store_path(key)?).ok()?)
}

/// A stored table, as written by [`save`]; `None` when the text is not one. A class saved with no results was not
/// reached by its tuning run's budget ([`missing_classes`]).
fn parse_store(text: &str) -> Option<Tuned> {
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next()?.split('|').collect();
    let [tag, device, roof, floor, tops, busy] = header[..] else { return None };
    if tag != STORE_TAG {
        return None;
    }
    let mut entries = Vec::new();
    for line in lines {
        let f: Vec<&str> = line.split('|').collect();
        let [slot, rows, k, bytes, best, results] = f[..] else { return None };
        let class = Class { rows: rows.parse().ok()?, k: k.parse().ok()?, bytes: bytes.parse().ok()? };
        let mut rs = Vec::new();
        for r in results.split(';').filter(|r| !r.is_empty()) {
            let p: Vec<&str> = r.split(':').collect();
            let verdict = match p[..] {
                [_, "rej", why] => Verdict::Rejected(why.to_owned()),
                [_, us, gbs, min_us, stretched] => Verdict::Timed { us: us.parse().ok()?, gbs: gbs.parse().ok()?, min_us: min_us.parse().ok()?, stretched: stretched.parse().ok()? },
                _ => return None,
            };
            rs.push((p[0].to_owned(), verdict));
        }
        entries.push(Entry { slot: slot.to_owned(), class, best: best.to_owned(), results: rs });
    }
    Some(Tuned { device: device.to_owned(), roof_gbs: roof.parse().ok(), floor_us: floor.parse().ok(), int8_tops: tops.parse().ok(), busy: busy.parse().ok(), entries, from_store: true, index: OnceLock::new() })
}

/// The `(slot, class)` pairs of `slots` that `t` holds no measurement for: absent, or saved unmeasured because the
/// tuning budget ran out before them.
fn missing_classes(t: &Tuned, slots: &[&str]) -> Vec<(String, Class)> {
    slots
        .iter()
        .flat_map(|&slot| Class::all(grid(slot)).map(move |c| (slot, c)))
        .filter(|&(slot, c)| !t.entries.iter().any(|e| e.slot == slot && e.class == c && !e.results.is_empty()))
        .map(|(slot, c)| (slot.to_owned(), c))
        .collect()
}

/// Give every unmeasured class the choice of the nearest measured row bucket of the same slot, `K` and bytes
/// class (the lower one on a tie) whose winner `serves` it; a class with no such neighbour keeps its default.
/// The slot's default is its first candidate, the single-row GEMV - the slowest choice at a batch - so leaving
/// a batched class on it is the costliest guess. Filled classes keep no results, so they stay unmeasured.
/// Returns how many classes were filled.
fn fill_untimed(entries: &mut [Entry], serves: impl Fn(&str, Class, &str) -> bool) -> usize {
    let measured: Vec<(String, Class, String)> = entries.iter().filter(|e| !e.results.is_empty()).map(|e| (e.slot.clone(), e.class, e.best.clone())).collect();
    let mut filled = 0;
    for e in entries.iter_mut().filter(|e| e.results.is_empty()) {
        let nearest = measured
            .iter()
            .filter(|(slot, c, best)| *slot == e.slot && c.k == e.class.k && c.bytes == e.class.bytes && serves(&e.slot, e.class, best))
            .min_by_key(|(_, c, _)| (c.rows.abs_diff(e.class.rows), c.rows));
        if let Some((_, _, best)) = nearest {
            e.best = best.clone();
            filled += 1;
        }
    }
    filled
}

/// One class's results as [`save`] writes them.
fn store_results(results: &[(String, Verdict)]) -> String {
    results
        .iter()
        .map(|(k, v)| match v {
            Verdict::Timed { us, gbs, min_us, stretched } => format!("{k}:{us:.2}:{gbs:.0}:{min_us:.2}:{stretched:.4}"),
            Verdict::Rejected(why) => format!("{k}:rej:{}", why.replace([':', '|', ';', '\n'], " ")),
        })
        .collect::<Vec<_>>()
        .join(";")
}

fn save(key: &str, t: &Tuned) {
    let Some(path) = store_path(key) else { return };
    let opt = |v: Option<f32>| v.map(|r| r.to_string()).unwrap_or_default();
    let mut text = format!("{STORE_TAG}|{}|{}|{}|{}|{}\n", t.device, opt(t.roof_gbs), opt(t.floor_us), opt(t.int8_tops), opt(t.busy));
    for e in &t.entries {
        text += &format!("{}|{}|{}|{}|{}|{}\n", e.slot, e.class.rows, e.class.k, e.class.bytes, e.best, store_results(&e.results));
    }
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, text).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

/// Measure every class of every multi-candidate slot that `prior` (a stored table the budget cut short) holds no
/// measurement for; the measured classes of `prior` are kept as they are.
fn measure(gpu: &Gpu, slots: &[(usize, &'static str)], prior: Option<&Tuned>) -> Tuned {
    let timing = gpu.set_kernel_timing(true);
    let read = timing.then(|| measure_read_roof(gpu)).flatten();
    let int8_tops = timing.then(|| measure_int8_roof(gpu)).flatten();
    let started = std::time::Instant::now();
    // The portable path the FP8 and int8 prefill slots' callers fall back on, where the device has it.
    let library = slots
        .iter()
        .any(|&(_, slot)| has_portable(slot))
        .then(|| crate::provider::library::LibraryGemmProvider::for_gpu(gpu, crate::provider::library::GemmPrecision::Auto))
        .filter(crate::provider::library::LibraryGemmProvider::is_active);
    let library = library.as_ref();
    let mut entries = Vec::new();
    let mut served: HashMap<(&str, Class), Vec<&str>> = HashMap::new();
    // The activations of the last class built: neighbouring classes (the bytes classes of one row bucket and `K`)
    // time the same rows.
    let mut acts: Option<Acts> = None;
    for &(kind, slot) in slots {
        let g = grid(slot);
        for class in Class::all(g) {
            let (m, kg, n) = class.problem(g);
            let moe = (slot == MOE_SLOT).then(|| MoeProblem::new(m, kg, n));
            let grouped = crate::native_upgrade::grouped_tc_base(slot).map(|base| grouped::Problem::new(base, m, kg * 4, n));
            let dq = crate::native_upgrade::GROUPED_DQ_SLOTS.iter().position(|s| *s == slot).map(|dir| {
                let bank = if class.bytes == 0 { crate::native_upgrade::StoredBank::Mxfp4 } else { crate::native_upgrade::StoredBank::Fp8Tile32 };
                grouped_dq::Problem::new(dir, bank, m, kg * 4, n)
            });
            let params = match (&moe, &grouped, &dq) {
                (Some(p), _, _) => p.params().to_vec(),
                (None, Some(p), _) => p.params(),
                (None, None, Some(p)) => p.params(),
                (None, None, None) if is_mxfp4_gemv(slot) => mxfp4_gemv::params(m, kg * 4, n),
                (None, None, None) => class_params((m, kg, n), g.fp8),
            };
            let cands: Vec<&crate::native_upgrade::Active> = crate::native_upgrade::candidates(gpu.native_rows(), kind, &params).collect();
            if cands.is_empty() {
                continue;
            }
            let portable = library.filter(|_| moe.is_none() && grouped.is_none() && portable_offered(slot, m));
            let reference = (grouped.is_some() || is_mxfp4_gemv(slot)).then_some(REFERENCE);
            let own_portable = dq.is_some().then_some(PORTABLE);
            served.insert((slot, class), cands.iter().map(|a| a.kernel).chain(portable.map(|_| PORTABLE)).chain(reference).chain(own_portable).collect());
            if let Some(e) = prior.and_then(|p| p.entries.iter().find(|e| e.slot == slot && e.class == class && !e.results.is_empty())) {
                entries.push(e.clone());
                continue;
            }
            // Past the budget a class is left unmeasured (filled from its neighbours below) rather than delaying the
            // start further; the next start measures it.
            let results = if started.elapsed() > BUDGET {
                Vec::new()
            } else if let Some(p) = &moe {
                time_moe_class(gpu, &cands, p, timing)
            } else if let Some(p) = &grouped {
                grouped::time_class(gpu, kind, &cands, p, timing)
            } else if let Some(p) = &dq {
                grouped_dq::time_class(gpu, &cands, p, timing)
            } else if is_mxfp4_gemv(slot) {
                mxfp4_gemv::time_class(gpu, kind, &cands, (m, kg * 4, n), timing)
            } else {
                if !acts.as_ref().is_some_and(|a| a.m == m && a.kg == kg) {
                    acts = Some(Acts::new(m, kg));
                }
                time_class(gpu, g, &cands, (m, kg, n), g.fp8, acts.as_ref().expect("built above"), timing, portable)
            };
            let best = fastest(&results).unwrap_or(cands[0].kernel).to_owned();
            entries.push(Entry { slot: slot.to_owned(), class, best, results });
        }
    }
    fill_untimed(&mut entries, |slot, class, name| served.get(&(slot, class)).is_some_and(|names| names.contains(&name)));
    gpu.set_kernel_timing(false);
    let device = crate::adapter_info().map(|(d, _)| d).unwrap_or_else(|| gpu.kind().to_owned());
    Tuned {
        device,
        roof_gbs: read.map(|r| r.gbs),
        floor_us: read.map(|r| r.floor_us),
        int8_tops,
        busy: read.map(|r| r.busy),
        entries,
        from_store: false,
        index: OnceLock::new(),
    }
}

/// Run and time each candidate on one synthetic problem `(m, kg, n)` of grid `g`, over the activations `acts`
/// (`m` rows, `kg * 4` wide). A candidate is handed the activation form it declares ([`Input`]) and judged by the
/// admission rule ([`admit`]) before it is timed. With `portable` (the device's vendor library), the slot's portable path
/// ([`PORTABLE`]) is judged and timed after them on the same weights, by the same rule and the same per-launch method.
#[allow(clippy::too_many_arguments)]
fn time_class(
    gpu: &Gpu,
    g: &Grid,
    cands: &[&crate::native_upgrade::Active],
    (m, kg, n): (u32, u32, u32),
    fp8: Option<crate::native_upgrade::Fp8Block>,
    acts: &Acts,
    timing: bool,
    portable: Option<&crate::provider::library::LibraryGemmProvider>,
) -> Vec<(String, Verdict)> {
    debug_assert!(acts.m == m && acts.kg == kg);
    let k = kg * 4;
    // Scales per weight: a row of int8 codes holds `k / 32`, an FP8 weight one per `bn x bk` block.
    let groups = (k / 32) as usize;
    let scale_words = match fp8 {
        Some(block) => fp8_scale_words(n, k, block),
        None => n as usize * groups,
    };
    let w = if fp8.is_some() { packed_e4m3(n as usize * kg as usize, 3) } else { packed_i8(n as usize * kg as usize, 3) };
    let sw = if fp8.is_some() { block_scales(scale_words, 4) } else { scales(scale_words, 4) };
    let xq = gpu.storage(u64::from(m * kg));
    let sxb = gpu.storage((m as usize * groups) as u64);
    let xb = gpu.storage(u64::from(m) * u64::from(kg) * 2);
    let x8 = gpu.storage(u64::from(m * kg).max(1));
    let sx8 = gpu.storage((acts.s8.len() as u64).max(1));
    gpu.write(&xq, &acts.xq);
    gpu.write_f32(&sxb, &acts.sx);
    gpu.write(&xb, &acts.bf16);
    if !acts.q8.is_empty() {
        gpu.write(&x8, &acts.q8);
        gpu.write_f32(&sx8, &acts.s8);
    }
    let wbytes = u64::from(n) * u64::from(kg) * 4 + scale_words as u64 * 4;
    let copies = if !timing || !g.streams(m) { 1 } else { g.footprint_bytes.div_ceil(wbytes).clamp(1, 128) as usize };
    let weights: Vec<_> = (0..copies)
        .map(|i| {
            let wb = gpu.storage(u64::from(n) * u64::from(kg));
            let sb = gpu.storage(scale_words as u64);
            if i == 0 {
                gpu.write(&wb, &w);
                gpu.write_f32(&sb, &sw);
            }
            (wb, sb)
        })
        .collect();
    let out = gpu.storage(u64::from(m) * u64::from(n));
    let poison = vec![f32::NAN; m as usize * n as usize];
    let positions = sample_positions(m, n);
    let stored = Stored { w: &w, sw: &sw, kg, fp8 };
    // The reference and, per input form, the error of rounding the inputs to it: computed once per form.
    let reference: Vec<(f64, f64)> = positions.iter().map(|&(r, c)| dot(acts, &stored, None, r, c)).collect();
    let mut resolution: Vec<(Input, Errors)> = Vec::new();
    for a in cands {
        if !resolution.iter().any(|(i, _)| *i == a.input) {
            let errors: Vec<f64> = positions.iter().zip(&reference).map(|(&(r, c), (truth, _))| (dot(acts, &stored, Some(a.input), r, c).0 - truth).abs()).collect();
            resolution.push((a.input, Errors::of(&errors)));
        }
    }
    let floor = Errors {
        rms: F32_EPS * (reference.iter().map(|(_, abs)| abs * abs).sum::<f64>() / reference.len() as f64).sqrt(),
        max: F32_EPS * reference.iter().fold(0.0f64, |a, (_, abs)| a.max(*abs)),
    };
    let params = class_params((m, kg, n), fp8);
    let mut results = Vec::new();
    for a in cands {
        let blocks = (a.blocks)(&params, a.tile);
        let step = |wi: &(crate::DeviceBuffer, crate::DeviceBuffer)| match a.input.act {
            ActFormat::Int8Group32 => gpu.native_step_raw(a.id, &[&xq, &wi.0, &sxb, &wi.1, &out], &params, blocks),
            ActFormat::Bf16 => gpu.native_step_raw(a.id, &[&xb, &wi.0, &wi.1, &out], &params, blocks),
            ActFormat::Fp8Group128 => gpu.native_step_raw(a.id, &[&x8, &wi.0, &sx8, &wi.1, &out], &params, blocks),
        };
        // The output holds NaN before the checked launch, so an element the candidate never stores is an error and not the value an earlier
        // candidate left in the shared buffer.
        gpu.write_f32(&out, &poison);
        let Some(check) = step(&weights[0]) else {
            results.push((a.kernel.to_owned(), Verdict::Rejected("backend declined the launch".into())));
            continue;
        };
        gpu.submit(&[], &[check]);
        gpu.poll_wait();
        let got = gpu.read(&out, (m * n) as usize);
        let errors: Vec<f64> = positions.iter().zip(&reference).map(|(&(r, c), (truth, _))| (f64::from(got[r as usize * n as usize + c as usize]) - truth).abs()).collect();
        let input = resolution.iter().find(|(i, _)| *i == a.input).map_or(Errors { rms: 0.0, max: 0.0 }, |(_, e)| *e);
        if let Err(why) = admit(Errors::of(&errors), input, floor) {
            results.push((a.kernel.to_owned(), Verdict::Rejected(why)));
            continue;
        }
        if !timing {
            results.push((a.kernel.to_owned(), Verdict::Timed { us: f64::NAN, gbs: 0.0, min_us: f64::NAN, stretched: 0.0 }));
            continue;
        }
        // Every launch is timed on its own, cycling the weight copies so a streaming class reads them from memory; the
        // median launch is the candidate's time ([`crate::launch_stats`]).
        let launches = copies.clamp(MIN_LAUNCHES, MAX_LAUNCHES);
        let steps: Vec<_> = (0..launches).filter_map(|i| step(&weights[i % copies])).collect();
        let Some(stats) = crate::launch_stats::measure(gpu, &steps) else {
            results.push((a.kernel.to_owned(), Verdict::Rejected("no device timing".into())));
            continue;
        };
        results.push((a.kernel.to_owned(), Verdict::timed(&stats, wbytes)));
    }
    if let Some(lib) = portable {
        let input = resolution.iter().find(|(i, _)| *i == Input::DEQUANT_BF16).map(|(_, e)| *e).unwrap_or_else(|| {
            let errors: Vec<f64> = positions.iter().zip(&reference).map(|(&(r, c), (truth, _))| (dot(acts, &stored, Some(Input::DEQUANT_BF16), r, c).0 - truth).abs()).collect();
            Errors::of(&errors)
        });
        let check = |run: &dyn Fn() -> Option<()>| {
            gpu.write_f32(&out, &poison);
            run()?;
            let got = gpu.read(&out, (m * n) as usize);
            let errors: Vec<f64> = positions.iter().zip(&reference).map(|(&(r, c), (truth, _))| (f64::from(got[r as usize * n as usize + c as usize]) - truth).abs()).collect();
            Some(admit(Errors::of(&errors), input, floor))
        };
        let verdict = time_portable(gpu, lib, &weights, (m, kg, n), fp8, (&xb, &out), timing, check, wbytes);
        results.push((PORTABLE.to_owned(), verdict));
    }
    results
}

/// The verdict of the portable path on one class: decode the weight (`weights[i]`, cycled per launch like a candidate's) to
/// bf16 into a scratch, then the vendor bf16 GEMM against the bf16 rows `xb` into `out`. `check` is handed a closure that
/// runs it once and answers the admission rule's verdict on the output (`None` when the device declined a step).
#[allow(clippy::too_many_arguments)]
fn time_portable(
    gpu: &Gpu,
    lib: &crate::provider::library::LibraryGemmProvider,
    weights: &[(crate::DeviceBuffer, crate::DeviceBuffer)],
    (m, kg, n): (u32, u32, u32),
    fp8: Option<crate::native_upgrade::Fp8Block>,
    (xb, out): (&crate::DeviceBuffer, &crate::DeviceBuffer),
    timing: bool,
    check: impl FnOnce(&dyn Fn() -> Option<()>) -> Option<Result<(), String>>,
    wbytes: u64,
) -> Verdict {
    use crate::provider::library::{Dequant, Operand};
    let k = kg * 4;
    // The decode reads one square scale block edge, as an FP8 weight stores it.
    let (format, block) = match fp8 {
        Some((bn, bk)) if bn != bk => return Verdict::Rejected(format!("the decode reads square scale blocks, not {bn}x{bk}")),
        Some((bn, _)) => (kernels::template::DecodeFormat::Fp8E4m3, bn),
        None => (kernels::template::DecodeFormat::I8, 1),
    };
    if !lib.can_dequant_bf16(n, k) || !lib.forward_bf16_serves(m, n, k, 0) {
        return Verdict::Rejected("the vendor library does not take the product".into());
    }
    let decoded = gpu.storage_uninit(u64::from(n) * u64::from(k) / 2);
    fn whole(buf: &crate::DeviceBuffer) -> Operand<'_> {
        Operand { buf, range: (0, 0) }
    }
    let launch = |(wb, sb): &(crate::DeviceBuffer, crate::DeviceBuffer)| -> Option<Vec<crate::Step>> {
        let d = Dequant { format, codes: whole(wb), scales: whole(sb), sub_scales: whole(sb), super_scales: whole(sb), row0: 0, rows: n, k, block, global: 1.0 };
        let mut steps = Vec::new();
        (lib.dequant_bf16(gpu, &mut steps, &d, &decoded) && lib.forward_bf16(gpu, &mut steps, xb, &whole(&decoded), &whole(out), m, n, k)).then_some(steps)
    };
    let once = || -> Option<()> {
        let steps = launch(&weights[0])?;
        gpu.submit(&[], &steps);
        gpu.poll_wait();
        Some(())
    };
    match check(&once) {
        None => return Verdict::Rejected("backend declined the launch".into()),
        Some(Err(why)) => return Verdict::Rejected(why),
        Some(Ok(())) => {}
    }
    if !timing {
        return Verdict::Timed { us: f64::NAN, gbs: 0.0, min_us: f64::NAN, stretched: 0.0 };
    }
    let copies = weights.len();
    let groups: Vec<Vec<crate::Step>> = (0..copies.clamp(MIN_LAUNCHES, MAX_LAUNCHES)).filter_map(|i| launch(&weights[i % copies])).collect();
    match crate::launch_stats::measure_groups(gpu, &groups) {
        Some(stats) => Verdict::timed(&stats, wbytes),
        None => Verdict::Rejected("no device timing".into()),
    }
}

/// The synthetic round of one [`MOE`] class: `ne` experts of `n` rows of `kg * 4` codes, `per` slots routed to each
/// (slot `s` to expert `s % ne`, so the `xdiv` slots of an activation row go to distinct experts, as a top-k router's
/// do), the routing tables `moe_route_*` would build for it, and the activations of its `slots / xdiv` rows.
struct MoeProblem {
    per: u32,
    kg: u32,
    n: u32,
    ne: u32,
    xdiv: u32,
    tab: Vec<u32>,
    perm: Vec<u32>,
}

impl MoeProblem {
    /// Slots in the synthetic round: a real prefill round's (a 4096-row round of a top-8 model is 32768 routed slots),
    /// since the ranking of the candidates follows the round's block count: on 8192 slots over at most 64 experts the
    /// staged runs led the gate and up projections that a 257-expert round of 36864 runs faster on the four-tile form
    /// (measured on a GH200; the qwen35moe roadmap ledger holds the figures). Only sampled outputs are graded on the host.
    const SLOTS: u32 = 32768;
    /// Experts in the synthetic round at most: a 256-expert release's.
    const MAX_EXPERTS: u32 = 256;
    /// Slots per activation row: a top-8 router's.
    const XDIV: u32 = 8;

    fn new(per: u32, kg: u32, n: u32) -> MoeProblem {
        let ne = (Self::SLOTS / per).clamp(Self::XDIV, Self::MAX_EXPERTS);
        let slots = per * ne;
        let tiles_each = per.div_ceil(8);
        let mut tab: Vec<u32> = (0..=ne).map(|e| e * per).collect();
        tab.extend((0..=ne).map(|e| e * tiles_each));
        let perm = (0..slots).map(|i| (i % per) * ne + i / per).collect();
        MoeProblem { per, kg, n, ne, xdiv: Self::XDIV, tab, perm }
    }

    fn slots(&self) -> u32 {
        self.per * self.ne
    }

    fn expert(&self, slot: u32) -> u32 {
        slot % self.ne
    }

    /// The dispatch's params, with `tiles` sized as the host sizes it (`ne` plus the slots' full tiles).
    fn params(&self) -> [u32; 5] {
        [self.ne + self.slots().div_ceil(8), self.kg, self.n, self.xdiv, self.ne]
    }

    /// Sampled outputs `(slot, column)`: the first and last slots of the round and of an expert's first and second
    /// tiles, a slot mid-round, against the columns of the warp and block edges.
    fn positions(&self) -> Vec<(u32, u32)> {
        let (slots, n) = (self.slots(), self.n);
        let rows = [0, 1, 7, 8, self.ne, 9 * self.ne, slots / 2, slots - 1];
        let cols = [0, 1, 15, 16, 17, 63, 64, n / 3, n / 2, n.saturating_sub(17), n.saturating_sub(1)];
        let mut out = Vec::new();
        for &r in &rows {
            for &c in &cols {
                if r < slots && c < n && !out.contains(&(r, c)) {
                    out.push((r, c));
                }
            }
        }
        out
    }
}

/// [`time_class`] for the grouped expert GEMM: every candidate runs the round `p` once and is graded by [`admit`]
/// against the f64 product of the activations as produced and the experts' weights as stored - within [`ALPHA`] times
/// what rounding the activations to the int8 codes every candidate reads costs - then timed.
///
/// That bound is the right one for a kernel that reassociates the per-group f32 sum: the activations' int8 rounding
/// is the resolution of the whole W8A8 function (knowledge 456: the int8 paths part by a few 1e-2 once one code of a
/// 40-layer stack flips, while the fp32 forwards agree to 1e-5), so an accumulation order adding errors of the order of
/// 2^-24 times the terms' size is far inside it, and an addressing or tiling defect (a wrong slot, row or group)
/// moves an output by the size of the output, far outside.
fn time_moe_class(gpu: &Gpu, cands: &[&crate::native_upgrade::Active], p: &MoeProblem, timing: bool) -> Vec<(String, Verdict)> {
    let (kg, n, ne, slots) = (p.kg, p.n, p.ne, p.slots());
    let groups = (kg / 8) as usize;
    let acts = Acts::new(slots / p.xdiv, kg);
    let w = packed_i8((ne * n * kg) as usize, 3);
    let sw = scales((ne * n) as usize * groups, 4);
    let upload = |v: &[u32]| {
        let b = gpu.storage(v.len().max(1) as u64);
        gpu.write(&b, v);
        b
    };
    let (xq, tab, perm, wb) = (upload(&acts.xq), upload(&p.tab), upload(&p.perm), upload(&w));
    let sxb = gpu.storage(acts.sx.len() as u64);
    gpu.write_f32(&sxb, &acts.sx);
    let sb = gpu.storage(sw.len() as u64);
    gpu.write_f32(&sb, &sw);
    let out = gpu.storage(u64::from(slots) * u64::from(n));
    let poison = vec![f32::NAN; slots as usize * n as usize];
    let stored = Stored { w: &w, sw: &sw, kg, fp8: None };
    let positions = p.positions();
    let at = |slot: u32, col: u32| (slot / p.xdiv, p.expert(slot) * n + col);
    let reference: Vec<(f64, f64)> = positions.iter().map(|&(s, c)| { let (r, row) = at(s, c); dot(&acts, &stored, None, r, row) }).collect();
    let input = Errors::of(&positions.iter().zip(&reference).map(|(&(s, c), (truth, _))| { let (r, row) = at(s, c); (dot(&acts, &stored, Some(Input::PACKED), r, row).0 - truth).abs() }).collect::<Vec<_>>());
    let floor = Errors {
        rms: F32_EPS * (reference.iter().map(|(_, abs)| abs * abs).sum::<f64>() / reference.len() as f64).sqrt(),
        max: F32_EPS * reference.iter().fold(0.0f64, |a, (_, abs)| a.max(*abs)),
    };
    let params = p.params();
    let wbytes = u64::from(ne * n * kg) * 4 + sw.len() as u64 * 4;
    let mut results = Vec::new();
    for a in cands {
        let blocks = (a.blocks)(&params, a.tile);
        let step = || gpu.native_step_raw(a.id, &[&xq, &sxb, &tab, &perm, &wb, &sb, &out], &params, blocks);
        gpu.write_f32(&out, &poison);
        let Some(check) = step() else {
            results.push((a.kernel.to_owned(), Verdict::Rejected("backend declined the launch".into())));
            continue;
        };
        gpu.submit(&[], &[check]);
        gpu.poll_wait();
        let got = gpu.read(&out, (slots * n) as usize);
        let errors: Vec<f64> = positions.iter().zip(&reference).map(|(&(s, c), (truth, _))| (f64::from(got[(s * n + c) as usize]) - truth).abs()).collect();
        if let Err(why) = admit(Errors::of(&errors), input, floor) {
            results.push((a.kernel.to_owned(), Verdict::Rejected(why)));
            continue;
        }
        if !timing {
            results.push((a.kernel.to_owned(), Verdict::Timed { us: f64::NAN, gbs: 0.0, min_us: f64::NAN, stretched: 0.0 }));
            continue;
        }
        let steps: Vec<_> = (0..MIN_LAUNCHES).filter_map(|_| step()).collect();
        let Some(stats) = crate::launch_stats::measure(gpu, &steps) else {
            results.push((a.kernel.to_owned(), Verdict::Rejected("no device timing".into())));
            continue;
        };
        results.push((a.kernel.to_owned(), Verdict::timed(&stats, wbytes)));
    }
    results
}

fn summary(t: &Tuned) -> String {
    let mut chosen: HashMap<(&str, &str), usize> = HashMap::new();
    for e in &t.entries {
        *chosen.entry((e.slot.as_str(), e.best.as_str())).or_default() += 1;
    }
    let mut parts: Vec<String> = chosen.iter().map(|((s, b), n)| format!("{s}->{b} x{n}")).collect();
    parts.sort();
    format!("brain: tuned native kernels on {} ({} classes): {}", t.device, t.entries.len(), parts.join(", "))
}

/// The tables built by this process, each graded against its roofs raised by `extra` ([`report`]'s module): per slot
/// and shape class the chosen candidate, its median, fastest launch and spread, its rate, the class's roof time and
/// bound, the fraction reached, the launch floor, the other candidates, the gap list and each slot's verdict.
pub fn graded(extra: &ExtraRoofs) -> Vec<TableReport> {
    TABLES.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|(_, t)| report::grade(t, extra)).collect()
}

/// [`graded`] with no outside roofs, as plain text.
pub fn report() -> String {
    let tables = graded(&ExtraRoofs::default());
    if tables.is_empty() {
        return "no native candidate slot was tuned (no multi-candidate kernel on this device, or autotune is off)\n".to_owned();
    }
    tables.iter().map(|t| t.render("")).collect()
}

/// Every `(slot, candidate)` pair the tuned handles offer.
pub fn offered() -> Vec<(String, String)> {
    let tables = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    let mut v: Vec<(String, String)> = tables.iter().flat_map(|(_, t)| t.entries.iter().flat_map(|e| e.results.iter().map(|(k, _)| (e.slot.clone(), k.clone())))).collect();
    v.sort();
    v.dedup();
    v
}

/// The kernels a handle registers to hold every slot the native candidate sets cover: the int8 decode linear, the int8
/// prefill GEMM (through `matmul_i8_dyn`) and the FP8 linear (through `matmul_fp8_gemv`).
const TUNED_SLOT_KERNELS: &[(&str, &str)] =
    &[("matmul_i8_gemv", kernels::MATMUL_I8_GEMV), ("matmul_i8_dyn", kernels::MATMUL_I8_DYN), ("matmul_fp8_gemv", kernels::MATMUL_FP8_GEMV)];

/// Tune `dev` (once per device and build, or read its stored tables; [`set_retune`] measures afresh) with no model
/// loaded, and grade every table it holds against its roofs raised by `extra`: what `brain perf roofline --kernels`
/// prints for one card.
pub fn tune_and_grade(dev: &crate::devices::DeviceId, extra: &ExtraRoofs) -> Vec<TableReport> {
    let gpu = Gpu::new_on(dev, TUNED_SLOT_KERNELS);
    gpu.prepare_fp8_linear();
    gpu.tuned_tables().into_iter().map(|t| report::grade(t, extra)).collect()
}

/// The process's default device tuned as [`tune_and_grade`] does, then [`report`].
pub fn report_for_default_device() -> String {
    let gpu = Gpu::new(TUNED_SLOT_KERNELS);
    gpu.prepare_fp8_linear();
    report()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every native probe compiles for every cubin target of the lane the loaded NVRTC builds, at or above the probe's
    /// own `min_cc` floor (with a CUDA 12 NVRTC that lane still serves Pascal). A probe that compiles only on newer
    /// parts leaves the older one's row unmeasured, and the AOT build never sees these probes, so this is the only
    /// check that would. A CUDA 13 NVRTC cannot build the CUDA 12 lane's pre-Volta targets at all, so the lane is the
    /// loaded toolkit's, not a fixed one.
    #[test]
    fn every_native_probe_compiles_for_every_lane_target_at_or_above_its_floor() {
        let toolkit = match backend_cuda::nvrtc::version() {
            Ok(v) => v,
            Err(why) => {
                brain_testutil::skip(&format!("no NVRTC to compile the probes with: {why}"));
                return;
            }
        };
        let plan = backend_cuda::aot::Plan::for_toolkit(toolkit);
        let mut failures = Vec::new();
        for k in NATIVE_PROBES {
            for target in plan.cubins.iter().filter(|t| t.cc >= k.min_cc) {
                if let Err(e) = backend_cuda::nvrtc::compile(k.src, target, &[]) {
                    failures.push(format!("{} on sm_{}{}: {}", k.name, target.cc.0, target.cc.1, e.lines().find(|l| l.contains("error")).unwrap_or(&e)));
                }
            }
        }
        assert!(failures.is_empty(), "native probes that do not compile on a target they claim:\n{}", failures.join("\n"));
    }

    /// Every registered CUDA kernel compiles for every real architecture from Turing to Hopper at or above the floor it
    /// declares (`min_cc`), with the loaded NVRTC. The floor is what decides which cards are offered a kernel; a kernel
    /// whose source uses an instruction newer than its floor fails to compile on the older card, is dropped at
    /// registration and silently never serves there (five streaming kernels used Hopper cluster instructions under an
    /// 8.0 floor and never ran on an A100). Instruction scans of the source miss such cases; compiling cannot.
    /// Architectures the loaded NVRTC cannot target are left out (a CUDA 13 NVRTC has no pre-Turing targets).
    #[test]
    fn every_registered_kernel_compiles_for_every_architecture_at_or_above_its_floor() {
        let toolkit = match backend_cuda::nvrtc::version() {
            Ok(v) => v,
            Err(why) => {
                brain_testutil::skip(&format!("no NVRTC to compile the kernels with: {why}"));
                return;
            }
        };
        const PROBE: &str = "extern \"C\" __global__ void brain_floor_probe(float* p) { p[0] = 1.0f; }";
        let archs: Vec<kernels_cuda::Cc> = [(6, 1), (7, 0), (7, 5), (8, 0), (8, 6), (8, 9), (9, 0)]
            .into_iter()
            .filter(|&cc| backend_cuda::nvrtc::compile(PROBE, &backend_cuda::nvrtc::Target::plain(cc), &[]).is_ok())
            .collect();
        assert!(!archs.is_empty(), "NVRTC {}.{} targets none of the architectures", toolkit.0, toolkit.1);
        // Every (kernel, architecture) pair is an independent NVRTC program: compiled across the host's cores, as one thread
        // takes the better part of an hour over the registry.
        let jobs: Vec<(&kernels_cuda::CudaKernel, kernels_cuda::Cc)> = kernels_cuda::ALL.iter().flat_map(|k| archs.iter().filter(|&&cc| cc >= k.min_cc).map(move |&cc| (k, cc))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get());
        let mut failures: Vec<String> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let mut mine = Vec::new();
                        while let Some(&(k, cc)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                            let Ok(target) = backend_cuda::nvrtc::Target::resolve(cc, backend_api::ArchFeatures::Preferred, toolkit) else { continue };
                            if let Err(e) = backend_cuda::nvrtc::compile(k.src, &target, &[]) {
                                mine.push(format!("{} on sm_{}{} (floor {}.{}): {}", k.name, cc.0, cc.1, k.min_cc.0, k.min_cc.1, e.lines().find(|l| l.contains("error")).unwrap_or(&e)));
                            }
                        }
                        mine
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().expect("a compile worker panicked")).collect()
        });
        failures.sort();
        assert!(failures.is_empty(), "kernels that do not compile on an architecture their floor admits:\n{}", failures.join("\n"));
    }

    /// A decode step of the grouped expert GEMM takes no class, so it keeps the untuned default (the exact one-pass
    /// kernel); a prefill round's slots per expert and `K` pick its class.
    #[test]
    fn a_moe_dispatch_is_classed_by_its_slots_per_expert_and_k() {
        let class = |slots: u32, kg: u32, n: u32, ne: u32| class_of(MOE_SLOT, &[ne + slots.div_ceil(8), kg, n, 8, ne]);
        assert_eq!(class(576, 512, 512, 257), None, "a 64-row decode step is two slots an expert");
        assert_eq!(class(36864, 512, 512, 257).map(|c| (c.rows, c.k)), Some((2, 1)), "a 4096-row gate/up: ~143 an expert, K 2048");
        assert_eq!(class(36864, 128, 2048, 257).map(|c| (c.rows, c.k)), Some((2, 0)), "its down: K 512");
        assert_eq!(class(1 << 20, 512, 512, 257).map(|c| c.rows), Some(MOE.rows.len() - 1), "wider rounds take the top class");
    }

    /// The synthetic round's tables are the ones `moe_route_count/scan/emit` build: expert offsets, then each expert's
    /// first tile and the total, and the slots grouped by expert.
    #[test]
    fn the_synthetic_moe_round_routes_like_the_router_tables() {
        let p = MoeProblem::new(20, 128, 64);
        let (ne, slots) = (p.ne, p.slots());
        assert_eq!(p.tab.len() as u32, 2 * (ne + 1));
        assert_eq!(p.tab[ne as usize], slots);
        assert_eq!(p.tab[2 * ne as usize + 1], ne * 20u32.div_ceil(8), "three tiles an expert of 20 slots");
        for e in 0..ne {
            let (lo, hi) = (p.tab[e as usize] as usize, p.tab[e as usize + 1] as usize);
            assert!(p.perm[lo..hi].iter().all(|&s| p.expert(s) == e), "expert {e}'s slots");
        }
        let mut seen = p.perm.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..slots).collect::<Vec<_>>(), "every slot once");
        assert!(p.params()[0] - ne >= 2 * ne, "dense enough for the run candidates");
    }

    #[test]
    fn every_decode_shape_falls_in_a_class_and_each_class_is_timed_inside_it() {
        for m in 1..=32u32 {
            for kg in [8u32, 256, 1280, 4352, 9000] {
                for n in [1u32, 48, 1024, 5120, 17408, 248320] {
                    let c = Class::of(&DECODE, m, kg, n).expect("a decode-regime shape has a class");
                    assert!((DECODE.rows[c.rows].0..=DECODE.rows[c.rows].1).contains(&m));
                }
            }
        }
        assert!(Class::of(&DECODE, 33, 1280, 1024).is_none(), "past the decode regime nothing is tuned on the decode grid");
        for g in [&DECODE, &PREFILL] {
            for c in Class::all(g) {
                let (m, kg, n) = c.problem(g);
                assert_eq!(Class::of(g, m, kg, n), Some(c), "{}: the problem timed for a class falls in that class", c.label(g));
            }
        }
    }

    /// The products of the 27B model's decode step that stream the most weight bytes are tuned on a representative of their
    /// own width: the fused `qkv | z` projection (16384 rows) shares the class of the MLP's gate and up (17408 rows) and
    /// is timed at the width of the latter, while the 12288-row query projection and the 10240-row `in_proj_qkv` of a
    /// prefill window keep a class timed at their own width. The ranking of the candidates reorders between those widths.
    #[test]
    fn the_fp8_grid_tunes_the_fused_projection_and_the_mlp_on_their_own_width() {
        for m in [1u32, 8, 16, 32, 64, 128] {
            let class = |n: u32| Class::of(&FP8, m, 1280, n).expect("an FP8 decode shape has a class");
            assert_eq!(class(16384), class(17408), "m={m}: the fused qkv|z product and the MLP's gate share a class");
            assert_eq!(class(17408).bytes, FP8.bytes_bounds.len() - 1, "m={m}: below the class of the widest products");
            assert_eq!(FP8.n_reps[0][class(17408).bytes], 17408, "m={m}: the class is timed at the MLP's width");
            assert_ne!(class(12288), class(16384), "m={m}: the query projection is timed at its own width");
            assert_eq!(class(10240), class(12288), "m={m}: the 10240-row projection takes the nearer representative");
        }
    }

    /// The prefill grid starts where the decode grid ends and takes every wider round into its last class, so no
    /// prefill-sized dispatch is left to the default for being wider than the grid.
    /// A class is timed on a problem that belongs to it: each grid's representative widths fall inside their own bytes
    /// class, at either `K` class.
    #[test]
    fn every_class_is_timed_on_a_problem_of_its_own_class() {
        for g in [&DECODE, &PREFILL, &FP8] {
            for class in Class::all(g) {
                let (m, kg, n) = class.problem(g);
                assert_eq!(Class::of(g, m, kg, n), Some(class), "the representative {m} x {kg} x {n} is timed for another class");
            }
        }
    }

    #[test]
    fn the_prefill_grid_continues_the_decode_grid_and_is_open_above() {
        let decode_top = DECODE.rows[DECODE.rows.len() - 1].1;
        assert_eq!(PREFILL.rows[0].0, decode_top + 1);
        for pair in PREFILL.rows.windows(2) {
            assert_eq!(pair[0].1 + 1, pair[1].0, "buckets are contiguous");
        }
        let top = Class::of(&PREFILL, PREFILL.rows[PREFILL.rows.len() - 1].1, 1280, 5120).unwrap();
        assert_eq!(Class::of(&PREFILL, 1 << 20, 1280, 5120), Some(top));
        // The classes that still read every weight once stream; the wider rounds are compute-bound.
        assert!(PREFILL.streams(128) && !PREFILL.streams(129));
        assert!(DECODE.streams(32));
    }

    #[test]
    fn a_table_names_its_choice_per_class_and_a_forced_candidate_wins() {
        let class = Class::of(&DECODE, 12, 1280, 5120).unwrap();
        let t = Tuned {
            device: "test".into(),
            roof_gbs: Some(1000.0),
            floor_us: Some(5.0),
            int8_tops: Some(600.0),
            busy: None,
            entries: vec![Entry { slot: "slot".into(), class, best: "fast".into(), results: vec![("fast".into(), Verdict::Timed { us: 1.0, gbs: 500.0, min_us: 1.0, stretched: 0.0 })] }],
            from_store: false,
            index: OnceLock::new(),
        };
        assert_eq!(t.choice("slot", &[12, 1280, 5120], &|_| true).as_deref(), Some("fast"));
        assert_eq!(t.choice("slot", &[12, 1280, 17], &|_| true).as_deref(), None, "an untuned class names nothing: the default stands");
        assert_eq!(t.choice("other", &[12, 1280, 5120], &|_| true), None);
        assert_eq!(t.entries[0].chosen(), Some(&Verdict::Timed { us: 1.0, gbs: 500.0, min_us: 1.0, stretched: 0.0 }));
    }

    /// The per-dispatch choice through the index equals the linear scan it replaced, on random tables (several
    /// slots, two grids, duplicate classes, tables with unaccepted winners) and random acceptance.
    #[test]
    fn the_indexed_choice_equals_the_linear_scan() {
        fn reference(t: &Tuned, slot: &str, params: &[u32], accepts: &dyn Fn(&str) -> bool) -> Option<String> {
            let class = match params {
                [m, kg, n, ..] => Class::of(grid(slot), *m, *kg, *n)?,
                _ => return None,
            };
            let e = t.entries.iter().find(|e| e.slot == slot && e.class == class)?;
            if accepts(&e.best) {
                return Some(e.best.clone());
            }
            let mut best: Option<(&str, f64)> = None;
            for (name, v) in &e.results {
                if let Verdict::Timed { us, .. } = v {
                    if accepts(name) && best.is_none_or(|(_, b)| *us < b * TIE) {
                        best = Some((name, *us));
                    }
                }
            }
            best.map(|(n, _)| n.to_owned())
        }
        let slots = ["slot", "other_slot", crate::native_upgrade::PREFILL_SLOT];
        let names = ["a", "b", "c", "d"];
        // seed: a fixed stream so a failing table reproduces
        let mut rng = data::rng::Lcg::new(21);
        let pick = |rng: &mut data::rng::Lcg, n: usize| ((rng.unit() * n as f32) as usize).min(n - 1);
        for _ in 0..60 {
            let entries: Vec<Entry> = (0..pick(&mut rng, 40) + 1)
                .map(|_| {
                    let slot = slots[pick(&mut rng, slots.len())];
                    let g = grid(slot);
                    let class = Class { rows: pick(&mut rng, g.rows.len()), k: pick(&mut rng, 2), bytes: pick(&mut rng, g.bytes_bounds.len() + 1) };
                    let mut results = Vec::new();
                    for n in names {
                        if rng.unit() < 0.7 {
                            results.push((n.to_string(), Verdict::Timed { us: 1.0 + rng.unit() as f64 * 5.0, gbs: 1.0, min_us: 1.0, stretched: 0.0 }));
                        }
                    }
                    Entry { slot: slot.into(), class, best: names[pick(&mut rng, names.len())].into(), results }
                })
                .collect();
            let t = Tuned { device: "t".into(), roof_gbs: None, floor_us: None, int8_tops: None, busy: None, entries, from_store: false, index: OnceLock::new() };
            let accepted: Vec<&str> = names.iter().copied().filter(|_| rng.unit() < 0.6).collect();
            let accepts = |n: &str| accepted.contains(&n);
            for _ in 0..80 {
                let slot = slots[pick(&mut rng, slots.len())];
                let g = grid(slot);
                let m = g.rows[pick(&mut rng, g.rows.len())].0;
                let params = [m, [1280, 17408][pick(&mut rng, 2)] / 4, [512, 5120, 50_000][pick(&mut rng, 3)]];
                assert_eq!(t.choice(slot, &params, &accepts).as_deref(), reference(&t, slot, &params, &accepts).as_deref(), "{slot} {params:?}");
            }
        }
    }

    /// A forced candidate wins for its slot only, while it is forced, and the table answers again once it is cleared.
    #[test]
    fn a_forced_candidate_overrides_its_slot_until_cleared() {
        let class = Class::of(&DECODE, 12, 1280, 5120).unwrap();
        let entry = |slot: &str| Entry { slot: slot.into(), class, best: "fast".into(), results: vec![("fast".into(), Verdict::Timed { us: 1.0, gbs: 1.0, min_us: 1.0, stretched: 0.0 })] };
        let t = Tuned { device: "t".into(), roof_gbs: None, floor_us: None, int8_tops: None, busy: None, entries: vec![entry("forced_slot"), entry("free_slot")], from_store: false, index: OnceLock::new() };
        let p = [12, 1280, 5120];
        force_candidate("forced_slot", "pinned");
        assert_eq!(t.choice("forced_slot", &p, &|_| true).as_deref(), Some("pinned"));
        assert_eq!(t.choice("free_slot", &p, &|_| true).as_deref(), Some("fast"), "another slot keeps the tuned choice");
        clear_forced();
        assert_eq!(t.choice("forced_slot", &p, &|_| true).as_deref(), Some("fast"));
    }

    fn timed(slot: &str, rows: usize, best: &str) -> Entry {
        Entry { slot: slot.into(), class: Class { rows, k: 0, bytes: 2 }, best: best.into(), results: vec![(best.into(), Verdict::Timed { us: 10.0, gbs: 1500.0, min_us: 9.8, stretched: 0.0 })] }
    }

    fn untimed(slot: &str, rows: usize) -> Entry {
        Entry { slot: slot.into(), class: Class { rows, k: 0, bytes: 2 }, best: "default".into(), results: Vec::new() }
    }

    /// A class the tuning budget did not reach takes the choice of the nearest measured row bucket of the same
    /// slot, `K` and bytes class whose winner also serves it - not the slot's default, which is the slowest
    /// candidate at a batch (a 32-row decode step on the default ran at a third of its bandwidth).
    #[test]
    fn a_class_the_budget_did_not_reach_takes_its_nearest_measured_neighbours_choice() {
        let mut entries = vec![timed("s", 3, "gemv"), timed("s", 4, "stream"), untimed("s", 5), untimed("s", 6), timed("other", 6, "x")];
        let filled = fill_untimed(&mut entries, |_, _, name| name != "x");
        assert_eq!(filled, 2);
        assert_eq!(entries[2].best, "stream", "rows 17-24 take rows 9-16's choice");
        assert_eq!(entries[3].best, "stream", "rows 25-32 take the nearest measured bucket's choice");
        assert!(entries[2].results.is_empty(), "a filled class stays marked unmeasured, so the next start measures it");
        assert_eq!(entries[1].best, "stream", "measured classes are untouched");

        let mut entries = vec![timed("s", 4, "stream"), untimed("s", 5)];
        fill_untimed(&mut entries, |_, class, name| !(class.rows == 5 && name == "stream"));
        assert_eq!(entries[1].best, "default", "a neighbour whose winner cannot serve the class is not copied");
    }

    /// A stored table holding an unmeasured class is incomplete: it is used, and the next start measures the
    /// missing classes instead of serving them from the default for as long as this build lives.
    #[test]
    fn a_stored_table_with_unmeasured_classes_is_incomplete() {
        let line = |e: &Entry| format!("{}|{}|{}|{}|{}|{}\n", e.slot, e.class.rows, e.class.k, e.class.bytes, e.best, store_results(&e.results));
        let all: Vec<Entry> = Class::all(&DECODE).map(|class| Entry { class, ..timed("s", 0, "gemv") }).collect();
        let text = |entries: &[Entry]| format!("{STORE_TAG}|dev|3700|6.5|600|0.02\n") + &entries.iter().map(line).collect::<String>();
        let complete = parse_store(&text(&all)).expect("a whole table parses");
        assert!(missing_classes(&complete, &["s"]).is_empty());
        let mut cut = all.clone();
        let last = cut.len() - 1;
        cut[last].results.clear();
        let partial = parse_store(&text(&cut)).expect("a table cut by the budget still parses");
        assert_eq!(missing_classes(&partial, &["s"]), vec![("s".to_owned(), cut[last].class)]);
        assert_eq!(missing_classes(&parse_store(&text(&all[1..])).unwrap(), &["s"]).len(), 1, "an absent class is missing too");
        assert_eq!(complete.busy, Some(0.02));
        assert_eq!(complete.entries[0].results[0].1, Verdict::Timed { us: 10.0, gbs: 1500.0, min_us: 9.8, stretched: 0.0 }, "a timed verdict round-trips");
        // A table of the earlier format (an averaged time and a fraction with the launch floor folded in) is not read:
        // the next start measures it again.
        // perf-number: a stored record of the earlier format, a fixture
        let v3 = "native-tune-v3|dev|3700|6.5|600\ns|0|0|0|gemv|gemv:10.00:1500:0.400\n";
        assert!(parse_store(v3).is_none());
    }

    /// The host emulation of `quant_e4m3_128`'s rounding: every finite E4M3 value encodes to its own byte, a tie between two
    /// neighbours goes to the even mantissa, and a value past 448 saturates.
    #[test]
    fn the_e4m3_encoder_rounds_to_nearest_even_and_saturates() {
        for b in 0..=255u8 {
            if b & 0x7F != 0x7F {
                assert_eq!(encode_e4m3(e4m3(b) as f32), if b == 0x80 { 0x80 } else { b }, "byte {b:#04x}");
            }
        }
        assert_eq!(encode_e4m3(1.0625), 0x38, "the midpoint of 1.0 and 1.125 goes to the even mantissa (1.0)");
        assert_eq!(encode_e4m3(1.1875), 0x3A, "the midpoint of 1.125 and 1.25 goes to the even mantissa (1.25)");
        assert_eq!(encode_e4m3(1000.0), 0x7E);
        assert_eq!(encode_e4m3(-1000.0), 0xFE);
        assert_eq!(encode_e4m3(2f32.powi(-10)), 0x00, "below half the smallest subnormal rounds to zero");
        assert_eq!(encode_e4m3(1.9999), 0x40, "a value that rounds up into the next binade");
    }

    /// The errors of a candidate over the positions of a small synthetic class, against the f64 reference of the
    /// stored representation, and of rounding the inputs to `input`'s forms.
    fn class_errors(input: Input, candidate: impl Fn(&Acts, &Stored, u32, u32) -> f64) -> (Errors, Errors, Errors) {
        let (m, kg, n) = (4u32, 64u32, 40u32);
        let acts = Acts::new(m, kg);
        let (w, sw) = (packed_i8(n as usize * kg as usize, 3), scales(n as usize * kg as usize / 8, 4));
        let stored = Stored { w: &w, sw: &sw, kg, fp8: None };
        let positions = sample_positions(m, n);
        let reference: Vec<(f64, f64)> = positions.iter().map(|&(r, c)| dot(&acts, &stored, None, r, c)).collect();
        let diff = |f: &dyn Fn(u32, u32) -> f64| Errors::of(&positions.iter().zip(&reference).map(|(&(r, c), (t, _))| (f(r, c) - t).abs()).collect::<Vec<_>>());
        let floor = Errors { rms: F32_EPS * reference.iter().map(|(_, a)| a * a).sum::<f64>().sqrt() / (reference.len() as f64).sqrt(), max: F32_EPS * reference.iter().fold(0.0f64, |a, (_, b)| a.max(*b)) };
        (diff(&|r, c| candidate(&acts, &stored, r, c)), diff(&|r, c| dot(&acts, &stored, Some(input), r, c).0), floor)
    }

    /// The rule admits the arithmetic each input form allows and refuses what is wrong, whatever the candidate's
    /// format: an int8-activation kernel (error dominated by the activation step), a bf16 dequantising kernel (weights
    /// rounded once more than the f64 emulation of the formats does) and a kernel that gets a tile edge wrong.
    #[test]
    fn the_admission_rule_follows_the_candidates_input_resolution() {
        // The existing integer-MMA candidates compute exactly the dot product of their inputs.
        let (cand, input, floor) = class_errors(Input::PACKED, |a, w, r, c| dot(a, w, Some(Input::PACKED), r, c).0);
        assert!(input.rms > 100.0 * floor.rms, "int8 activations cost far more than the fp32 accumulation: {input:?} vs {floor:?}");
        assert_eq!(admit(cand, input, floor), Ok(()), "an int8-activation candidate is admitted");

        // A bf16 kernel that rounds the group scale to bf16 before the product (the cheap packed dequantisation).
        let scale_bf16 = |a: &Acts, w: &Stored, r: u32, c: u32| {
            (0..(w.kg * 4) as usize).map(|i| a.value(Some(ActFormat::Bf16), r, i) * round_bf16(round_bf16(f64::from(w.sw[c as usize * (w.kg as usize / 8) + i / 32])) * f64::from(byte(w.w, c as usize * (w.kg as usize * 4) + i)))).sum::<f64>()
        };
        let (cand, input, floor) = class_errors(Input::DEQUANT_BF16, scale_bf16);
        assert_eq!(admit(cand, input, floor), Ok(()), "a bf16 dequantising candidate is admitted: {cand:?} vs {input:?}");

        // The same bf16 kernel with one output wrong by a tenth of its rms is refused (max bound), and so is a kernel
        // 100x off; NaN is refused.
        let wrong = |a: &Acts, w: &Stored, r: u32, c: u32| scale_bf16(a, w, r, c) * if (r, c) == (0, 17) { 1.1 } else { 1.0 };
        let (cand, input, floor) = class_errors(Input::DEQUANT_BF16, wrong);
        assert!(admit(cand, input, floor).is_err(), "a single wrong output fails the maximum: {cand:?} vs {input:?}");
        let (cand, input, floor) = class_errors(Input::PACKED, |a, w, r, c| dot(a, w, Some(Input::PACKED), r, c).0);
        assert_eq!(admit(Errors { rms: f64::NAN, max: 0.0 }, input, floor), Err("non-finite output".into()));
        assert!(admit(Errors { rms: input.rms * 100.0, max: input.max * 100.0 }, input, floor).is_err(), "a kernel 100x off the input resolution is refused");
        assert_eq!(admit(cand, input, floor), Ok(()));
    }

    /// A candidate that consumes its inputs unrounded has no resolution error to scale: the bound falls to the
    /// accumulation floor, which an fp32-accurate kernel meets and a bf16-accurate one does not.
    #[test]
    fn a_zero_input_error_leaves_the_fp32_accumulation_floor() {
        let none = Errors { rms: 0.0, max: 0.0 };
        let floor = Errors { rms: 1e-6, max: 3e-6 };
        assert_eq!(admit(Errors { rms: 5e-6, max: 2e-5 }, none, floor), Ok(()));
        assert!(admit(Errors { rms: 5e-5, max: 2e-4 }, none, floor).is_err());
    }

    #[test]
    fn the_store_round_trips_a_table() {
        let class = Class::of(&DECODE, 12, 1280, 5120).unwrap();
        let entry = Entry {
            slot: "slot".into(),
            class,
            best: "b".into(),
            results: vec![("a".into(), Verdict::Rejected("bad: output".into())), ("b".into(), Verdict::Timed { us: 12.5, gbs: 1800.0, min_us: 12.0, stretched: 0.0 })],
        };
        let line = format!("{}|{}|{}|{}|{}|", entry.slot, class.rows, class.k, class.bytes, entry.best);
        assert!(line.starts_with("slot|"));
        assert_eq!(fnv(&["a"]), fnv(&["a"]));
        assert_ne!(fnv(&["a"]), fnv(&["b"]), "a changed candidate source changes the store key");
    }

    fn us(us: f64) -> Verdict {
        Verdict::Timed { us, gbs: 1.0, min_us: us, stretched: 0.0 }
    }

    /// The portable path is one more timed alternative of a class: it wins where it is faster than every native candidate
    /// (a wide prefill round on a device whose vendor GEMM outruns the dequantising kernel), the native kernel wins where it
    /// is faster (a narrower round), a native kernel keeps a near tie (it needs no decoded copy of the weight), and a
    /// portable path the admission rule refused is never chosen.
    #[test]
    fn the_portable_path_is_chosen_by_measurement_against_the_native_candidates() {
        let class = |native: f64, portable: Verdict| vec![("matmul_fp8_dq_mma_o2".to_owned(), us(native)), (PORTABLE.to_owned(), portable)];
        // An A100's 4096-row round of 17408 x 5120: the portable path at 1.3x the GEMM's rate.
        assert_eq!(fastest(&class(1300.0, us(1000.0))), Some(PORTABLE));
        // Its 1024-row round: the native GEMM ahead.
        assert_eq!(fastest(&class(250.0, us(300.0))), Some("matmul_fp8_dq_mma_o2"));
        assert_eq!(fastest(&class(100.0, us(98.0))), Some("matmul_fp8_dq_mma_o2"), "a native candidate keeps a near tie");
        assert_eq!(fastest(&class(1300.0, Verdict::Rejected("error".into()))), Some("matmul_fp8_dq_mma_o2"));
        // Only the portable path admitted: it is the class's choice, and so "no native kernel for this class".
        let only = vec![("matmul_fp8_dq_mma_o2".to_owned(), Verdict::Rejected("error".into())), (PORTABLE.to_owned(), us(10.0))];
        assert_eq!(fastest(&only), Some(PORTABLE));
        assert_eq!(fastest(&[("a".to_owned(), Verdict::Rejected("error".into()))]), None);
    }

    /// A class whose measured winner is the portable path names it to a caller that can run it, and the fastest native
    /// candidate to one that cannot; the per-row-bucket choice follows the measurement, so a wide round and a narrow one of
    /// the same width and `K` choose differently.
    #[test]
    fn a_table_names_the_portable_path_only_to_a_caller_that_runs_it() {
        let slot = crate::native_upgrade::FP8_SLOT;
        let wide = Class::of(&FP8, 4096, 1280, 17408).unwrap();
        let narrow = Class::of(&FP8, 1024, 1280, 17408).unwrap();
        assert_ne!(wide, narrow);
        let entry = |class, native: f64, portable: f64| {
            let results = vec![("dq".to_owned(), us(native)), ("other".to_owned(), us(native * 2.0)), (PORTABLE.to_owned(), us(portable))];
            Entry { slot: slot.into(), class, best: fastest(&results).unwrap().to_owned(), results }
        };
        let t = Tuned {
            device: "t".into(),
            roof_gbs: None,
            floor_us: None,
            int8_tops: None,
            busy: None,
            entries: vec![entry(wide, 1300.0, 1000.0), entry(narrow, 250.0, 300.0)],
            from_store: false,
            index: OnceLock::new(),
        };
        let p = |m: u32| crate::native_upgrade::fp8_params(m, 1280, 17408, crate::native_upgrade::FP8_BLOCK_128);
        let natives = |n: &str| n != PORTABLE;
        assert_eq!(t.choice(slot, &p(4096), &|_| true).as_deref(), Some(PORTABLE));
        assert_eq!(t.choice(slot, &p(3000), &|_| true).as_deref(), Some(PORTABLE), "every row count of the class");
        assert_eq!(t.choice(slot, &p(4096), &natives).as_deref(), Some("dq"), "a caller without the portable path gets the fastest native");
        assert_eq!(t.choice(slot, &p(1024), &|_| true).as_deref(), Some("dq"));
    }

    /// The portable path is an alternative of the two slots whose callers have one, past the decode regime only.
    #[test]
    fn the_portable_path_is_offered_past_the_decode_regime_of_the_fp8_and_int8_prefill_slots() {
        let decode = backend_api::select::DECODE_REGIME_MAX_ROWS;
        for slot in [crate::native_upgrade::FP8_SLOT, crate::native_upgrade::PREFILL_SLOT] {
            assert!(portable_offered(slot, decode + 1) && portable_offered(slot, 4096), "{slot}");
            assert!(!portable_offered(slot, decode) && !portable_offered(slot, 1), "{slot}");
        }
        assert!(!portable_offered("matmul_i8_gemv", 64));
        assert!(!portable_offered(MOE_SLOT, 64));
        // Every compute-bound class of both grids has the alternative.
        for g in [&FP8, &PREFILL] {
            assert!(g.rows.iter().filter(|&&(_, hi)| !g.streams(hi)).all(|&(_, hi)| hi > decode));
        }
    }

    /// A class the budget did not reach inherits a neighbour's portable choice like any other, and the stored table keeps it.
    #[test]
    fn a_portable_choice_is_inherited_and_stored_like_a_kernel() {
        let slot = crate::native_upgrade::PREFILL_SLOT;
        let mut entries = vec![timed(slot, 7, PORTABLE), untimed(slot, 6)];
        assert_eq!(fill_untimed(&mut entries, |_, _, _| true), 1);
        assert_eq!(entries[1].best, PORTABLE);
        let line = format!("{slot}|7|0|2|{PORTABLE}|matmul_i8_mma:900.00:0:890.00:0.0000;{PORTABLE}:700.00:0:690.00:0.0000\n");
        let t = parse_store(&format!("{STORE_TAG}|dev|1000|5|600|0\n{line}")).expect("a stored table");
        assert_eq!(t.entries[0].best, PORTABLE);
        assert_eq!(t.entries[0].results[1], (PORTABLE.to_owned(), Verdict::Timed { us: 700.0, gbs: 0.0, min_us: 690.0, stretched: 0.0 }));
        assert_eq!(store_results(&t.entries[0].results), line.split('|').nth(5).unwrap().trim_end());
    }
}
