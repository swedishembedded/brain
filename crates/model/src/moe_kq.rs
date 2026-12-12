// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements serving of sparse mixture-of-experts GGUF
// releases in the K-quant precision they were published in for its clients.
// If your team needs expertise in running Q4_K/Q5_K expert banks on the GPUs
// it already owns, without re-encoding them to a wider format, then you can
// procure our services by sending an email to info@swedishembedded.com.

//! Affine K-quant (Q4_K, Q5_K) expert banks for the slot-gather sparse-MoE
//! sublayer ([`crate::moe_i8`]'s sibling): one projection of every expert of a
//! layer as ONE fused bank held as stored, and the gather GEMV that reads each
//! routed slot's expert out of it by id.
//!
//! From a crossover row count up the slots are ordered by expert (`moe_route_*`, [`crate::moe_i8`]'s routing table) and
//! the grouped product decodes each weight group once for up to eight slots of its expert (`moe_kq_grouped`), with the
//! gather's arithmetic to the bit: the WGSL references equal each other, and so do the native candidates (one tile
//! code), so a slot's output does not depend on how many rows its call carries.
//!
//! The bank is [`crate::ops::Weight::KQuant`]'s device layout stacked over
//! experts: expert `e`'s `[n, k]` matrix is rows `e*n .. (e+1)*n` of every
//! plane, so a K-quant release's stacked expert tensor becomes a bank by the
//! same row-by-row relayout any K-quant linear takes. The product reads the
//! int8-quantised activation next to its per-group sums (`quant_group_sum`),
//! exactly as a dense K-quant product does ([`crate::ops::Ops::act_kq`]).

use gpu_core::select::Dtype;
use gpu_core::{DeviceBuffer, Dispatch, Gpu, Step};

use crate::int8::GROUP;

/// Weight rows one `moe_kq_gemv_gather` workgroup covers (64 threads, 16 lanes per row): the kernel's own constant,
/// restated to size its grid.
const GATHER_COLS: u32 = 4;

/// Name of kernel `base` (`moe_kq_gemv_gather` or `moe_kq_grouped`) specialised to `bits`-wide codes (4 for Q4_K, 8 for
/// Q5_K).
fn kernel_name(base: &str, bits: u32) -> String {
    format!("{base}#CODE_BITS={bits}")
}

/// The K-quant code width of a bank tier: 4 for [`Dtype::Q4K`], 8 for [`Dtype::Q8K`] (a Q5_K bank holds its codes in
/// 8 bits). `None` for any other tier.
pub fn code_bits(tier: Dtype) -> Option<u32> {
    match tier {
        Dtype::Q4K => Some(4),
        Dtype::Q8K => Some(8),
        _ => None,
    }
}

/// One projection of every expert of a layer, held as an affine K-quant (see this module's doc). `blocks` is the
/// number of stacked `[n, k]` matrices: the experts, plus one when the shared expert rides in the bank.
pub struct KqBank {
    /// `[blocks * n, k * bits / 32]` unsigned codes, `32 / bits` per word, low bits first.
    pub wq: DeviceBuffer,
    /// `[blocks * n, ceil(k / 32 / 2)]` packed per-group `(sc, m)` byte pairs.
    pub wsm: DeviceBuffer,
    /// `[blocks * n, ceil(k / 256)]` packed per-super-block `(d, dmin)` f16 pairs.
    pub wd: DeviceBuffer,
    /// Output width of one expert's matrix.
    pub n: u32,
    /// Contraction width, a multiple of 256 (one K-quant super-block).
    pub k: u32,
    pub blocks: u32,
    /// Code width: 4 ([`Dtype::Q4K`]) or 8 ([`Dtype::Q8K`]).
    pub bits: u32,
}

impl KqBank {
    /// The tier the bank is held at.
    pub fn tier(&self) -> Dtype {
        if self.bits == 4 {
            Dtype::Q4K
        } else {
            Dtype::Q8K
        }
    }
}

/// Rows of a sublayer call from which the grouped product's WGSL reference beats the gather: it re-reads an expert's
/// codes once per tile of eight slots but decodes them in a generated loop, so it pays only once every expert holds
/// many slots (measured on a P40 at the 35B-A3B's Q4_K expert shapes, top-8: it ties the gather at the crossover and falls
/// behind it only when rows are fewer; `measure_the_grouped_product_against_the_gather` reproduces it). Where native candidates serve both products the crossover is [`NATIVE_GROUPED_MIN_ROWS`]
/// ([`KqKernels::grouped_min_rows`]).
pub const REFERENCE_GROUPED_MIN_ROWS: u32 = 128;

/// Rows of a sublayer call from which the native grouped product beats the native gather. The two share one tile code
/// and write the same bits for a slot, so the choice is speed only (measured on a P40 at the 35B-A3B's Q4_K expert
/// shapes, top-8, by `measure_the_grouped_product_against_the_gather`: the grouped product takes longer than the
/// gather at the fewest rows, the times meet near this row count, and past it the grouped product takes less).
pub const NATIVE_GROUPED_MIN_ROWS: u32 = 36;

/// The slots of a sublayer call ordered by expert: `moe_route_scan`'s table and `moe_route_emit`'s permutation.
pub struct Routes<'a> {
    pub tab: &'a DeviceBuffer,
    pub perm: &'a DeviceBuffer,
    pub slots: u32,
    /// Experts the table covers (the bank's blocks).
    pub experts: u32,
}

/// The int8 activation rows a product reads: `xq` (`[rows, k / 4]`), its group scales `sx` (`[rows, k / 32]`), and
/// `xdiv`, the slots that share one row (slot `s` reads row `s / xdiv`).
pub struct SlotAct<'a> {
    pub xq: &'a DeviceBuffer,
    pub sx: &'a DeviceBuffer,
    pub xdiv: u32,
}

/// The kernels the K-quant slot sublayer dispatches, by pipeline index on one [`Gpu`].
#[derive(Clone, Copy, Debug)]
pub struct KqKernels {
    gather: [usize; 2],
    grouped: [usize; 2],
    group_sum: usize,
}

impl KqKernels {
    /// The `(name, source)` pairs a model adds to its pipeline list: the gather and grouped kernels at each code width
    /// and the activation group sums the gather's correction term reads.
    pub fn pipelines() -> Vec<(&'static str, &'static str)> {
        let mut v: Vec<(&'static str, &'static str)> = [("moe_kq_gemv_gather", kernels::MOE_KQ_GEMV_GATHER), ("moe_kq_grouped", kernels::MOE_KQ_GROUPED)]
            .into_iter()
            .flat_map(|(base, src)| [4u32, 8].map(|bits| kernels::template::interned(base, src, &[("CODE_BITS", bits)]).unwrap_or_else(|e| panic!("{base} at {bits}-bit codes: {e}"))))
            .collect();
        v.push(("quant_group_sum", kernels::QUANT_GROUP_SUM));
        v
    }

    /// Look the kernels up by name on `g`.
    pub fn resolve(g: &Gpu) -> Result<KqKernels, String> {
        let find = |name: &str| g.kernel_index(name).ok_or_else(|| format!("K-quant slot MoE: kernel '{name}' is not registered on this Gpu (add moe_kq::KqKernels::pipelines)"));
        let both = |base: &str| -> Result<[usize; 2], String> { Ok([find(&kernel_name(base, 4))?, find(&kernel_name(base, 8))?]) };
        Ok(KqKernels { gather: both("moe_kq_gemv_gather")?, grouped: both("moe_kq_grouped")?, group_sum: find("quant_group_sum")? })
    }

    /// The group sums `xgs` (`[rows, k / 32]` f32) of `rows` int8-packed activation rows `xq` (`[rows, k / 4]`): the
    /// term every affine K-quant product subtracts. `k` must be a multiple of 32.
    pub fn group_sums(&self, g: &Gpu, xq: &DeviceBuffer, xgs: &DeviceBuffer, rows: u32, k: u32) -> Step {
        assert_eq!(k % GROUP as u32, 0, "K-quant activation K must be a multiple of {GROUP} (got {k})");
        g.step(self.group_sum, &[xq, xgs], &[rows, k], rows * k / GROUP as u32)
    }

    /// One launch computing every slot's projection over `bank`: slot `s` reads expert `ids[s]`'s rows and the
    /// activation row `s / xdiv` (`xq`, its scales `sx` and group sums `xgs`), and writes `out[s, 0..n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather(&self, g: &Gpu, bank: &KqBank, slots: u32, xq: &DeviceBuffer, sx: &DeviceBuffer, xgs: &DeviceBuffer, ids: &DeviceBuffer, xdiv: u32, out: &DeviceBuffer) -> Step {
        let kernel = self.gather[usize::from(bank.bits == 8)];
        g.dispatch(kernel, &[xq, sx, ids, &bank.wq, &bank.wsm, &bank.wd, xgs, out], &[slots, bank.k, bank.n, xdiv], Dispatch::Workgroups(slots * bank.n.div_ceil(GATHER_COLS)))
    }

    /// The row count from which a sublayer call over `bank` on `g` orders its slots by expert and runs
    /// [`Self::grouped`] instead of [`Self::gather`]: [`NATIVE_GROUPED_MIN_ROWS`] where the device runs the grouped
    /// product natively (its gather is then native too), [`REFERENCE_GROUPED_MIN_ROWS`] on the WGSL reference.
    pub fn grouped_min_rows(&self, g: &Gpu, bank: &KqBank) -> u32 {
        let kernel = self.grouped[usize::from(bank.bits == 8)];
        let params = [bank.blocks + 1, bank.k, bank.n, 1, bank.blocks];
        if g.native_kernel_for(kernel, &params).is_some() {
            NATIVE_GROUPED_MIN_ROWS
        } else {
            REFERENCE_GROUPED_MIN_ROWS
        }
    }

    /// One launch computing every slot's projection over `bank` with the slots ordered by expert (`routes`): each weight
    /// group is decoded once for up to [`crate::moe_i8::GROUPED_MR`] slots of its expert. Writes `out[s, 0..n]` for every
    /// slot `s`, equal bit for bit to [`Self::gather`]'s; needs no activation group sums.
    pub fn grouped(&self, g: &Gpu, bank: &KqBank, routes: &Routes, act: &SlotAct, out: &DeviceBuffer) -> Step {
        let kernel = self.grouped[usize::from(bank.bits == 8)];
        // Worst-case tile count; a workgroup past the real count finds the table's end and exits.
        let tiles = routes.experts + routes.slots.div_ceil(crate::moe_i8::GROUPED_MR);
        g.dispatch(
            kernel,
            &[act.xq, act.sx, routes.tab, routes.perm, &bank.wq, &bank.wsm, &bank.wd, out],
            &[tiles, bank.k, bank.n, act.xdiv, routes.experts],
            Dispatch::Workgroups(tiles * bank.n.div_ceil(crate::moe_i8::GROUPED_COLS)),
        )
    }
}
