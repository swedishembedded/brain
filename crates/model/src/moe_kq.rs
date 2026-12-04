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

/// Name of the gather kernel specialised to `bits`-wide codes (4 for Q4_K, 8 for Q5_K).
fn gather_name(bits: u32) -> String {
    format!("moe_kq_gemv_gather#CODE_BITS={bits}")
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

/// The kernels the K-quant slot sublayer dispatches, by pipeline index on one [`Gpu`].
#[derive(Clone, Copy, Debug)]
pub struct KqKernels {
    gather: [usize; 2],
    group_sum: usize,
}

impl KqKernels {
    /// The `(name, source)` pairs a model adds to its pipeline list: the gather kernel at each code width and the
    /// activation group sums its correction term reads.
    pub fn pipelines() -> Vec<(&'static str, &'static str)> {
        let mut v: Vec<(&'static str, &'static str)> = [4u32, 8]
            .into_iter()
            .map(|bits| kernels::template::interned("moe_kq_gemv_gather", kernels::MOE_KQ_GEMV_GATHER, &[("CODE_BITS", bits)]).unwrap_or_else(|e| panic!("moe_kq_gemv_gather at {bits}-bit codes: {e}")))
            .collect();
        v.push(("quant_group_sum", kernels::QUANT_GROUP_SUM));
        v
    }

    /// Look the kernels up by name on `g`.
    pub fn resolve(g: &Gpu) -> Result<KqKernels, String> {
        let find = |name: &str| g.kernel_index(name).ok_or_else(|| format!("K-quant slot MoE: kernel '{name}' is not registered on this Gpu (add moe_kq::KqKernels::pipelines)"));
        Ok(KqKernels { gather: [find(&gather_name(4))?, find(&gather_name(8))?], group_sum: find("quant_group_sum")? })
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
}
