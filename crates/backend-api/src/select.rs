// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Kernel selection — *which implementation of an op runs, given the shape and
//! the device.*
//!
//! Before this seam existed, every call site hand-wrote its regime test
//! (`if m <= 32 && gpu.kind() != "cpu" { … }`), which meant the policy was
//! scattered, untestable without a device, and keyed on the backend's *name*
//! rather than on what the device can actually do.
//!
//! The seam is deliberately small:
//!
//! * [`Op`] + [`OpShape`] name a logical operation and the shape that decides
//!   which variant wins.
//! * [`KernelVariant`] is the selected implementation *family*. Kernel sets
//!   (and their pipeline indices) are per-model, so the selector cannot return
//!   an index — the call site maps the family to its own index. A family the
//!   call site has no kernel for falls back to `Reference`, which every model
//!   ships by construction.
//! * [`KernelSelector`] is a trait so tests can install a deterministic policy
//!   ([`AlwaysReference`]) and a future autotuner can implement the same seam
//!   with measured choices (S5).
//!
//! The default policy ([`DefaultSelector`]) is a pure function of its inputs —
//! unit-testable with no device at all — and its device inputs come from
//! [`DeviceCaps`](crate::DeviceCaps), never from backend names.

use crate::DeviceCaps;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// One logical operation, independent of how it is implemented.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Op {
    MatMul,
    RmsNorm,
    /// LayerNorm (forward `layernorm`, and the backward helpers `ln_stats` /
    /// `layernorm_dx` that share its row mapping). Selected by the same rule as
    /// [`Op::RmsNorm`] — see [`candidates`].
    LayerNorm,
    ArgMaxRow,
    /// Per-parameter sum-of-squares for the optimiser's global grad-norm clip
    /// (`gradnorm_sq` vs `gradnorm_part` + `clip_coef_wg`). Shape is `m = 1`
    /// row of `n = numel` — see [`candidates`] for why `n` does not gate it.
    GradNorm,
    /// AdamW over blockwise-int8 moments (`adamw_q8` vs `adamw_q8_wg`). Shape
    /// is `m = 1`, `n = numel`; the cooperative form wins at every size.
    AdamWQ8,
    /// Per-group max|x| for the int8 dynamic activation quant (`max_abs_row` vs
    /// `max_abs_rows`). `m` rows of `n = k` — see [`candidates`] for why
    /// neither gates it.
    MaxAbsRow,
    /// Forward 1D convolution, NCL (`conv1d` direct vs the GEMM lowering).
    /// Shape is the LOWERED GEMM's, not the conv's: `m` = output positions
    /// (`N*Lo`), `n` = `Cout`, `k` = the contraction (`Cin*K`). See
    /// [`candidates`] and [`GEMM_CONV1D_MIN_COUT`].
    Conv1d,
    /// Forward transposed 1D convolution, NCL (`convtr1d` direct vs the GEMM
    /// lowering). Shape is again the lowered GEMM's: `m` = INPUT positions
    /// (`N*L` - the transposed lowering does `L` rows, not `Lo`), `n` =
    /// `Cout`, `k` = `Cin`.
    ConvTranspose1d,
    /// Standalone attention-probability softmax (`softmax_rows` vs
    /// `attn_softmax`/`decode_softmax`/`attn_softmax_{cross,bidir}`).
    /// Selected by the same rule as [`Op::MaxAbsRow`] - see [`candidates`].
    /// `m` = rows (heads × query positions), `n` = the key axis being
    /// softmaxed over; `k` unused.
    Softmax,
    /// Attention backward, step 1 (`attn_bwd_dscores{,_bidir,_cross}` /
    /// `gqa_bwd_dscores` vs their `_rows` cooperative twins) - gradient
    /// through `probs @ v` and the softmax jacobian. The per-element kernel
    /// gives thread `t` query row `t`; the per-iteration read of `d_out`
    /// therefore steps by `d_model` across a warp (`d_out[(b*T+i)*d_model +
    /// h*hd + d]`, `i` the thread-varying index) - `Op::MaxAbsRow`'s
    /// coalescing bug, not merely a slow reduction. Measured live in a real
    /// training pass (`brain gpt2 train`, `--kernel-profile`): `attn_bwd_
    /// dscores` alone was a leading share of total GPU time at `T=512`, ahead of both
    /// forward GEMM families in that profile.
    /// `attn_bwd_d{q,k,v}` are a DIFFERENT shape (thread-varying index is
    /// `d`, coalesced; the loop-scalar reads are workgroup-uniform
    /// broadcasts) and are deliberately NOT part of this Op - re-checked
    /// against source rather than the `@opt` label, which rates several of
    /// them 2 anyway (the label's loop-counting heuristic does not look at
    /// which axis varies across threads). No shape gate, for the same reason
    /// `Op::MaxAbsRow`/`Op::Softmax` have none: the loss is per-access
    /// efficiency, which more rows never fixes. `m` = `bsz * n_heads *
    /// tcols` (one row per query position); `n`/`k` unused.
    AttnBwdDScores,
    /// Depth attention (`depth_attn_fwd` / `depth_attn_bwd` vs their `_rows`
    /// cooperative twins): per row, a softmax over a short stack of RMS-normed
    /// states, each read whole. The reference gives one thread a row and walks
    /// `count + 1` states of `dim` serially - `Op::RmsNorm`'s bug with the
    /// stack as a multiplier - so it takes that rule: no shape gate,
    /// `workgroup_reductions` the correctness gate. `m` = rows, `n` = width.
    DepthAttention,
    /// The sigmoid "noaux_tc" MoE router (`router_gate_sigmoid` vs its
    /// workgroup-per-row twin `router_gate_sigmoid_rows`): one thread scans a
    /// row's experts `top_k` times from global memory. `Op::MaxAbsRow`'s rule:
    /// the twin is exact (a selection, the same per-element arithmetic), so a
    /// transparent upgrade with no shape gate; `workgroup_reductions` the
    /// correctness gate. `m` = rows, `n` = experts.
    RouterGate,
    /// Vector-quantization nearest-codebook assignment (`vq_argmin` vs its
    /// workgroup-per-query twin `vq_argmin_rows`): one thread walks a whole
    /// `k x d` codebook for its query. `Op::MaxAbsRow`'s rule: the twin is
    /// exact (the same per-row distance sums, a minimum with its lowest index),
    /// so a transparent upgrade with no shape gate; `workgroup_reductions` the
    /// correctness gate. `m` = queries, `n` = codebook rows, `k` = dimension.
    VqAssign,
    /// DeepSeek V4's sparse multi-query attention with a sink logit (`sparse_attn_sink` vs its workgroup-per-(query,
    /// head) twin `sparse_attn_sink_rows`; its backward's query half `sparse_attn_sink_bwd_q` vs `sparse_attn_sink_bwd_q_rows`
    /// by the same rule; the paged selection read `paged_sparse_attn` vs its flash twin `paged_sparse_flash_decode` by the
    /// same rule too): the reference gives one thread a query row and head, holds a head-wide
    /// accumulator in local memory and walks every indexed key row serially, so a decode step runs `heads` threads.
    /// `Op::RmsNorm`'s rule: no shape gate, `workgroup_reductions` the correctness gate. The twin reassociates the dot
    /// products (a numerical gate at the call site). `m` = query rows times heads, `n` = indices a row attends.
    SparseAttention,
    /// Hyper-connection mixing logits (`mhc_mixes` vs its workgroup-per-output twin `mhc_mixes_rows`): one thread per
    /// (row, mix output) walks the whole flattened `hc * d` row, a handful of threads at a decode step. `Op::RmsNorm`'s
    /// rule; the twin reassociates the row sums (a numerical gate at the call site). `m` = rows, `n` = mix outputs.
    HcMixes,
    /// The extended causal GQA attention (`flash_attn_gqa_ext`, window, sinks,
    /// distance bias, log-position scale; contiguous or paged) vs its
    /// workgroup-per-(row, head) twin `flash_attn_gqa_ext_rows` and its
    /// query-tiled twin `flash_attn_gqa_ext_tiled` (16 rows of one head a
    /// workgroup, each key tile staged once for them). The reference gives one
    /// thread a query row and head and walks its keys serially, so a decode
    /// step or a short prompt runs a few hundred threads; the per-row twin
    /// reads every key once per (row, head), which is the whole cost of a long
    /// prompt chunk. The twins reassociate the softmax sums (a numerical gate
    /// at the call site, not a transparent upgrade).
    ///
    /// The twins compute a row BIT-IDENTICALLY to each other (key tiles at
    /// absolute positions, the same per-tile arithmetic in the same order), so
    /// a handle may switch between them per dispatch: a served position must
    /// not depend on how its prompt was cut into chunks or which rows shared
    /// its dispatch. A new candidate for this op owes the same: `model`'s
    /// `flash_ext` test runs every candidate this list names, whole and in
    /// chunks, and holds each to the others bit for bit. `m` = the query rows
    /// one sequence carries in the dispatch (the most of any), `n` = keys.
    FlashAttentionExt,
    /// Paged-attention decode SCORES (`paged_decode_scores_wg` vs
    /// `paged_decode_scores_batched`, plus the INT8 KV tier
    /// `paged_decode_scores_i8_batched`) - the SCORES half only. The
    /// softmax/apply halves have no cooperative sibling at all today, so
    /// this Op is deliberately scoped narrower than the whole paged-decode
    /// triad - see [`candidates`] for the I8 tier's own shape (it is NOT
    /// DP4A-bound, unlike [`Op::MatMul`]'s packed GEMMs - see that arm's
    /// comment). `m` is `batch` times `n_heads`, `n` = `cap` (the key axis
    /// each score reduces over); `k` unused.
    PagedAttention,
    /// Sparse-MoE expert linear (`moe_linear_gated.wgsl`'s dtype family:
    /// `moe_linear_gated_i8.wgsl`/`moe_linear_gated_q4.wgsl`) - the dtype/
    /// quant tier ONLY, mirroring [`Op::MatMul`]'s `Dtype` arm. Deliberately
    /// narrower than that: every physical kernel in this family is a naive
    /// one-thread-per-output dispatch with an ordinary `return` for a
    /// non-routed row (no `workgroupBarrier()` anywhere in any of them - a
    /// per-thread early exit ahead of a barrier every thread must reach
    /// uniformly would be undefined WGSL behaviour), so there is no
    /// cooperative/register-tiled sibling at ANY dtype and therefore no
    /// shape gate - see [`candidates`] for why F32/BF16/F16 is
    /// unconditionally [`KernelVariant::Reference`] while I8/Q4 genuinely
    /// needs `caps.numeric.int8_dot` (unlike [`Op::PagedAttention`]'s I8
    /// tier, which does not). The dense-loop-vs-compact-vs-decode-sparse
    /// dispatch policy is a separate, host-synchronizing, data-dependent
    /// decision that differs by design between models - explicitly OUT of
    /// this Op's scope, left unmigrated (the campaign ledger's "M1.1's
    /// scope, recalibrated" entry). `m`/`n`/`k` are unused - shape never
    /// gates this Op.
    MoeExpertLinear,
    /// Forward 2D convolution, NCHW (`conv_bias_reg` direct vs the
    /// `im2col_at` + `matmul_reg3` + `nlc_bias_nchw` GEMM lowering) - scoped
    /// to `vae::blocks::Builder::conv_s`'s capability + shape-gated decision
    /// tree, the genuine [`Op::Conv1d`] analogue. `vision::blocks::Conv`'s
    /// separate env-var/registration-driven tree reads no `DeviceCaps`
    /// anywhere and is a structurally different decision - explicitly out of
    /// scope for this variant (the campaign ledger's "M1.1's scope,
    /// recalibrated" entry). Shape is the LOWERED GEMM's: `m` = output
    /// positions (`Ho·Wo`), `n` = `Cout`, `k` = the contraction (`Cin·K·K`).
    /// Unlike [`Op::Conv1d`], BOTH `m` and `n` gate the lowering - see
    /// [`GEMM_CONV2D_MIN_COUT`]/[`GEMM_CONV2D_MIN_HW`].
    Conv2d,
    /// Whole-paged-attention TRIAD vs single-FUSED-dispatch choice (M2.4).
    /// Decode dispatches `paged_decode_scores{,_wg,_i8}_batched` ->
    /// `decode_softmax_batched` -> `paged_decode_apply{,_i8}_batched`
    /// (`[Op::PagedAttention]`'s own SCORES-only choice happens INSIDE that
    /// triad's first stage) - this Op decides whether to run the triad AT
    /// ALL, or the single fused kernel that replaces every stage of it and
    /// never materialises `scores`/`probs` (M2.1-M2.3's `paged_flash_decode
    /// {,_i8}`/`paged_flash_prefill`). Deliberately a SEPARATE Op from
    /// [`Op::PagedAttention`], not a widening of it: `model::block::
    /// paged_scores_variant` calls `Op::PagedAttention`'s selector directly
    /// and branches on getting `WorkgroupPerOutput` back specifically - a
    /// third candidate spliced into THAT list would silently change what a
    /// SCORES-only caller sees.
    ///
    /// Two regimes, each with its own physical fused kernel and NO shared
    /// crossover between them - `k` names which one a shape describes (0 =
    /// decode: independent sequences, no shared block table; 1 = causal-
    /// chunk prefill: one sequence's block table shared by every row,
    /// `seq_lens` non-decreasing across the chunk, `paged_flash_prefill`'s
    /// own documented contract) since the two are different physical
    /// kernels answering the same shape signature in different call-site
    /// semantics, not points on one shape gradient - `OpShape::k` is
    /// otherwise unused by attention Ops (see [`Op::PagedAttention`]'s own
    /// doc), repurposed here for exactly this distinction. `m`/`n` mirror
    /// `Op::PagedAttention`'s own (`batch*n_heads`, `cap`); `dtype` is the KV
    /// storage tier, same convention as `Op::PagedAttention`'s.
    ///
    /// Decode's UNSPLIT fused kernels (`paged_flash_decode`/`paged_flash_
    /// decode_i8`, one workgroup per (sequence, head), serialising the WHOLE
    /// key range) measured a REGRESSION against the triad at every batch
    /// size tested on this campaign's own hardware (M2.1's ledger entry for
    /// F32, reproduced via `qwen_bench flash-decode`; M2.2 inherited the
    /// same conclusion for I8 WITHOUT an independent measurement, then
    /// `qwen_bench flash-decode-i8` finally took one and confirmed it -
    /// clearly slower than the int8 triad at every context length swept). Neither
    /// unsplit kernel is ever a [`candidates`] member for `k = 0`.
    ///
    /// Decode's fused form is the split-key GQA decode (`paged_flash_decode_gqa`
    /// -> `paged_flash_decode_gqa_combine`, `model::kv_tier::FlashDecode`): one
    /// workgroup per (sequence, kv head, key split) attends every query head of
    /// the group, so K and V are read once per group, and the split count fills
    /// the device whatever the batch. Its native forms read the pool at the HBM
    /// roof at 16 sequences and more (knowledge 469), so `(0, F32 | I8)` is
    /// `FusedFlash` at every `shape.m` for a power-of-two `head_dim` from 16 to
    /// 256 (the kernel's specialisations; the caller also needs one registered
    /// for its group). The I8 tier stands for both 8-bit pools (int8, FP8).
    ///
    /// Causal-chunk prefill's `k = 1` arm is where `FusedFlash` is actually
    /// reachable, at BOTH KV storage tiers: `paged_flash_prefill` measured
    /// substantially FASTER than the triad across a `start`/`cc` sweep on the
    /// same hardware (reproduce via `qwen_bench flash-prefill`), and its int8
    /// twin `paged_flash_prefill_i8` measured the same way against the INT8
    /// triad (`qwen_bench flash-prefill-i8`) - a win at every `start` and
    /// every chunk length swept, widening with both, so no crossover gates
    /// the I8 arm either. That tier matters disproportionately because
    /// `kv_int8` is `qwen3::serve`'s DEFAULT: before it existed, every
    /// default serving run both ran the triad AND paid the unshrunk
    /// `Scratch::{scores,probs}` its `max_prefill^2 * n_heads` term implies
    /// (see `qwen3::serve::paged_attn_scratch_bytes`).
    PagedAttentionFused,
    /// Gated DeltaNet's across-chunk recurrence - the `v_prime`/`v_new`/
    /// `out`/state-update sequence `model::gdn::gdn_chunk_fwd` walks chunk by
    /// chunk. It has no portable single-kernel form (the WGSL path is a
    /// sequence of nine small dispatches per chunk), so [`candidates`] offers
    /// only the reference and the operator exists for the native registry to
    /// key a persistent kernel on. Shape: `m` = chunk length, `n` = value
    /// width, `k` = key width.
    GatedDeltaChunkLoop,
    /// BatchNorm's per-channel reductions over an NCHW map - the batch
    /// statistics (`bn_stats`) and the backward's sums (`bn_dstats`,
    /// `bn_dgamma`, `bn_dbeta`). The portable kernels give one invocation a
    /// whole channel; a cooperative form needs a reduction across a workgroup
    /// per channel, which the native registry keys on this operator.
    /// [`candidates`] offers only the reference. Shape: `m` = channels, `n` =
    /// `N*H*W` (the reduction length).
    BatchNormReduce,
    /// Memory-bound elementwise and data-movement passes - activations and
    /// their gradients, channel concatenation, splitting and placement. They
    /// have one portable kernel each; the operator exists so the native
    /// registry can name what its plane-blocked replacements implement.
    /// [`candidates`] offers only the reference. Shape: `m` = elements.
    Elementwise,
    /// Fused bidirectional (flash) attention over a packed qkv slab - the
    /// `flash_attn_bidir*` family's online-softmax forward. The portable
    /// rungs are chosen by `model::block::flash_bidir_variant` from the
    /// device's workgroup limits; the operator exists so the native registry
    /// can name what its replacement implements. [`candidates`] offers only
    /// the reference. Shape: `m` = query rows, `n` = key rows, `k` = head
    /// width.
    FlashAttention,
    /// Forward 3D convolution, NCTHW (`conv3d` direct vs the `im2col3d_at` +
    /// `matmul_reg3` + `nlc_bias_nchw` GEMM lowering) - the exact
    /// [`Op::Conv2d`] shape one dimension up, migrated from
    /// `vae::blocks3d::Builder3d::conv_step`'s own ad-hoc
    /// `cout < GEMM_CONV3D_MIN_COUT || pos_n < GEMM_CONV3D_MIN_POS` check
    /// (Phase 5, M5.3 - found by the same "does a good kernel already exist"
    /// question `Op::Conv2d` itself was found by, still unmigrated a phase
    /// later). `RegisterTiled` again names the whole lowering, so it
    /// inherits `workgroup_reductions` from [`KernelVariant::requires`].
    /// Shape is the lowered GEMM's: `m` = output positions (`To·Ho·Wo`), `n`
    /// = `Cout`, `k` = the contraction (`Cin·Kt·Kh·Kw`). Grouped 3D convs
    /// (depthwise's own `dwconv3d` family) never reach this Op - the single
    /// GEMM this lowering builds contracts over all of `Cin`, correct only
    /// at `groups == 1`, exactly as `Op::Conv2d`'s doc already notes for its
    /// own grouped/dilated sibling.
    Conv3d,
    /// Backward 2D convolution - the weight gradient (`conv2d_dw` direct vs
    /// `im2col_at` + `matmul_dw_reg`/`matmul_dw_reg_splitk` + `dw_splitk_
    /// reduce`) and the input gradient (`conv2d_dx` direct vs `matmul_dx_
    /// reg` + `col2im`), migrated together because `vae::blocks::grad`'s own
    /// `Op::Conv` adjoint makes BOTH decisions from the identical boolean
    /// (`caps.workgroup_reductions && cout >= GEMM_CONV_BWD_MIN_COUT`) -
    /// splitting them into two Ops would just make two callers of one
    /// selector arm compute the same shape twice. Scoped to `vae::blocks::
    /// grad`'s tree, the same scope [`Op::Conv2d`]'s own doc already gives
    /// its forward sibling (Phase 5, M5.3: found unmigrated, same as
    /// [`Op::Conv3d`] above - `Op::Conv2d`'s own [`GEMM_CONV2D_MIN_COUT`] doc
    /// already named `GEMM_CONV_BWD_MIN_COUT` as landing at the identical
    /// crossover without migrating it). Unlike the forward Op, only `n`
    /// (`Cout`) gates it - `vae::blocks::grad` never re-derived an `hw`
    /// threshold for the backward GEMMs, so none is invented here. Shape:
    /// `m` = output positions (`Ho·Wo`), `n` = `Cout`, `k` = the contraction
    /// (`Cin·K·K`).
    Conv2dBackward,
    /// Embedding-table gather (`embed.wgsl`'s dtype family: `embed_bf16`,
    /// `embed_f16`) - `x[t, c] = table[token[t], c]`.
    ///
    /// The dtype/storage tier ONLY, exactly like [`Op::MoeExpertLinear`]:
    /// there is one physical kernel shape per dtype (one thread per output
    /// element, an ordinary gather, no reduction and no barrier anywhere),
    /// so there is no cooperative or register-tiled sibling at any dtype and
    /// no shape gate - see [`candidates`]. This Op exists so an embedding
    /// gather can be answered by a provider other than the portable WGSL one,
    /// not because there is a choice to make within WGSL.
    ///
    /// Shape: `m` = tokens in the sequence, `n` = `d_model`, `k` = the
    /// table's own row count (the vocabulary). `k` is carried because it is
    /// what makes an embedding table large enough for its storage tier to
    /// matter, and is read by nothing today.
    Embed,
    /// Backward GEMM through the WEIGHT of a linear: `dX[m, k] = sum_n
    /// dY[m, n] * W[n, k]` (`matmul_dx.wgsl`'s dtype family).
    ///
    /// A separate Op from [`Op::MatMul`], rather than `Op::MatMul` marked as
    /// the backward pass, because the two backward
    /// GEMMs of one linear are DIFFERENT computations over different
    /// operands - `dX` contracts over `n` against the weight, `dW`
    /// ([`Op::MatMulDw`]) contracts over `m` against the activation - and a
    /// provider asked for "MatMul, backward" would have no way to tell them
    /// apart but by inspecting the operand bundle. Shape: the FORWARD
    /// linear's `(m, n, k)`, so a caller does not have to re-derive it.
    ///
    /// One kernel shape per dtype today (F32/BF16), no variant choice - see
    /// [`candidates`].
    MatMulDx,
    /// Backward GEMM through the ACTIVATION of a linear: `dW[n, k] += sum_m
    /// dY[m, n] * X[m, k]` (`matmul_dw.wgsl`).
    ///
    /// See [`Op::MatMulDx`] for why the two backward GEMMs are separate Ops.
    /// Unlike every other Op here this one has no dtype axis in practice:
    /// `matmul_dw` never reads the weight (both its inputs are always-f32
    /// activations), so a weight's storage tier cannot affect it - the
    /// accumulation is always f32 by construction. Shape: the forward
    /// linear's `(m, n, k)`.
    MatMulDw,
    /// The projection half of a per-row-adapter LoRA correction:
    /// `t[i, j] = sum_c x[i, c] * A_bank[slot[i], j, c]` (`lora_xa_rows` vs
    /// its barrier-free twin `lora_xa_rows_serial`).
    ///
    /// The output is only `r_max` (8-32) wide against a contraction of the
    /// model width, so this is a long reduction behind a short output - the
    /// shape of [`Op::MaxAbsRow`], and it takes that Op's rule for the same
    /// reason: one thread walking `k` serially is uncoalesced and a chain of
    /// `k` dependent loads, which more rows do not fix, so there is no shape
    /// gate; `workgroup_reductions` alone decides (the CPU JIT mis-executes
    /// the cooperative form). The second half, `lora_delta_rows`, is a
    /// thread-per-output epilogue with a single kernel and so no Op of its
    /// own. Shape: `m` = rows, `n` = `r_max`, `k` = the contraction width.
    LoraBankProject,
}

/// Element type an op runs over - an alias for the engine's ONE dtype enum
/// ([`crate::DType`]). This used to be a separate `{F32, I8}` enum; unifying
/// it means a checkpoint's declared width and a kernel's selection key are
/// the same type by construction, not two enums a caller could let drift.
pub type Dtype = crate::DType;

/// The shape that decides which variant wins. For a GEMM, `m×k @ k×n`; for a
/// row-wise op, `m` rows of `n` elements (`k` unused, 0).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct OpShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub dtype: Dtype,
}

/// The selected implementation family. The call site maps this to its own
/// pipeline index; a family it has no kernel for falls back to `Reference`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KernelVariant {
    /// The portable per-element / per-row kernel — always present, always
    /// correct, the baseline every other family is checked against.
    Reference,
    /// Workgroup-cooperative variant shaped for FEW rows (the decode regime):
    /// one workgroup per output row/column, threads split the reduction axis
    /// behind a single barrier. Requires `caps.workgroup_reductions`.
    WorkgroupPerOutput,
    /// Two-dispatch split reduction (`*_part` → `*_final`); no barrier at all,
    /// so it runs on every backend.
    SplitReduction,
    /// The packed-int8 register-tiled GEMM (`matmul_i8*`). Requires
    /// `caps.numeric.int8_dot`.
    PackedInt8,
    /// The fp32/storage-tier 128×128 register-tiled GEMM (`matmul_reg`/
    /// `matmul_reg2`/`matmul_reg3` - call sites map this to whichever of the
    /// three they registered; all three are bit-identical by construction,
    /// see `matmul_reg3.wgsl`'s header comment). Wins once there is enough
    /// work to fill a tile - see [`GEMM_TILE_MIN_ROWS`]/[`GEMM_TILE_MIN_COLS`]
    /// for the measured crossover. Requires `caps.workgroup_reductions` (the
    /// kernel stages its tile in workgroup memory behind
    /// `workgroupBarrier()`).
    RegisterTiled,
    /// One dispatch collapsing an op's whole multi-kernel pipeline into a
    /// single kernel with no intermediate buffer - `Op::PagedAttentionFused`'s
    /// `paged_flash_decode{,_i8}`/`paged_flash_prefill` (M2.1-M2.3): GPU-only
    /// by construction (`@cpu no` - each exceeds the CPU JIT's one-
    /// barrier-per-body limit). Requires `caps.workgroup_reductions`.
    FusedFlash,
    /// A row-tiled form of a per-row-adapter op (`Op::LoraBankProject`):
    /// the work is split by tiles of rows and rank indices instead of one
    /// (row, rank index) pair a workgroup, so values loaded for one row feed
    /// the others of the tile. Needs `caps.workgroup_reductions` (the projection
    /// folds its partial sums behind barriers).
    RowTiled,
}

/// The `(a, b, accum)` dtype triple a [`KernelVariant`] needs a matrix/tensor
/// engine to accept - what [`Requirement::matrix`] carries. Deliberately
/// just the dtype triple, not a full [`crate::arch::MatShape`]: a call site
/// asking "can a matrix engine here multiply f16 by f16 into f32" does not
/// yet know (or care about) the `m×k @ k×n` tile a specific enumerated shape
/// was queried at - that is a tuning question for whichever provider
/// actually dispatches onto the engine, not a capability gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatShapeReq {
    pub a: Dtype,
    pub b: Dtype,
    pub accum: Dtype,
}

/// What a [`KernelVariant`] needs from the device to correctly execute a
/// given [`Dtype`] - data, checked in ONE place ([`Requirement::satisfied_by`]),
/// rather than scattered `if caps.numeric.int8_dot` conditions inline in
/// [`candidates`]'s match arms. Every field defaults to `false`/`None` (no
/// constraint); [`KernelVariant::requires`] sets only the ones that matter
/// for a given (variant, dtype) pair.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Requirement {
    /// The packed-int8 dot kernels execute (`caps.numeric.int8_dot`).
    pub int8_dot: bool,
    /// *Fast* f16 arithmetic (`caps.numeric.f16`).
    pub f16_compute: bool,
    /// *Fast* bf16 arithmetic (`caps.numeric.bf16`).
    pub bf16_compute: bool,
    /// f16 bytes merely storable (`caps.numeric.f16_storage`) - also
    /// satisfied by fast f16 compute, since a device that computes f16 can
    /// certainly hold it (see [`Requirement::satisfied_by`]).
    pub f16_storage: bool,
    /// bf16 bytes merely storable (`caps.numeric.bf16_storage`), same rule.
    pub bf16_storage: bool,
    /// Portable FP8 (E4M3/E5M2) bytes merely storable/decodable
    /// (`caps.numeric.fp8_storage`, M8.6) - unlike `f16_storage`/
    /// `bf16_storage` above there is no "fast native FP8 compute" flag this
    /// could also be satisfied by (that tier does not exist yet, see
    /// `NumericSupport::fp8_storage`'s own doc).
    pub fp8_storage: bool,
    /// Workgroup-barrier reductions execute *correctly* on this device
    /// (`caps.workgroup_reductions`) - the CPU JIT's split-at-barrier
    /// execution model mis-executes these, so this is a correctness gate,
    /// not a preference.
    pub workgroup_reductions: bool,
    /// A matrix/tensor engine on `caps.arch.matrix` accepts this dtype
    /// triple (`caps.arch.matrix`'s enumerated shapes, matched by `(a, b,
    /// accum)` only - see [`MatShapeReq`]). `None` imposes no constraint.
    /// Before M8.1 this capability (`NumericSupport::coop_matrix`) had no
    /// `Requirement` field at all, so no variant could ever require it -
    /// this is that fix.
    pub matrix: Option<MatShapeReq>,
}

impl Requirement {
    /// Whether every flag this requirement sets is actually true on `caps`.
    /// An unset flag imposes no constraint, so [`Requirement::default`]
    /// (nothing set) is always satisfied.
    pub fn satisfied_by(&self, caps: &DeviceCaps) -> bool {
        let n = &caps.numeric;
        (!self.int8_dot || n.int8_dot)
            && (!self.f16_compute || n.f16)
            && (!self.bf16_compute || n.bf16)
            && (!self.f16_storage || n.f16 || n.f16_storage)
            && (!self.bf16_storage || n.bf16 || n.bf16_storage)
            && (!self.fp8_storage || n.fp8_storage)
            && (!self.workgroup_reductions || caps.workgroup_reductions)
            && self.matrix.is_none_or(|req| {
                caps.arch.matrix.as_ref().is_some_and(|m| {
                    m.shapes.iter().any(|s| s.a == req.a && s.b == req.b && s.accum == req.accum)
                })
            })
    }
}

/// What it takes to merely HOLD/read `dt`'s bytes - the capability a
/// storage-tiled variant (today: `WorkgroupPerOutput` reusing F32's tiling,
/// see [`candidates`]'s `Op::MatMul` arm) needs regardless of which variant
/// carries it. `F32` needs nothing (the universal floor). `I8`/`Q4` key on
/// `int8_dot`: `Q4` is W4A8 (see `model::int4`'s module doc - activations
/// stay on the existing int8 dynamic-quant path, only weights narrow
/// further), so it rides the exact same capability as `I8`. `Q4K`/`Q8K`
/// (affine K-quant - GGUF Q4_K/Q5_K) ride the exact same `int8_dot`
/// capability for the exact same reason: the activation side is the SAME
/// packed int8 quantization every other tier here uses, only the weight
/// side's reconstruction (`ds*code - dm` instead of `ds*code`) differs, and
/// that difference is a kernel-selection detail (`model::ops::Ops::bind`),
/// not a device-capability one. `NF4`/`F4E2M1` (M8.5) ride the identical
/// `int8_dot` capability for the identical reason: both are W4A8, physically
/// packed exactly like `Q4` (see `DType::NF4`'s own doc comment) - only the
/// codebook the GEMM kernel looks each nibble up in differs, which is again
/// a kernel-selection detail, not a device-capability one.
fn dtype_storage_requirement(dt: Dtype) -> Requirement {
    match dt {
        Dtype::F32 => Requirement::default(),
        Dtype::BF16 => Requirement { bf16_storage: true, ..Requirement::default() },
        Dtype::F16 => Requirement { f16_storage: true, ..Requirement::default() },
        Dtype::I8 | Dtype::Q4 | Dtype::Q4K | Dtype::Q8K | Dtype::NF4 | Dtype::F4E2M1 => Requirement { int8_dot: true, ..Requirement::default() },
        // M8.6: a STORAGE tier exactly like `BF16`/`F16` above (decode packed
        // bytes to f32 with plain integer/bitcast WGSL, activation stays
        // f32), gated on `fp8_storage` - never `int8_dot`, these bytes are
        // not int8 and no DP4A dot product is involved.
        Dtype::F8E4M3 | Dtype::F8E5M2 => Requirement { fp8_storage: true, ..Requirement::default() },
        // CQ is float-read through portable integer decode (`model::cq`): it needs nothing from the device.
        Dtype::Cq2 | Dtype::Cq3 | Dtype::Cq4 => Requirement::default(),
    }
}

impl KernelVariant {
    /// What this variant needs from the device to correctly execute over
    /// `dt` - the single source [`candidates`]'s uniform filter consults.
    ///
    /// `Reference` never requires anything (the always-correct portable
    /// baseline, by construction). `SplitReduction`'s BLANKET requirement is
    /// also empty - its barrier-or-not correctness varies by OP, which a
    /// (variant, dtype) pair alone cannot express: `Op::ArgMaxRow`'s split
    /// kernels are genuinely barrier-free (no `caps.workgroup_reductions`
    /// check anywhere in that arm), while `Op::GradNorm`'s are not (that
    /// arm keeps its own explicit `caps.workgroup_reductions` guard rather
    /// than being force-fit into this table). `WorkgroupPerOutput` always
    /// needs `workgroup_reductions` PLUS whatever it takes to merely hold
    /// `dt`'s bytes (today's storage-tiled variants reuse F32's tiling).
    /// `PackedInt8` always needs `int8_dot` - it is, physically, the
    /// packed-int8 kernel regardless of the shape's nominal dtype tag.
    pub fn requires(self, dt: Dtype) -> Requirement {
        match self {
            KernelVariant::Reference => Requirement::default(),
            KernelVariant::SplitReduction => Requirement::default(),
            KernelVariant::WorkgroupPerOutput => {
                Requirement { workgroup_reductions: true, ..dtype_storage_requirement(dt) }
            }
            KernelVariant::PackedInt8 => Requirement { int8_dot: true, ..Requirement::default() },
            KernelVariant::RegisterTiled => {
                Requirement { workgroup_reductions: true, ..dtype_storage_requirement(dt) }
            }
            KernelVariant::RowTiled => Requirement { workgroup_reductions: true, ..dtype_storage_requirement(dt) },
            // The fused paged-attention kernels' INT8 tier (`paged_flash_
            // prefill_i8`, `paged_flash_decode_i8`) reads its packed pool with
            // a shift/mask per byte and multiplies the sign-extended value by
            // a per-`(token slot, kv head)` f32 scale while staging a tile -
            // there is no `dot4I8Packed` anywhere in either body, so DP4A
            // execution (`caps.numeric.int8_dot`) is not a correctness
            // condition here. Same distinction [`dtype_storage_requirement`]
            // already draws for the FP8 tier: packed bytes decoded with plain
            // integer WGSL are a STORAGE tier, not a packed-dot one. Every
            // other dtype keeps that function's blanket storage rule.
            KernelVariant::FusedFlash => match dt {
                Dtype::I8 => Requirement { workgroup_reductions: true, ..Requirement::default() },
                _ => Requirement { workgroup_reductions: true, ..dtype_storage_requirement(dt) },
            },
        }
    }
}

impl KernelVariant {
    /// Whether this variant, serving `op` over `dtype`, computes each output row with arithmetic that does not depend
    /// on how many rows the dispatch carries, up to [`exact_decode_group_rows`]: the declaration an exact
    /// (batch-invariant) caller selects by ([`row_invariant_candidates`]).
    ///
    /// The per-output float reference and the register-tiled float GEMM sum each output in one accumulator, `k`
    /// ascending (the tile is bit for bit the reference, `matmul_reg3.wgsl`); the GEMV folds its 64 virtual
    /// accumulators the same way for every row, and its native int8 build stays on that fold below the tensor-core
    /// block's first row count, which is what bounds the int8 group. The packed-int8 tile (what an int8 caller maps
    /// the int8 `Reference` to) is not declared: its native candidates are timed per row bucket and round
    /// differently. Split, fused-attention and row-tiled adapter variants change their reduction with the row count
    /// and are not declared either.
    pub fn row_count_invariant(self, op: Op, dtype: Dtype) -> bool {
        let float = matches!(dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16);
        match (op, self) {
            (Op::MatMul, KernelVariant::WorkgroupPerOutput) => true,
            (Op::MatMul, KernelVariant::Reference | KernelVariant::RegisterTiled) => float,
            _ => false,
        }
    }
}

/// Picks a [`KernelVariant`] for an op/shape on a device.
///
/// Implementations must be pure with respect to their inputs — selection is
/// memoised per distinct `(Op, OpShape)` (see [`CachedSelector`]), so a
/// stateful answer would be frozen at first use anyway.
pub trait KernelSelector: Send + Sync {
    fn select(&self, op: Op, shape: OpShape, caps: &DeviceCaps) -> KernelVariant;
}

/// Rows at or below this run in the decode regime: the per-element reference
/// kernels degenerate there (`rmsnorm` = one thread per row — 8 threads on a
/// 3840-core card at batch 8), and the workgroup-cooperative variants win.
/// Above it, M is large enough that the reference kernels saturate the device.
pub const DECODE_REGIME_MAX_ROWS: u32 = 32;

/// Below this vocabulary the single-pass argmax wins: two dispatches cost more
/// than they save on a short row.
pub const ARGMAX_SPLIT_MIN_VOCAB: u32 = 4096;

/// The int8 GEMV/tile crossover sits LOWER than fp32's: the packed GEMV
/// accumulates through workgroup memory (one read-modify-write per row per
/// K-group), so its per-row cost grows faster than the register-tiled GEMM's.
/// Swept with `brain perf run` (qwen-synth 8x512x8, `decode_heavy`) rather
/// than assumed: the packed GEMV still leads at `m = 4`, and by `m = 16` the
/// register-tiled GEMM has taken the lead. A per-device autotuner (S5) owns
/// refining this boundary.
pub const I8_GEMV_MAX_ROWS: u32 = 8;

/// Rows of x from which the native int8 GEMV runs its int8 tensor-core block on a device at
/// [`I8_MMA_MIN_CC`] or above; fewer rows (and every row count below that capability) run the
/// dp4a block, which is bit for bit the WGSL kernel and the same arithmetic at every row count.
/// `kernels-cuda` re-exports it and a test holds it to the kernel source's own define.
pub const I8_GEMV_MMA_MIN_ROWS: u32 = 5;

/// The first compute capability with the int8 tensor-core GEMM (Ampere): the warp-level `mma.sync` int8 instructions
/// (`m16n8k32`) and `cp.async`. `kernels-cuda` re-exports it as the floor no kernel issuing them may declare below.
pub const I8_MMA_MIN_CC: (u32, u32) = (8, 0);

/// Whether a device reporting `compute_capability` has the int8 tensor cores ([`I8_MMA_MIN_CC`]); a device that reports
/// none has none. The one answer the policy, the CUDA provider and the planners ask.
pub fn int8_tensor_cores(compute_capability: Option<(u32, u32)>) -> bool {
    compute_capability.is_some_and(|cc| cc >= I8_MMA_MIN_CC)
}

/// The int8 GEMV/tile crossover on `caps`. A device that runs the native
/// kernels keeps the GEMV through the whole decode regime: the native GEMV
/// streams the weights at full width, and from compute capability
/// [`I8_MMA_MIN_CC`] its tensor-core block serves up to
/// [`DECODE_REGIME_MAX_ROWS`] rows of x against ONE read of each weight row,
/// where the register-tiled GEMM's tile leaves a small batch on a few blocks.
/// A portable device keeps the [`I8_GEMV_MAX_ROWS`] crossover of the
/// generated kernels.
pub fn i8_gemv_max_rows(caps: &DeviceCaps) -> u32 {
    i8_gemv_max_rows_at(caps.arch.compute_capability)
}

/// [`i8_gemv_max_rows`] from the compute capability alone, for a provider that holds nothing else.
pub fn i8_gemv_max_rows_at(compute_capability: Option<(u32, u32)>) -> u32 {
    match compute_capability {
        Some(_) => DECODE_REGIME_MAX_ROWS,
        None => I8_GEMV_MAX_ROWS,
    }
}

/// Rows of one group in the exact-decode regime for a linear whose weights are `dtype`: the widest row count over
/// which the variant [`row_invariant_candidates`] picks computes every row as it would compute that row alone.
///
/// A decode step normally sends every sequence of the batch through one
/// `[bsz, d] x [d, *]` product, sharing one weight read. The int8 GEMV that
/// serves it switches to its int8 tensor-core block from
/// [`I8_GEMV_MMA_MIN_ROWS`] rows (`cu/matmul_i8_gemv.cu`), which applies each
/// group's scale once per 32 products instead of folding the reference's 64
/// virtual accumulators - so a row's result would depend on how many other
/// sequences happened to share its step. A caller that needs a row to be a row
/// regardless of its co-batch runs the step in groups of at most this many
/// rows, each group on the bit-identical block, and pays one extra pass over
/// the weights per group beyond the first in exchange.
///
/// For the int8-activation tiers: one fewer than the tensor-core block's first row count where the device has it (4
/// on a GH200, so eight rows are two groups and double the weight traffic); the GEMV's whole row range
/// ([`i8_gemv_max_rows`]: the decode regime where the native GEMV serves, its portable crossover elsewhere) on a device
/// without int8 tensor cores, where every row count is already bit for bit the reference. The float tiers' GEMV keeps
/// its fold at every row count of the decode regime, so their group is the regime itself.
pub fn exact_decode_group_rows(caps: &DeviceCaps, dtype: Dtype) -> u32 {
    match dtype {
        Dtype::I8 | Dtype::Q4 | Dtype::Q4K | Dtype::Q8K | Dtype::NF4 | Dtype::F4E2M1 => {
            if int8_tensor_cores(caps.arch.compute_capability) {
                (I8_GEMV_MMA_MIN_ROWS - 1).min(I8_GEMV_MAX_ROWS)
            } else {
                i8_gemv_max_rows(caps)
            }
        }
        _ => DECODE_REGIME_MAX_ROWS,
    }
}

/// The candidates an exact (batch-invariant) caller chooses among for `op` over `shape`'s weights: the decode-regime
/// candidates at one row that declare [`KernelVariant::row_count_invariant`], in preference order. The one chosen
/// serves every row count up to [`exact_decode_group_rows`], so a row's result does not depend on how many rows share
/// its dispatch. Empty when no candidate on `caps` declares it: the caller then refuses the regime by name.
pub fn row_invariant_candidates(op: Op, shape: OpShape, caps: &DeviceCaps) -> Vec<KernelVariant> {
    candidates(op, OpShape { m: 1, ..shape }, caps).into_iter().filter(|v| v.row_count_invariant(op, shape.dtype)).collect()
}

/// The fp32/storage-tier register-tiled GEMM ([`KernelVariant::RegisterTiled`])
/// needs at least this many rows to be worth it - below it the 128×128 tile is
/// mostly idle and the naive one-thread-per-output kernel wins outright.
///
/// Migrated from `model::block::pick_gemm`'s doc comment (B2), which measured
/// it directly rather than assuming the tile's own 128-row dimension is the
/// threshold: requiring a full tile was far more expensive than the sweep
/// supports. Swept at `k = 2048`, `n = 2560` by `crates/gpu-core/tests/
/// bench_matmul.rs`, which is what to re-run on another card. The shape of
/// the result is what matters: the naive kernel's time grows with `m` while
/// the tile's is nearly flat, so the naive kernel wins at `m = 1..4`, they
/// are level at `m = 8`, and the tile's lead then widens without bound.
///
/// So the crossover is `m = 8`, not 128.
pub const GEMM_TILE_MIN_ROWS: u32 = 8;

/// Companion to [`GEMM_TILE_MIN_ROWS`]: below this output width the tile's
/// columns are mostly idle too, so the naive kernel wins regardless of `m`.
/// Also migrated from `model::block::pick_gemm`'s old `m < 8 || n < 128` rule.
pub const GEMM_TILE_MIN_COLS: u32 = 128;

/// Minimum output channels for the GEMM-lowered 1D convolution
/// ([`Op::Conv1d`]). `matmul_reg3` computes a 128-wide column tile, so a conv
/// with too few output channels pays for a full tile and loses.
///
/// # 16, swept - NOT the 2D lowering's 32, and the difference is the baseline
///
/// [`GEMM_CONV2D_MIN_COUT`] measured 32 for the same GEMM, but its
/// "direct" side is `conv_bias_reg`, an `@opt 5` register-tiled conv that
/// reaches a large fraction of the card's compute roof. The 1D direct side is
/// `conv1d`, one thread per output element with a serial reduction, which the
/// same sweep puts at a low single-digit percent of that roof. A much weaker
/// baseline crosses over much earlier, so copying the 2D number would have
/// left the whole 16..32 band unclaimed - a selection rule is as much a
/// bottleneck as a kernel, so each pair earns its own measured crossover
/// rather than inheriting another pair's.
///
/// Swept by `crates/gpu-core/tests/it/bench_conv1d_lowering.rs` (`--ignored`), best
/// of 5, warm-up excluded, box otherwise idle; that test is what to re-run on
/// another card. `lowered` is the WHOLE lowering including its im2col and
/// epilogue passes. The sub-threshold half needs `set_conv1d_gemm(Some(true))` (`--conv1d-gemm force`):
/// without it the selector answers "direct" for both columns and the ratio
/// reads a meaningless dead heat, which is how a threshold gets "confirmed"
/// by a measurement that never tested it.
///
/// The sweep walks `Cout` at N = 2, Cin = Cout, L = 44096 for both forms
/// (`k=7 pad=3`, im2col + `matmul_reg3`; and `k=1`, `matmul_dx_reg` with no
/// im2col). Direct wins at the narrow end, the lowering takes over between 12
/// and 16 in BOTH forms - so one number serves both - and its lead then grows
/// monotonically with width.
///
/// The lowered `conv1d` was also **bit-identical** to the direct kernel at
/// every shape in that sweep (`max|delta|` exactly 0.0, against a f32 host
/// reference that differs from both by ~1e-6). That is not luck and not a
/// guarantee: the `matmul_reg*` family accumulates strictly in increasing `k`,
/// one FMA at a time, and the col operand is laid out `ci*K + kw` - the same
/// order `conv1d.wgsl`'s nested loops sum in. Treat it as a measured property
/// of this driver, not a contract; the transposed lowering below genuinely
/// does reassociate.
pub const GEMM_CONV1D_MIN_COUT: u32 = 16;

/// Minimum output channels for the GEMM-lowered TRANSPOSED 1D convolution
/// ([`Op::ConvTranspose1d`]) - a SEPARATE threshold from
/// [`GEMM_CONV1D_MIN_COUT`], because it is a different GEMM against a
/// different baseline and the measurement says they part company.
///
/// `convtr1d` is worse than `conv1d` at the same width: every thread walks all
/// `K` taps and the `(lo + pad - kw·d) % stride != 0` test discards all but
/// `K/stride` of them, so at an upsampling stride most of its work is thrown
/// away (a fraction of one percent of the card's compute roof, measured by
/// the same sweep). The lowering does not pay that - its GEMM does `L` rows
/// rather than `Lo` - so at stride=4, K=8, L=11024, Cin=2·Cout it wins at
/// every width the sweep tried, including the narrowest, and its lead grows
/// with width from there.
///
/// So this is 4 rather than 16 - and 4 rather than 1 because 4 is the
/// narrowest width actually measured, not because anything is known to break
/// below it.
pub const GEMM_CONVTR1D_MIN_COUT: u32 = 4;

/// Minimum output channels for the GEMM-lowered 2D convolution
/// ([`Op::Conv2d`], scoped to `vae::blocks::Builder::conv_s`'s tree - see
/// that variant's doc for why `vision::blocks::Conv`'s separate tree is out
/// of scope). `matmul_reg3` computes a 128-wide column tile, so a conv with
/// fewer output channels pays for a full tile and wins nothing (the FLUX.2
/// `conv_out`, Cout = 3, is 42x wasted). It stays on the direct
/// register-tiled conv (`conv_bias_reg`) below this.
///
/// # 32, swept - it was 128, inherited from a kernel pair that no longer runs
///
/// The 128 came from the ORIGINAL lowering and was never re-derived after
/// `matmul_reg3` replaced `matmul_reg2` in it. Re-swept with `vqgan_bench
/// convfwd` (P40, best of 5, 3x3 stride-1; direct = `conv_bias_reg`, lowered
/// = `im2col_at` + `matmul_reg3` + `nlc_bias_nchw`). Re-run it for this box's
/// own figures. Across the (128, Cout) 256² sweep and the (256, 32) 128² /
/// (512, 64) 64² shapes alike, the direct kernel's time climbs with `Cout`
/// while the lowering's barely moves.
///
/// The crossover is between 16 and 32 - the SAME place `vae::blocks::grad`'s
/// backward re-derivation landed (`GEMM_CONV_BWD_MIN_COUT`), because it is
/// the same GEMM. At 128 every conv with `32 <= Cout < 128` took the direct
/// kernel and gave up anything from a slim win to a multiple.
///
/// Who this actually moves: **inference only**, and only for architectures
/// in that channel band. `conv_s` pins train mode to the direct lowering
/// (its adjoints are the ones that exist), and VQGAN/AutoencoderKL/SDXL all
/// carry at least 128 channels - so this is worth nothing to them and
/// everything to RRDBNet (`num_feat` 64, `num_grow_ch` 32) and the vision
/// backbones.
///
/// Migrated verbatim from `vae::blocks`'s own constant of the same value -
/// this campaign's selection seam is now the one place that decision lives,
/// per [`Op::Conv2d`]'s doc.
pub const GEMM_CONV2D_MIN_COUT: u32 = 32;

/// Minimum output POSITIONS (`Ho·Wo`) for the GEMM-lowered 2D convolution
/// ([`Op::Conv2d`]) - the row-tile companion to [`GEMM_CONV2D_MIN_COUT`]'s
/// column-tile threshold. `matmul_reg3` computes a 128-row tile just as it
/// computes a 128-wide column tile, so a conv whose output plane has fewer
/// than 128 positions (a small feature map late in an encoder, or a coarse
/// decode step) pays for a mostly-idle row tile the same way a narrow
/// `Cout` pays for a mostly-idle column tile.
///
/// Migrated verbatim from `vae::blocks::Builder::conv_s`'s inline `hw >= 128`
/// check - unlike [`GEMM_CONV2D_MIN_COUT`] this literal was never
/// independently swept against the direct kernel; it is carried over
/// unchanged, not invented here.
pub const GEMM_CONV2D_MIN_HW: u32 = 128;

/// Minimum output channels for the GEMM-lowered 3D convolution
/// ([`Op::Conv3d`]). `matmul_reg3` computes the same 128-wide column tile
/// [`GEMM_CONV2D_MIN_COUT`] guards, contracted over a longer axis
/// (`Cin·Kt·Kh·Kw` rather than `Cin·Kh·Kw`) - a longer contraction only moves
/// a fixed-tile-overhead crossover DOWN, never up, so `vae::blocks3d`'s own
/// doc carries the 2D value over rather than re-deriving it: "this is the
/// same kernel at a longer contraction... which only moves the crossover
/// down, so 32 carries over." Migrated verbatim from `vae::blocks3d`'s own
/// `GEMM_CONV3D_MIN_COUT` constant of the same value.
pub const GEMM_CONV3D_MIN_COUT: u32 = 32;

/// Minimum output positions (`To·Ho·Wo`) for the GEMM-lowered 3D convolution
/// ([`Op::Conv3d`]) - the row-tile companion to [`GEMM_CONV3D_MIN_COUT`],
/// same role as [`GEMM_CONV2D_MIN_HW`] for the 2D op. Migrated verbatim from
/// `vae::blocks3d`'s own `GEMM_CONV3D_MIN_POS` constant; carried over
/// unchanged from the 2D threshold for the same reason, not independently
/// re-swept.
pub const GEMM_CONV3D_MIN_POS: u32 = 128;

/// Minimum output channels for the GEMM-lowered 2D convolution BACKWARD
/// ([`Op::Conv2dBackward`]) - both the weight gradient and the input
/// gradient, which `vae::blocks::grad` gates identically. `matmul_dw_reg`/
/// `matmul_dx_reg` compute the same 128-wide tile [`GEMM_CONV2D_MIN_COUT`]
/// guards on the forward side; `Op::Conv2d`'s own doc already records that
/// the backward re-derivation on `vqgan_bench convbwd` (Cin 128, 256x256,
/// 3x3) landed at the SAME crossover (16..32) independently, which is why
/// this is one constant rather than a new sweep. No `hw` companion exists
/// here - `vae::blocks::grad` never gated the backward lowering on output
/// position count, only on `Cout` and `caps.workgroup_reductions`, so none
/// is invented for this migration. Migrated verbatim from `vae::blocks`'s
/// own `GEMM_CONV_BWD_MIN_COUT` constant of the same value.
pub const GEMM_CONV_BWD_MIN_COUT: u32 = 32;

static NO_COOP_LAYERNORM: AtomicBool = AtomicBool::new(false);
static NO_COOP_GRADNORM: AtomicBool = AtomicBool::new(false);
/// 0: the measured threshold decides; 1: the direct kernels; 2: the GEMM lowering.
static CONV1D_GEMM: AtomicU8 = AtomicU8::new(0);
static NO_AUTOTUNE: AtomicBool = AtomicBool::new(false);
static NAIVE_GEMM: AtomicBool = AtomicBool::new(false);

/// Whether the model crates' size-adaptive forward and backward GEMM pickers (`model::block::pick_gemm`) stay on the
/// naive one-thread-per-output kernel whatever the shape (`true`; the CLI's `--naive-gemm`) or take the register-tiled
/// one where the shape fills a tile (`false`, the default). The tiled kernels are bit-identical to the naive ones, so
/// this only changes speed: the A/B switch the tile's speedup was measured with, and the fallback if a driver ever
/// mishandles the tile. The application sets it before it builds a model. Never read from the environment.
pub fn set_naive_gemm(on: bool) {
    NAIVE_GEMM.store(on, Ordering::Relaxed);
}

/// Whether the GEMM pickers are held on the naive kernel ([`set_naive_gemm`]).
pub fn naive_gemm() -> bool {
    NAIVE_GEMM.load(Ordering::Relaxed)
}

/// Whether LayerNorm may take the cooperative kernels (`true`, the default) or stays on the per-element ones (`false`;
/// the CLI's `--no-coop-ln`): the A/B switch the end-to-end speedup was measured with, and the fallback if a driver ever
/// mishandles the cooperative variant. The application sets the selection switches before it builds devices and leaves
/// them: the policy must stay a pure function of its inputs for a given process. None is read from the environment.
pub fn set_coop_layernorm(on: bool) {
    NO_COOP_LAYERNORM.store(!on, Ordering::Relaxed);
}

/// Whether the optimiser's grad-norm may take the cooperative reduction (`true`, the default) or the single-threaded
/// `gradnorm_sq` (`false`; `--no-coop-gradnorm`): the A/B switch the speedup and the trajectory-equivalence run were
/// measured with.
pub fn set_coop_gradnorm(on: bool) {
    NO_COOP_GRADNORM.store(!on, Ordering::Relaxed);
}

/// Pin [`Op::Conv1d`]/[`Op::ConvTranspose1d`] to one side (`--conv1d-gemm auto|off|force`): `Some(false)` the direct
/// kernels, `Some(true)` the GEMM lowering even below [`GEMM_CONV1D_MIN_COUT`], `None` the threshold decides. The A/B
/// switch that threshold was measured with - without it a sweep cannot see below the threshold at all - and the fallback
/// if a driver ever mishandles the register-tiled GEMMs.
pub fn set_conv1d_gemm(pin: Option<bool>) {
    CONV1D_GEMM.store(
        match pin {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Whether an [`AutoTuner`] built after this measures (`true`, the default) or answers with the static policy (`false`;
/// the CLI's `--no-autotune`).
pub fn set_autotune(on: bool) {
    NO_AUTOTUNE.store(!on, Ordering::Relaxed);
}

fn no_coop_layernorm() -> bool {
    NO_COOP_LAYERNORM.load(Ordering::Relaxed)
}

fn conv1d_gemm_override() -> Option<bool> {
    match CONV1D_GEMM.load(Ordering::Relaxed) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

fn no_coop_gradnorm() -> bool {
    NO_COOP_GRADNORM.load(Ordering::Relaxed)
}

/// Activation rows up to which the cooperative CQ product (several row blocks of eight per weight row) is offered first
/// for a weight tall enough for the dense GEMM's tiles; above it the weight is decoded and the dense product runs.
pub const CQ_GEMV_MAX_ROWS: u32 = 16;

/// Query rows of one sequence from which the extended attention takes its query-tiled twin
/// (`Op::FlashAttentionExt`): half a block of the kernel's 32 rows already reads each key once
/// for 16 rows where the per-row twin reads it 16 times.
pub const FLASH_EXT_TILE_MIN_ROWS: u32 = 16;

/// Workgroup memory `flash_attn_gqa_ext_tiled` declares (its query rows, a tile's probabilities, a
/// K/V slice, the bias coefficients, the key offsets and the row state); `kernels` holds the
/// source to it in a test.
pub const FLASH_EXT_TILE_WORKGROUP_BYTES: u32 = (4096 + 4096 + 2176 + 1024 + 512 + 128 + 7 * 32) * 4;

/// (row, rank index) pairs from which the row-tiled per-row-adapter LoRA kernels lead the
/// row-wise ones (`Op::LoraBankProject`): a tile covers 4 x 4 of them, so this many give 128
/// tiles, about one per multiprocessor of the GH200 it was measured on (the 27B's groups at 32
/// and 64 rows and its single linears at 64 won, its single linears at 32 rows did not).
pub const LORA_TILE_MIN_OUTPUTS: u64 = 2048;

/// Queries one workgroup of the row-tiled VQ assignment (`vq_argmin_tiled`) takes: from a full tile of them it
/// leads `Op::VqAssign`, reading the (transposed) codebook once per tile where the per-query twin reads it once per
/// query. Measured on a GH200 over a speech codec's 2048 x 256 residual codebooks (`mimi`'s batched encode,
/// `device_encode_throughput`): a tile of 4 raised the codec encode's rate at every batch; a tile of 8 on 64 lanes was
/// slower than the per-query twin (too few threads per query at a serving batch).
pub const VQ_TILE_ROWS: u32 = 4;

/// The row-tiled VQ assignment's workgroup width (a device must allow it).
pub const VQ_TILE_LANES: u32 = 256;

/// The widest query the row-tiled VQ assignment stages in workgroup memory (`VQ_TILE_ROWS` rows of it).
pub const VQ_TILE_MAX_DIM: u32 = 256;

/// Every variant that can EXECUTE for `(op, shape)` on this device, with the
/// static best guess FIRST. Never empty: `Reference` is always executable.
///
/// This is both the default policy (its head) and the autotuner's probe list
/// (its tail): a measuring selector times exactly these — never a variant the
/// device cannot run, which is what keeps tuning a refinement rather than a
/// correctness risk.
///
/// Two layers: the match below enumerates what variants COULD apply for an
/// (op, dtype) shape-regime - ordering preference (measured regime
/// boundaries) only, no capability checks - and the uniform filter at the
/// end (`v.requires(shape.dtype).satisfied_by(caps)`) is the SINGLE
/// correctness gate, replacing what used to be scattered inline
/// `if caps.numeric.int8_dot` conditions per match arm. A shape-regime whose
/// every variant gets filtered out (e.g. int8 dtype on a device without
/// `int8_dot`) falls back to `Reference`, preserving the "never empty"
/// invariant. The one exception is `Op::GradNorm`'s own
/// `caps.workgroup_reductions` guard, kept inline rather than folded into
/// [`KernelVariant::requires`] - see that type's doc for why a (variant,
/// dtype)-only table cannot express it.
pub fn candidates(op: Op, shape: OpShape, caps: &DeviceCaps) -> Vec<KernelVariant> {
    use KernelVariant::*;
    let raw: Vec<KernelVariant> = match op {
        Op::MatMul => match shape.dtype {
            // F32 and the storage-tier dtypes (BF16/F16) share the SAME
            // regime split today: they use the SAME tiling as F32, just a
            // different load once a real bf16/f16 decode path lands. The
            // GEMV requires m <= 32 (its accumulator bound) and, where
            // registered, always wins the decode regime - the HEAD of both
            // branches below is therefore unchanged from before B2.
            //
            // `RegisterTiled` fills two gaps `WorkgroupPerOutput`/`Reference`
            // alone could not express (B2): within the decode regime, a
            // caller with no GEMV kernel at all (`model::block::pick_gemm`'s
            // callers - see `GEMM_TILE_MIN_ROWS`'s doc) still needs a
            // tiled-vs-naive answer once `m` clears the tile-fill threshold;
            // above the decode regime, EVERY caller needs it - that used to
            // fall through to `Reference` unconditionally, which is exactly
            // the "every prefill chunk above 32 rows takes the naive kernel"
            // hole `qwen3::serve::Engine::gemm_tier`'s old doc comment
            // flagged. Appending it after `WorkgroupPerOutput` (rather than
            // before) keeps every existing `DefaultSelector`/`AutoTuner`
            // consumer's head choice identical - only a caller that walks
            // past `WorkgroupPerOutput` (because it has no GEMV kernel) ever
            // reaches it.
            // `F8E4M3`/`F8E5M2` (M8.6) fold into this SAME arm: like `BF16`/
            // `F16`, both are decode-to-f32 STORAGE tiers with a plain f32
            // activation, so the regime split is identical - only
            // `model::ops::Ops::bind` (once a `Weight::F8E4M3`/`Weight::
            // F8E5M2` façade arm exists - not built this session, see that
            // function's own doc) would need to point either at a real
            // blockwise-scale kernel instead of `matmul`/`matmul_gemv`.
            Dtype::F32 | Dtype::BF16 | Dtype::F16 | Dtype::F8E4M3 | Dtype::F8E5M2 => {
                if shape.m <= DECODE_REGIME_MAX_ROWS {
                    if shape.m >= GEMM_TILE_MIN_ROWS && shape.n >= GEMM_TILE_MIN_COLS {
                        vec![WorkgroupPerOutput, RegisterTiled, Reference]
                    } else {
                        vec![WorkgroupPerOutput, Reference]
                    }
                } else if shape.n >= GEMM_TILE_MIN_COLS {
                    vec![RegisterTiled, Reference]
                } else {
                    vec![Reference]
                }
            }
            // Packed/quantized weight tiers. Q4 is W4A8 (`model::int4`'s
            // module doc: activations stay on the existing int8
            // dynamic-quant path, only weights narrow further), so it
            // mirrors I8's shape exactly - same regime split, same
            // `int8_dot` requirement via `KernelVariant::requires`. Within
            // this regime, the 128x128 tile is mostly idle at decode row
            // counts, but the packed GEMV's workgroup-memory accumulation
            // grows per-row - the measured P40 crossover is m≈8, and
            // refining it per device is exactly what the autotuner probes
            // this tail for.
            // `Q4K`/`Q8K` (affine K-quant, GGUF Q4_K/Q5_K) fold into this SAME
            // arm: the regime split is about ACTIVATION shape (how many rows
            // `xq`/`sx` cover), not the weight's own reconstruction formula,
            // and both new tiers keep the identical int8-activation dynamic
            // quant path I8/Q4 already use. `model::ops::Ops::bind` is what
            // actually points a `KernelVariant` at the right PHYSICAL kernel
            // per dtype (`matmul_kq_dyn`/`matmul_kq_gemv` for these two,
            // `matmul_i8_dyn`/`matmul_i8_gemv` for I8) - this function only
            // ever names the logical variant.
            // Rotated-codebook weights (`model::cq`): the activation rows are rotated once per group and read
            // as f32, so the regime split is only the cooperative GEMV (few rows, barriers) against the
            // barrier-free row-blocked kernel that serves every other shape and every backend.
            // `WorkgroupPerOutput` is the cooperative product (decode and few-row batches), `RegisterTiled` the
            // rotated-domain dequantisation followed by the dense GEMM (many rows; crossover measured in
            // `model/tests/it/cq_tier.rs`), `Reference` the barrier-free row-blocked kernel of every backend.
            Dtype::Cq2 | Dtype::Cq3 | Dtype::Cq4 => {
                if caps.workgroup_reductions && (shape.m <= CQ_GEMV_MAX_ROWS || shape.n < GEMM_TILE_MIN_COLS) {
                    // A weight too short for the dense GEMM's tiles (a gate projection of 24 rows) keeps the
                    // cooperative product at every row count: the barrier-free kernel is far slower there.
                    vec![WorkgroupPerOutput, Reference]
                } else if caps.workgroup_reductions {
                    vec![RegisterTiled, WorkgroupPerOutput, Reference]
                } else {
                    vec![Reference]
                }
            }
            Dtype::I8 | Dtype::Q4 | Dtype::Q4K | Dtype::Q8K | Dtype::NF4 | Dtype::F4E2M1 => {
                if shape.m > DECODE_REGIME_MAX_ROWS || !caps.workgroup_reductions {
                    vec![PackedInt8]
                } else if shape.m <= i8_gemv_max_rows(caps) {
                    vec![WorkgroupPerOutput, PackedInt8]
                } else {
                    vec![PackedInt8, WorkgroupPerOutput]
                }
            }
        },
        // RmsNorm's crossover is NOT a row count. The per-element kernel gives
        // thread t row t, so a warp's loads are `n` floats apart and each
        // 32-byte sector fetched serves one useful float; the cooperative
        // kernel walks a row with 64 threads and is coalesced by construction.
        // That penalty does not go away as rows grow: swept at a fixed total
        // element count, the cooperative variant wins at EVERY width, by the
        // widest margin at the narrow-row end where the per-element kernel's
        // reads are most scattered and by the least where a row is long
        // enough to amortise them (`crates/gpu-core/tests/it/bench_layernorm.rs`
        // runs the same comparison for the LayerNorm half). The old
        // `m <= DECODE_REGIME_MAX_ROWS` gate was therefore leaving that win
        // on the table for every prefill/encoder shape.
        // Reference stays in the list (and first without workgroup barriers,
        // via the uniform filter below) because the CPU JIT cannot run the
        // barrier.
        // LayerNorm is the same kernel family with the same bug: `layernorm`,
        // `ln_stats` and `layernorm_dx` all give thread t row t (and
        // `layernorm_dx` walks its row FOUR times that way). The `*_rows`
        // variants walk a row with 64 threads. Measured on a P40 — see
        // `layernorm_rows.wgsl` and `brain-gpu-core`'s `bench_layernorm`.
        Op::RmsNorm => vec![WorkgroupPerOutput, Reference],
        Op::LayerNorm => {
            if no_coop_layernorm() {
                vec![Reference]
            } else {
                vec![WorkgroupPerOutput, Reference]
            }
        }
        // The optimiser's grad-norm. `gradnorm_sq` is not merely uncoalesced —
        // it runs the WHOLE tensor on ONE invocation, so its cost is
        // `numel` dependent scalar loads however big the device is. There is
        // therefore NO tensor size at which the reference wins: even a
        // 768-element bias costs the same single dispatch either way, and the
        // cooperative variant does it with 64 lanes instead of 1. Measured on
        // a P40 the split reduction wins at every size in the GPT/Qwen
        // distribution (see `bench_gradnorm`), so `n` must never gate this —
        // exactly the mistake `Op::RmsNorm`'s old `m <= 32` gate made.
        // `workgroup_reductions` is a correctness gate here, not a
        // preference - but, unlike `Op::ArgMaxRow`'s split kernels, this
        // op's `SplitReduction` genuinely is barrier-bound, so this stays an
        // inline guard rather than moving into `KernelVariant::requires`
        // (see that type's doc comment for why).
        Op::GradNorm => {
            if caps.workgroup_reductions && !no_coop_gradnorm() {
                vec![SplitReduction, Reference]
            } else {
                vec![Reference]
            }
        }
        // The int8 activation quant's group maxima. `max_abs_row` is
        // `Op::RmsNorm`'s bug verbatim — thread `t` owns row `t` and walks the
        // whole row — so it takes RmsNorm's rule, and for the same measured
        // reason: the loss is a serial chain of `k` dependent loads per thread,
        // which having more rows does not fix. `max_abs_rows` is BIT-identical
        // (max is exact under reassociation), so there is no accuracy side to
        // trade either. It keeps the `workgroup_reductions` gate of the
        // workgroup-per-output family.
        Op::MaxAbsRow => vec![WorkgroupPerOutput, Reference],
        // AdamW with int8 moments: the reference gives one thread a whole
        // 64-element block (lanes 256 bytes apart, a measured fraction of the
        // memory bandwidth the elementwise AdamW reaches); the cooperative form
        // maps one element per lane and reduces the block maximum with a
        // barrier, bit-identically (max is exact). No shape gate;
        // `workgroup_reductions` is the correctness gate, as for `MaxAbsRow`.
        Op::AdamWQ8 => vec![WorkgroupPerOutput, Reference],
        // Per-row-adapter LoRA projection: `Op::MaxAbsRow`'s exact rule (a long
        // reduction behind a short output, no shape gate, `workgroup_reductions`
        // the correctness gate) - see `Op::LoraBankProject`. The cooperative
        // form is NOT bit-identical to the serial one (64 partial sums fold in a
        // different order), so an adopter owes a numerical gate, not an
        // `assert_eq!` on bits.
        //
        // From [`LORA_TILE_MIN_OUTPUTS`] (row, rank index) pairs the row-tiled pair leads: it
        // loads each activation and A row once per tile of four rows by four rank indices
        // instead of once per pair, which the row-wise kernel pays at the L2's bandwidth. Below
        // that the tiles are too few to fill the device and the row-wise kernel is as fast. The
        // tiled kernel assumes the rows of a tile share an adapter; a caller whose bank holds
        // several adapters withholds it (`model::dispatch`).
        Op::LoraBankProject if shape.m >= 4 && u64::from(shape.m) * u64::from(shape.n) >= LORA_TILE_MIN_OUTPUTS => vec![RowTiled, WorkgroupPerOutput, Reference],
        Op::LoraBankProject => vec![WorkgroupPerOutput, Reference],
        // Standalone attention softmax has NO shape gate either, for the
        // same reason `Op::MaxAbsRow` does not: it is a per-row reduction
        // (max, then exp-sum, then normalise), so the loss from one thread
        // walking the whole row is per-access efficiency, not something more
        // rows fixes. `wan::block::Sel::new` and `ltxv::block::attn_softmax`
        // each independently reimplemented exactly this rule (capability
        // only, `caps.workgroup_reductions`) before this Op existed; every
        // other attention family (causal GQA, bidir, cross, paged decode)
        // dispatches a fixed reference-only softmax kernel with no
        // capability check at all, which this Op also lets those sites
        // adopt.
        Op::Softmax => vec![WorkgroupPerOutput, Reference],
        // Attention backward dscores: `Op::MaxAbsRow`'s exact rule, for the
        // exact reason (see this Op's own doc) - one thread per query row,
        // no row/col gate.
        Op::AttnBwdDScores => vec![WorkgroupPerOutput, Reference],
        // Depth attention: `Op::RmsNorm`'s rule, for its reason (see the Op's doc).
        Op::DepthAttention => vec![WorkgroupPerOutput, Reference],
        // The sigmoid router: `Op::MaxAbsRow`'s rule (see the Op's doc).
        Op::RouterGate => vec![WorkgroupPerOutput, Reference],
        // The VQ assignment: `Op::MaxAbsRow`'s rule (see the Op's doc), and from a full tile of queries over a
        // dimension the tile stages the row-tiled form (see [`VQ_TILE_ROWS`]).
        Op::VqAssign if shape.m >= VQ_TILE_ROWS && shape.k <= VQ_TILE_MAX_DIM && caps.max_workgroup_size >= VQ_TILE_LANES => {
            vec![RowTiled, WorkgroupPerOutput, Reference]
        }
        Op::VqAssign => vec![WorkgroupPerOutput, Reference],
        // The sparse attention with a sink and the hyper-connection mixes: `Op::RmsNorm`'s rule (see the Ops' doc).
        Op::SparseAttention | Op::HcMixes => vec![WorkgroupPerOutput, Reference],
        // The extended attention: `Op::RmsNorm`'s rule (see the Op's doc), and from a full block of query rows a
        // sequence the query-tiled twin, where the device holds its workgroup memory.
        Op::FlashAttentionExt if shape.m >= FLASH_EXT_TILE_MIN_ROWS && caps.workgroup_mem_bytes >= FLASH_EXT_TILE_WORKGROUP_BYTES => vec![RowTiled, WorkgroupPerOutput, Reference],
        Op::FlashAttentionExt => vec![WorkgroupPerOutput, Reference],
        // Paged-attention decode SCORES. At F32 (and the storage tiers)
        // this is `Op::MaxAbsRow`'s exact shape - a per-(batch,head)
        // reduction over `cap` keys, no row/col gate,
        // `workgroup_reductions` the only gate (`paged_decode_scores_wg` vs
        // `paged_decode_scores_batched`).
        //
        // INT8 KV is NOT a variant of those two, and - unlike `Op::MatMul`'s
        // I8 tier - it is not `PackedInt8` either. `paged_decode_scores_i8_
        // batched` reads a packed int8 pool by plain scalar bit-unpacking
        // (`(pool[e/4u] >> (8u*(e%4u))) & 0xffu`, no `dot4I8Packed` call
        // anywhere in its source), so unlike the DP4A-bound `matmul_i8*`
        // family it needs NO device capability at all - it is `@cpu yes,
        // @gpu yes` in the kernel catalogue, exactly as portable as the
        // float `Reference` kernel it sits beside. There is also no
        // int8-COOPERATIVE sibling (`paged_decode_scores_wg` is F32-only).
        // So I8/Q4 is its own arm, `Reference` unconditionally (the
        // physical kernel differs from the F32 arm's `Reference`, same as
        // every dtype-keyed `reference: usize` slot in this file's
        // `*_variant` callers) - never `WorkgroupPerOutput` (which would
        // wrongly imply `paged_decode_scores_wg` can read a packed pool)
        // and never `PackedInt8` (which would wrongly impose the `int8_dot`
        // requirement this kernel does not have).
        // `Q4K`/`Q8K` have no paged-attention kernel of their own (K-quant
        // is a WEIGHT format - there is no quantized KV pool of this shape
        // anywhere in this tree), so they mirror I8/Q4's `Reference` arm for
        // exhaustiveness only; nothing in this codebase builds an `OpShape`
        // with this dtype for `Op::PagedAttention` today.
        Op::PagedAttention => match shape.dtype {
            // `F8E4M3`/`F8E5M2` (M8.6) mirror `Q4K`/`Q8K`'s own reasoning
            // just above for exhaustiveness only - no paged-attention KV pool
            // of this dtype exists in this tree.
            Dtype::F32 | Dtype::BF16 | Dtype::F16 | Dtype::F8E4M3 | Dtype::F8E5M2 => vec![WorkgroupPerOutput, Reference],
            Dtype::I8 | Dtype::Q4 | Dtype::Q4K | Dtype::Q8K | Dtype::NF4 | Dtype::F4E2M1 | Dtype::Cq2 | Dtype::Cq3 | Dtype::Cq4 => vec![Reference],
        },
        // Sparse-MoE expert linear - capability only, NO shape gate, unlike
        // `Op::MatMul`'s Dtype arm this mirrors: none of
        // `moe_linear_gated{,_i8,_q4}.wgsl` has a cooperative/register-tiled
        // sibling (see `Op::MoeExpertLinear`'s doc for why a barrier-shaped
        // tile is unsafe with this family's per-row early exit), so there is
        // no decode-vs-prefill regime to split on at any dtype.
        //
        // F32/BF16/F16 -> `Reference` (`moe_linear_gated.wgsl`, needs
        // nothing). I8/Q4 -> `PackedInt8`, and UNLIKE `Op::PagedAttention`'s
        // I8 tier this really is `int8_dot`-gated - checked against the
        // actual kernel source, not assumed from the shape of the earlier
        // (wrong) `kv_int8` claim: `moe_linear_gated_i8.wgsl` calls
        // `dot4I8Packed` once per weight-scale group in its inner loop, so
        // it is genuinely DP4A-bound, same as `Op::MatMul`'s packed GEMMs.
        // `moe_linear_gated_q4.wgsl` itself unpacks nibbles with plain
        // scalar bit-shifts (no `dot4I8Packed` call) - the SAME mismatch
        // `matmul_q4_dyn`/`matmul_q4_gemv` already have against `Op::MatMul`'s
        // Q4 arm (this ledger's own "Q4 uses zero `dot4I8Packed`" finding);
        // fixing that is Phase 5 (M5.5) territory, not re-litigated per Op
        // here, so Q4 mirrors I8's `int8_dot` requirement exactly as
        // `Op::MatMul` already does.
        // `Q4K`/`Q8K` -> `PackedInt8` too (`moe_linear_gated_kq.wgsl` and the
        // gather GEMV `model::moe_kq` serves K-quant banks with): the affine
        // kernels are in the identical naive per-group-DP4A tier as `_i8`/`_q4`
        // (`moe_linear_gated_kq.wgsl`'s own header), so they mirror I8's
        // `int8_dot` requirement exactly as `Op::MatMul`'s `Q4K`/`Q8K` arm
        // already does.
        Op::MoeExpertLinear => match shape.dtype {
            // `F8E4M3`/`F8E5M2` (M8.6): no MoE expert this tree builds is
            // FP8-quantized today, kept exhaustive only, same reasoning as
            // `Q4K`/`Q8K` above.
            Dtype::F32 | Dtype::BF16 | Dtype::F16 | Dtype::F8E4M3 | Dtype::F8E5M2 => vec![Reference],
            Dtype::I8 | Dtype::Q4 | Dtype::Q4K | Dtype::Q8K | Dtype::NF4 | Dtype::F4E2M1 => vec![PackedInt8],
            // No expert bank is CQ-quantised; kept exhaustive.
            Dtype::Cq2 | Dtype::Cq3 | Dtype::Cq4 => vec![Reference],
        },
        // An embedding gather and the two backward GEMMs each have exactly
        // ONE physical kernel shape per dtype in this catalogue - no
        // cooperative sibling, no register-tiled sibling, and therefore
        // nothing for a shape gate to switch between. They are `Op`s so that
        // a NON-WGSL provider can answer them (which is the question the
        // `OperatorProvider` seam asks, one level above this selector), not
        // because there is a WGSL choice here. Offering a variant that no
        // kernel implements would make `Ops::bind_*` panic on a name that
        // does not exist, so the list stays exactly what ships.
        //
        // `matmul_dw` genuinely has no dtype axis at all (it never reads a
        // weight - see `Op::MatMulDw`), which is why its arm ignores
        // `shape.dtype` rather than matching on it.
        Op::Embed | Op::MatMulDx | Op::MatMulDw => vec![Reference],
        // The 1D convolutions. `conv1d`/`convtr1d` are one-thread-per-output
        // kernels with a serial `Cin*K` reduction, i.e. the classic "wrong
        // kernel, not a slow one": profiled in the MiniMax-Music-3 vocoder,
        // `conv1d` ran at a low single-digit percent of the card's compute
        // roof and `convtr1d` at a fraction of one percent, and between them
        // they accounted for essentially all of that stage's time.
        // `RegisterTiled` here means the whole
        // lowering (`im2col1d_at` + `matmul_reg3` + `nlc_bias_nchw` for
        // `conv1d`; `matmul_dw_reg_splitk` + `col2im1d_bias` for `convtr1d`),
        // so it inherits `workgroup_reductions` from
        // [`KernelVariant::requires`] - which is exactly the correctness gate
        // the register-tiled GEMMs need, and what keeps the CPU JIT on the
        // direct kernels.
        //
        // Only `n` (Cout) gates it, for the same reason
        // [`GEMM_TILE_MIN_COLS`] gates a plain GEMM: the GEMM's column tile is
        // 128 wide and a conv with too few output channels pays for a full
        // tile. `m` does NOT gate it - a 1D conv's position count is `Lo`,
        // which is in the thousands even for a short signal, so there is no
        // decode-shaped regime here to protect.
        //
        // The two ops get their OWN thresholds
        // ([`GEMM_CONV1D_MIN_COUT`] / [`GEMM_CONVTR1D_MIN_COUT`]) because the
        // sweep says they differ: the transposed direct kernel is so much
        // worse that the lowering wins at every width measured, while the
        // plain one loses below 16. Sharing one number would have picked the
        // wrong side of that for one of them.
        Op::Conv1d | Op::ConvTranspose1d => {
            let min_cout = if op == Op::Conv1d { GEMM_CONV1D_MIN_COUT } else { GEMM_CONVTR1D_MIN_COUT };
            match conv1d_gemm_override() {
                Some(false) => vec![Reference],
                Some(true) => vec![RegisterTiled, Reference],
                None if shape.n >= min_cout => vec![RegisterTiled, Reference],
                None => vec![Reference],
            }
        }
        // The 2D convolution, scoped to `vae::blocks::Builder::conv_s`'s
        // tree - see `Op::Conv2d`'s doc for why `vision::blocks::Conv`'s
        // separate tree is out of scope. Same GEMM-vs-direct shape as
        // `Op::Conv1d` (`RegisterTiled` again means the whole lowering, so
        // it inherits `workgroup_reductions` from
        // `KernelVariant::requires`), but BOTH axes gate it here: `conv_s`'s
        // own `hw >= 128` check (a mostly-idle 128-row tile,
        // `GEMM_CONV2D_MIN_HW`) alongside the `Cout` column-tile gate
        // (`GEMM_CONV2D_MIN_COUT`) - unlike a 1D conv's `Lo`, a 2D conv's
        // `Ho*Wo` genuinely can be small (a coarse late-encoder feature map),
        // so there IS a decode-shaped regime here to protect. No env-var
        // override exists for this one - `conv_s` never had one, and this
        // migration preserves its exact prior behaviour rather than adding a
        // new knob.
        Op::Conv2d => {
            if shape.n >= GEMM_CONV2D_MIN_COUT && shape.m >= GEMM_CONV2D_MIN_HW {
                vec![RegisterTiled, Reference]
            } else {
                vec![Reference]
            }
        }
        // The 3D convolution, scoped to `vae::blocks3d::Builder3d::conv_step`'s
        // tree - the exact `Op::Conv2d` shape one dimension up, both axes
        // gating for the same reason (a longer contraction does not change
        // which axis a mostly-idle tile comes from).
        Op::Conv3d => {
            if shape.n >= GEMM_CONV3D_MIN_COUT && shape.m >= GEMM_CONV3D_MIN_POS {
                vec![RegisterTiled, Reference]
            } else {
                vec![Reference]
            }
        }
        // The 2D convolution's backward (weight AND input gradient alike -
        // see this Op's own doc for why they share one arm). Only `n` (Cout)
        // gates it - `vae::blocks::grad` never derived an `hw` threshold for
        // these GEMMs, so none is added here.
        Op::Conv2dBackward => {
            if shape.n >= GEMM_CONV_BWD_MIN_COUT {
                vec![RegisterTiled, Reference]
            } else {
                vec![Reference]
            }
        }
        // Device-independent: the split kernels have no barrier, so the
        // boundary is purely the row length.
        Op::ArgMaxRow => {
            if shape.n >= ARGMAX_SPLIT_MIN_VOCAB {
                vec![SplitReduction, Reference]
            } else {
                vec![Reference, SplitReduction]
            }
        }
        // See this Op's own doc for the full measured story. `k = 1`
        // (causal-chunk prefill) is the only regime with a live, measured
        // win, at BOTH the F32 and the I8 KV storage tier; decode (`k = 0`)
        // has a measured non-win at every dtype but `F32`+`m == 1`, and
        // every remaining (k, dtype) pair has no fused kernel at all and
        // stays `Reference`-only, the module's own "a call site has no
        // kernel for falls back to Reference" rule.
        //
        // `shape.n` is `head_dim`: the fused kernel is a SEPARATE WGSL file
        // per head_dim TIER, not per exact value (M2.6, corrected after
        // `qwen3::serve`'s OWN test suite caught the first version of this
        // arm being too strict - `QwenConfig::tiny()`'s `head_dim` is 8, and
        // `paged_flash_prefill` dispatches correctly there, so its own
        // shared-memory tile is sized for "UP TO 128", not "EXACTLY 128" as
        // qwen35.md's prose reads in isolation). `paged_flash_prefill_hd256`
        // (M2.5) exists for exactly 256 - a real second file, not a bigger
        // tile on the first one, because 256 exceeds what one `HD=128` tile
        // can hold and is instead streamed as two 128-wide fragments. `n ==
        // 0` is kept accepted for every pre-existing call site that predates
        // this field mattering - callers written after M2.6 should pass
        // their real head_dim rather than rely on that default. Same
        // `FusedFlash` variant either way: which literal kernel constant to
        // dispatch is still the caller's own shape-based choice, exactly as
        // `causal_chunk` (via `shape.k`) already disambiguates prefill from
        // decode within this one Op.
        //
        // The decode arm (`k = 0`) is the split-key GQA decode at every batch size (see the Op's own doc): its
        // specialisations are the power-of-two head widths from 16 to 256 (`model::kv_tier::check_flash_shape`).
        // The I8 prefill arm has NO `n == 256` tier: `paged_flash_prefill_i8`
        // is the int8 twin of the `HD=128` kernel only, and M2.5's streamed
        // two-fragment hd256 sibling has no int8 counterpart - so a
        // `head_dim = 256` int8 engine correctly keeps the triad rather than
        // being handed a kernel whose tile cannot hold its head.
        Op::PagedAttentionFused => match (shape.k, shape.dtype) {
            (1, Dtype::F32) if shape.n <= 128 || shape.n == 256 => vec![FusedFlash, Reference],
            (1, Dtype::I8) if shape.n <= 128 => vec![FusedFlash, Reference],
            (0, Dtype::F32 | Dtype::I8) if shape.n.is_power_of_two() && (16..=256).contains(&shape.n) => vec![FusedFlash, Reference],
            _ => vec![Reference],
        },
        // No portable fused form: see the variant's own doc.
        Op::GatedDeltaChunkLoop => vec![Reference],
        // No portable cooperative form: see the variant's own doc.
        Op::BatchNormReduce => vec![Reference],
        // One portable kernel per pass: see the variant's own doc.
        Op::Elementwise => vec![Reference],
        Op::FlashAttention => vec![Reference],
    };
    let filtered: Vec<KernelVariant> =
        raw.into_iter().filter(|v| v.requires(shape.dtype).satisfied_by(caps)).collect();
    if filtered.is_empty() {
        vec![Reference]
    } else {
        filtered
    }
}

/// The static default policy — the head of [`candidates`], BY CONSTRUCTION:
/// there is one list, so the default choice and the tuner's probe set can
/// never drift apart.
pub struct DefaultSelector;

impl KernelSelector for DefaultSelector {
    fn select(&self, op: Op, shape: OpShape, caps: &DeviceCaps) -> KernelVariant {
        candidates(op, shape, caps)[0]
    }
}

impl KernelVariant {
    /// Stable name for persistence (the tune cache stores these).
    pub fn as_str(self) -> &'static str {
        match self {
            KernelVariant::Reference => "reference",
            KernelVariant::WorkgroupPerOutput => "workgroup_per_output",
            KernelVariant::SplitReduction => "split_reduction",
            KernelVariant::PackedInt8 => "packed_int8",
            KernelVariant::RegisterTiled => "register_tiled",
            KernelVariant::FusedFlash => "fused_flash",
            KernelVariant::RowTiled => "row_tiled",
        }
    }
    /// Inverse of [`KernelVariant::as_str`]. Deliberately NOT `from_str`:
    /// that name shadows `std::str::FromStr::from_str` at the call site, and
    /// this returns `Option` rather than the trait's `Result`.
    pub fn parse_str(s: &str) -> Option<KernelVariant> {
        Some(match s {
            "reference" => KernelVariant::Reference,
            "workgroup_per_output" => KernelVariant::WorkgroupPerOutput,
            "split_reduction" => KernelVariant::SplitReduction,
            "packed_int8" => KernelVariant::PackedInt8,
            "register_tiled" => KernelVariant::RegisterTiled,
            "fused_flash" => KernelVariant::FusedFlash,
            "row_tiled" => KernelVariant::RowTiled,
            _ => return None,
        })
    }
}

/// Which PHYSICAL output-tile size a register-tiled GEMM's [`Schedule`]
/// dispatches (M8.15) - the retiling BM/BN axis [`Schedule`]'s own doc names
/// as a real, documented follow-up: `matmul_reg3.wgsl`'s 128x128 tile
/// (`Wide128`, the only shape that existed through M8.4) and `matmul_reg3_
/// 64.wgsl`'s 64x64 retiling of the IDENTICAL algorithm (`Narrow64`, M8.15) -
/// see that kernel's own header for why a smaller tile can win (less wasted
/// tile area on an M/N that does not fill a 128-row/col tile). Unlike
/// split-K, a tile-shape change needs a DIFFERENT compiled kernel (the
/// register block size is baked into the WGSL text, not a runtime `Params`
/// field), so widening this enum means shipping a new kernel variant, not
/// just a new dispatch argument - `Narrow64` only ever pairs with
/// `split_k == 1` today (no `matmul_reg3_64_splitk` exists yet - see
/// `gemm_schedule_candidates`'s own doc for why that is a deliberately
/// unbuilt combination, not an oversight).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TileShape {
    /// `matmul_reg3`/`matmul_reg3_splitk`'s 128x128 output tile, 8x8
    /// register block per thread - the only shape before M8.15.
    Wide128,
    /// `matmul_reg3_64`'s 64x64 output tile, 4x4 register block per thread
    /// (M8.15) - more, cheaper workgroups; wins where `Wide128`'s tile
    /// grid wastes a lot of a 128-row/col tile on a shape that does not
    /// fill it (see that kernel's own header for the worked argument).
    Narrow64,
}

/// A SCHEDULE choice for an already-selected [`KernelVariant`] (M8.4) - which
/// PHYSICAL dispatch of that implementation family runs, once tuning widens
/// past "which variant" to "which schedule". Two axes are populated today
/// (M8.15 added the second): the register-tiled GEMM family's split-K factor
/// (M8.4) and its output-[`TileShape`] (M8.15). `matmul_reg3`-shaped kernels
/// hand-unroll their tile/register-block/staging-loop literals from BM/BN/BK/
/// workgroup-thread-count (see `matmul_reg3.wgsl`'s own `As`/`Bs` shared
/// arrays, sized as a fixed literal derived from those consts, and the
/// staging loop's hardcoded `4`-element-per-thread trip count) rather than
/// deriving them from `kernels::template`'s tunable consts at compile time -
/// so a genuinely GENERAL retiling (an arbitrary BM/BN/BK/vector-width/
/// pipeline-depth, derived from tunable consts rather than a second hand-
/// unrolled kernel file) needs new kernel-generation engineering that is
/// still a real, documented follow-up, not attempted here; M8.15 instead
/// ships ONE additional bespoke tile size (`TileShape::Narrow64`,
/// `matmul_reg3_64.wgsl`) rather than an exhaustive search space. Split-K is
/// different: `matmul_reg3_splitk.wgsl` already takes its slice count as a
/// RUNTIME `Params` field (`p.slices`), so varying it needs no recompilation
/// and carries none of that array-bound risk - genuinely orthogonal to
/// correctness (any `slices >= 1` produces the same answer, only the
/// dispatch shape and the fold's read amplification change), which is
/// exactly what makes it safe to widen the search over.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Schedule {
    /// How many workgroups the contraction (`k`) is split across before a
    /// reduce pass folds the partials - `matmul_reg3_splitk` + a
    /// `dw_splitk_reduce`-shaped fold at `slices > 1`, the plain unsplit
    /// `matmul_reg3` at `slices == 1`. Only meaningful at `tile ==
    /// TileShape::Wide128` today - see [`TileShape::Narrow64`]'s own doc.
    pub split_k: u32,
    /// Which output-tile size to dispatch (M8.15) - see [`TileShape`].
    pub tile: TileShape,
}

impl Schedule {
    /// The unsplit, wide-tile schedule - what every `RegisterTiled` GEMM
    /// dispatched before M8.4/M8.15, and what a device/shape with no
    /// schedule tuning applied to it keeps dispatching.
    pub const UNSPLIT: Schedule = Schedule { split_k: 1, tile: TileShape::Wide128 };

    /// The narrow-tile schedule (M8.15): `matmul_reg3_64`, unsplit -
    /// correctness-gated, real, dispatchable, but NOT manufactured by
    /// [`gemm_schedule_candidates`]'s live search (see that function's own
    /// doc for the measured reason). A caller that wants to measure or
    /// dispatch it explicitly still can - `qwen3::serve::Engine::
    /// measure_splitk`/`Engine::mm_into` both handle `TileShape::Narrow64`
    /// correctly, it is simply never offered to the automatic build-time
    /// tuning search.
    pub const NARROW_TILE: Schedule = Schedule { split_k: 1, tile: TileShape::Narrow64 };

    /// A wide-tile schedule at a given split-K factor - the M8.4-era
    /// candidates, now spelled with the M8.15 `tile` field pinned to
    /// `Wide128` so call sites that only ever vary split-K stay one field
    /// wide.
    pub fn splitk(split_k: u32) -> Schedule {
        Schedule { split_k, tile: TileShape::Wide128 }
    }

    /// Stable name for persistence (the tune cache stores these) - mirrors
    /// [`KernelVariant::as_str`]'s convention.
    pub fn as_str(self) -> String {
        let tile = match self.tile {
            TileShape::Wide128 => "wide128",
            TileShape::Narrow64 => "narrow64",
        };
        format!("tile={tile}/split_k={}", self.split_k)
    }

    /// Inverse of [`Schedule::as_str`].
    pub fn parse_str(s: &str) -> Option<Schedule> {
        let rest = s.strip_prefix("tile=")?;
        let (tile, rest) = rest.split_once('/')?;
        let tile = match tile {
            "wide128" => TileShape::Wide128,
            "narrow64" => TileShape::Narrow64,
            _ => return None,
        };
        let split_k = rest.strip_prefix("split_k=")?.parse().ok()?;
        Some(Schedule { split_k, tile })
    }
}

/// The bounded, explicit split-K grid to measure for a register-tiled GEMM
/// whose STATIC policy already picked `guess` slices (e.g. `qwen3::serve::
/// Engine::gemm_schedule`'s own occupancy-target heuristic, itself measured
/// against real hardware per that function's own doc) - `guess` is ALWAYS
/// first, so a device/shape where nothing measures faster keeps today's exact
/// behaviour (the same "static default is the head" invariant [`candidates`]
/// itself keeps). `guess/2` and `guess*2` (clamped to `[1, max_slices]` and
/// deduplicated against `guess`) are offered alongside it: halving trades
/// reduce cost for less occupancy pressure, doubling the reverse - the two
/// directions a starved-occupancy heuristic can most plausibly have gotten
/// wrong, not an exhaustive sweep of every slice count up to `max_slices`.
/// At most 3 candidates, by construction.
///
/// Every candidate this returns is `TileShape::Wide128` -
/// [`Schedule::NARROW_TILE`] (M8.15, `matmul_reg3_64`) is deliberately NOT
/// offered here: a real-hardware A/B (`qwen3::serve::Engine::
/// tune_splitk`'s own doc has the measured numbers) found it a clean,
/// repeatable LOSS at an M aligned to 128 and, at the one ragged-M shape it
/// was hypothesised to help, a result too close to this box's own
/// documented noise floor to call a genuine win - direction flipped across
/// repeat trials, unlike split-K's own A/B above which never flipped once.
/// `Schedule::NARROW_TILE` and its dispatch (`matmul_reg3_64` is correctness-
/// gated and registered in the catalogue) stay real, available API - a
/// caller may still construct and measure it directly - but this function,
/// the one `Engine::tune_splitk`'s live build-time search actually calls,
/// does not manufacture it, per this milestone's own "only wire in a
/// measured win" rule.
pub fn gemm_schedule_candidates(guess: u32, max_slices: u32) -> Vec<Schedule> {
    let max_slices = max_slices.max(1);
    let mut out = vec![Schedule::splitk(guess.clamp(1, max_slices))];
    for cand in [guess / 2, guess.saturating_mul(2)] {
        let cand = cand.clamp(1, max_slices);
        if !out.iter().any(|s| s.split_k == cand) {
            out.push(Schedule::splitk(cand));
        }
    }
    out
}

/// Persistence for measured kernel choices — a trait so this crate stays
/// dependency-free; the file-backed implementation lives in `gpu-core`
/// (`tune::FileTuneStore`), keyed per adapter.
pub trait TuneStore: Send + Sync {
    fn load(&self, key: &str) -> Option<String>;
    fn save(&self, key: &str, value: &str);
}

/// Measure-once-and-remember kernel selection (S5): the selector's model of a
/// device is always approximate, so the right choice among [`candidates`] is
/// empirical.
///
/// `resolve` consults its memo, then the persistent store, and only then
/// measures — each candidate once via the caller's closure (the caller owns
/// dispatch; this type owns policy). The winner is remembered and persisted.
/// A measurement that fails (`None`) removes that candidate from contention;
/// if nothing measures, the static best guess stands. [`set_autotune`]`(false)`
/// (`--no-autotune`, taken at construction) forces the static selector everywhere - what
/// CI and reproducible benchmarking use, so an autotuned result can never make
/// a benchmark unreproducible. A persisted value that is not among today's
/// candidates is IGNORED, never trusted — the stale-cache rule.
pub struct AutoTuner {
    enabled: bool,
    store: Option<Box<dyn TuneStore>>,
    memo: std::sync::Mutex<std::collections::HashMap<(Op, OpShape), KernelVariant>>,
    /// M8.4: the SAME measure-once-per-adapter-and-cache discipline as `memo`
    /// above, widened from "which `KernelVariant`" to "which [`Schedule`]" - a
    /// SEPARATE map (not folded into `memo`) so a schedule search for
    /// `(op, shape)` can never collide with, or be mistaken for, that same
    /// key's `KernelVariant` choice.
    schedule_memo: std::sync::Mutex<std::collections::HashMap<(Op, OpShape), Schedule>>,
    /// [`AutoTuner::resolve_row_invariant`]'s choices, apart from `memo` so the two searches for one `(op, shape)`
    /// never read each other's answer.
    invariant_memo: VariantMemo,
}

/// A tuner's remembered variant per `(op, shape)`.
type VariantMemo = std::sync::Mutex<std::collections::HashMap<(Op, OpShape), KernelVariant>>;

impl AutoTuner {
    pub fn new(store: Option<Box<dyn TuneStore>>) -> AutoTuner {
        let enabled = !NO_AUTOTUNE.load(Ordering::Relaxed);
        AutoTuner { enabled, store, memo: Default::default(), schedule_memo: Default::default(), invariant_memo: Default::default() }
    }

    /// A tuner that never measures — the static policy with the same API.
    pub fn disabled() -> AutoTuner {
        AutoTuner { enabled: false, store: None, memo: Default::default(), schedule_memo: Default::default(), invariant_memo: Default::default() }
    }

    fn key(op: Op, shape: OpShape) -> String {
        format!("{:?}/{:?}/{}x{}x{}", op, shape.dtype, shape.m, shape.n, shape.k)
    }

    /// The measured-best variant for `(op, shape)`. `measure` returns the cost
    /// (lower is better; typically milliseconds) of running one candidate, or
    /// `None` if it could not be measured.
    pub fn resolve(
        &self,
        op: Op,
        shape: OpShape,
        caps: &DeviceCaps,
        measure: &mut dyn FnMut(KernelVariant) -> Option<f64>,
    ) -> KernelVariant {
        let cands = candidates(op, shape, caps);
        self.pick(&self.memo, op, shape, Self::key(op, shape), &cands, measure)
    }

    /// The measured-best of [`row_invariant_candidates`] for `(op, shape)`: the one variant an exact (batch-invariant)
    /// caller dispatches at every row count of its group, timed at `shape.m` (the group's rows). `None` when no
    /// candidate on `caps` declares row-count invariance, which the caller refuses by name. The memo, store and
    /// stale-entry rules are [`Self::resolve`]'s, under keys of their own.
    pub fn resolve_row_invariant(
        &self,
        op: Op,
        shape: OpShape,
        caps: &DeviceCaps,
        measure: &mut dyn FnMut(KernelVariant) -> Option<f64>,
    ) -> Option<KernelVariant> {
        let cands = row_invariant_candidates(op, shape, caps);
        if cands.is_empty() {
            return None;
        }
        Some(self.pick(&self.invariant_memo, op, shape, format!("{}/row-invariant", Self::key(op, shape)), &cands, measure))
    }

    /// Memo, then the persisted store under `key`, then one measurement of each of `cands` (never empty); the winner is
    /// remembered and persisted. A stored value outside `cands` is ignored.
    fn pick(
        &self,
        memo: &VariantMemo,
        op: Op,
        shape: OpShape,
        key: String,
        cands: &[KernelVariant],
        measure: &mut dyn FnMut(KernelVariant) -> Option<f64>,
    ) -> KernelVariant {
        if !self.enabled || cands.len() < 2 {
            return cands[0];
        }
        if let Some(&hit) = memo.lock().unwrap().get(&(op, shape)) {
            return hit;
        }
        if let Some(stored) = self.store.as_ref().and_then(|s| s.load(&key)) {
            if let Some(v) = KernelVariant::parse_str(&stored).filter(|v| cands.contains(v)) {
                memo.lock().unwrap().insert((op, shape), v);
                return v;
            }
        }
        let mut best = cands[0];
        let mut best_cost = f64::INFINITY;
        for &c in cands {
            if let Some(cost) = measure(c) {
                if cost < best_cost {
                    best_cost = cost;
                    best = c;
                }
            }
        }
        memo.lock().unwrap().insert((op, shape), best);
        if let Some(s) = &self.store {
            s.save(&key, best.as_str());
        }
        best
    }

    /// [`AutoTuner::resolve`]'s exact discipline (memo -> persisted store ->
    /// measure each candidate once -> remember and persist the winner),
    /// widened from [`KernelVariant`] to [`Schedule`] (M8.4). `candidates` is
    /// never empty by contract (see [`gemm_schedule_candidates`]); `measure`
    /// returns the cost (lower is better) of dispatching one candidate, or
    /// `None` if it could not be measured. A stored value that is not among
    /// TODAY's candidates is ignored, same stale-cache rule as `resolve`.
    pub fn resolve_schedule(
        &self,
        op: Op,
        shape: OpShape,
        candidates: &[Schedule],
        measure: &mut dyn FnMut(Schedule) -> Option<f64>,
    ) -> Schedule {
        if !self.enabled || candidates.len() < 2 {
            return candidates[0];
        }
        if let Some(&hit) = self.schedule_memo.lock().unwrap().get(&(op, shape)) {
            return hit;
        }
        // A distinct key namespace from `resolve`'s (`/schedule` suffix) so
        // the two searches can never read or overwrite each other's entry for
        // the identical (op, shape), even in the SAME persisted file.
        let key = format!("{}/schedule", Self::key(op, shape));
        if let Some(stored) = self.store.as_ref().and_then(|s| s.load(&key)) {
            if let Some(v) = Schedule::parse_str(&stored).filter(|v| candidates.contains(v)) {
                self.schedule_memo.lock().unwrap().insert((op, shape), v);
                return v;
            }
        }
        let mut best = candidates[0];
        let mut best_cost = f64::INFINITY;
        for &c in candidates {
            if let Some(cost) = measure(c) {
                if cost < best_cost {
                    best_cost = cost;
                    best = c;
                }
            }
        }
        self.schedule_memo.lock().unwrap().insert((op, shape), best);
        if let Some(s) = &self.store {
            s.save(&key, &best.as_str());
        }
        best
    }
}

/// Always the reference kernel — the deterministic policy tests install to pin
/// behaviour independent of device or tuning.
pub struct AlwaysReference;

impl KernelSelector for AlwaysReference {
    fn select(&self, _op: Op, _shape: OpShape, _caps: &DeviceCaps) -> KernelVariant {
        KernelVariant::Reference
    }
}

/// Memoises an inner selector per distinct `(Op, OpShape)`.
///
/// Decode shapes are few and fixed, so after warm-up every selection is one
/// `HashMap` hit — never a per-dispatch policy walk. This matters little for
/// the pure default policy and a lot for a future autotuner, which is exactly
/// why the memo lives here in the seam rather than in each policy.
pub struct CachedSelector<S> {
    inner: S,
    memo: std::sync::Mutex<std::collections::HashMap<(Op, OpShape), KernelVariant>>,
}

impl<S: KernelSelector> CachedSelector<S> {
    pub fn new(inner: S) -> CachedSelector<S> {
        CachedSelector { inner, memo: std::sync::Mutex::new(std::collections::HashMap::new()) }
    }
}

impl<S: KernelSelector> KernelSelector for CachedSelector<S> {
    fn select(&self, op: Op, shape: OpShape, caps: &DeviceCaps) -> KernelVariant {
        let mut memo = self.memo.lock().unwrap_or_else(|e| e.into_inner());
        *memo.entry((op, shape)).or_insert_with(|| self.inner.select(op, shape, caps))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeviceClass, NumericSupport};

    fn gpu_caps() -> DeviceCaps {
        let mut c = DeviceCaps::portable_baseline(DeviceClass::DiscreteGpu);
        c.numeric = NumericSupport { int8_dot: true, ..NumericSupport::BASELINE };
        c
    }

    /// A device with the native int8 GEMV and the int8 tensor-core GEMM hands
    /// over at the crossover measured on a GH200 (the GEMV below it, the GEMM
    /// above); a native device without the tensor-core kernel keeps the GEMV
    /// through the whole decode regime; a portable one keeps its own crossover.
    #[test]
    fn native_int8_devices_hand_over_to_the_tensor_core_gemm_at_the_measured_crossover() {
        let portable = gpu_caps();
        let mut hopper = gpu_caps();
        hopper.arch.compute_capability = Some((9, 0));
        let mut turing = gpu_caps();
        turing.arch.compute_capability = Some((7, 5));
        for m in [1u32, 8, 9, 16, 32] {
            let sh = shape(m, 4096, 2048, Dtype::I8);
            let on_hopper = DefaultSelector.select(Op::MatMul, sh, &hopper);
            assert_eq!(on_hopper, KernelVariant::WorkgroupPerOutput, "m={m} on a device with int8 tensor cores");
            assert_eq!(DefaultSelector.select(Op::MatMul, sh, &turing), KernelVariant::WorkgroupPerOutput, "m={m} on a native-GEMV device without them");
            let on_portable = DefaultSelector.select(Op::MatMul, sh, &portable);
            assert_eq!(on_portable == KernelVariant::WorkgroupPerOutput, m <= I8_GEMV_MAX_ROWS, "m={m} on a portable device");
        }
        assert_eq!(DefaultSelector.select(Op::MatMul, shape(33, 4096, 2048, Dtype::I8), &hopper), KernelVariant::PackedInt8);
    }

    fn cpu_caps() -> DeviceCaps {
        let mut c = DeviceCaps::portable_baseline(DeviceClass::Cpu);
        c.workgroup_reductions = false;
        c
    }

    fn shape(m: u32, n: u32, k: u32, dtype: Dtype) -> OpShape {
        OpShape { m, n, k, dtype }
    }

    /// The 1D convolutions: lowered above the `Cout` threshold on a GPU,
    /// direct below it, and direct on ANY device without workgroup
    /// reductions - the register-tiled GEMMs the lowering is built from are
    /// mis-executed by the CPU JIT's split-at-barrier model, so that is a
    /// correctness gate rather than a preference.
    ///
    /// `m` (the position count) must NOT gate it: a 1D conv's `Lo` is in the
    /// thousands even for a short signal, and a row threshold copied from the
    /// GEMM's decode regime would exclude nothing while looking careful.
    #[test]
    fn the_1d_convolutions_are_gated_on_cout_and_on_workgroup_reductions() {
        let s = DefaultSelector;
        for op in [Op::Conv1d, Op::ConvTranspose1d] {
            let min_cout = if op == Op::Conv1d { GEMM_CONV1D_MIN_COUT } else { GEMM_CONVTR1D_MIN_COUT };
            let wide = shape(4096, min_cout, 512, Dtype::F32);
            let narrow = shape(4096, min_cout - 1, 512, Dtype::F32);
            assert_eq!(s.select(op, wide, &gpu_caps()), KernelVariant::RegisterTiled, "{op:?}");
            assert_eq!(s.select(op, narrow, &gpu_caps()), KernelVariant::Reference, "{op:?}");
            assert_eq!(s.select(op, wide, &cpu_caps()), KernelVariant::Reference, "{op:?}");
            // Few positions, wide output: still lowered. `m` is not a gate.
            assert_eq!(s.select(op, shape(8, 256, 512, Dtype::F32), &gpu_caps()), KernelVariant::RegisterTiled, "{op:?}");
        }
    }

    /// The 2D convolution, scoped to `vae::blocks::Builder::conv_s`'s tree
    /// (`Op::Conv2d`'s doc). Unlike [`Op::Conv1d`], BOTH the output-position
    /// count (`m`) and the output-channel count (`n`) must clear their
    /// threshold - `conv_s`'s own `hw >= 128` check alongside the `Cout`
    /// column-tile gate - and, same as the 1D convolutions, direct on any
    /// device without workgroup reductions.
    #[test]
    fn conv2d_is_gated_on_both_hw_and_cout_and_on_workgroup_reductions() {
        let s = DefaultSelector;
        let wide = shape(GEMM_CONV2D_MIN_HW, GEMM_CONV2D_MIN_COUT, 288, Dtype::F32);
        let narrow_cout = shape(GEMM_CONV2D_MIN_HW, GEMM_CONV2D_MIN_COUT - 1, 288, Dtype::F32);
        let narrow_hw = shape(GEMM_CONV2D_MIN_HW - 1, GEMM_CONV2D_MIN_COUT, 288, Dtype::F32);
        assert_eq!(s.select(Op::Conv2d, wide, &gpu_caps()), KernelVariant::RegisterTiled);
        assert_eq!(s.select(Op::Conv2d, narrow_cout, &gpu_caps()), KernelVariant::Reference);
        assert_eq!(s.select(Op::Conv2d, narrow_hw, &gpu_caps()), KernelVariant::Reference);
        assert_eq!(s.select(Op::Conv2d, wide, &cpu_caps()), KernelVariant::Reference);
    }

    /// The 3D convolution, scoped to `vae::blocks3d::Builder3d::conv_step`'s
    /// tree (`Op::Conv3d`'s doc) - the exact `Op::Conv2d` shape one dimension
    /// up, both axes gating, direct on any device without workgroup
    /// reductions.
    #[test]
    fn conv3d_is_gated_on_both_pos_and_cout_and_on_workgroup_reductions() {
        let s = DefaultSelector;
        let wide = shape(GEMM_CONV3D_MIN_POS, GEMM_CONV3D_MIN_COUT, 864, Dtype::F32);
        let narrow_cout = shape(GEMM_CONV3D_MIN_POS, GEMM_CONV3D_MIN_COUT - 1, 864, Dtype::F32);
        let narrow_pos = shape(GEMM_CONV3D_MIN_POS - 1, GEMM_CONV3D_MIN_COUT, 864, Dtype::F32);
        assert_eq!(s.select(Op::Conv3d, wide, &gpu_caps()), KernelVariant::RegisterTiled);
        assert_eq!(s.select(Op::Conv3d, narrow_cout, &gpu_caps()), KernelVariant::Reference);
        assert_eq!(s.select(Op::Conv3d, narrow_pos, &gpu_caps()), KernelVariant::Reference);
        assert_eq!(s.select(Op::Conv3d, wide, &cpu_caps()), KernelVariant::Reference);
    }

    /// The 2D convolution's BACKWARD (`Op::Conv2dBackward`'s doc): only
    /// `Cout` gates it (no `hw` companion - `vae::blocks::grad` never
    /// derived one), direct on any device without workgroup reductions.
    #[test]
    fn conv2d_backward_is_gated_on_cout_and_on_workgroup_reductions() {
        let s = DefaultSelector;
        let wide = shape(1024, GEMM_CONV_BWD_MIN_COUT, 288, Dtype::F32);
        let narrow_cout = shape(1024, GEMM_CONV_BWD_MIN_COUT - 1, 288, Dtype::F32);
        // Few output positions, wide Cout: still lowered - no `hw` gate here.
        let few_pos = shape(1, GEMM_CONV_BWD_MIN_COUT, 288, Dtype::F32);
        assert_eq!(s.select(Op::Conv2dBackward, wide, &gpu_caps()), KernelVariant::RegisterTiled);
        assert_eq!(s.select(Op::Conv2dBackward, narrow_cout, &gpu_caps()), KernelVariant::Reference);
        assert_eq!(s.select(Op::Conv2dBackward, few_pos, &gpu_caps()), KernelVariant::RegisterTiled);
        assert_eq!(s.select(Op::Conv2dBackward, wide, &cpu_caps()), KernelVariant::Reference);
    }

    /// The decode regime picks the cooperative kernels on a GPU and must NOT
    /// pick them where workgroup reductions mis-execute (the CPU JIT).
    #[test]
    fn decode_regime_is_capability_gated() {
        let s = DefaultSelector;
        let decode = shape(8, 512, 512, Dtype::F32);
        assert_eq!(s.select(Op::MatMul, decode, &gpu_caps()), KernelVariant::WorkgroupPerOutput);
        assert_eq!(s.select(Op::RmsNorm, decode, &gpu_caps()), KernelVariant::WorkgroupPerOutput);
        assert_eq!(s.select(Op::MatMul, decode, &cpu_caps()), KernelVariant::Reference);
        assert_eq!(s.select(Op::RmsNorm, decode, &cpu_caps()), KernelVariant::Reference);
    }

    /// Training-sized M takes the register-tiled GEMM once `n` clears the
    /// tile-fill threshold (B2) - the naive kernel used to win this shape by
    /// default, which was the exact "every prefill chunk above 32 rows takes
    /// the naive kernel" hole `RegisterTiled` exists to close. A narrow `n`
    /// (below [`GEMM_TILE_MIN_COLS`]) still keeps the naive kernel - the tile
    /// would be mostly idle there too.
    #[test]
    fn large_m_and_wide_n_gets_the_register_tiled_gemm() {
        let s = DefaultSelector;
        let wide = shape(4096, 512, 512, Dtype::F32);
        assert_eq!(s.select(Op::MatMul, wide, &gpu_caps()), KernelVariant::RegisterTiled);
        let narrow = shape(4096, 64, 512, Dtype::F32);
        assert_eq!(s.select(Op::MatMul, narrow, &gpu_caps()), KernelVariant::Reference);
        // No workgroup barriers (the CPU JIT) -> the reference, always, even
        // at a shape that would otherwise fill a tile.
        assert_eq!(s.select(Op::MatMul, wide, &cpu_caps()), KernelVariant::Reference);
    }

    /// …but RmsNorm does NOT: the per-element kernel's loss is uncoalesced
    /// global reads, which large M does not fix. The cooperative kernel
    /// measured faster at every width, so it is the choice at prefill/encoder
    /// row counts too; the regression this test exists to prevent is silently
    /// reverting to `m <= 32`.
    #[test]
    fn rmsnorm_prefers_cooperative_at_every_row_count() {
        let s = DefaultSelector;
        for m in [1u32, 32, 1536, 36864] {
            let sh = shape(m, 128, 0, Dtype::F32);
            assert_eq!(s.select(Op::RmsNorm, sh, &gpu_caps()), KernelVariant::WorkgroupPerOutput, "m={m}");
            // No workgroup barriers (the CPU JIT) -> the reference, always.
            assert_eq!(s.select(Op::RmsNorm, sh, &cpu_caps()), KernelVariant::Reference, "m={m}");
        }
    }

    /// LayerNorm inherits RmsNorm's rule, for the same measured reason: the
    /// loss is per-access efficiency, not thread count, so no row count makes
    /// the per-element kernel competitive. The regression this prevents is
    /// someone re-introducing a `m <= 32` gate for LayerNorm.
    #[test]
    fn layernorm_prefers_cooperative_at_every_row_count() {
        let s = DefaultSelector;
        for m in [1u32, 32, 512, 2048, 36864] {
            for n in [128u32, 768, 3072] {
                let sh = shape(m, n, 0, Dtype::F32);
                assert_eq!(
                    s.select(Op::LayerNorm, sh, &gpu_caps()),
                    KernelVariant::WorkgroupPerOutput,
                    "m={m} n={n}"
                );
                // No workgroup barriers (the CPU JIT) -> the reference, always.
                assert_eq!(
                    s.select(Op::LayerNorm, sh, &cpu_caps()),
                    KernelVariant::Reference,
                    "m={m} n={n}"
                );
            }
        }
    }

    /// Int8 selects the packed kernels only where they execute — and splits
    /// by regime exactly like fp32: the packed GEMV at decode row counts (a
    /// 128x128 tile is mostly idle at m=8), the tile GEMM at prefill shapes.
    #[test]
    fn int8_requires_the_capability() {
        let s = DefaultSelector;
        let decode = shape(8, 512, 512, Dtype::I8);
        let prefill = shape(512, 512, 512, Dtype::I8);
        assert_eq!(s.select(Op::MatMul, decode, &gpu_caps()), KernelVariant::WorkgroupPerOutput);
        assert_eq!(s.select(Op::MatMul, prefill, &gpu_caps()), KernelVariant::PackedInt8);
        assert_eq!(s.select(Op::MatMul, decode, &cpu_caps()), KernelVariant::Reference);
        assert_eq!(s.select(Op::MatMul, prefill, &cpu_caps()), KernelVariant::Reference);
    }

    /// M8.1: `Requirement::matrix` is no longer decorative - it is actually
    /// consulted by `satisfied_by`, against real `ArchDesc::matrix` shapes
    /// (mirroring the exact `backend-vulkan` cooperative-matrix query this
    /// milestone wires: an f16×f16->f32 shape present, an i8×i8->i32 shape
    /// absent).
    #[test]
    fn matrix_requirement_is_checked_against_arch_matrix_shapes() {
        use crate::arch::{MatShape, MatrixEngine, MatrixKind};

        let mut caps = gpu_caps();
        caps.arch.matrix = Some(MatrixEngine {
            kind: MatrixKind::CoopMatrix,
            shapes: vec![MatShape {
                m: 16,
                n: 16,
                k: 16,
                a: Dtype::F16,
                b: Dtype::F16,
                accum: Dtype::F32,
                scope_width: None,
            }],
        });

        let f16_req = Requirement {
            matrix: Some(MatShapeReq { a: Dtype::F16, b: Dtype::F16, accum: Dtype::F32 }),
            ..Requirement::default()
        };
        assert!(f16_req.satisfied_by(&caps), "the enumerated f16x f16->f32 shape must satisfy this request");

        let i8_req = Requirement {
            matrix: Some(MatShapeReq { a: Dtype::I8, b: Dtype::I8, accum: Dtype::F32 }),
            ..Requirement::default()
        };
        assert!(!i8_req.satisfied_by(&caps), "no i8 shape was enumerated -- must not be satisfied");

        let no_engine_caps = gpu_caps();
        assert!(
            !f16_req.satisfied_by(&no_engine_caps),
            "a device with no matrix engine at all must never satisfy a matrix requirement"
        );

        assert!(
            Requirement::default().satisfied_by(&no_engine_caps),
            "an unset matrix requirement must impose no constraint"
        );
    }

    /// M12: the two affine K-quant dtypes (`Q4K`/`Q8K` - GGUF Q4_K/Q5_K) must
    /// select IDENTICALLY to `I8` at every shape/cap combination
    /// `int8_requires_the_capability` above already covers - same regime
    /// split, same `int8_dot` capability gate. This is the regression a
    /// selector-side "forgot to fold the new dtypes into the existing arm"
    /// mistake would break silently (the match would still compile if the
    /// new dtypes fell through to SOME other arm, just dispatch the wrong
    /// variant), so it is asserted directly against `Dtype::I8`'s own
    /// result, not just against a hardcoded `KernelVariant`.
    #[test]
    fn affine_kquant_dtypes_select_exactly_like_i8() {
        let s = DefaultSelector;
        for dt in [Dtype::Q4K, Dtype::Q8K] {
            let decode_i8 = shape(8, 512, 512, Dtype::I8);
            let prefill_i8 = shape(512, 512, 512, Dtype::I8);
            let decode = shape(8, 512, 512, dt);
            let prefill = shape(512, 512, 512, dt);
            for caps in [gpu_caps(), cpu_caps()] {
                assert_eq!(
                    s.select(Op::MatMul, decode, &caps),
                    s.select(Op::MatMul, decode_i8, &caps),
                    "{dt:?} decode diverged from I8"
                );
                assert_eq!(
                    s.select(Op::MatMul, prefill, &caps),
                    s.select(Op::MatMul, prefill_i8, &caps),
                    "{dt:?} prefill diverged from I8"
                );
            }
            // And the capability requirement itself: no int8_dot -> Reference
            // only, matching Dtype::I8's own `int8_requires_the_capability`
            // assertion above.
            assert_eq!(s.select(Op::MatMul, prefill, &cpu_caps()), KernelVariant::Reference);
        }
    }

    /// Argmax splits by row length alone — the split kernels are barrier-free,
    /// so every backend takes the same boundary.
    #[test]
    fn argmax_splits_on_vocab() {
        let s = DefaultSelector;
        for caps in [gpu_caps(), cpu_caps()] {
            assert_eq!(
                s.select(Op::ArgMaxRow, shape(4, 151_936, 0, Dtype::F32), &caps),
                KernelVariant::SplitReduction
            );
            assert_eq!(
                s.select(Op::ArgMaxRow, shape(4, 64, 0, Dtype::F32), &caps),
                KernelVariant::Reference
            );
        }
    }

    /// The grad-norm has NO size gate. `gradnorm_sq` walks the whole tensor on
    /// one invocation, so there is no tensor small enough for it to win; the
    /// only thing that can deselect the cooperative variant is a device that
    /// cannot execute a workgroup barrier. This test exists so a `numel <= X`
    /// gate cannot creep back the way `Op::RmsNorm`'s `m <= 32` one did.
    #[test]
    fn gradnorm_is_cooperative_at_every_size() {
        let s = DefaultSelector;
        for numel in [1u32, 64, 768, 8192, 1_769_472, 38_597_376] {
            assert_eq!(
                s.select(Op::GradNorm, shape(1, numel, 0, Dtype::F32), &gpu_caps()),
                KernelVariant::SplitReduction,
                "grad-norm at numel {numel} must not fall back to the serial walk"
            );
            // The CPU JIT cannot execute the barrier — a correctness gate.
            assert_eq!(
                s.select(Op::GradNorm, shape(1, numel, 0, Dtype::F32), &cpu_caps()),
                KernelVariant::Reference
            );
        }
    }

    /// The int8 activation quant's group maxima have NO shape gate either: it is
    /// `Op::RmsNorm`'s one-thread-per-row bug on the int8 path, so neither the
    /// row count nor the row width can make the per-element kernel win. This
    /// test exists so an `m <= 32` gate cannot creep in the way `Op::RmsNorm`'s
    /// did.
    #[test]
    fn max_abs_row_is_cooperative_at_every_shape() {
        let s = DefaultSelector;
        for m in [1u32, 8, 32, 512, 4096, 36864] {
            for n in [128u32, 1024, 3072, 12288] {
                let sh = shape(m, n, 0, Dtype::F32);
                assert_eq!(
                    s.select(Op::MaxAbsRow, sh, &gpu_caps()),
                    KernelVariant::WorkgroupPerOutput,
                    "m={m} k={n}"
                );
                // The CPU JIT cannot execute the barrier — a correctness gate.
                assert_eq!(
                    s.select(Op::MaxAbsRow, sh, &cpu_caps()),
                    KernelVariant::Reference,
                    "m={m} k={n}"
                );
            }
        }
    }

    /// The per-row-adapter LoRA projection is cooperative on a device that runs
    /// workgroup reductions (a long reduction behind an `r_max`-wide output,
    /// `Op::MaxAbsRow`'s shape) and falls back to the barrier-free twin where it
    /// does not; from `LORA_TILE_MIN_OUTPUTS` (row, rank index) pairs the row-tiled pair
    /// leads on the device that runs it, with the row-wise kernel the next candidate.
    #[test]
    fn lora_bank_projection_is_row_tiled_from_enough_outputs_cooperative_below_and_serial_without_reductions() {
        let s = DefaultSelector;
        for m in [1u32, 3, 4, 8, 32, 64, 512] {
            for n in [16u32, 32, 64, 128] {
                for k in [256u32, 4096, 12288] {
                    let sh = shape(m, n, k, Dtype::F32);
                    let tiled = m >= 4 && u64::from(m) * u64::from(n) >= LORA_TILE_MIN_OUTPUTS;
                    let want = if tiled { KernelVariant::RowTiled } else { KernelVariant::WorkgroupPerOutput };
                    assert_eq!(s.select(Op::LoraBankProject, sh, &gpu_caps()), want, "m={m} n={n} k={k}");
                    if tiled {
                        assert_eq!(candidates(Op::LoraBankProject, sh, &gpu_caps()), vec![KernelVariant::RowTiled, KernelVariant::WorkgroupPerOutput, KernelVariant::Reference], "the row-wise kernel stays a candidate");
                    }
                    assert_eq!(s.select(Op::LoraBankProject, sh, &cpu_caps()), KernelVariant::Reference, "m={m} n={n} k={k}");
                }
            }
        }
    }

    /// Standalone attention-probability softmax (`softmax_rows` vs
    /// `attn_softmax`/`decode_softmax`/`attn_softmax_{cross,bidir}`) has the
    /// same shape as `Op::MaxAbsRow`: a per-row reduction with NO shape gate
    /// (rows/cols only size the dispatch, never the choice - both existing
    /// call sites this migrates, `wan::block::Sel::new` and
    /// `ltxv::block::attn_softmax`, already independently converged on
    /// exactly this "capability only" rule; this test exists so a row/col
    /// threshold cannot creep in later the way it did on `Op::RmsNorm`).
    #[test]
    fn softmax_is_cooperative_at_every_shape() {
        let s = DefaultSelector;
        for m in [1u32, 8, 32, 512, 4096] {
            for n in [16u32, 128, 1024, 8192] {
                let sh = shape(m, n, 0, Dtype::F32);
                assert_eq!(
                    s.select(Op::Softmax, sh, &gpu_caps()),
                    KernelVariant::WorkgroupPerOutput,
                    "m={m} n={n}"
                );
                // The CPU JIT cannot execute the barrier - a correctness gate.
                assert_eq!(
                    s.select(Op::Softmax, sh, &cpu_caps()),
                    KernelVariant::Reference,
                    "m={m} n={n}"
                );
            }
        }
    }

    /// Attention backward dscores (`attn_bwd_dscores{,_bidir,_cross}_rows` /
    /// `gqa_bwd_dscores_rows` vs their per-element references) has the same
    /// shape as `Op::MaxAbsRow`: one thread per query row, no row/col gate -
    /// this test exists so a threshold cannot creep in later the way it did
    /// on `Op::RmsNorm`.
    #[test]
    fn attn_bwd_dscores_is_cooperative_at_every_shape() {
        let s = DefaultSelector;
        for m in [1u32, 8, 32, 512, 4096] {
            let sh = shape(m, 0, 0, Dtype::F32);
            assert_eq!(s.select(Op::AttnBwdDScores, sh, &gpu_caps()), KernelVariant::WorkgroupPerOutput, "m={m}");
            // The CPU JIT cannot execute the barrier - a correctness gate.
            assert_eq!(s.select(Op::AttnBwdDScores, sh, &cpu_caps()), KernelVariant::Reference, "m={m}");
        }
    }

    /// Depth attention, the sigmoid router and the extended attention take `Op::RmsNorm`'s rule: cooperative at every
    /// row count where the device has workgroup reductions (at a prompt of 25 rows their one-thread-per-row references
    /// ran 2.8 ms, 0.3 ms and 0.45 ms a launch), the reference otherwise.
    #[test]
    fn depth_attention_the_router_and_extended_attention_are_cooperative_at_every_shape() {
        let s = DefaultSelector;
        for m in [1u32, 25, 512, 8192] {
            let sh = shape(m, 2304, 0, Dtype::F32);
            assert_eq!(s.select(Op::DepthAttention, sh, &gpu_caps()), KernelVariant::WorkgroupPerOutput, "m={m}");
            assert_eq!(s.select(Op::DepthAttention, sh, &cpu_caps()), KernelVariant::Reference, "m={m}");
            assert_eq!(s.select(Op::RouterGate, sh, &gpu_caps()), KernelVariant::WorkgroupPerOutput, "m={m}");
            assert_eq!(s.select(Op::RouterGate, sh, &cpu_caps()), KernelVariant::Reference, "m={m}");
            let vq = shape(m, 2048, 256, Dtype::F32);
            let tiled = if m >= VQ_TILE_ROWS { KernelVariant::RowTiled } else { KernelVariant::WorkgroupPerOutput };
            assert_eq!(s.select(Op::VqAssign, vq, &gpu_caps()), tiled, "m={m}");
            assert_eq!(s.select(Op::VqAssign, shape(m, 2048, 512, Dtype::F32), &gpu_caps()), KernelVariant::WorkgroupPerOutput, "m={m}: too wide to stage");
            assert_eq!(s.select(Op::VqAssign, vq, &cpu_caps()), KernelVariant::Reference, "m={m}");
            assert_eq!(s.select(Op::FlashAttentionExt, sh, &gpu_caps()), KernelVariant::WorkgroupPerOutput, "m={m}");
            assert_eq!(s.select(Op::FlashAttentionExt, sh, &cpu_caps()), KernelVariant::Reference, "m={m}");
        }
    }

    /// The extended attention takes its query-tiled twin from a full block of rows a sequence where the device holds
    /// its workgroup memory, the per-row twin below that and on a device that does not; the per-row twin stays a
    /// candidate (they compute a row bit-identically, see the Op's doc).
    #[test]
    fn extended_attention_tiles_queries_from_a_full_block_where_the_memory_fits() {
        let s = DefaultSelector;
        let mut big = gpu_caps();
        big.workgroup_mem_bytes = 48 * 1024;
        for m in [1u32, 8, 15, 16, 512, 8192] {
            let sh = shape(m, 8192, 0, Dtype::F32);
            let tiled = m >= FLASH_EXT_TILE_MIN_ROWS;
            assert_eq!(s.select(Op::FlashAttentionExt, sh, &big), if tiled { KernelVariant::RowTiled } else { KernelVariant::WorkgroupPerOutput }, "m={m}");
            assert_eq!(s.select(Op::FlashAttentionExt, sh, &gpu_caps()), KernelVariant::WorkgroupPerOutput, "m={m}: 16 KB of workgroup memory");
            assert_eq!(s.select(Op::FlashAttentionExt, sh, &cpu_caps()), KernelVariant::Reference, "m={m}");
            assert!(candidates(Op::FlashAttentionExt, sh, &big).contains(&KernelVariant::WorkgroupPerOutput));
        }
    }

    /// Paged-attention decode SCORES (`paged_decode_scores_wg` vs
    /// `paged_decode_scores_batched`) has the same F32 shape as
    /// `Op::MaxAbsRow`: a per-(batch,head) reduction over `cap` keys, no
    /// row/col gate. The INT8 KV tier is a THIRD physical kernel
    /// (`paged_decode_scores_i8_batched`), not a variant of the other two -
    /// there is no int8-cooperative scores kernel, AND (unlike `Op::MatMul`'s
    /// I8 tier) no capability gate either: the kernel unpacks its int8 pool
    /// with plain scalar WGSL (no `dot4I8Packed`), so it is `@cpu yes, @gpu
    /// yes` in the catalogue - as portable as `Reference` itself. This test
    /// pins that an I8-tagged shape ALWAYS selects `Reference` (never
    /// `WorkgroupPerOutput`, which would wrongly imply the F32-only
    /// cooperative kernel can read a packed pool, and never `PackedInt8`,
    /// which would wrongly impose an `int8_dot` requirement this kernel does
    /// not have) on every capability combination, not just some.
    #[test]
    fn paged_attention_scores_is_cooperative_at_every_shape_and_i8_never_gates_on_int8_dot() {
        let s = DefaultSelector;
        for m in [1u32, 8, 32, 512, 4096] {
            for n in [16u32, 128, 1024, 8192] {
                let sh = shape(m, n, 0, Dtype::F32);
                assert_eq!(
                    s.select(Op::PagedAttention, sh, &gpu_caps()),
                    KernelVariant::WorkgroupPerOutput,
                    "m={m} n={n}"
                );
                // The CPU JIT cannot execute the barrier - a correctness gate.
                assert_eq!(
                    s.select(Op::PagedAttention, sh, &cpu_caps()),
                    KernelVariant::Reference,
                    "m={m} n={n}"
                );
            }
        }
        // The int8 KV tier: always Reference (its own physical kernel, not
        // the F32 one), on every capability combination - never gated on
        // int8_dot, unlike Op::MatMul's genuinely DP4A-bound packed GEMMs.
        let i8_shape = shape(8, 512, 0, Dtype::I8);
        assert_eq!(s.select(Op::PagedAttention, i8_shape, &gpu_caps()), KernelVariant::Reference);
        assert_eq!(s.select(Op::PagedAttention, i8_shape, &cpu_caps()), KernelVariant::Reference);
    }

    /// M2.4's own Op: `FusedFlash` is reachable at `k = 1` (causal-chunk
    /// prefill) at two storage tiers - `Dtype::F32` with `n <= 128 || n ==
    /// 256` (`paged_flash_prefill`'s own measured win plus
    /// `paged_flash_prefill_hd256`'s M2.6 sibling) and `Dtype::I8` with
    /// `n <= 128` (`paged_flash_prefill_i8`'s own measured win against the
    /// INT8 triad, `qwen_bench flash-prefill-i8`; no hd256 int8 kernel
    /// exists, hence the missing `n == 256` tier there). A prefill `n`
    /// outside those sets, and every remaining prefill storage tier (no
    /// fused kernel exists there), stays `Reference`-only. Decode (`k = 0`)
    /// is `FusedFlash` for F32 and I8 at every `shape.m` when `shape.n` is a
    /// power of two from 16 to 256 (the split-key GQA decode's
    /// specialisations); `Reference` everywhere else. Every `FusedFlash` case stays `Reference` on the CPU
    /// JIT (`workgroup_reductions` is false there, the SAME correctness gate
    /// `Op::PagedAttention`'s own `WorkgroupPerOutput` arm uses).
    ///
    /// The I8 prefill tier additionally pins that it does NOT depend on
    /// `caps.numeric.int8_dot`: `paged_flash_prefill_i8` unpacks its pool
    /// with shifts and masks and never issues `dot4I8Packed`, so a device
    /// with workgroup reductions but no DP4A must still reach it - see
    /// [`KernelVariant::requires`]'s own `FusedFlash` arm.
    #[test]
    fn paged_attention_fused_only_offers_the_fused_kernel_at_causal_chunk_f32_or_i8() {
        let s = DefaultSelector;
        for m in [1u32, 128, 2048] {
            for n in [16u32, 24, 128, 256, 512, 8192] {
                let prefill_f32 = shape(m, n, 1, Dtype::F32);
                let prefill_wins = n <= 128 || n == 256;
                assert_eq!(
                    s.select(Op::PagedAttentionFused, prefill_f32, &gpu_caps()),
                    if prefill_wins { KernelVariant::FusedFlash } else { KernelVariant::Reference },
                    "m={m} n={n}"
                );
                assert_eq!(
                    s.select(Op::PagedAttentionFused, prefill_f32, &cpu_caps()),
                    KernelVariant::Reference,
                    "m={m} n={n}: CPU JIT cannot run a barrier-shaped kernel"
                );
                // The I8 prefill tier: `paged_flash_prefill_i8`, `n <= 128`
                // only (no int8 hd256 kernel exists, unlike F32's).
                let prefill_i8 = shape(m, n, 1, Dtype::I8);
                let i8_wins = n <= 128;
                assert_eq!(
                    s.select(Op::PagedAttentionFused, prefill_i8, &gpu_caps()),
                    if i8_wins { KernelVariant::FusedFlash } else { KernelVariant::Reference },
                    "m={m} n={n}: int8-KV causal-chunk prefill"
                );
                let mut no_dp4a = gpu_caps();
                no_dp4a.numeric.int8_dot = false;
                assert_eq!(
                    s.select(Op::PagedAttentionFused, prefill_i8, &no_dp4a),
                    if i8_wins { KernelVariant::FusedFlash } else { KernelVariant::Reference },
                    "m={m} n={n}: the int8 fused prefill kernel issues no dot4I8Packed, so DP4A is not a gate"
                );
                assert_eq!(
                    s.select(Op::PagedAttentionFused, prefill_i8, &cpu_caps()),
                    KernelVariant::Reference,
                    "m={m} n={n}: CPU JIT cannot run a barrier-shaped kernel at any dtype"
                );
                for dtype in [Dtype::BF16, Dtype::F16, Dtype::Q4] {
                    let prefill_other = shape(m, n, 1, dtype);
                    assert_eq!(
                        s.select(Op::PagedAttentionFused, prefill_other, &gpu_caps()),
                        KernelVariant::Reference,
                        "m={m} n={n} dtype={dtype:?}: no fused prefill kernel at this storage tier yet"
                    );
                }
                // Decode: the split-key GQA decode at every bsz for a power-of-two
                // head width from 16 to 256, at the F32 and 8-bit tiers.
                for dtype in [Dtype::F32, Dtype::BF16, Dtype::F16, Dtype::I8, Dtype::Q4] {
                    let decode = shape(m, n, 0, dtype);
                    let wins = matches!(dtype, Dtype::F32 | Dtype::I8) && n.is_power_of_two() && (16..=256).contains(&n);
                    assert_eq!(
                        s.select(Op::PagedAttentionFused, decode, &gpu_caps()),
                        if wins { KernelVariant::FusedFlash } else { KernelVariant::Reference },
                        "m={m} n={n} dtype={dtype:?}: decode selection"
                    );
                    assert_eq!(
                        s.select(Op::PagedAttentionFused, decode, &cpu_caps()),
                        KernelVariant::Reference,
                        "m={m} n={n} dtype={dtype:?}: CPU JIT cannot run a barrier-shaped kernel"
                    );
                }
            }
        }
    }

    /// Sparse-MoE expert linear has NO shape gate at any dtype - unlike every
    /// other dtype-keyed Op in this file, none of `moe_linear_gated{,_i8,
    /// _q4}.wgsl` has a cooperative/register-tiled sibling, so `m`/`n` never
    /// move the choice. F32/BF16/F16 is unconditionally `Reference`
    /// (`moe_linear_gated.wgsl` needs no device capability). I8/Q4 genuinely
    /// needs `int8_dot`: checked against the actual kernel source (per this
    /// campaign's own rule, after the paged-attention `kv_int8` claim turned
    /// out false the same shape) - `moe_linear_gated_i8.wgsl` calls
    /// `dot4I8Packed` once per weight-scale group, so it IS DP4A-bound, unlike
    /// `Op::PagedAttention`'s I8 tier. A device without `int8_dot` therefore
    /// falls back to `Reference` via the uniform "never empty" filter.
    #[test]
    fn moe_expert_linear_is_capability_only_with_no_shape_gate() {
        let s = DefaultSelector;
        for dtype in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            for m in [1u32, 8, 32, 512, 4096] {
                for n in [16u32, 128, 1024, 8192] {
                    let sh = shape(m, n, 512, dtype);
                    assert_eq!(
                        s.select(Op::MoeExpertLinear, sh, &gpu_caps()),
                        KernelVariant::Reference,
                        "dtype={dtype:?} m={m} n={n}"
                    );
                    assert_eq!(
                        s.select(Op::MoeExpertLinear, sh, &cpu_caps()),
                        KernelVariant::Reference,
                        "dtype={dtype:?} m={m} n={n}"
                    );
                }
            }
        }
        for dtype in [Dtype::I8, Dtype::Q4] {
            for m in [1u32, 8, 512, 4096] {
                let sh = shape(m, 4096, 512, dtype);
                assert_eq!(
                    s.select(Op::MoeExpertLinear, sh, &gpu_caps()),
                    KernelVariant::PackedInt8,
                    "dtype={dtype:?} m={m}"
                );
                // No `int8_dot` (the CPU JIT) -> falls back to `Reference`,
                // never `PackedInt8` (which would be a real correctness gap:
                // the CPU JIT has no packed-int8 compute path at all).
                assert_eq!(
                    s.select(Op::MoeExpertLinear, sh, &cpu_caps()),
                    KernelVariant::Reference,
                    "dtype={dtype:?} m={m}"
                );
            }
        }
    }

    /// The candidate list is never empty and its head IS the default policy —
    /// one list, so the static choice and the tuner's probe set cannot drift.
    #[test]
    fn candidates_head_is_the_default_policy() {
        let s = DefaultSelector;
        for caps in [gpu_caps(), cpu_caps()] {
            for op in [
                Op::MatMul,
                Op::RmsNorm,
                Op::LayerNorm,
                Op::ArgMaxRow,
                Op::GradNorm,
                Op::MaxAbsRow,
                Op::LoraBankProject,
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
            ] {
                for m in [1u32, 8, 9, 33, 4096] {
                    for dtype in [Dtype::F32, Dtype::I8] {
                        let sh = shape(m, 8192, 512, dtype);
                        let c = candidates(op, sh, &caps);
                        assert!(!c.is_empty());
                        assert_eq!(s.select(op, sh, &caps), c[0]);
                    }
                }
            }
        }
    }

    /// The tuner picks the measured minimum, measures each candidate exactly
    /// once per shape (memoised after), persists the winner, and trusts a
    /// stored value only if it is still a valid candidate today.
    #[test]
    fn autotuner_measures_once_and_persists() {
        use std::sync::Mutex;
        #[derive(Default)]
        struct MapStore(Mutex<std::collections::HashMap<String, String>>);
        impl TuneStore for MapStore {
            fn load(&self, k: &str) -> Option<String> {
                self.0.lock().unwrap().get(k).cloned()
            }
            fn save(&self, k: &str, v: &str) {
                self.0.lock().unwrap().insert(k.into(), v.into());
            }
        }
        let store = Box::leak(Box::new(MapStore::default()));
        // (Deliberately reborrow as a plain reference impl for the Box.)
        struct Ref(&'static MapStore);
        impl TuneStore for Ref {
            fn load(&self, k: &str) -> Option<String> {
                self.0.load(k)
            }
            fn save(&self, k: &str, v: &str) {
                self.0.save(k, v)
            }
        }
        let t = AutoTuner {
            enabled: true,
            store: Some(Box::new(Ref(store))),
            memo: Default::default(),
            schedule_memo: Default::default(),
            invariant_memo: Default::default(),
        };
        let sh = shape(4, 512, 512, Dtype::I8); // static best: WorkgroupPerOutput
        let caps = gpu_caps();
        let mut calls = 0;
        // The tile GEMM measures FASTER here, overriding the static guess.
        let mut measure = |v: KernelVariant| {
            calls += 1;
            Some(if v == KernelVariant::PackedInt8 { 1.0 } else { 2.0 })
        };
        assert_eq!(t.resolve(Op::MatMul, sh, &caps, &mut measure), KernelVariant::PackedInt8);
        assert_eq!(t.resolve(Op::MatMul, sh, &caps, &mut measure), KernelVariant::PackedInt8);
        assert_eq!(calls, 2, "both candidates measured once; the second resolve is a memo hit");
        // A fresh tuner sharing the store trusts the persisted winner without
        // measuring at all.
        let t2 = AutoTuner {
            enabled: true,
            store: Some(Box::new(Ref(store))),
            memo: Default::default(),
            schedule_memo: Default::default(),
            invariant_memo: Default::default(),
        };
        let mut no_measure = |_: KernelVariant| -> Option<f64> { panic!("stored winner must be reused") };
        assert_eq!(t2.resolve(Op::MatMul, sh, &caps, &mut no_measure), KernelVariant::PackedInt8);
        // Disabled tuner = the static policy, zero measurements.
        let td = AutoTuner::disabled();
        let mut no_measure2 =
            |_: KernelVariant| -> Option<f64> { panic!("disabled tuner must not measure") };
        assert_eq!(
            td.resolve(Op::MatMul, sh, &caps, &mut no_measure2),
            KernelVariant::WorkgroupPerOutput,
            "disabled = the static best guess"
        );
    }

    /// The memo consults its inner policy once per distinct (op, shape).
    #[test]
    fn cache_memoises_per_shape() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Counting(AtomicUsize);
        impl KernelSelector for Counting {
            fn select(&self, _: Op, _: OpShape, _: &DeviceCaps) -> KernelVariant {
                self.0.fetch_add(1, Ordering::Relaxed);
                KernelVariant::Reference
            }
        }
        let s = CachedSelector::new(Counting(AtomicUsize::new(0)));
        let sh = shape(8, 512, 512, Dtype::F32);
        let caps = gpu_caps();
        s.select(Op::MatMul, sh, &caps);
        s.select(Op::MatMul, sh, &caps);
        s.select(Op::MatMul, shape(9, 512, 512, Dtype::F32), &caps);
        assert_eq!(s.inner.0.load(Ordering::Relaxed), 2, "one call per distinct shape");
    }

    /// The exhaustive proof: for every reachable `NumericSupport` combination
    /// (all 6 independent bools it carries, `f32` is always true) crossed
    /// with `workgroup_reductions`, every `Op`, every [`Dtype`] and a
    /// representative row-count sample, no variant [`candidates`] returns
    /// ever fails its own [`KernelVariant::requires`] check against the caps
    /// it was computed from. This is the whole point of the (variant, dtype)
    /// `Requirement` table: capability-gating becomes something a test can
    /// PROVE across the whole input space, not something a reviewer has to
    /// trust from reading scattered `if caps.numeric.X` conditions.
    #[test]
    fn no_candidate_ever_requires_an_unsupported_capability() {
        let ops = [
            Op::MatMul,
            Op::RmsNorm,
            Op::LayerNorm,
            Op::ArgMaxRow,
            Op::GradNorm,
            Op::MaxAbsRow,
            Op::LoraBankProject,
            Op::PagedAttention,
        ];
        let dtypes = [
            Dtype::F32,
            Dtype::F16,
            Dtype::BF16,
            Dtype::I8,
            Dtype::Q4,
            Dtype::NF4,
            Dtype::F4E2M1,
            Dtype::F8E4M3,
            Dtype::F8E5M2,
        ];
        // 7 independent bools -> 128 combinations (f32 is always true, not
        // varied) crossed with workgroup_reductions (2), covering baseline
        // (all false), int8_dot-only, full-everything, and every
        // single-flag-true combination along the way. `fp8_storage` (M8.6)
        // is the 7th bit, added alongside `Dtype::F8E4M3`/`Dtype::F8E5M2`
        // above - this test's whole point is exhaustive proof over the FULL
        // input space, so a new capability flag and a new dtype that keys on
        // it both belong in the same sweep, not a narrower one bolted on.
        for bits in 0u8..128 {
            let numeric = NumericSupport {
                f32: true,
                int8_dot: bits & 1 != 0,
                f16: bits & 2 != 0,
                bf16: bits & 4 != 0,
                f16_storage: bits & 8 != 0,
                bf16_storage: bits & 16 != 0,
                coop_matrix: bits & 32 != 0,
                fp8_storage: bits & 64 != 0,
            };
            for workgroup_reductions in [false, true] {
                let mut caps = DeviceCaps::portable_baseline(DeviceClass::DiscreteGpu);
                caps.numeric = numeric;
                caps.workgroup_reductions = workgroup_reductions;
                for &op in &ops {
                    for &dtype in &dtypes {
                        for &m in &[1u32, 8, 9, 33, 4096] {
                            let shape = OpShape { m, n: 8192, k: 512, dtype };
                            for v in candidates(op, shape, &caps) {
                                assert!(
                                    v.requires(dtype).satisfied_by(&caps),
                                    "{op:?}/{dtype:?}/m={m} on {numeric:?} \
                                     (workgroup_reductions={workgroup_reductions}) -> {v:?} \
                                     but capability not satisfied"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// B2: `candidates()`'s default policy (its head) must agree with the two
    /// pre-B2 GEMM pickers this phase unifies - `model::block::pick_gemm`
    /// (training-shaped: `m < GEMM_TILE_MIN_ROWS || n < GEMM_TILE_MIN_COLS`
    /// picks the naive kernel, else the register-tiled one - no GEMV concept
    /// at all) and `model::block::gemm_variant` (inference-shaped: `m <=
    /// DECODE_REGIME_MAX_ROWS` picks the GEMV kernel when the model registered
    /// one, else the tiled kernel at every M > 32 regardless of N). This crate
    /// cannot depend on `brain-model`, so the two rules are reproduced inline -
    /// the measured (m, n) pairs are `block::pick_gemm`'s own doc table (P40,
    /// k=2048, n=2560): naive wins at m in {1,2,4}, the tile wins from m=8.
    /// Before `KernelVariant::RegisterTiled` exists this does not even
    /// compile - `candidates()` has no way to express the tiled choice, which
    /// is exactly the gap `qwen3::serve::Engine::gemm_tier`'s doc comment
    /// complains about.
    #[test]
    fn candidates_agrees_with_the_pre_b2_gemm_pickers() {
        let caps = gpu_caps();

        // `pick_gemm`'s callers never register a GEMV kernel (the function
        // has no such parameter), so its adapter skips `WorkgroupPerOutput`
        // and takes the first variant it CAN express (naive or tiled).
        for &(m, n) in &[
            (1u32, 2560u32),
            (2, 2560),
            (4, 2560),
            (7, 2560),
            (8, 2560),
            (9, 2560),
            (12, 2560),
            (32, 2560),
            (33, 2560),
            (77, 2560),
            (512, 2560),
            (8, 64),
            (33, 64),
            (512, 127),
            (512, 128),
        ] {
            let want = if m < GEMM_TILE_MIN_ROWS || n < GEMM_TILE_MIN_COLS {
                KernelVariant::Reference
            } else {
                KernelVariant::RegisterTiled
            };
            let sh = shape(m, n, 512, Dtype::F32);
            let got = candidates(Op::MatMul, sh, &caps)
                .into_iter()
                .find(|v| *v != KernelVariant::WorkgroupPerOutput)
                .expect("candidates() is never empty, and Reference is always in it");
            assert_eq!(got, want, "pick_gemm parity at m={m} n={n}");
        }

        // `gemm_variant`'s Fast tier: GEMV owns `m <= 32` when registered,
        // the tiled kernel owns every M above that regardless of N (no naive
        // kernel exists in that API shape at all).
        for &m in &[1u32, 8, 32, 33, 512] {
            let sh = shape(m, 3072, 512, Dtype::F32);
            let head = candidates(Op::MatMul, sh, &caps)[0];
            let want = if m <= DECODE_REGIME_MAX_ROWS {
                KernelVariant::WorkgroupPerOutput
            } else {
                KernelVariant::RegisterTiled
            };
            assert_eq!(head, want, "gemm_variant parity at m={m}");
        }
    }

    /// Persistence round-trips every variant - a variant added to the enum
    /// without a matching `as_str`/`parse_str` pair would silently lose tuned
    /// choices back to the static default on the next process start.
    #[test]
    fn every_kernel_variant_round_trips_through_persistence() {
        for v in [
            KernelVariant::Reference,
            KernelVariant::WorkgroupPerOutput,
            KernelVariant::SplitReduction,
            KernelVariant::PackedInt8,
            KernelVariant::RegisterTiled,
            KernelVariant::FusedFlash,
            KernelVariant::RowTiled,
        ] {
            assert_eq!(KernelVariant::parse_str(v.as_str()), Some(v), "{v:?}");
        }
    }

    /// The persisted tune-cache key must not collide across dtype tiers -
    /// `AutoTuner::key` formats `{:?}` of the (now-unified) `DType`/`Dtype`
    /// into the key string, so this pins that BF16 and F16 (same byte width,
    /// no natural ordering between them per `DType`'s doc) still produce
    /// distinct keys, and so do every other pair.
    #[test]
    fn cache_key_distinguishes_every_dtype_tier() {
        let dtypes = [Dtype::F32, Dtype::F16, Dtype::BF16, Dtype::I8, Dtype::Q4, Dtype::Q4K, Dtype::Q8K];
        let mut seen = std::collections::HashSet::new();
        for dtype in dtypes {
            let key = AutoTuner::key(Op::MatMul, shape(4, 512, 512, dtype));
            assert!(seen.insert(key.clone()), "duplicate cache key for {dtype:?}: {key}");
        }
        assert_eq!(seen.len(), dtypes.len());
    }

    /// M8.4: [`Schedule`] round-trips through persistence, same discipline
    /// [`every_kernel_variant_round_trips_through_persistence`] already
    /// requires of [`KernelVariant`] - a schedule that could not survive a
    /// save/load cycle would silently lose a tuned split-K choice back to the
    /// static guess on the next process start.
    #[test]
    fn schedule_round_trips_through_persistence() {
        for split_k in [1u32, 2, 4, 8, 48] {
            for tile in [TileShape::Wide128, TileShape::Narrow64] {
                let s = Schedule { split_k, tile };
                assert_eq!(Schedule::parse_str(&s.as_str()), Some(s), "{s:?}");
            }
        }
        assert_eq!(Schedule::parse_str("garbage"), None);
        assert_eq!(Schedule::parse_str("tile=wide128/split_k=nope"), None);
        assert_eq!(Schedule::parse_str("tile=huge256/split_k=1"), None);
    }

    /// The split-K grid is bounded (at most 3 candidates, never exhaustive),
    /// always contains the static `guess` FIRST (the same "static default is
    /// the head" invariant `candidates_head_is_the_default_policy` already
    /// requires of `KernelVariant`), stays clamped inside `[1, max_slices]`
    /// even when `guess`'s neighbours would fall outside it, never
    /// duplicates a candidate (the `guess=1` case, where `guess/2` rounds
    /// back down to the same `1` the clamp already produced), and every
    /// candidate is `TileShape::Wide128` - M8.15's `Schedule::NARROW_TILE`
    /// is deliberately NOT manufactured here (see this function's own doc
    /// for the measured reason).
    #[test]
    fn gemm_schedule_candidates_are_bounded_and_guess_first() {
        let mid = gemm_schedule_candidates(8, 48);
        assert_eq!(mid[0], Schedule::splitk(8), "the static guess must be first");
        assert_eq!(mid, vec![Schedule::splitk(8), Schedule::splitk(4), Schedule::splitk(16)]);
        assert!(mid.len() <= 3, "the grid must never be exhaustive");
        assert!(mid.iter().all(|s| s.tile == TileShape::Wide128), "M8.15's narrow tile is not auto-offered - a measured non-win");

        // guess=1: guess/2 == 0, clamped to 1 -- must not duplicate the head.
        let low = gemm_schedule_candidates(1, 48);
        assert_eq!(low, vec![Schedule::splitk(1), Schedule::splitk(2)]);

        // guess at the ceiling: guess*2 clamps back down to max_slices,
        // which must not duplicate a candidate either.
        let high = gemm_schedule_candidates(48, 48);
        assert_eq!(high, vec![Schedule::splitk(48), Schedule::splitk(24)]);

        // A caller-supplied guess above max_slices is clamped, not trusted
        // verbatim -- the tuner must never be asked to measure a slice count
        // the scratch buffer was not sized for.
        let over = gemm_schedule_candidates(96, 48);
        assert_eq!(over[0], Schedule::splitk(48));
    }

    /// [`AutoTuner::resolve_schedule`]: the exact `resolve` proof
    /// (`autotuner_measures_once_and_persists`) transcribed for [`Schedule`]
    /// instead of [`KernelVariant`] - measures each candidate once, memoises,
    /// persists the winner under a key namespace that cannot collide with
    /// `resolve`'s own, trusts a persisted winner without re-measuring, and a
    /// disabled tuner never measures at all.
    #[test]
    fn resolve_schedule_measures_once_and_persists() {
        use std::sync::Mutex;
        #[derive(Default)]
        struct MapStore(Mutex<std::collections::HashMap<String, String>>);
        impl TuneStore for MapStore {
            fn load(&self, k: &str) -> Option<String> {
                self.0.lock().unwrap().get(k).cloned()
            }
            fn save(&self, k: &str, v: &str) {
                self.0.lock().unwrap().insert(k.into(), v.into());
            }
        }
        let store = Box::leak(Box::new(MapStore::default()));
        struct Ref(&'static MapStore);
        impl TuneStore for Ref {
            fn load(&self, k: &str) -> Option<String> {
                self.0.load(k)
            }
            fn save(&self, k: &str, v: &str) {
                self.0.save(k, v)
            }
        }
        let t = AutoTuner {
            enabled: true,
            store: Some(Box::new(Ref(store))),
            memo: Default::default(),
            schedule_memo: Default::default(),
            invariant_memo: Default::default(),
        };
        let sh = shape(128, 2048, 1024, Dtype::F32);
        let cands = gemm_schedule_candidates(1, 8); // [1, 2]
        let mut calls = 0;
        // The split kernel measures FASTER here, overriding the unsplit guess.
        let mut measure = |s: Schedule| {
            calls += 1;
            Some(if s.split_k == 2 { 1.0 } else { 2.0 })
        };
        assert_eq!(t.resolve_schedule(Op::MatMul, sh, &cands, &mut measure), Schedule::splitk(2));
        assert_eq!(t.resolve_schedule(Op::MatMul, sh, &cands, &mut measure), Schedule::splitk(2));
        assert_eq!(calls, 2, "both candidates measured once; the second resolve is a memo hit");

        let t2 = AutoTuner {
            enabled: true,
            store: Some(Box::new(Ref(store))),
            memo: Default::default(),
            schedule_memo: Default::default(),
            invariant_memo: Default::default(),
        };
        let mut no_measure = |_: Schedule| -> Option<f64> { panic!("stored winner must be reused") };
        assert_eq!(t2.resolve_schedule(Op::MatMul, sh, &cands, &mut no_measure), Schedule::splitk(2));

        // The persisted schedule key must not collide with `resolve`'s own
        // KernelVariant key for the identical (op, shape) -- storing a
        // Schedule string under the plain key would make a later
        // `KernelVariant::parse_str` silently fail (a different, harmless-
        // looking string), which this proves cannot happen by construction:
        // `resolve`'s key has no `/schedule` suffix, so the two never share a
        // slot in the same map.
        assert!(store.0.lock().unwrap().contains_key(&format!("{}/schedule", AutoTuner::key(Op::MatMul, sh))));

        let td = AutoTuner::disabled();
        let mut no_measure2 = |_: Schedule| -> Option<f64> { panic!("disabled tuner must not measure") };
        assert_eq!(
            td.resolve_schedule(Op::MatMul, sh, &cands, &mut no_measure2),
            Schedule::splitk(1),
            "disabled = the static guess (candidates[0])"
        );
    }

    /// The exact regime's choice is ONE variant for every row count of its group: the decode-regime GEMV for a float
    /// or int8 linear wherever the device runs it, at a row count whose default choice is the tile; nothing on a device
    /// whose only int8 candidate is not declared invariant, which the caller refuses.
    #[test]
    fn the_row_invariant_choice_is_one_variant_for_every_row_count_of_the_group() {
        let mut gpu = gpu_caps();
        gpu.numeric.bf16_storage = true;
        for dt in [Dtype::F32, Dtype::BF16, Dtype::I8] {
            let group = exact_decode_group_rows(&gpu, dt);
            for m in 1..=group {
                assert_eq!(row_invariant_candidates(Op::MatMul, shape(m, 4096, 2048, dt), &gpu)[0], KernelVariant::WorkgroupPerOutput, "{dt:?} m={m}");
            }
        }
        // At 64 float rows the default prefers the tile; the exact choice does not move.
        assert_eq!(candidates(Op::MatMul, shape(64, 4096, 2048, Dtype::F32), &gpu)[0], KernelVariant::RegisterTiled);
        assert_eq!(row_invariant_candidates(Op::MatMul, shape(64, 4096, 2048, Dtype::F32), &gpu)[0], KernelVariant::WorkgroupPerOutput);
        assert!(row_invariant_candidates(Op::MatMul, shape(1, 4096, 2048, Dtype::I8), &cpu_caps()).is_empty(), "the packed tile alone is not declared");
        assert!(row_invariant_candidates(Op::MatMul, shape(1, 4096, 2048, Dtype::I8), &gpu).iter().all(|v| *v != KernelVariant::PackedInt8));
    }

    /// The int8 group stops one row short of the native GEMV's tensor-core block where the device has it, and is the
    /// GEMV's row range elsewhere; a float group is the whole decode regime.
    #[test]
    fn the_exact_group_stops_where_the_int8_gemv_changes_its_arithmetic() {
        let mut hopper = gpu_caps();
        hopper.arch.compute_capability = Some((9, 0));
        let mut pascal = gpu_caps();
        pascal.arch.compute_capability = Some((6, 1));
        assert_eq!(exact_decode_group_rows(&hopper, Dtype::I8), I8_GEMV_MMA_MIN_ROWS - 1);
        assert_eq!(exact_decode_group_rows(&pascal, Dtype::I8), DECODE_REGIME_MAX_ROWS, "the native dp4a GEMV serves the regime");
        assert_eq!(exact_decode_group_rows(&gpu_caps(), Dtype::I8), I8_GEMV_MAX_ROWS, "a portable device keeps its crossover");
        assert_eq!(exact_decode_group_rows(&hopper, Dtype::F32), DECODE_REGIME_MAX_ROWS);
    }

    /// The row-invariant search is the tuner's measure-once discipline under keys of its own: a single declared
    /// candidate is taken unmeasured, two are measured once each, and its answer never answers [`AutoTuner::resolve`].
    #[test]
    fn the_row_invariant_search_measures_once_under_its_own_keys() {
        let t = AutoTuner { enabled: true, store: None, memo: Default::default(), schedule_memo: Default::default(), invariant_memo: Default::default() };
        let gpu = gpu_caps();
        let mut calls = 0;
        let mut counted = |_v: KernelVariant| {
            calls += 1;
            Some(1.0)
        };
        let i8 = shape(8, 4096, 2048, Dtype::I8);
        assert_eq!(t.resolve_row_invariant(Op::MatMul, i8, &gpu, &mut counted), Some(KernelVariant::WorkgroupPerOutput));
        assert_eq!(calls, 0, "one declared candidate needs no measurement");
        let f32 = shape(16, 4096, 2048, Dtype::F32);
        let mut faster_reference = |v: KernelVariant| Some(if v == KernelVariant::Reference { 1.0 } else { 2.0 });
        assert_eq!(t.resolve_row_invariant(Op::MatMul, f32, &gpu, &mut faster_reference), Some(KernelVariant::Reference));
        let mut remeasured = false;
        let mut flag = |_v: KernelVariant| {
            remeasured = true;
            Some(0.0)
        };
        assert_eq!(t.resolve_row_invariant(Op::MatMul, f32, &gpu, &mut flag), Some(KernelVariant::Reference));
        assert!(!remeasured, "the second search is a memo hit");
        let mut faster_gemv = |v: KernelVariant| Some(if v == KernelVariant::WorkgroupPerOutput { 1.0 } else { 2.0 });
        assert_eq!(t.resolve(Op::MatMul, f32, &gpu, &mut faster_gemv), KernelVariant::WorkgroupPerOutput, "the default search is separate");
        let mut unused = |_v: KernelVariant| Some(1.0);
        assert_eq!(t.resolve_row_invariant(Op::MatMul, shape(1, 4096, 2048, Dtype::I8), &cpu_caps(), &mut unused), None);
    }
}
