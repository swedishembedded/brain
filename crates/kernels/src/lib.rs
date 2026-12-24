// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Raw WGSL compute kernels - the single source of truth for brain's GPU
//! engine. fp32 COMPUTE is the universal baseline every kernel supports
//! (single bind group, <=8 storage buffers/kernel - the largest today binds
//! 7, this header used to claim <=4), so the same text runs on old desktop
//! GPUs and on any device that meets the WebGPU minimum limits. A small, explicitly-declared,
//! machine-checked subset additionally supports bf16/f16 WEIGHT STORAGE
//! tiers on top of that baseline - the matmul family (`matmul`/`matmul_gemv`/
//! `matmul_reg3`, B4/B5), embedding-table gather (`embed`/`embed_tile`), the
//! sparse-MoE expert linear (`moe_linear_gated`), and 3 forward conv kernels
//! (`conv2d`/`conv1d`/`conv_bias`, B8) today, rewritten inline per variant by
//! `kernels::template::dtype_variant` -
//! every kernel's position stated in its own header's `@dtype` field and
//! cross-checked by `scripts/build/gen-kernel-table.py` - storage means
//! the packed bytes can be held and decoded to f32 with plain integer WGSL,
//! not that the device computes in that format natively. Atomics and
//! subgroups remain genuinely absent workspace-wide - no kernel here uses
//! either.
//!
//! Swedish Embedded AB implements portable GPU compute kernels for teams that
//! need one implementation to run on old desktop GPUs, integrated graphics and
//! CPUs alike, rather than one per vendor. If your team needs expertise in
//! writing and optimizing GPU kernels - and in proving the fast version still
//! computes the same answer as the one it replaced - you can procure our
//! services by sending an email to info@swedishembedded.com.
//!
//! Workgroup size is `@workgroup_size(64)` everywhere except the register-tiled
//! GEMMs (`matmul_reg*`), which need 256 invocations to hold a 128x128 output
//! tile. Backends read each kernel's declared size via
//! `backend_api::workgroup_size_of`, so a kernel's WGSL is the only place its
//! size is written down - but a kernel that departs from 64 must also
//! reconstruct its flat invocation id with its own size.
//!
//! Each `.wgsl` file under `wgsl/` is embedded as a `pub const` (UPPER_SNAKE of
//! the file stem) and indexed by name via [`src`]. This crate is pure string
//! data: no GPU, no std beyond core, safe for every target.

/// Kernel specialisation: one source, tunable constants (S3).
pub mod template;

/// `wgsl/accum_bf16.wgsl`
pub const ACCUM_BF16: &str = include_str!("../wgsl/accum_bf16.wgsl");
/// `wgsl/act_qdq_nvfp4_mxfp8.wgsl`
pub const ACT_QDQ_NVFP4_MXFP8: &str = include_str!("../wgsl/act_qdq_nvfp4_mxfp8.wgsl");
/// `wgsl/adaln_row.wgsl`
pub const ADALN_ROW: &str = include_str!("../wgsl/adaln_row.wgsl");
/// `wgsl/adamw.wgsl`
pub const ADAMW: &str = include_str!("../wgsl/adamw.wgsl");
/// `wgsl/adamw_bf16.wgsl`
pub const ADAMW_BF16: &str = include_str!("../wgsl/adamw_bf16.wgsl");
/// `wgsl/adamw_q8.wgsl`
pub const ADAMW_Q8: &str = include_str!("../wgsl/adamw_q8.wgsl");
/// `wgsl/adamw_q8_wg.wgsl`
pub const ADAMW_Q8_WG: &str = include_str!("../wgsl/adamw_q8_wg.wgsl");
/// `wgsl/adaptive_avgpool2d.wgsl`
pub const ADAPTIVE_AVGPOOL2D: &str = include_str!("../wgsl/adaptive_avgpool2d.wgsl");
/// `wgsl/adaptive_avgpool2d_dx.wgsl`
pub const ADAPTIVE_AVGPOOL2D_DX: &str = include_str!("../wgsl/adaptive_avgpool2d_dx.wgsl");
/// `wgsl/add.wgsl`
pub const ADD: &str = include_str!("../wgsl/add.wgsl");
/// `wgsl/add2.wgsl`
pub const ADD2: &str = include_str!("../wgsl/add2.wgsl");
/// `wgsl/add_chan_bcast.wgsl`
pub const ADD_CHAN_BCAST: &str = include_str!("../wgsl/add_chan_bcast.wgsl");
/// `wgsl/add_chan_bcast_dv.wgsl`
pub const ADD_CHAN_BCAST_DV: &str = include_str!("../wgsl/add_chan_bcast_dv.wgsl");
/// `wgsl/add_chan_inplace.wgsl`
pub const ADD_CHAN_INPLACE: &str = include_str!("../wgsl/add_chan_inplace.wgsl");
/// `wgsl/add_index_mask.wgsl`
pub const ADD_INDEX_MASK: &str = include_str!("../wgsl/add_index_mask.wgsl");
/// `wgsl/add_inplace.wgsl`
pub const ADD_INPLACE: &str = include_str!("../wgsl/add_inplace.wgsl");
/// `wgsl/anchor_bank_gather.wgsl`
pub const ANCHOR_BANK_GATHER: &str = include_str!("../wgsl/anchor_bank_gather.wgsl");
/// `wgsl/anchor_commit.wgsl`
pub const ANCHOR_COMMIT: &str = include_str!("../wgsl/anchor_commit.wgsl");
/// `wgsl/anchor_push.wgsl`
pub const ANCHOR_PUSH: &str = include_str!("../wgsl/anchor_push.wgsl");
/// `wgsl/anchor_push_bf16.wgsl`
pub const ANCHOR_PUSH_BF16: &str = include_str!("../wgsl/anchor_push_bf16.wgsl");
/// `wgsl/anchor_read_apply.wgsl`
pub const ANCHOR_READ_APPLY: &str = include_str!("../wgsl/anchor_read_apply.wgsl");
/// `wgsl/anchor_read_bwd_dp.wgsl`
pub const ANCHOR_READ_BWD_DP: &str = include_str!("../wgsl/anchor_read_bwd_dp.wgsl");
/// `wgsl/anchor_read_bwd_kv.wgsl`
pub const ANCHOR_READ_BWD_KV: &str = include_str!("../wgsl/anchor_read_bwd_kv.wgsl");
/// `wgsl/anchor_read_bwd_q.wgsl`
pub const ANCHOR_READ_BWD_Q: &str = include_str!("../wgsl/anchor_read_bwd_q.wgsl");
/// `wgsl/anchor_read_gate.wgsl`
pub const ANCHOR_READ_GATE: &str = include_str!("../wgsl/anchor_read_gate.wgsl");
/// `wgsl/anchor_read_gate_bwd.wgsl`
pub const ANCHOR_READ_GATE_BWD: &str = include_str!("../wgsl/anchor_read_gate_bwd.wgsl");
/// `wgsl/anchor_read_gate_wgrad.wgsl`
pub const ANCHOR_READ_GATE_WGRAD: &str = include_str!("../wgsl/anchor_read_gate_wgrad.wgsl");
/// `wgsl/anchor_read_merge.wgsl`
pub const ANCHOR_READ_MERGE: &str = include_str!("../wgsl/anchor_read_merge.wgsl");
/// `wgsl/anchor_read_scores.wgsl`
pub const ANCHOR_READ_SCORES: &str = include_str!("../wgsl/anchor_read_scores.wgsl");
/// `wgsl/anchor_read_split.wgsl`
pub const ANCHOR_READ_SPLIT: &str = include_str!("../wgsl/anchor_read_split.wgsl");
/// `wgsl/anchor_rows_copy.wgsl`
pub const ANCHOR_ROWS_COPY: &str = include_str!("../wgsl/anchor_rows_copy.wgsl");
/// `wgsl/anchor_slot_inverse.wgsl`
pub const ANCHOR_SLOT_INVERSE: &str = include_str!("../wgsl/anchor_slot_inverse.wgsl");
/// `wgsl/arcface_margin.wgsl`
pub const ARCFACE_MARGIN: &str = include_str!("../wgsl/arcface_margin.wgsl");
/// `wgsl/arcface_margin_bwd.wgsl`
pub const ARCFACE_MARGIN_BWD: &str = include_str!("../wgsl/arcface_margin_bwd.wgsl");
/// `wgsl/argmax_final.wgsl`
pub const ARGMAX_FINAL: &str = include_str!("../wgsl/argmax_final.wgsl");
/// `wgsl/argmax_part.wgsl`
pub const ARGMAX_PART: &str = include_str!("../wgsl/argmax_part.wgsl");
/// `wgsl/argmax_row.wgsl`
pub const ARGMAX_ROW: &str = include_str!("../wgsl/argmax_row.wgsl");
/// `wgsl/attention.wgsl`
pub const ATTENTION: &str = include_str!("../wgsl/attention.wgsl");
/// `wgsl/attn_apply.wgsl`
pub const ATTN_APPLY: &str = include_str!("../wgsl/attn_apply.wgsl");
/// `wgsl/attn_apply_band.wgsl`
pub const ATTN_APPLY_BAND: &str = include_str!("../wgsl/attn_apply_band.wgsl");
/// `wgsl/attn_apply_bidir.wgsl`
pub const ATTN_APPLY_BIDIR: &str = include_str!("../wgsl/attn_apply_bidir.wgsl");
/// `wgsl/attn_apply_cross.wgsl`
pub const ATTN_APPLY_CROSS: &str = include_str!("../wgsl/attn_apply_cross.wgsl");
/// `wgsl/attn_apply_full.wgsl`
pub const ATTN_APPLY_FULL: &str = include_str!("../wgsl/attn_apply_full.wgsl");
/// `wgsl/attn_bias_groups.wgsl`
pub const ATTN_BIAS_GROUPS: &str = include_str!("../wgsl/attn_bias_groups.wgsl");
/// `wgsl/attn_bwd_dbias.wgsl`
pub const ATTN_BWD_DBIAS: &str = include_str!("../wgsl/attn_bwd_dbias.wgsl");
/// `wgsl/attn_bwd_dk.wgsl`
pub const ATTN_BWD_DK: &str = include_str!("../wgsl/attn_bwd_dk.wgsl");
/// `wgsl/attn_bwd_dk_band_acc.wgsl`
pub const ATTN_BWD_DK_BAND_ACC: &str = include_str!("../wgsl/attn_bwd_dk_band_acc.wgsl");
/// `wgsl/attn_bwd_dk_bias.wgsl`
pub const ATTN_BWD_DK_BIAS: &str = include_str!("../wgsl/attn_bwd_dk_bias.wgsl");
/// `wgsl/attn_bwd_dk_bidir.wgsl`
pub const ATTN_BWD_DK_BIDIR: &str = include_str!("../wgsl/attn_bwd_dk_bidir.wgsl");
/// `wgsl/attn_bwd_dk_cross.wgsl`
pub const ATTN_BWD_DK_CROSS: &str = include_str!("../wgsl/attn_bwd_dk_cross.wgsl");
/// `wgsl/attn_bwd_dk_cross_acc.wgsl`
pub const ATTN_BWD_DK_CROSS_ACC: &str = include_str!("../wgsl/attn_bwd_dk_cross_acc.wgsl");
/// `wgsl/attn_bwd_dk_spans.wgsl`
pub const ATTN_BWD_DK_SPANS: &str = include_str!("../wgsl/attn_bwd_dk_spans.wgsl");
/// `wgsl/attn_bwd_dq.wgsl`
pub const ATTN_BWD_DQ: &str = include_str!("../wgsl/attn_bwd_dq.wgsl");
/// `wgsl/attn_bwd_dq_band.wgsl`
pub const ATTN_BWD_DQ_BAND: &str = include_str!("../wgsl/attn_bwd_dq_band.wgsl");
/// `wgsl/attn_bwd_dq_bias.wgsl`
pub const ATTN_BWD_DQ_BIAS: &str = include_str!("../wgsl/attn_bwd_dq_bias.wgsl");
/// `wgsl/attn_bwd_dq_bidir.wgsl`
pub const ATTN_BWD_DQ_BIDIR: &str = include_str!("../wgsl/attn_bwd_dq_bidir.wgsl");
/// `wgsl/attn_bwd_dq_cross.wgsl`
pub const ATTN_BWD_DQ_CROSS: &str = include_str!("../wgsl/attn_bwd_dq_cross.wgsl");
/// `wgsl/attn_bwd_dq_spans.wgsl`
pub const ATTN_BWD_DQ_SPANS: &str = include_str!("../wgsl/attn_bwd_dq_spans.wgsl");
/// `wgsl/attn_bwd_dscores.wgsl`
pub const ATTN_BWD_DSCORES: &str = include_str!("../wgsl/attn_bwd_dscores.wgsl");
/// `wgsl/attn_bwd_dscores_band.wgsl`
pub const ATTN_BWD_DSCORES_BAND: &str = include_str!("../wgsl/attn_bwd_dscores_band.wgsl");
/// `wgsl/attn_bwd_dscores_bidir.wgsl`
pub const ATTN_BWD_DSCORES_BIDIR: &str = include_str!("../wgsl/attn_bwd_dscores_bidir.wgsl");
/// `wgsl/attn_bwd_dscores_bidir_rows.wgsl`
pub const ATTN_BWD_DSCORES_BIDIR_ROWS: &str = include_str!("../wgsl/attn_bwd_dscores_bidir_rows.wgsl");
/// `wgsl/attn_bwd_dscores_cross.wgsl`
pub const ATTN_BWD_DSCORES_CROSS: &str = include_str!("../wgsl/attn_bwd_dscores_cross.wgsl");
/// `wgsl/attn_bwd_dscores_cross_rows.wgsl`
pub const ATTN_BWD_DSCORES_CROSS_ROWS: &str = include_str!("../wgsl/attn_bwd_dscores_cross_rows.wgsl");
/// `wgsl/attn_bwd_dscores_rows.wgsl`
pub const ATTN_BWD_DSCORES_ROWS: &str = include_str!("../wgsl/attn_bwd_dscores_rows.wgsl");
/// `wgsl/attn_bwd_dscores_spans.wgsl`
pub const ATTN_BWD_DSCORES_SPANS: &str = include_str!("../wgsl/attn_bwd_dscores_spans.wgsl");
/// `wgsl/attn_bwd_dv.wgsl`
pub const ATTN_BWD_DV: &str = include_str!("../wgsl/attn_bwd_dv.wgsl");
/// `wgsl/attn_bwd_dv_band_acc.wgsl`
pub const ATTN_BWD_DV_BAND_ACC: &str = include_str!("../wgsl/attn_bwd_dv_band_acc.wgsl");
/// `wgsl/attn_bwd_dv_bidir.wgsl`
pub const ATTN_BWD_DV_BIDIR: &str = include_str!("../wgsl/attn_bwd_dv_bidir.wgsl");
/// `wgsl/attn_bwd_dv_cross.wgsl`
pub const ATTN_BWD_DV_CROSS: &str = include_str!("../wgsl/attn_bwd_dv_cross.wgsl");
/// `wgsl/attn_bwd_dv_cross_acc.wgsl`
pub const ATTN_BWD_DV_CROSS_ACC: &str = include_str!("../wgsl/attn_bwd_dv_cross_acc.wgsl");
/// `wgsl/attn_bwd_dv_spans.wgsl`
pub const ATTN_BWD_DV_SPANS: &str = include_str!("../wgsl/attn_bwd_dv_spans.wgsl");
/// `wgsl/attn_decode_apply.wgsl`
pub const ATTN_DECODE_APPLY: &str = include_str!("../wgsl/attn_decode_apply.wgsl");
/// `wgsl/attn_decode_scores.wgsl`
pub const ATTN_DECODE_SCORES: &str = include_str!("../wgsl/attn_decode_scores.wgsl");
/// `wgsl/attn_decode_scores_win.wgsl`
pub const ATTN_DECODE_SCORES_WIN: &str = include_str!("../wgsl/attn_decode_scores_win.wgsl");
/// `wgsl/attn_keypad_mask.wgsl`
pub const ATTN_KEYPAD_MASK: &str = include_str!("../wgsl/attn_keypad_mask.wgsl");
/// `wgsl/attn_prefix_mask.wgsl`
pub const ATTN_PREFIX_MASK: &str = include_str!("../wgsl/attn_prefix_mask.wgsl");
/// `wgsl/attn_relpos_add.wgsl`
pub const ATTN_RELPOS_ADD: &str = include_str!("../wgsl/attn_relpos_add.wgsl");
/// `wgsl/attn_relpos_dq.wgsl`
pub const ATTN_RELPOS_DQ: &str = include_str!("../wgsl/attn_relpos_dq.wgsl");
/// `wgsl/attn_relpos_dr.wgsl`
pub const ATTN_RELPOS_DR: &str = include_str!("../wgsl/attn_relpos_dr.wgsl");
/// `wgsl/attn_relpos_drh.wgsl`
pub const ATTN_RELPOS_DRH: &str = include_str!("../wgsl/attn_relpos_drh.wgsl");
/// `wgsl/attn_relpos_drw.wgsl`
pub const ATTN_RELPOS_DRW: &str = include_str!("../wgsl/attn_relpos_drw.wgsl");
/// `wgsl/attn_relpos_qr.wgsl`
pub const ATTN_RELPOS_QR: &str = include_str!("../wgsl/attn_relpos_qr.wgsl");
/// `wgsl/attn_scores.wgsl`
pub const ATTN_SCORES: &str = include_str!("../wgsl/attn_scores.wgsl");
/// `wgsl/attn_scores_band.wgsl`
pub const ATTN_SCORES_BAND: &str = include_str!("../wgsl/attn_scores_band.wgsl");
/// `wgsl/attn_scores_bidir.wgsl`
pub const ATTN_SCORES_BIDIR: &str = include_str!("../wgsl/attn_scores_bidir.wgsl");
/// `wgsl/attn_scores_bidir_bias.wgsl`
pub const ATTN_SCORES_BIDIR_BIAS: &str = include_str!("../wgsl/attn_scores_bidir_bias.wgsl");
/// `wgsl/attn_scores_causal_bias.wgsl`
pub const ATTN_SCORES_CAUSAL_BIAS: &str = include_str!("../wgsl/attn_scores_causal_bias.wgsl");
/// `wgsl/attn_scores_cross.wgsl`
pub const ATTN_SCORES_CROSS: &str = include_str!("../wgsl/attn_scores_cross.wgsl");
/// `wgsl/attn_scores_cross_kt.wgsl`
pub const ATTN_SCORES_CROSS_KT: &str = include_str!("../wgsl/attn_scores_cross_kt.wgsl");
/// `wgsl/attn_scores_cross_kt_win.wgsl`
pub const ATTN_SCORES_CROSS_KT_WIN: &str = include_str!("../wgsl/attn_scores_cross_kt_win.wgsl");
/// `wgsl/attn_scores_cross_win.wgsl`
pub const ATTN_SCORES_CROSS_WIN: &str = include_str!("../wgsl/attn_scores_cross_win.wgsl");
/// `wgsl/attn_scores_full.wgsl`
pub const ATTN_SCORES_FULL: &str = include_str!("../wgsl/attn_scores_full.wgsl");
/// `wgsl/attn_scores_masked.wgsl`
pub const ATTN_SCORES_MASKED: &str = include_str!("../wgsl/attn_scores_masked.wgsl");
/// `wgsl/attn_scores_qk.wgsl`
pub const ATTN_SCORES_QK: &str = include_str!("../wgsl/attn_scores_qk.wgsl");
/// `wgsl/attn_scores_qk_kmask.wgsl`
pub const ATTN_SCORES_QK_KMASK: &str = include_str!("../wgsl/attn_scores_qk_kmask.wgsl");
/// `wgsl/attn_scores_spans.wgsl`
pub const ATTN_SCORES_SPANS: &str = include_str!("../wgsl/attn_scores_spans.wgsl");
/// `wgsl/attn_softmax.wgsl`
pub const ATTN_SOFTMAX: &str = include_str!("../wgsl/attn_softmax.wgsl");
/// `wgsl/attn_softmax_bidir.wgsl`
pub const ATTN_SOFTMAX_BIDIR: &str = include_str!("../wgsl/attn_softmax_bidir.wgsl");
/// `wgsl/attn_softmax_cross.wgsl`
pub const ATTN_SOFTMAX_CROSS: &str = include_str!("../wgsl/attn_softmax_cross.wgsl");
/// `wgsl/attn_softmax_full.wgsl`
pub const ATTN_SOFTMAX_FULL: &str = include_str!("../wgsl/attn_softmax_full.wgsl");
/// `wgsl/attn_softmax_masked.wgsl`
pub const ATTN_SOFTMAX_MASKED: &str = include_str!("../wgsl/attn_softmax_masked.wgsl");
/// `wgsl/attn_softmax_relpos.wgsl`
pub const ATTN_SOFTMAX_RELPOS: &str = include_str!("../wgsl/attn_softmax_relpos.wgsl");
/// `wgsl/attn_softmax_spans.wgsl`
pub const ATTN_SOFTMAX_SPANS: &str = include_str!("../wgsl/attn_softmax_spans.wgsl");
/// `wgsl/avgpool2d.wgsl`
pub const AVGPOOL2D: &str = include_str!("../wgsl/avgpool2d.wgsl");
/// `wgsl/avgpool2d_dx.wgsl`
pub const AVGPOOL2D_DX: &str = include_str!("../wgsl/avgpool2d_dx.wgsl");
/// `wgsl/axpy.wgsl`
pub const AXPY: &str = include_str!("../wgsl/axpy.wgsl");
/// `wgsl/axpy_at.wgsl`
pub const AXPY_AT: &str = include_str!("../wgsl/axpy_at.wgsl");
/// `wgsl/bce_logits.wgsl`
pub const BCE_LOGITS: &str = include_str!("../wgsl/bce_logits.wgsl");
/// `wgsl/bce_logits_grad.wgsl`
pub const BCE_LOGITS_GRAD: &str = include_str!("../wgsl/bce_logits_grad.wgsl");
/// `wgsl/bias_add.wgsl`
pub const BIAS_ADD: &str = include_str!("../wgsl/bias_add.wgsl");
/// `wgsl/bias_grad.wgsl`
pub const BIAS_GRAD: &str = include_str!("../wgsl/bias_grad.wgsl");
/// `wgsl/bias_grad_final.wgsl`
pub const BIAS_GRAD_FINAL: &str = include_str!("../wgsl/bias_grad_final.wgsl");
/// `wgsl/bias_grad_ncl.wgsl`
pub const BIAS_GRAD_NCL: &str = include_str!("../wgsl/bias_grad_ncl.wgsl");
/// `wgsl/bias_grad_part.wgsl`
pub const BIAS_GRAD_PART: &str = include_str!("../wgsl/bias_grad_part.wgsl");
/// `wgsl/blend_accumulate.wgsl`
pub const BLEND_ACCUMULATE: &str = include_str!("../wgsl/blend_accumulate.wgsl");
/// `wgsl/bmm.wgsl`
pub const BMM: &str = include_str!("../wgsl/bmm.wgsl");
/// `wgsl/bmm_acc.wgsl`
pub const BMM_ACC: &str = include_str!("../wgsl/bmm_acc.wgsl");
/// `wgsl/bmm_tiled.wgsl`
pub const BMM_TILED: &str = include_str!("../wgsl/bmm_tiled.wgsl");
/// `wgsl/bn_dbeta.wgsl`
pub const BN_DBETA: &str = include_str!("../wgsl/bn_dbeta.wgsl");
/// `wgsl/bn_dgamma.wgsl`
pub const BN_DGAMMA: &str = include_str!("../wgsl/bn_dgamma.wgsl");
/// `wgsl/bn_dparams.wgsl`
pub const BN_DPARAMS: &str = include_str!("../wgsl/bn_dparams.wgsl");
/// `wgsl/bn_dstats.wgsl`
pub const BN_DSTATS: &str = include_str!("../wgsl/bn_dstats.wgsl");
/// `wgsl/bn_dx.wgsl`
pub const BN_DX: &str = include_str!("../wgsl/bn_dx.wgsl");
/// `wgsl/bn_eval.wgsl`
pub const BN_EVAL: &str = include_str!("../wgsl/bn_eval.wgsl");
/// `wgsl/bn_pack.wgsl`
pub const BN_PACK: &str = include_str!("../wgsl/bn_pack.wgsl");
/// `wgsl/bn_running.wgsl`
pub const BN_RUNNING: &str = include_str!("../wgsl/bn_running.wgsl");
/// `wgsl/bn_stats.wgsl`
pub const BN_STATS: &str = include_str!("../wgsl/bn_stats.wgsl");
/// `wgsl/bn_train.wgsl`
pub const BN_TRAIN: &str = include_str!("../wgsl/bn_train.wgsl");
/// `wgsl/broadcast_add_hw.wgsl`
pub const BROADCAST_ADD_HW: &str = include_str!("../wgsl/broadcast_add_hw.wgsl");
/// `wgsl/broadcast_add_hw_da.wgsl`
pub const BROADCAST_ADD_HW_DA: &str = include_str!("../wgsl/broadcast_add_hw_da.wgsl");
/// `wgsl/bsq_quantize.wgsl`
pub const BSQ_QUANTIZE: &str = include_str!("../wgsl/bsq_quantize.wgsl");
/// `wgsl/causal_conv1d_step.wgsl`
pub const CAUSAL_CONV1D_STEP: &str = include_str!("../wgsl/causal_conv1d_step.wgsl");
/// `wgsl/ce_gather_logprob.wgsl`
pub const CE_GATHER_LOGPROB: &str = include_str!("../wgsl/ce_gather_logprob.wgsl");
/// `wgsl/ce_grad.wgsl`
pub const CE_GRAD: &str = include_str!("../wgsl/ce_grad.wgsl");
/// `wgsl/ce_grad_masked.wgsl`
pub const CE_GRAD_MASKED: &str = include_str!("../wgsl/ce_grad_masked.wgsl");
/// `wgsl/ce_grad_stats.wgsl`
pub const CE_GRAD_STATS: &str = include_str!("../wgsl/ce_grad_stats.wgsl");
/// `wgsl/ce_sparse_targets.wgsl`
pub const CE_SPARSE_TARGETS: &str = include_str!("../wgsl/ce_sparse_targets.wgsl");
/// `wgsl/ce_stats.wgsl`
pub const CE_STATS: &str = include_str!("../wgsl/ce_stats.wgsl");
/// `wgsl/ce_value.wgsl`
pub const CE_VALUE: &str = include_str!("../wgsl/ce_value.wgsl");
/// `wgsl/ce_value_masked.wgsl`
pub const CE_VALUE_MASKED: &str = include_str!("../wgsl/ce_value_masked.wgsl");
/// `wgsl/ce_value_stats_rows.wgsl`
pub const CE_VALUE_STATS_ROWS: &str = include_str!("../wgsl/ce_value_stats_rows.wgsl");
/// `wgsl/chan_place.wgsl`
pub const CHAN_PLACE: &str = include_str!("../wgsl/chan_place.wgsl");
/// `wgsl/chan_scale_contract.wgsl`
pub const CHAN_SCALE_CONTRACT: &str = include_str!("../wgsl/chan_scale_contract.wgsl");
/// `wgsl/chan_scale_expand.wgsl`
pub const CHAN_SCALE_EXPAND: &str = include_str!("../wgsl/chan_scale_expand.wgsl");
/// `wgsl/chan_scale_grad.wgsl`
pub const CHAN_SCALE_GRAD: &str = include_str!("../wgsl/chan_scale_grad.wgsl");
/// `wgsl/ciou.wgsl`
pub const CIOU: &str = include_str!("../wgsl/ciou.wgsl");
/// `wgsl/ciou_grad.wgsl`
pub const CIOU_GRAD: &str = include_str!("../wgsl/ciou_grad.wgsl");
/// `wgsl/clamp_range.wgsl`
pub const CLAMP_RANGE: &str = include_str!("../wgsl/clamp_range.wgsl");
/// `wgsl/clamp_range_bwd.wgsl`
pub const CLAMP_RANGE_BWD: &str = include_str!("../wgsl/clamp_range_bwd.wgsl");
/// `wgsl/clip_coef.wgsl`
pub const CLIP_COEF: &str = include_str!("../wgsl/clip_coef.wgsl");
/// `wgsl/clip_coef_wg.wgsl`
pub const CLIP_COEF_WG: &str = include_str!("../wgsl/clip_coef_wg.wgsl");
/// `wgsl/col2im.wgsl`
pub const COL2IM: &str = include_str!("../wgsl/col2im.wgsl");
/// `wgsl/col2im1d_bias.wgsl`
pub const COL2IM1D_BIAS: &str = include_str!("../wgsl/col2im1d_bias.wgsl");
/// `wgsl/concat2.wgsl`
pub const CONCAT2: &str = include_str!("../wgsl/concat2.wgsl");
/// `wgsl/concat_split.wgsl`
pub const CONCAT_SPLIT: &str = include_str!("../wgsl/concat_split.wgsl");
/// `wgsl/conv1d.wgsl`
pub const CONV1D: &str = include_str!("../wgsl/conv1d.wgsl");
/// `wgsl/conv1d_dw.wgsl`
pub const CONV1D_DW: &str = include_str!("../wgsl/conv1d_dw.wgsl");
/// `wgsl/conv1d_dx.wgsl`
pub const CONV1D_DX: &str = include_str!("../wgsl/conv1d_dx.wgsl");
/// `wgsl/conv2d.wgsl`
pub const CONV2D: &str = include_str!("../wgsl/conv2d.wgsl");
/// `wgsl/conv2d_dw.wgsl`
pub const CONV2D_DW: &str = include_str!("../wgsl/conv2d_dw.wgsl");
/// `wgsl/conv2d_dx.wgsl`
pub const CONV2D_DX: &str = include_str!("../wgsl/conv2d_dx.wgsl");
/// `wgsl/conv2d_gd.wgsl`
pub const CONV2D_GD: &str = include_str!("../wgsl/conv2d_gd.wgsl");
/// `wgsl/conv2d_gd_dw.wgsl`
pub const CONV2D_GD_DW: &str = include_str!("../wgsl/conv2d_gd_dw.wgsl");
/// `wgsl/conv2d_gd_dx.wgsl`
pub const CONV2D_GD_DX: &str = include_str!("../wgsl/conv2d_gd_dx.wgsl");
/// `wgsl/conv2d_gd_reg.wgsl`
pub const CONV2D_GD_REG: &str = include_str!("../wgsl/conv2d_gd_reg.wgsl");
/// `wgsl/conv2d_tiled.wgsl`
pub const CONV2D_TILED: &str = include_str!("../wgsl/conv2d_tiled.wgsl");
/// `wgsl/conv3d.wgsl`
pub const CONV3D: &str = include_str!("../wgsl/conv3d.wgsl");
/// `wgsl/conv3d_dw.wgsl`
pub const CONV3D_DW: &str = include_str!("../wgsl/conv3d_dw.wgsl");
/// `wgsl/conv3d_dx.wgsl`
pub const CONV3D_DX: &str = include_str!("../wgsl/conv3d_dx.wgsl");
/// `wgsl/conv_act.wgsl`
pub const CONV_ACT: &str = include_str!("../wgsl/conv_act.wgsl");
/// `wgsl/conv_act_reg.wgsl`
pub const CONV_ACT_REG: &str = include_str!("../wgsl/conv_act_reg.wgsl");
/// `wgsl/conv_act_tiled.wgsl`
pub const CONV_ACT_TILED: &str = include_str!("../wgsl/conv_act_tiled.wgsl");
/// `wgsl/conv_bias.wgsl`
pub const CONV_BIAS: &str = include_str!("../wgsl/conv_bias.wgsl");
/// `wgsl/conv_bias_reg.wgsl`
pub const CONV_BIAS_REG: &str = include_str!("../wgsl/conv_bias_reg.wgsl");
/// `wgsl/conv_epilogue.wgsl`
pub const CONV_EPILOGUE: &str = include_str!("../wgsl/conv_epilogue.wgsl");
/// `wgsl/conv_state_tail.wgsl`
pub const CONV_STATE_TAIL: &str = include_str!("../wgsl/conv_state_tail.wgsl");
/// `wgsl/convex_upsample.wgsl`
pub const CONVEX_UPSAMPLE: &str = include_str!("../wgsl/convex_upsample.wgsl");
/// `wgsl/convex_upsample_dd.wgsl`
pub const CONVEX_UPSAMPLE_DD: &str = include_str!("../wgsl/convex_upsample_dd.wgsl");
/// `wgsl/convex_upsample_dmask.wgsl`
pub const CONVEX_UPSAMPLE_DMASK: &str = include_str!("../wgsl/convex_upsample_dmask.wgsl");
/// `wgsl/convtr1d.wgsl`
pub const CONVTR1D: &str = include_str!("../wgsl/convtr1d.wgsl");
/// `wgsl/convtr1d_dw.wgsl`
pub const CONVTR1D_DW: &str = include_str!("../wgsl/convtr1d_dw.wgsl");
/// `wgsl/convtr1d_dx.wgsl`
pub const CONVTR1D_DX: &str = include_str!("../wgsl/convtr1d_dx.wgsl");
/// `wgsl/convtr2d.wgsl`
pub const CONVTR2D: &str = include_str!("../wgsl/convtr2d.wgsl");
/// `wgsl/convtr2d_dw.wgsl`
pub const CONVTR2D_DW: &str = include_str!("../wgsl/convtr2d_dw.wgsl");
/// `wgsl/convtr2d_dx.wgsl`
pub const CONVTR2D_DX: &str = include_str!("../wgsl/convtr2d_dx.wgsl");
/// `wgsl/copy_cols.wgsl`
pub const COPY_COLS: &str = include_str!("../wgsl/copy_cols.wgsl");
/// `wgsl/copy_within.wgsl`
pub const COPY_WITHIN: &str = include_str!("../wgsl/copy_within.wgsl");
/// `wgsl/cq_dequant_rotated.wgsl`
pub const CQ_DEQUANT_ROTATED: &str = include_str!("../wgsl/cq_dequant_rotated.wgsl");
/// `wgsl/cq_rotate.wgsl`
pub const CQ_ROTATE: &str = include_str!("../wgsl/cq_rotate.wgsl");
/// `wgsl/cq_rotate_a8.wgsl`
pub const CQ_ROTATE_A8: &str = include_str!("../wgsl/cq_rotate_a8.wgsl");
/// `wgsl/cq_rotate_a8_wg.wgsl`
pub const CQ_ROTATE_A8_WG: &str = include_str!("../wgsl/cq_rotate_a8_wg.wgsl");
/// `wgsl/cq_rotate_wg.wgsl`
pub const CQ_ROTATE_WG: &str = include_str!("../wgsl/cq_rotate_wg.wgsl");
/// `wgsl/crop2d.wgsl`
pub const CROP2D: &str = include_str!("../wgsl/crop2d.wgsl");
/// `wgsl/ct_state_scan.wgsl`
pub const CT_STATE_SCAN: &str = include_str!("../wgsl/ct_state_scan.wgsl");
/// `wgsl/ct_state_scan_bwd.wgsl`
pub const CT_STATE_SCAN_BWD: &str = include_str!("../wgsl/ct_state_scan_bwd.wgsl");
/// `wgsl/ctc_loss.wgsl`
pub const CTC_LOSS: &str = include_str!("../wgsl/ctc_loss.wgsl");
/// `wgsl/decode_advance.wgsl`
pub const DECODE_ADVANCE: &str = include_str!("../wgsl/decode_advance.wgsl");
/// `wgsl/decode_feed.wgsl`
pub const DECODE_FEED: &str = include_str!("../wgsl/decode_feed.wgsl");
/// `wgsl/decode_softmax.wgsl`
pub const DECODE_SOFTMAX: &str = include_str!("../wgsl/decode_softmax.wgsl");
/// `wgsl/decode_softmax_batched.wgsl`
pub const DECODE_SOFTMAX_BATCHED: &str = include_str!("../wgsl/decode_softmax_batched.wgsl");
/// `wgsl/depth_attn_bwd.wgsl`
pub const DEPTH_ATTN_BWD: &str = include_str!("../wgsl/depth_attn_bwd.wgsl");
/// `wgsl/depth_attn_bwd_query.wgsl`
pub const DEPTH_ATTN_BWD_QUERY: &str = include_str!("../wgsl/depth_attn_bwd_query.wgsl");
/// `wgsl/depth_attn_bwd_rows.wgsl`
pub const DEPTH_ATTN_BWD_ROWS: &str = include_str!("../wgsl/depth_attn_bwd_rows.wgsl");
/// `wgsl/depth_attn_fwd.wgsl`
pub const DEPTH_ATTN_FWD: &str = include_str!("../wgsl/depth_attn_fwd.wgsl");
/// `wgsl/depth_attn_fwd_rows.wgsl`
pub const DEPTH_ATTN_FWD_ROWS: &str = include_str!("../wgsl/depth_attn_fwd_rows.wgsl");
/// `wgsl/depth_to_space3d.wgsl`
pub const DEPTH_TO_SPACE3D: &str = include_str!("../wgsl/depth_to_space3d.wgsl");
/// `wgsl/dfl_decode.wgsl`
pub const DFL_DECODE: &str = include_str!("../wgsl/dfl_decode.wgsl");
/// `wgsl/dfl_grad.wgsl`
pub const DFL_GRAD: &str = include_str!("../wgsl/dfl_grad.wgsl");
/// `wgsl/dfl_loss.wgsl`
pub const DFL_LOSS: &str = include_str!("../wgsl/dfl_loss.wgsl");
/// `wgsl/dfl_loss_grad.wgsl`
pub const DFL_LOSS_GRAD: &str = include_str!("../wgsl/dfl_loss_grad.wgsl");
/// `wgsl/dora_gain.wgsl`
pub const DORA_GAIN: &str = include_str!("../wgsl/dora_gain.wgsl");
/// `wgsl/dora_gain_bwd.wgsl`
pub const DORA_GAIN_BWD: &str = include_str!("../wgsl/dora_gain_bwd.wgsl");
/// `wgsl/draw_feed.wgsl`
pub const DRAW_FEED: &str = include_str!("../wgsl/draw_feed.wgsl");
/// `wgsl/draw_final.wgsl`
pub const DRAW_FINAL: &str = include_str!("../wgsl/draw_final.wgsl");
/// `wgsl/draw_list.wgsl`
pub const DRAW_LIST: &str = include_str!("../wgsl/draw_list.wgsl");
/// `wgsl/draw_list_rows.wgsl`
pub const DRAW_LIST_ROWS: &str = include_str!("../wgsl/draw_list_rows.wgsl");
/// `wgsl/draw_part.wgsl`
pub const DRAW_PART: &str = include_str!("../wgsl/draw_part.wgsl");
/// `wgsl/dw_splitk_reduce.wgsl`
pub const DW_SPLITK_REDUCE: &str = include_str!("../wgsl/dw_splitk_reduce.wgsl");
/// `wgsl/dwconv3d.wgsl`
pub const DWCONV3D: &str = include_str!("../wgsl/dwconv3d.wgsl");
/// `wgsl/dwconv3d_dw.wgsl`
pub const DWCONV3D_DW: &str = include_str!("../wgsl/dwconv3d_dw.wgsl");
/// `wgsl/dwconv3d_dx.wgsl`
pub const DWCONV3D_DX: &str = include_str!("../wgsl/dwconv3d_dx.wgsl");
/// `wgsl/dyn_group_conv1d.wgsl`
pub const DYN_GROUP_CONV1D: &str = include_str!("../wgsl/dyn_group_conv1d.wgsl");
/// `wgsl/dyn_group_conv1d_dbase.wgsl`
pub const DYN_GROUP_CONV1D_DBASE: &str = include_str!("../wgsl/dyn_group_conv1d_dbase.wgsl");
/// `wgsl/dyn_group_conv1d_ddyn.wgsl`
pub const DYN_GROUP_CONV1D_DDYN: &str = include_str!("../wgsl/dyn_group_conv1d_ddyn.wgsl");
/// `wgsl/dyn_group_conv1d_dx.wgsl`
pub const DYN_GROUP_CONV1D_DX: &str = include_str!("../wgsl/dyn_group_conv1d_dx.wgsl");
/// `wgsl/dyn_group_conv1d_step.wgsl`
pub const DYN_GROUP_CONV1D_STEP: &str = include_str!("../wgsl/dyn_group_conv1d_step.wgsl");
/// `wgsl/edm_mix.wgsl`
pub const EDM_MIX: &str = include_str!("../wgsl/edm_mix.wgsl");
/// `wgsl/edm_wrap.wgsl`
pub const EDM_WRAP: &str = include_str!("../wgsl/edm_wrap.wgsl");
/// `wgsl/elu.wgsl`
pub const ELU: &str = include_str!("../wgsl/elu.wgsl");
/// `wgsl/elu_bwd.wgsl`
pub const ELU_BWD: &str = include_str!("../wgsl/elu_bwd.wgsl");
/// `wgsl/emb_bwd.wgsl`
pub const EMB_BWD: &str = include_str!("../wgsl/emb_bwd.wgsl");
/// `wgsl/emb_bwd_part.wgsl`
pub const EMB_BWD_PART: &str = include_str!("../wgsl/emb_bwd_part.wgsl");
/// `wgsl/emb_bwd_uniq.wgsl`
pub const EMB_BWD_UNIQ: &str = include_str!("../wgsl/emb_bwd_uniq.wgsl");
/// `wgsl/emb_bwd_uniq_bf16.wgsl`
pub const EMB_BWD_UNIQ_BF16: &str = include_str!("../wgsl/emb_bwd_uniq_bf16.wgsl");
/// `wgsl/embed.wgsl`
pub const EMBED: &str = include_str!("../wgsl/embed.wgsl");
/// `wgsl/embed_i8.wgsl`
pub const EMBED_I8: &str = include_str!("../wgsl/embed_i8.wgsl");
/// `wgsl/embed_tile.wgsl`
pub const EMBED_TILE: &str = include_str!("../wgsl/embed_tile.wgsl");
/// `wgsl/engram_gate.wgsl`
pub const ENGRAM_GATE: &str = include_str!("../wgsl/engram_gate.wgsl");
/// `wgsl/engram_gate_bwd_cols.wgsl`
pub const ENGRAM_GATE_BWD_COLS: &str = include_str!("../wgsl/engram_gate_bwd_cols.wgsl");
/// `wgsl/engram_gate_bwd_rows.wgsl`
pub const ENGRAM_GATE_BWD_ROWS: &str = include_str!("../wgsl/engram_gate_bwd_rows.wgsl");
/// `wgsl/engram_gated_value.wgsl`
pub const ENGRAM_GATED_VALUE: &str = include_str!("../wgsl/engram_gated_value.wgsl");
/// `wgsl/entropy_cols.wgsl`
pub const ENTROPY_COLS: &str = include_str!("../wgsl/entropy_cols.wgsl");
/// `wgsl/entropy_dcb.wgsl`
pub const ENTROPY_DCB: &str = include_str!("../wgsl/entropy_dcb.wgsl");
/// `wgsl/entropy_dz.wgsl`
pub const ENTROPY_DZ: &str = include_str!("../wgsl/entropy_dz.wgsl");
/// `wgsl/entropy_logp.wgsl`
pub const ENTROPY_LOGP: &str = include_str!("../wgsl/entropy_logp.wgsl");
/// `wgsl/exp.wgsl`
pub const EXP: &str = include_str!("../wgsl/exp.wgsl");
/// `wgsl/expert_counts.wgsl`
pub const EXPERT_COUNTS: &str = include_str!("../wgsl/expert_counts.wgsl");
/// `wgsl/film_chan.wgsl`
pub const FILM_CHAN: &str = include_str!("../wgsl/film_chan.wgsl");
/// `wgsl/film_chan_dsb.wgsl`
pub const FILM_CHAN_DSB: &str = include_str!("../wgsl/film_chan_dsb.wgsl");
/// `wgsl/film_chan_dx.wgsl`
pub const FILM_CHAN_DX: &str = include_str!("../wgsl/film_chan_dx.wgsl");
/// `wgsl/film_row.wgsl`
pub const FILM_ROW: &str = include_str!("../wgsl/film_row.wgsl");
/// `wgsl/film_row_dsb.wgsl`
pub const FILM_ROW_DSB: &str = include_str!("../wgsl/film_row_dsb.wgsl");
/// `wgsl/film_row_dx.wgsl`
pub const FILM_ROW_DX: &str = include_str!("../wgsl/film_row_dx.wgsl");
/// `wgsl/flash_attn_bidir.wgsl`
pub const FLASH_ATTN_BIDIR: &str = include_str!("../wgsl/flash_attn_bidir.wgsl");
/// `wgsl/flash_attn_bidir_bias.wgsl`
pub const FLASH_ATTN_BIDIR_BIAS: &str = include_str!("../wgsl/flash_attn_bidir_bias.wgsl");
/// `wgsl/flash_attn_bidir_reg.wgsl`
pub const FLASH_ATTN_BIDIR_REG: &str = include_str!("../wgsl/flash_attn_bidir_reg.wgsl");
/// `wgsl/flash_attn_bidir_reg2.wgsl`
pub const FLASH_ATTN_BIDIR_REG2: &str = include_str!("../wgsl/flash_attn_bidir_reg2.wgsl");
/// `wgsl/flash_attn_bidir_spans.wgsl`
pub const FLASH_ATTN_BIDIR_SPANS: &str = include_str!("../wgsl/flash_attn_bidir_spans.wgsl");
/// `wgsl/flash_attn_bidir_split.wgsl`
pub const FLASH_ATTN_BIDIR_SPLIT: &str = include_str!("../wgsl/flash_attn_bidir_split.wgsl");
/// `wgsl/flash_attn_causal_gqa.wgsl`
pub const FLASH_ATTN_CAUSAL_GQA: &str = include_str!("../wgsl/flash_attn_causal_gqa.wgsl");
/// `wgsl/flash_attn_causal_gqa_bwd_dkv.wgsl`
pub const FLASH_ATTN_CAUSAL_GQA_BWD_DKV: &str = include_str!("../wgsl/flash_attn_causal_gqa_bwd_dkv.wgsl");
/// `wgsl/flash_attn_causal_gqa_bwd_dq.wgsl`
pub const FLASH_ATTN_CAUSAL_GQA_BWD_DQ: &str = include_str!("../wgsl/flash_attn_causal_gqa_bwd_dq.wgsl");
/// `wgsl/flash_attn_cross_reg2.wgsl`
pub const FLASH_ATTN_CROSS_REG2: &str = include_str!("../wgsl/flash_attn_cross_reg2.wgsl");
/// `wgsl/flash_attn_cross_relpos.wgsl`
pub const FLASH_ATTN_CROSS_RELPOS: &str = include_str!("../wgsl/flash_attn_cross_relpos.wgsl");
/// `wgsl/flash_attn_gqa_ext.wgsl`
pub const FLASH_ATTN_GQA_EXT: &str = include_str!("../wgsl/flash_attn_gqa_ext.wgsl");
/// `wgsl/flash_attn_gqa_ext_bwd_dbank.wgsl`
pub const FLASH_ATTN_GQA_EXT_BWD_DBANK: &str = include_str!("../wgsl/flash_attn_gqa_ext_bwd_dbank.wgsl");
/// `wgsl/flash_attn_gqa_ext_bwd_dkv.wgsl`
pub const FLASH_ATTN_GQA_EXT_BWD_DKV: &str = include_str!("../wgsl/flash_attn_gqa_ext_bwd_dkv.wgsl");
/// `wgsl/flash_attn_gqa_ext_bwd_dq.wgsl`
pub const FLASH_ATTN_GQA_EXT_BWD_DQ: &str = include_str!("../wgsl/flash_attn_gqa_ext_bwd_dq.wgsl");
/// `wgsl/flash_attn_gqa_ext_bwd_prep.wgsl`
pub const FLASH_ATTN_GQA_EXT_BWD_PREP: &str = include_str!("../wgsl/flash_attn_gqa_ext_bwd_prep.wgsl");
/// `wgsl/flash_attn_gqa_ext_rows.wgsl`
pub const FLASH_ATTN_GQA_EXT_ROWS: &str = include_str!("../wgsl/flash_attn_gqa_ext_rows.wgsl");
/// `wgsl/flash_attn_gqa_ext_tiled.wgsl`
pub const FLASH_ATTN_GQA_EXT_TILED: &str = include_str!("../wgsl/flash_attn_gqa_ext_tiled.wgsl");
/// `wgsl/flash_attn_vsa.wgsl`
pub const FLASH_ATTN_VSA: &str = include_str!("../wgsl/flash_attn_vsa.wgsl");
/// `wgsl/focal_dice_grad.wgsl`
pub const FOCAL_DICE_GRAD: &str = include_str!("../wgsl/focal_dice_grad.wgsl");
/// `wgsl/focal_dice_stats.wgsl`
pub const FOCAL_DICE_STATS: &str = include_str!("../wgsl/focal_dice_stats.wgsl");
/// `wgsl/gate_row.wgsl`
pub const GATE_ROW: &str = include_str!("../wgsl/gate_row.wgsl");
/// `wgsl/gate_row_dg.wgsl`
pub const GATE_ROW_DG: &str = include_str!("../wgsl/gate_row_dg.wgsl");
/// `wgsl/gate_row_dh.wgsl`
pub const GATE_ROW_DH: &str = include_str!("../wgsl/gate_row_dh.wgsl");
/// `wgsl/gate_rows.wgsl`
pub const GATE_ROWS: &str = include_str!("../wgsl/gate_rows.wgsl");
/// `wgsl/gated_pool.wgsl`
pub const GATED_POOL: &str = include_str!("../wgsl/gated_pool.wgsl");
/// `wgsl/gated_pool_bwd.wgsl`
pub const GATED_POOL_BWD: &str = include_str!("../wgsl/gated_pool_bwd.wgsl");
/// `wgsl/gated_residual_read.wgsl`
pub const GATED_RESIDUAL_READ: &str = include_str!("../wgsl/gated_residual_read.wgsl");
/// `wgsl/gated_residual_read_bwd.wgsl`
pub const GATED_RESIDUAL_READ_BWD: &str = include_str!("../wgsl/gated_residual_read_bwd.wgsl");
/// `wgsl/gated_residual_write.wgsl`
pub const GATED_RESIDUAL_WRITE: &str = include_str!("../wgsl/gated_residual_write.wgsl");
/// `wgsl/gated_residual_write_bwd.wgsl`
pub const GATED_RESIDUAL_WRITE_BWD: &str = include_str!("../wgsl/gated_residual_write_bwd.wgsl");
/// `wgsl/gauss_cens_nll_grad.wgsl`, after `wgsl/lib/{normal}.wgsl`
pub const GAUSS_CENS_NLL_GRAD: &str = concat!(
    include_str!("../wgsl/lib/normal.wgsl"),
    include_str!("../wgsl/gauss_cens_nll_grad.wgsl"),
);
/// `wgsl/gauss_cens_nll_value.wgsl`, after `wgsl/lib/{normal}.wgsl`
pub const GAUSS_CENS_NLL_VALUE: &str = concat!(
    include_str!("../wgsl/lib/normal.wgsl"),
    include_str!("../wgsl/gauss_cens_nll_value.wgsl"),
);
/// `wgsl/gdn_add_identity.wgsl`
pub const GDN_ADD_IDENTITY: &str = include_str!("../wgsl/gdn_add_identity.wgsl");
/// `wgsl/gdn_chunk_cumsum_step.wgsl`
pub const GDN_CHUNK_CUMSUM_STEP: &str = include_str!("../wgsl/gdn_chunk_cumsum_step.wgsl");
/// `wgsl/gdn_chunk_reverse_cumsum_step.wgsl`
pub const GDN_CHUNK_REVERSE_CUMSUM_STEP: &str = include_str!("../wgsl/gdn_chunk_reverse_cumsum_step.wgsl");
/// `wgsl/gdn_decay_gate.wgsl`
pub const GDN_DECAY_GATE: &str = include_str!("../wgsl/gdn_decay_gate.wgsl");
/// `wgsl/gdn_decay_gate_bwd.wgsl`
pub const GDN_DECAY_GATE_BWD: &str = include_str!("../wgsl/gdn_decay_gate_bwd.wgsl");
/// `wgsl/gdn_decay_mask.wgsl`
pub const GDN_DECAY_MASK: &str = include_str!("../wgsl/gdn_decay_mask.wgsl");
/// `wgsl/gdn_decay_mask_bwd.wgsl`
pub const GDN_DECAY_MASK_BWD: &str = include_str!("../wgsl/gdn_decay_mask_bwd.wgsl");
/// `wgsl/gdn_decay_scale.wgsl`
pub const GDN_DECAY_SCALE: &str = include_str!("../wgsl/gdn_decay_scale.wgsl");
/// `wgsl/gdn_decay_scale_bwd.wgsl`
pub const GDN_DECAY_SCALE_BWD: &str = include_str!("../wgsl/gdn_decay_scale_bwd.wgsl");
/// `wgsl/gdn_decay_scale_bwd_last.wgsl`
pub const GDN_DECAY_SCALE_BWD_LAST: &str = include_str!("../wgsl/gdn_decay_scale_bwd_last.wgsl");
/// `wgsl/gdn_gap_gate.wgsl`
pub const GDN_GAP_GATE: &str = include_str!("../wgsl/gdn_gap_gate.wgsl");
/// `wgsl/gdn_gap_gate_bwd.wgsl`
pub const GDN_GAP_GATE_BWD: &str = include_str!("../wgsl/gdn_gap_gate_bwd.wgsl");
/// `wgsl/gdn_layout_permute.wgsl`
pub const GDN_LAYOUT_PERMUTE: &str = include_str!("../wgsl/gdn_layout_permute.wgsl");
/// `wgsl/gdn_mask_strict_lower.wgsl`
pub const GDN_MASK_STRICT_LOWER: &str = include_str!("../wgsl/gdn_mask_strict_lower.wgsl");
/// `wgsl/gdn_mask_strict_lower_bwd.wgsl`
pub const GDN_MASK_STRICT_LOWER_BWD: &str = include_str!("../wgsl/gdn_mask_strict_lower_bwd.wgsl");
/// `wgsl/gdn_row_scale_off.wgsl`
pub const GDN_ROW_SCALE_OFF: &str = include_str!("../wgsl/gdn_row_scale_off.wgsl");
/// `wgsl/gdn_state_decay.wgsl`
pub const GDN_STATE_DECAY: &str = include_str!("../wgsl/gdn_state_decay.wgsl");
/// `wgsl/gdn_state_decay_bwd_dscale.wgsl`
pub const GDN_STATE_DECAY_BWD_DSCALE: &str = include_str!("../wgsl/gdn_state_decay_bwd_dscale.wgsl");
/// `wgsl/gdn_ut_bwd_dattn0.wgsl`
pub const GDN_UT_BWD_DATTN0: &str = include_str!("../wgsl/gdn_ut_bwd_dattn0.wgsl");
/// `wgsl/gdn_ut_bwd_dtmat.wgsl`
pub const GDN_UT_BWD_DTMAT: &str = include_str!("../wgsl/gdn_ut_bwd_dtmat.wgsl");
/// `wgsl/gdn_ut_fwd.wgsl`
pub const GDN_UT_FWD: &str = include_str!("../wgsl/gdn_ut_fwd.wgsl");
/// `wgsl/gdn_ut_step.wgsl`
pub const GDN_UT_STEP: &str = include_str!("../wgsl/gdn_ut_step.wgsl");
/// `wgsl/geglu_shift.wgsl`
pub const GEGLU_SHIFT: &str = include_str!("../wgsl/geglu_shift.wgsl");
/// `wgsl/geglu_shift_da.wgsl`
pub const GEGLU_SHIFT_DA: &str = include_str!("../wgsl/geglu_shift_da.wgsl");
/// `wgsl/geglu_shift_db.wgsl`
pub const GEGLU_SHIFT_DB: &str = include_str!("../wgsl/geglu_shift_db.wgsl");
/// `wgsl/gelu.wgsl`
pub const GELU: &str = include_str!("../wgsl/gelu.wgsl");
/// `wgsl/gelu_bwd.wgsl`
pub const GELU_BWD: &str = include_str!("../wgsl/gelu_bwd.wgsl");
/// `wgsl/gelu_erf.wgsl`
pub const GELU_ERF: &str = include_str!("../wgsl/gelu_erf.wgsl");
/// `wgsl/gelu_erf_bwd.wgsl`
pub const GELU_ERF_BWD: &str = include_str!("../wgsl/gelu_erf_bwd.wgsl");
/// `wgsl/glu.wgsl`
pub const GLU: &str = include_str!("../wgsl/glu.wgsl");
/// `wgsl/glu_act.wgsl`
pub const GLU_ACT: &str = include_str!("../wgsl/glu_act.wgsl");
/// `wgsl/glu_act_bwd.wgsl`
pub const GLU_ACT_BWD: &str = include_str!("../wgsl/glu_act_bwd.wgsl");
/// `wgsl/glu_bwd.wgsl`
pub const GLU_BWD: &str = include_str!("../wgsl/glu_bwd.wgsl");
/// `wgsl/gn_apply.wgsl`
pub const GN_APPLY: &str = include_str!("../wgsl/gn_apply.wgsl");
/// `wgsl/gn_dbeta.wgsl`
pub const GN_DBETA: &str = include_str!("../wgsl/gn_dbeta.wgsl");
/// `wgsl/gn_dgamma.wgsl`
pub const GN_DGAMMA: &str = include_str!("../wgsl/gn_dgamma.wgsl");
/// `wgsl/gn_dgb2.wgsl`
pub const GN_DGB2: &str = include_str!("../wgsl/gn_dgb2.wgsl");
/// `wgsl/gn_dgb_part.wgsl`
pub const GN_DGB_PART: &str = include_str!("../wgsl/gn_dgb_part.wgsl");
/// `wgsl/gn_dsum.wgsl`
pub const GN_DSUM: &str = include_str!("../wgsl/gn_dsum.wgsl");
/// `wgsl/gn_dsum2.wgsl`
pub const GN_DSUM2: &str = include_str!("../wgsl/gn_dsum2.wgsl");
/// `wgsl/gn_dsum_part.wgsl`
pub const GN_DSUM_PART: &str = include_str!("../wgsl/gn_dsum_part.wgsl");
/// `wgsl/gn_dx.wgsl`
pub const GN_DX: &str = include_str!("../wgsl/gn_dx.wgsl");
/// `wgsl/gn_part.wgsl`
pub const GN_PART: &str = include_str!("../wgsl/gn_part.wgsl");
/// `wgsl/gn_stats.wgsl`
pub const GN_STATS: &str = include_str!("../wgsl/gn_stats.wgsl");
/// `wgsl/gn_stats2.wgsl`
pub const GN_STATS2: &str = include_str!("../wgsl/gn_stats2.wgsl");
/// `wgsl/gn_stats_wg.wgsl`
pub const GN_STATS_WG: &str = include_str!("../wgsl/gn_stats_wg.wgsl");
/// `wgsl/gqa_apply.wgsl`
pub const GQA_APPLY: &str = include_str!("../wgsl/gqa_apply.wgsl");
/// `wgsl/gqa_bwd_dk.wgsl`
pub const GQA_BWD_DK: &str = include_str!("../wgsl/gqa_bwd_dk.wgsl");
/// `wgsl/gqa_bwd_dq.wgsl`
pub const GQA_BWD_DQ: &str = include_str!("../wgsl/gqa_bwd_dq.wgsl");
/// `wgsl/gqa_bwd_dscores.wgsl`
pub const GQA_BWD_DSCORES: &str = include_str!("../wgsl/gqa_bwd_dscores.wgsl");
/// `wgsl/gqa_bwd_dscores_rows.wgsl`
pub const GQA_BWD_DSCORES_ROWS: &str = include_str!("../wgsl/gqa_bwd_dscores_rows.wgsl");
/// `wgsl/gqa_bwd_dv.wgsl`
pub const GQA_BWD_DV: &str = include_str!("../wgsl/gqa_bwd_dv.wgsl");
/// `wgsl/gqa_ring_chunk_attn.wgsl`
pub const GQA_RING_CHUNK_ATTN: &str = include_str!("../wgsl/gqa_ring_chunk_attn.wgsl");
/// `wgsl/gqa_scores.wgsl`
pub const GQA_SCORES: &str = include_str!("../wgsl/gqa_scores.wgsl");
/// `wgsl/gqa_scores_kmask.wgsl`
pub const GQA_SCORES_KMASK: &str = include_str!("../wgsl/gqa_scores_kmask.wgsl");
/// `wgsl/gqa_scores_win.wgsl`
pub const GQA_SCORES_WIN: &str = include_str!("../wgsl/gqa_scores_win.wgsl");
/// `wgsl/grad_match.wgsl`
pub const GRAD_MATCH: &str = include_str!("../wgsl/grad_match.wgsl");
/// `wgsl/grad_scale.wgsl`
pub const GRAD_SCALE: &str = include_str!("../wgsl/grad_scale.wgsl");
/// `wgsl/grad_scale_buf.wgsl`
pub const GRAD_SCALE_BUF: &str = include_str!("../wgsl/grad_scale_buf.wgsl");
/// `wgsl/gradnorm_part.wgsl`
pub const GRADNORM_PART: &str = include_str!("../wgsl/gradnorm_part.wgsl");
/// `wgsl/gradnorm_part_bf16.wgsl`
pub const GRADNORM_PART_BF16: &str = include_str!("../wgsl/gradnorm_part_bf16.wgsl");
/// `wgsl/gradnorm_sq.wgsl`
pub const GRADNORM_SQ: &str = include_str!("../wgsl/gradnorm_sq.wgsl");
/// `wgsl/grid_sample.wgsl`
pub const GRID_SAMPLE: &str = include_str!("../wgsl/grid_sample.wgsl");
/// `wgsl/grid_sample_dgrid.wgsl`
pub const GRID_SAMPLE_DGRID: &str = include_str!("../wgsl/grid_sample_dgrid.wgsl");
/// `wgsl/grid_sample_dx.wgsl`
pub const GRID_SAMPLE_DX: &str = include_str!("../wgsl/grid_sample_dx.wgsl");
/// `wgsl/hadamard_rows.wgsl`
pub const HADAMARD_ROWS: &str = include_str!("../wgsl/hadamard_rows.wgsl");
/// `wgsl/hardsigmoid.wgsl`
pub const HARDSIGMOID: &str = include_str!("../wgsl/hardsigmoid.wgsl");
/// `wgsl/hardsigmoid_bwd.wgsl`
pub const HARDSIGMOID_BWD: &str = include_str!("../wgsl/hardsigmoid_bwd.wgsl");
/// `wgsl/hardswish.wgsl`
pub const HARDSWISH: &str = include_str!("../wgsl/hardswish.wgsl");
/// `wgsl/hardswish_bwd.wgsl`
pub const HARDSWISH_BWD: &str = include_str!("../wgsl/hardswish_bwd.wgsl");
/// `wgsl/hconv_glu.wgsl`
pub const HCONV_GLU: &str = include_str!("../wgsl/hconv_glu.wgsl");
/// `wgsl/head_pack.wgsl`
pub const HEAD_PACK: &str = include_str!("../wgsl/head_pack.wgsl");
/// `wgsl/head_pack_t.wgsl`
pub const HEAD_PACK_T: &str = include_str!("../wgsl/head_pack_t.wgsl");
/// `wgsl/head_unpack.wgsl`
pub const HEAD_UNPACK: &str = include_str!("../wgsl/head_unpack.wgsl");
/// `wgsl/helix_mix.wgsl`
pub const HELIX_MIX: &str = include_str!("../wgsl/helix_mix.wgsl");
/// `wgsl/helix_mix_bwd.wgsl`
pub const HELIX_MIX_BWD: &str = include_str!("../wgsl/helix_mix_bwd.wgsl");
/// `wgsl/helix_update.wgsl`
pub const HELIX_UPDATE: &str = include_str!("../wgsl/helix_update.wgsl");
/// `wgsl/helix_update_bwd.wgsl`
pub const HELIX_UPDATE_BWD: &str = include_str!("../wgsl/helix_update_bwd.wgsl");
/// `wgsl/im2col.wgsl`
pub const IM2COL: &str = include_str!("../wgsl/im2col.wgsl");
/// `wgsl/im2col1d_at.wgsl`
pub const IM2COL1D_AT: &str = include_str!("../wgsl/im2col1d_at.wgsl");
/// `wgsl/im2col3d_at.wgsl`
pub const IM2COL3D_AT: &str = include_str!("../wgsl/im2col3d_at.wgsl");
/// `wgsl/im2col_at.wgsl`
pub const IM2COL_AT: &str = include_str!("../wgsl/im2col_at.wgsl");
/// `wgsl/index_candidate_blocks.wgsl`
pub const INDEX_CANDIDATE_BLOCKS: &str = include_str!("../wgsl/index_candidate_blocks.wgsl");
/// `wgsl/index_mask_fill.wgsl`
pub const INDEX_MASK_FILL: &str = include_str!("../wgsl/index_mask_fill.wgsl");
/// `wgsl/index_topk_list.wgsl`
pub const INDEX_TOPK_LIST: &str = include_str!("../wgsl/index_topk_list.wgsl");
/// `wgsl/index_topk_select.wgsl`
pub const INDEX_TOPK_SELECT: &str = include_str!("../wgsl/index_topk_select.wgsl");
/// `wgsl/isp_grid_grad.wgsl`, after `wgsl/lib/{isp}.wgsl`
pub const ISP_GRID_GRAD: &str = concat!(
    include_str!("../wgsl/lib/isp.wgsl"),
    include_str!("../wgsl/isp_grid_grad.wgsl"),
);
/// `wgsl/isp_pixel.wgsl`, after `wgsl/lib/{isp}.wgsl`
pub const ISP_PIXEL: &str = concat!(
    include_str!("../wgsl/lib/isp.wgsl"),
    include_str!("../wgsl/isp_pixel.wgsl"),
);
/// `wgsl/kd_kl_rows.wgsl`
pub const KD_KL_ROWS: &str = include_str!("../wgsl/kd_kl_rows.wgsl");
/// `wgsl/kv_append.wgsl`
pub const KV_APPEND: &str = include_str!("../wgsl/kv_append.wgsl");
/// `wgsl/kv_block_gather.wgsl`
pub const KV_BLOCK_GATHER: &str = include_str!("../wgsl/kv_block_gather.wgsl");
/// `wgsl/kv_block_scatter.wgsl`
pub const KV_BLOCK_SCATTER: &str = include_str!("../wgsl/kv_block_scatter.wgsl");
/// `wgsl/kv_expand.wgsl`
pub const KV_EXPAND: &str = include_str!("../wgsl/kv_expand.wgsl");
/// `wgsl/kv_expand_bwd.wgsl`
pub const KV_EXPAND_BWD: &str = include_str!("../wgsl/kv_expand_bwd.wgsl");
/// `wgsl/kv_k_headt.wgsl`
pub const KV_K_HEADT: &str = include_str!("../wgsl/kv_k_headt.wgsl");
/// `wgsl/kv_roundtrip_fp8.wgsl`
pub const KV_ROUNDTRIP_FP8: &str = include_str!("../wgsl/kv_roundtrip_fp8.wgsl");
/// `wgsl/kv_roundtrip_i8.wgsl`
pub const KV_ROUNDTRIP_I8: &str = include_str!("../wgsl/kv_roundtrip_i8.wgsl");
/// `wgsl/l1ssim_grad_v.wgsl`
pub const L1SSIM_GRAD_V: &str = include_str!("../wgsl/l1ssim_grad_v.wgsl");
/// `wgsl/l1ssim_map_v.wgsl`
pub const L1SSIM_MAP_V: &str = include_str!("../wgsl/l1ssim_map_v.wgsl");
/// `wgsl/l1ssim_moments_h.wgsl`
pub const L1SSIM_MOMENTS_H: &str = include_str!("../wgsl/l1ssim_moments_h.wgsl");
/// `wgsl/l1ssim_partials_h.wgsl`
pub const L1SSIM_PARTIALS_H: &str = include_str!("../wgsl/l1ssim_partials_h.wgsl");
/// `wgsl/l2clip_branch.wgsl`
pub const L2CLIP_BRANCH: &str = include_str!("../wgsl/l2clip_branch.wgsl");
/// `wgsl/l2clip_scale.wgsl`
pub const L2CLIP_SCALE: &str = include_str!("../wgsl/l2clip_scale.wgsl");
/// `wgsl/l2clip_scale_ds.wgsl`
pub const L2CLIP_SCALE_DS: &str = include_str!("../wgsl/l2clip_scale_ds.wgsl");
/// `wgsl/l2clip_scale_dx.wgsl`
pub const L2CLIP_SCALE_DX: &str = include_str!("../wgsl/l2clip_scale_dx.wgsl");
/// `wgsl/l2norm_scale.wgsl`
pub const L2NORM_SCALE: &str = include_str!("../wgsl/l2norm_scale.wgsl");
/// `wgsl/l2norm_scale2d.wgsl`
pub const L2NORM_SCALE2D: &str = include_str!("../wgsl/l2norm_scale2d.wgsl");
/// `wgsl/l2norm_scale_dg.wgsl`
pub const L2NORM_SCALE_DG: &str = include_str!("../wgsl/l2norm_scale_dg.wgsl");
/// `wgsl/l2norm_scale_dx.wgsl`
pub const L2NORM_SCALE_DX: &str = include_str!("../wgsl/l2norm_scale_dx.wgsl");
/// `wgsl/layernorm.wgsl`
pub const LAYERNORM: &str = include_str!("../wgsl/layernorm.wgsl");
/// `wgsl/layernorm2d.wgsl`
pub const LAYERNORM2D: &str = include_str!("../wgsl/layernorm2d.wgsl");
/// `wgsl/layernorm_dbeta.wgsl`
pub const LAYERNORM_DBETA: &str = include_str!("../wgsl/layernorm_dbeta.wgsl");
/// `wgsl/layernorm_dgamma.wgsl`
pub const LAYERNORM_DGAMMA: &str = include_str!("../wgsl/layernorm_dgamma.wgsl");
/// `wgsl/layernorm_dgamma_part.wgsl`
pub const LAYERNORM_DGAMMA_PART: &str = include_str!("../wgsl/layernorm_dgamma_part.wgsl");
/// `wgsl/layernorm_dx.wgsl`
pub const LAYERNORM_DX: &str = include_str!("../wgsl/layernorm_dx.wgsl");
/// `wgsl/layernorm_dx_rows.wgsl`
pub const LAYERNORM_DX_ROWS: &str = include_str!("../wgsl/layernorm_dx_rows.wgsl");
/// `wgsl/layernorm_nobias.wgsl`
pub const LAYERNORM_NOBIAS: &str = include_str!("../wgsl/layernorm_nobias.wgsl");
/// `wgsl/layernorm_rows.wgsl`
pub const LAYERNORM_ROWS: &str = include_str!("../wgsl/layernorm_rows.wgsl");
/// `wgsl/leaky_relu.wgsl`
pub const LEAKY_RELU: &str = include_str!("../wgsl/leaky_relu.wgsl");
/// `wgsl/leaky_relu_bwd.wgsl`
pub const LEAKY_RELU_BWD: &str = include_str!("../wgsl/leaky_relu_bwd.wgsl");
/// `wgsl/lif_step.wgsl`
pub const LIF_STEP: &str = include_str!("../wgsl/lif_step.wgsl");
/// `wgsl/lightning_index_scores.wgsl`
pub const LIGHTNING_INDEX_SCORES: &str = include_str!("../wgsl/lightning_index_scores.wgsl");
/// `wgsl/ln_head.wgsl`
pub const LN_HEAD: &str = include_str!("../wgsl/ln_head.wgsl");
/// `wgsl/ln_head_dgb.wgsl`
pub const LN_HEAD_DGB: &str = include_str!("../wgsl/ln_head_dgb.wgsl");
/// `wgsl/ln_head_dx.wgsl`
pub const LN_HEAD_DX: &str = include_str!("../wgsl/ln_head_dx.wgsl");
/// `wgsl/ln_stats.wgsl`
pub const LN_STATS: &str = include_str!("../wgsl/ln_stats.wgsl");
/// `wgsl/ln_stats_rows.wgsl`
pub const LN_STATS_ROWS: &str = include_str!("../wgsl/ln_stats_rows.wgsl");
/// `wgsl/logit_cap_mask.wgsl`
pub const LOGIT_CAP_MASK: &str = include_str!("../wgsl/logit_cap_mask.wgsl");
/// `wgsl/logit_cap_mask_bwd.wgsl`
pub const LOGIT_CAP_MASK_BWD: &str = include_str!("../wgsl/logit_cap_mask_bwd.wgsl");
/// `wgsl/lora_delta.wgsl`
pub const LORA_DELTA: &str = include_str!("../wgsl/lora_delta.wgsl");
/// `wgsl/lora_delta_rows.wgsl`
pub const LORA_DELTA_ROWS: &str = include_str!("../wgsl/lora_delta_rows.wgsl");
/// `wgsl/lora_delta_rows_multi.wgsl`
pub const LORA_DELTA_ROWS_MULTI: &str = include_str!("../wgsl/lora_delta_rows_multi.wgsl");
/// `wgsl/lora_delta_rows_multi_tiled.wgsl`
pub const LORA_DELTA_ROWS_MULTI_TILED: &str = include_str!("../wgsl/lora_delta_rows_multi_tiled.wgsl");
/// `wgsl/lora_delta_rows_tiled.wgsl`
pub const LORA_DELTA_ROWS_TILED: &str = include_str!("../wgsl/lora_delta_rows_tiled.wgsl");
/// `wgsl/lora_expert_slots.wgsl`
pub const LORA_EXPERT_SLOTS: &str = include_str!("../wgsl/lora_expert_slots.wgsl");
/// `wgsl/lora_xa_rows.wgsl`
pub const LORA_XA_ROWS: &str = include_str!("../wgsl/lora_xa_rows.wgsl");
/// `wgsl/lora_xa_rows_serial.wgsl`
pub const LORA_XA_ROWS_SERIAL: &str = include_str!("../wgsl/lora_xa_rows_serial.wgsl");
/// `wgsl/lora_xa_rows_tiled.wgsl`
pub const LORA_XA_ROWS_TILED: &str = include_str!("../wgsl/lora_xa_rows_tiled.wgsl");
/// `wgsl/lsa_index_keys_i8.wgsl`
pub const LSA_INDEX_KEYS_I8: &str = include_str!("../wgsl/lsa_index_keys_i8.wgsl");
/// `wgsl/lsa_index_vectors.wgsl`
pub const LSA_INDEX_VECTORS: &str = include_str!("../wgsl/lsa_index_vectors.wgsl");
/// `wgsl/lsa_native_bwd_dkv.wgsl`
pub const LSA_NATIVE_BWD_DKV: &str = include_str!("../wgsl/lsa_native_bwd_dkv.wgsl");
/// `wgsl/lsa_native_bwd_dq.wgsl`
pub const LSA_NATIVE_BWD_DQ: &str = include_str!("../wgsl/lsa_native_bwd_dq.wgsl");
/// `wgsl/lsa_native_fwd.wgsl`
pub const LSA_NATIVE_FWD: &str = include_str!("../wgsl/lsa_native_fwd.wgsl");
/// `wgsl/lsa_native_offsets.wgsl`
pub const LSA_NATIVE_OFFSETS: &str = include_str!("../wgsl/lsa_native_offsets.wgsl");
/// `wgsl/lsa_native_pairs.wgsl`
pub const LSA_NATIVE_PAIRS: &str = include_str!("../wgsl/lsa_native_pairs.wgsl");
/// `wgsl/lsa_read.wgsl`
pub const LSA_READ: &str = include_str!("../wgsl/lsa_read.wgsl");
/// `wgsl/lsa_read_tree.wgsl`
pub const LSA_READ_TREE: &str = include_str!("../wgsl/lsa_read_tree.wgsl");
/// `wgsl/lsa_ward.wgsl`
pub const LSA_WARD: &str = include_str!("../wgsl/lsa_ward.wgsl");
/// `wgsl/lstm_gates.wgsl`
pub const LSTM_GATES: &str = include_str!("../wgsl/lstm_gates.wgsl");
/// `wgsl/lstm_gates_bwd.wgsl`
pub const LSTM_GATES_BWD: &str = include_str!("../wgsl/lstm_gates_bwd.wgsl");
/// `wgsl/masked_l1.wgsl`
pub const MASKED_L1: &str = include_str!("../wgsl/masked_l1.wgsl");
/// `wgsl/masked_l1_grad.wgsl`
pub const MASKED_L1_GRAD: &str = include_str!("../wgsl/masked_l1_grad.wgsl");
/// `wgsl/matmul.wgsl`
pub const MATMUL: &str = include_str!("../wgsl/matmul.wgsl");
/// `wgsl/matmul_bf16_gemv.wgsl`
pub const MATMUL_BF16_GEMV: &str = include_str!("../wgsl/matmul_bf16_gemv.wgsl");
/// `wgsl/matmul_cq_a8_gemm.wgsl`
pub const MATMUL_CQ_A8_GEMM: &str = include_str!("../wgsl/matmul_cq_a8_gemm.wgsl");
/// `wgsl/matmul_cq_a8_gemv.wgsl`
pub const MATMUL_CQ_A8_GEMV: &str = include_str!("../wgsl/matmul_cq_a8_gemv.wgsl");
/// `wgsl/matmul_cq_gemm.wgsl`
pub const MATMUL_CQ_GEMM: &str = include_str!("../wgsl/matmul_cq_gemm.wgsl");
/// `wgsl/matmul_cq_gemv.wgsl`
pub const MATMUL_CQ_GEMV: &str = include_str!("../wgsl/matmul_cq_gemv.wgsl");
/// `wgsl/matmul_dw.wgsl`
pub const MATMUL_DW: &str = include_str!("../wgsl/matmul_dw.wgsl");
/// `wgsl/matmul_dw_reg.wgsl`
pub const MATMUL_DW_REG: &str = include_str!("../wgsl/matmul_dw_reg.wgsl");
/// `wgsl/matmul_dw_reg_splitk.wgsl`
pub const MATMUL_DW_REG_SPLITK: &str = include_str!("../wgsl/matmul_dw_reg_splitk.wgsl");
/// `wgsl/matmul_dw_reg_tn.wgsl`
pub const MATMUL_DW_REG_TN: &str = include_str!("../wgsl/matmul_dw_reg_tn.wgsl");
/// `wgsl/matmul_dx.wgsl`
pub const MATMUL_DX: &str = include_str!("../wgsl/matmul_dx.wgsl");
/// `wgsl/matmul_dx_reg.wgsl`
pub const MATMUL_DX_REG: &str = include_str!("../wgsl/matmul_dx_reg.wgsl");
/// `wgsl/matmul_fp8_gemv.wgsl`
pub const MATMUL_FP8_GEMV: &str = include_str!("../wgsl/matmul_fp8_gemv.wgsl");
/// `wgsl/matmul_gemv.wgsl`
pub const MATMUL_GEMV: &str = include_str!("../wgsl/matmul_gemv.wgsl");
/// `wgsl/matmul_gemv_f8e4m3.wgsl`
pub const MATMUL_GEMV_F8E4M3: &str = include_str!("../wgsl/matmul_gemv_f8e4m3.wgsl");
/// `wgsl/matmul_gemv_f8e5m2.wgsl`
pub const MATMUL_GEMV_F8E5M2: &str = include_str!("../wgsl/matmul_gemv_f8e5m2.wgsl");
/// `wgsl/matmul_gemv_reg.wgsl`
pub const MATMUL_GEMV_REG: &str = include_str!("../wgsl/matmul_gemv_reg.wgsl");
/// `wgsl/matmul_grouped_dw.wgsl`
pub const MATMUL_GROUPED_DW: &str = include_str!("../wgsl/matmul_grouped_dw.wgsl");
/// `wgsl/matmul_grouped_nn.wgsl`
pub const MATMUL_GROUPED_NN: &str = include_str!("../wgsl/matmul_grouped_nn.wgsl");
/// `wgsl/matmul_i8.wgsl`
pub const MATMUL_I8: &str = include_str!("../wgsl/matmul_i8.wgsl");
/// `wgsl/matmul_i8_dyn.wgsl`
pub const MATMUL_I8_DYN: &str = include_str!("../wgsl/matmul_i8_dyn.wgsl");
/// `wgsl/matmul_i8_gemv.wgsl`
pub const MATMUL_I8_GEMV: &str = include_str!("../wgsl/matmul_i8_gemv.wgsl");
/// `wgsl/matmul_i8_gemv_reg.wgsl`
pub const MATMUL_I8_GEMV_REG: &str = include_str!("../wgsl/matmul_i8_gemv_reg.wgsl");
/// `wgsl/matmul_kq_dyn.wgsl`
pub const MATMUL_KQ_DYN: &str = include_str!("../wgsl/matmul_kq_dyn.wgsl");
/// `wgsl/matmul_kq_gemv.wgsl`
pub const MATMUL_KQ_GEMV: &str = include_str!("../wgsl/matmul_kq_gemv.wgsl");
/// `wgsl/matmul_kq_gemv_reg.wgsl`
pub const MATMUL_KQ_GEMV_REG: &str = include_str!("../wgsl/matmul_kq_gemv_reg.wgsl");
/// `wgsl/matmul_mxfp4_gemv.wgsl`
pub const MATMUL_MXFP4_GEMV: &str = include_str!("../wgsl/matmul_mxfp4_gemv.wgsl");
/// `wgsl/matmul_mxfp8_gemv.wgsl`
pub const MATMUL_MXFP8_GEMV: &str = include_str!("../wgsl/matmul_mxfp8_gemv.wgsl");
/// `wgsl/matmul_nvfp4_gemv.wgsl`
pub const MATMUL_NVFP4_GEMV: &str = include_str!("../wgsl/matmul_nvfp4_gemv.wgsl");
/// `wgsl/matmul_q4_dyn.wgsl`
pub const MATMUL_Q4_DYN: &str = include_str!("../wgsl/matmul_q4_dyn.wgsl");
/// `wgsl/matmul_q4_dyn_reg.wgsl`
pub const MATMUL_Q4_DYN_REG: &str = include_str!("../wgsl/matmul_q4_dyn_reg.wgsl");
/// `wgsl/matmul_q4_gemv.wgsl`
pub const MATMUL_Q4_GEMV: &str = include_str!("../wgsl/matmul_q4_gemv.wgsl");
/// `wgsl/matmul_q4_gemv_f4e2m1.wgsl`
pub const MATMUL_Q4_GEMV_F4E2M1: &str = include_str!("../wgsl/matmul_q4_gemv_f4e2m1.wgsl");
/// `wgsl/matmul_q4_gemv_nf4.wgsl`
pub const MATMUL_Q4_GEMV_NF4: &str = include_str!("../wgsl/matmul_q4_gemv_nf4.wgsl");
/// `wgsl/matmul_q4_gemv_reg.wgsl`
pub const MATMUL_Q4_GEMV_REG: &str = include_str!("../wgsl/matmul_q4_gemv_reg.wgsl");
/// `wgsl/matmul_reg.wgsl`
pub const MATMUL_REG: &str = include_str!("../wgsl/matmul_reg.wgsl");
/// `wgsl/matmul_reg2.wgsl`
pub const MATMUL_REG2: &str = include_str!("../wgsl/matmul_reg2.wgsl");
/// `wgsl/matmul_reg3.wgsl`
pub const MATMUL_REG3: &str = include_str!("../wgsl/matmul_reg3.wgsl");
/// `wgsl/matmul_reg3_64.wgsl`
pub const MATMUL_REG3_64: &str = include_str!("../wgsl/matmul_reg3_64.wgsl");
/// `wgsl/matmul_reg3_grouped.wgsl`
pub const MATMUL_REG3_GROUPED: &str = include_str!("../wgsl/matmul_reg3_grouped.wgsl");
/// `wgsl/matmul_reg3_splitk.wgsl`
pub const MATMUL_REG3_SPLITK: &str = include_str!("../wgsl/matmul_reg3_splitk.wgsl");
/// `wgsl/matmul_reg4.wgsl`
pub const MATMUL_REG4: &str = include_str!("../wgsl/matmul_reg4.wgsl");
/// `wgsl/matmul_rows.wgsl`
pub const MATMUL_ROWS: &str = include_str!("../wgsl/matmul_rows.wgsl");
/// `wgsl/matmul_tile.wgsl`
pub const MATMUL_TILE: &str = include_str!("../wgsl/matmul_tile.wgsl");
/// `wgsl/matmul_tile16.wgsl`
pub const MATMUL_TILE16: &str = include_str!("../wgsl/matmul_tile16.wgsl");
/// `wgsl/matmul_tiled.wgsl`
pub const MATMUL_TILED: &str = include_str!("../wgsl/matmul_tiled.wgsl");
/// `wgsl/matmul_w8_gemv.wgsl`
pub const MATMUL_W8_GEMV: &str = include_str!("../wgsl/matmul_w8_gemv.wgsl");
/// `wgsl/max_abs_row.wgsl`
pub const MAX_ABS_ROW: &str = include_str!("../wgsl/max_abs_row.wgsl");
/// `wgsl/max_abs_rows.wgsl`
pub const MAX_ABS_ROWS: &str = include_str!("../wgsl/max_abs_rows.wgsl");
/// `wgsl/maxpool2d.wgsl`
pub const MAXPOOL2D: &str = include_str!("../wgsl/maxpool2d.wgsl");
/// `wgsl/maxpool2d_dx.wgsl`
pub const MAXPOOL2D_DX: &str = include_str!("../wgsl/maxpool2d_dx.wgsl");
/// `wgsl/mhc_maps.wgsl`
pub const MHC_MAPS: &str = include_str!("../wgsl/mhc_maps.wgsl");
/// `wgsl/mhc_maps_bwd.wgsl`
pub const MHC_MAPS_BWD: &str = include_str!("../wgsl/mhc_maps_bwd.wgsl");
/// `wgsl/mhc_mixes.wgsl`
pub const MHC_MIXES: &str = include_str!("../wgsl/mhc_mixes.wgsl");
/// `wgsl/mhc_mixes_bwd_w.wgsl`
pub const MHC_MIXES_BWD_W: &str = include_str!("../wgsl/mhc_mixes_bwd_w.wgsl");
/// `wgsl/mhc_mixes_bwd_x.wgsl`
pub const MHC_MIXES_BWD_X: &str = include_str!("../wgsl/mhc_mixes_bwd_x.wgsl");
/// `wgsl/mhc_mixes_rows.wgsl`
pub const MHC_MIXES_ROWS: &str = include_str!("../wgsl/mhc_mixes_rows.wgsl");
/// `wgsl/mhc_param_grad.wgsl`
pub const MHC_PARAM_GRAD: &str = include_str!("../wgsl/mhc_param_grad.wgsl");
/// `wgsl/mhc_post.wgsl`
pub const MHC_POST: &str = include_str!("../wgsl/mhc_post.wgsl");
/// `wgsl/mhc_post_bwd_maps.wgsl`
pub const MHC_POST_BWD_MAPS: &str = include_str!("../wgsl/mhc_post_bwd_maps.wgsl");
/// `wgsl/mhc_post_bwd_x.wgsl`
pub const MHC_POST_BWD_X: &str = include_str!("../wgsl/mhc_post_bwd_x.wgsl");
/// `wgsl/mhc_pre.wgsl`
pub const MHC_PRE: &str = include_str!("../wgsl/mhc_pre.wgsl");
/// `wgsl/mhc_pre_bwd.wgsl`
pub const MHC_PRE_BWD: &str = include_str!("../wgsl/mhc_pre_bwd.wgsl");
/// `wgsl/mirage_add_masked.wgsl`
pub const MIRAGE_ADD_MASKED: &str = include_str!("../wgsl/mirage_add_masked.wgsl");
/// `wgsl/mirage_argmax_ban_wg.wgsl`
pub const MIRAGE_ARGMAX_BAN_WG: &str = include_str!("../wgsl/mirage_argmax_ban_wg.wgsl");
/// `wgsl/mirage_argmax_wg.wgsl`
pub const MIRAGE_ARGMAX_WG: &str = include_str!("../wgsl/mirage_argmax_wg.wgsl");
/// `wgsl/mirage_attn.wgsl`
pub const MIRAGE_ATTN: &str = include_str!("../wgsl/mirage_attn.wgsl");
/// `wgsl/mirage_attn_apply.wgsl`
pub const MIRAGE_ATTN_APPLY: &str = include_str!("../wgsl/mirage_attn_apply.wgsl");
/// `wgsl/mirage_attn_decode.wgsl`
pub const MIRAGE_ATTN_DECODE: &str = include_str!("../wgsl/mirage_attn_decode.wgsl");
/// `wgsl/mirage_attn_merge.wgsl`
pub const MIRAGE_ATTN_MERGE: &str = include_str!("../wgsl/mirage_attn_merge.wgsl");
/// `wgsl/mirage_attn_scores.wgsl`
pub const MIRAGE_ATTN_SCORES: &str = include_str!("../wgsl/mirage_attn_scores.wgsl");
/// `wgsl/mirage_attn_softmax.wgsl`
pub const MIRAGE_ATTN_SOFTMAX: &str = include_str!("../wgsl/mirage_attn_softmax.wgsl");
/// `wgsl/mirage_attn_step_wg.wgsl`
pub const MIRAGE_ATTN_STEP_WG: &str = include_str!("../wgsl/mirage_attn_step_wg.wgsl");
/// `wgsl/mirage_axpy.wgsl`
pub const MIRAGE_AXPY: &str = include_str!("../wgsl/mirage_axpy.wgsl");
/// `wgsl/mirage_band_cols.wgsl`
pub const MIRAGE_BAND_COLS: &str = include_str!("../wgsl/mirage_band_cols.wgsl");
/// `wgsl/mirage_chan_fma.wgsl`
pub const MIRAGE_CHAN_FMA: &str = include_str!("../wgsl/mirage_chan_fma.wgsl");
/// `wgsl/mirage_conv2d.wgsl`
pub const MIRAGE_CONV2D: &str = include_str!("../wgsl/mirage_conv2d.wgsl");
/// `wgsl/mirage_copy_rows.wgsl`
pub const MIRAGE_COPY_ROWS: &str = include_str!("../wgsl/mirage_copy_rows.wgsl");
/// `wgsl/mirage_cq_gather.wgsl`
pub const MIRAGE_CQ_GATHER: &str = include_str!("../wgsl/mirage_cq_gather.wgsl");
/// `wgsl/mirage_dwconv.wgsl`
pub const MIRAGE_DWCONV: &str = include_str!("../wgsl/mirage_dwconv.wgsl");
/// `wgsl/mirage_embed_lanes.wgsl`
pub const MIRAGE_EMBED_LANES: &str = include_str!("../wgsl/mirage_embed_lanes.wgsl");
/// `wgsl/mirage_engram_gate.wgsl`
pub const MIRAGE_ENGRAM_GATE: &str = include_str!("../wgsl/mirage_engram_gate.wgsl");
/// `wgsl/mirage_engram_rows.wgsl`
pub const MIRAGE_ENGRAM_ROWS: &str = include_str!("../wgsl/mirage_engram_rows.wgsl");
/// `wgsl/mirage_gated_mix.wgsl`
pub const MIRAGE_GATED_MIX: &str = include_str!("../wgsl/mirage_gated_mix.wgsl");
/// `wgsl/mirage_gather_rows.wgsl`
pub const MIRAGE_GATHER_ROWS: &str = include_str!("../wgsl/mirage_gather_rows.wgsl");
/// `wgsl/mirage_grn_apply.wgsl`
pub const MIRAGE_GRN_APPLY: &str = include_str!("../wgsl/mirage_grn_apply.wgsl");
/// `wgsl/mirage_grn_energy.wgsl`
pub const MIRAGE_GRN_ENERGY: &str = include_str!("../wgsl/mirage_grn_energy.wgsl");
/// `wgsl/mirage_grn_scale.wgsl`
pub const MIRAGE_GRN_SCALE: &str = include_str!("../wgsl/mirage_grn_scale.wgsl");
/// `wgsl/mirage_hada_mid.wgsl`
pub const MIRAGE_HADA_MID: &str = include_str!("../wgsl/mirage_hada_mid.wgsl");
/// `wgsl/mirage_hada_mlp_wg.wgsl`
pub const MIRAGE_HADA_MLP_WG: &str = include_str!("../wgsl/mirage_hada_mlp_wg.wgsl");
/// `wgsl/mirage_hconv_band_glu.wgsl`
pub const MIRAGE_HCONV_BAND_GLU: &str = include_str!("../wgsl/mirage_hconv_band_glu.wgsl");
/// `wgsl/mirage_kron_hada.wgsl`
pub const MIRAGE_KRON_HADA: &str = include_str!("../wgsl/mirage_kron_hada.wgsl");
/// `wgsl/mirage_kron_hada_wg.wgsl`
pub const MIRAGE_KRON_HADA_WG: &str = include_str!("../wgsl/mirage_kron_hada_wg.wgsl");
/// `wgsl/mirage_kron_rows.wgsl`
pub const MIRAGE_KRON_ROWS: &str = include_str!("../wgsl/mirage_kron_rows.wgsl");
/// `wgsl/mirage_kron_rows_wg.wgsl`
pub const MIRAGE_KRON_ROWS_WG: &str = include_str!("../wgsl/mirage_kron_rows_wg.wgsl");
/// `wgsl/mirage_lane_mean.wgsl`
pub const MIRAGE_LANE_MEAN: &str = include_str!("../wgsl/mirage_lane_mean.wgsl");
/// `wgsl/mirage_mean_h.wgsl`
pub const MIRAGE_MEAN_H: &str = include_str!("../wgsl/mirage_mean_h.wgsl");
/// `wgsl/mirage_mhc_front_wg.wgsl`
pub const MIRAGE_MHC_FRONT_WG: &str = include_str!("../wgsl/mirage_mhc_front_wg.wgsl");
/// `wgsl/mirage_mhc_maps.wgsl`
pub const MIRAGE_MHC_MAPS: &str = include_str!("../wgsl/mirage_mhc_maps.wgsl");
/// `wgsl/mirage_mhc_mix.wgsl`
pub const MIRAGE_MHC_MIX: &str = include_str!("../wgsl/mirage_mhc_mix.wgsl");
/// `wgsl/mirage_mhc_post.wgsl`
pub const MIRAGE_MHC_POST: &str = include_str!("../wgsl/mirage_mhc_post.wgsl");
/// `wgsl/mirage_pos_inc.wgsl`
pub const MIRAGE_POS_INC: &str = include_str!("../wgsl/mirage_pos_inc.wgsl");
/// `wgsl/mirage_qk_rope.wgsl`
pub const MIRAGE_QK_ROPE: &str = include_str!("../wgsl/mirage_qk_rope.wgsl");
/// `wgsl/mirage_rms_axpy.wgsl`
pub const MIRAGE_RMS_AXPY: &str = include_str!("../wgsl/mirage_rms_axpy.wgsl");
/// `wgsl/mirage_rms_axpy_norm.wgsl`
pub const MIRAGE_RMS_AXPY_NORM: &str = include_str!("../wgsl/mirage_rms_axpy_norm.wgsl");
/// `wgsl/mirage_rms_axpy_norm_wg.wgsl`
pub const MIRAGE_RMS_AXPY_NORM_WG: &str = include_str!("../wgsl/mirage_rms_axpy_norm_wg.wgsl");
/// `wgsl/mirage_rms_rope.wgsl`
pub const MIRAGE_RMS_ROPE: &str = include_str!("../wgsl/mirage_rms_rope.wgsl");
/// `wgsl/mirage_rope2d.wgsl`
pub const MIRAGE_ROPE2D: &str = include_str!("../wgsl/mirage_rope2d.wgsl");
/// `wgsl/mirage_rope_pos.wgsl`
pub const MIRAGE_ROPE_POS: &str = include_str!("../wgsl/mirage_rope_pos.wgsl");
/// `wgsl/mirage_row_write.wgsl`
pub const MIRAGE_ROW_WRITE: &str = include_str!("../wgsl/mirage_row_write.wgsl");
/// `wgsl/mirage_rows_mask.wgsl`
pub const MIRAGE_ROWS_MASK: &str = include_str!("../wgsl/mirage_rows_mask.wgsl");
/// `wgsl/mirage_sigmoid_mul.wgsl`
pub const MIRAGE_SIGMOID_MUL: &str = include_str!("../wgsl/mirage_sigmoid_mul.wgsl");
/// `wgsl/mirage_swiglu_rows.wgsl`
pub const MIRAGE_SWIGLU_ROWS: &str = include_str!("../wgsl/mirage_swiglu_rows.wgsl");
/// `wgsl/mirage_t_act_bwd.wgsl`
pub const MIRAGE_T_ACT_BWD: &str = include_str!("../wgsl/mirage_t_act_bwd.wgsl");
/// `wgsl/mirage_t_attn_delta.wgsl`
pub const MIRAGE_T_ATTN_DELTA: &str = include_str!("../wgsl/mirage_t_attn_delta.wgsl");
/// `wgsl/mirage_t_attn_dkv.wgsl`
pub const MIRAGE_T_ATTN_DKV: &str = include_str!("../wgsl/mirage_t_attn_dkv.wgsl");
/// `wgsl/mirage_t_attn_dq.wgsl`
pub const MIRAGE_T_ATTN_DQ: &str = include_str!("../wgsl/mirage_t_attn_dq.wgsl");
/// `wgsl/mirage_t_attn_fwd.wgsl`
pub const MIRAGE_T_ATTN_FWD: &str = include_str!("../wgsl/mirage_t_attn_fwd.wgsl");
/// `wgsl/mirage_t_band.wgsl`
pub const MIRAGE_T_BAND: &str = include_str!("../wgsl/mirage_t_band.wgsl");
/// `wgsl/mirage_t_band_dw.wgsl`
pub const MIRAGE_T_BAND_DW: &str = include_str!("../wgsl/mirage_t_band_dw.wgsl");
/// `wgsl/mirage_t_band_dx.wgsl`
pub const MIRAGE_T_BAND_DX: &str = include_str!("../wgsl/mirage_t_band_dx.wgsl");
/// `wgsl/mirage_t_bcast_acc.wgsl`
pub const MIRAGE_T_BCAST_ACC: &str = include_str!("../wgsl/mirage_t_bcast_acc.wgsl");
/// `wgsl/mirage_t_bce_dice.wgsl`
pub const MIRAGE_T_BCE_DICE: &str = include_str!("../wgsl/mirage_t_bce_dice.wgsl");
/// `wgsl/mirage_t_bce_dice_bwd.wgsl`
pub const MIRAGE_T_BCE_DICE_BWD: &str = include_str!("../wgsl/mirage_t_bce_dice_bwd.wgsl");
/// `wgsl/mirage_t_ce_bwd.wgsl`
pub const MIRAGE_T_CE_BWD: &str = include_str!("../wgsl/mirage_t_ce_bwd.wgsl");
/// `wgsl/mirage_t_ce_rows.wgsl`
pub const MIRAGE_T_CE_ROWS: &str = include_str!("../wgsl/mirage_t_ce_rows.wgsl");
/// `wgsl/mirage_t_col_red.wgsl`
pub const MIRAGE_T_COL_RED: &str = include_str!("../wgsl/mirage_t_col_red.wgsl");
/// `wgsl/mirage_t_conv_dk.wgsl`
pub const MIRAGE_T_CONV_DK: &str = include_str!("../wgsl/mirage_t_conv_dk.wgsl");
/// `wgsl/mirage_t_conv_dx.wgsl`
pub const MIRAGE_T_CONV_DX: &str = include_str!("../wgsl/mirage_t_conv_dx.wgsl");
/// `wgsl/mirage_t_ctc_dp.wgsl`
pub const MIRAGE_T_CTC_DP: &str = include_str!("../wgsl/mirage_t_ctc_dp.wgsl");
/// `wgsl/mirage_t_ctc_grad.wgsl`
pub const MIRAGE_T_CTC_GRAD: &str = include_str!("../wgsl/mirage_t_ctc_grad.wgsl");
/// `wgsl/mirage_t_ctc_lp.wgsl`
pub const MIRAGE_T_CTC_LP: &str = include_str!("../wgsl/mirage_t_ctc_lp.wgsl");
/// `wgsl/mirage_t_dwconv_dk.wgsl`
pub const MIRAGE_T_DWCONV_DK: &str = include_str!("../wgsl/mirage_t_dwconv_dk.wgsl");
/// `wgsl/mirage_t_dwconv_dx.wgsl`
pub const MIRAGE_T_DWCONV_DX: &str = include_str!("../wgsl/mirage_t_dwconv_dx.wgsl");
/// `wgsl/mirage_t_ew.wgsl`
pub const MIRAGE_T_EW: &str = include_str!("../wgsl/mirage_t_ew.wgsl");
/// `wgsl/mirage_t_focal.wgsl`
pub const MIRAGE_T_FOCAL: &str = include_str!("../wgsl/mirage_t_focal.wgsl");
/// `wgsl/mirage_t_gather_cols.wgsl`
pub const MIRAGE_T_GATHER_COLS: &str = include_str!("../wgsl/mirage_t_gather_cols.wgsl");
/// `wgsl/mirage_t_grn_de.wgsl`
pub const MIRAGE_T_GRN_DE: &str = include_str!("../wgsl/mirage_t_grn_de.wgsl");
/// `wgsl/mirage_t_grn_dy.wgsl`
pub const MIRAGE_T_GRN_DY: &str = include_str!("../wgsl/mirage_t_grn_dy.wgsl");
/// `wgsl/mirage_t_kron_da.wgsl`
pub const MIRAGE_T_KRON_DA: &str = include_str!("../wgsl/mirage_t_kron_da.wgsl");
/// `wgsl/mirage_t_kron_db.wgsl`
pub const MIRAGE_T_KRON_DB: &str = include_str!("../wgsl/mirage_t_kron_db.wgsl");
/// `wgsl/mirage_t_kron_left.wgsl`
pub const MIRAGE_T_KRON_LEFT: &str = include_str!("../wgsl/mirage_t_kron_left.wgsl");
/// `wgsl/mirage_t_kron_right.wgsl`
pub const MIRAGE_T_KRON_RIGHT: &str = include_str!("../wgsl/mirage_t_kron_right.wgsl");
/// `wgsl/mirage_t_l1.wgsl`
pub const MIRAGE_T_L1: &str = include_str!("../wgsl/mirage_t_l1.wgsl");
/// `wgsl/mirage_t_mix.wgsl`
pub const MIRAGE_T_MIX: &str = include_str!("../wgsl/mirage_t_mix.wgsl");
/// `wgsl/mirage_t_mix_dh.wgsl`
pub const MIRAGE_T_MIX_DH: &str = include_str!("../wgsl/mirage_t_mix_dh.wgsl");
/// `wgsl/mirage_t_mix_dx.wgsl`
pub const MIRAGE_T_MIX_DX: &str = include_str!("../wgsl/mirage_t_mix_dx.wgsl");
/// `wgsl/mirage_t_mul_acc.wgsl`
pub const MIRAGE_T_MUL_ACC: &str = include_str!("../wgsl/mirage_t_mul_acc.wgsl");
/// `wgsl/mirage_t_plan.wgsl`
pub const MIRAGE_T_PLAN: &str = include_str!("../wgsl/mirage_t_plan.wgsl");
/// `wgsl/mirage_t_rms_dscale.wgsl`
pub const MIRAGE_T_RMS_DSCALE: &str = include_str!("../wgsl/mirage_t_rms_dscale.wgsl");
/// `wgsl/mirage_t_rms_dx.wgsl`
pub const MIRAGE_T_RMS_DX: &str = include_str!("../wgsl/mirage_t_rms_dx.wgsl");
/// `wgsl/mirage_t_rms_stats.wgsl`
pub const MIRAGE_T_RMS_STATS: &str = include_str!("../wgsl/mirage_t_rms_stats.wgsl");
/// `wgsl/mirage_t_rope.wgsl`
pub const MIRAGE_T_ROPE: &str = include_str!("../wgsl/mirage_t_rope.wgsl");
/// `wgsl/mirage_t_row_red.wgsl`
pub const MIRAGE_T_ROW_RED: &str = include_str!("../wgsl/mirage_t_row_red.wgsl");
/// `wgsl/mirage_t_sinkhorn.wgsl`
pub const MIRAGE_T_SINKHORN: &str = include_str!("../wgsl/mirage_t_sinkhorn.wgsl");
/// `wgsl/mirage_t_sinkhorn_bwd.wgsl`
pub const MIRAGE_T_SINKHORN_BWD: &str = include_str!("../wgsl/mirage_t_sinkhorn_bwd.wgsl");
/// `wgsl/mirage_t_softmax.wgsl`
pub const MIRAGE_T_SOFTMAX: &str = include_str!("../wgsl/mirage_t_softmax.wgsl");
/// `wgsl/mirage_t_softmax_bwd.wgsl`
pub const MIRAGE_T_SOFTMAX_BWD: &str = include_str!("../wgsl/mirage_t_softmax_bwd.wgsl");
/// `wgsl/mirage_t_span.wgsl`
pub const MIRAGE_T_SPAN: &str = include_str!("../wgsl/mirage_t_span.wgsl");
/// `wgsl/mirage_t_sum.wgsl`
pub const MIRAGE_T_SUM: &str = include_str!("../wgsl/mirage_t_sum.wgsl");
/// `wgsl/mirage_t_taps.wgsl`
pub const MIRAGE_T_TAPS: &str = include_str!("../wgsl/mirage_t_taps.wgsl");
/// `wgsl/mirage_t_taps_dt.wgsl`
pub const MIRAGE_T_TAPS_DT: &str = include_str!("../wgsl/mirage_t_taps_dt.wgsl");
/// `wgsl/mirage_t_taps_dx.wgsl`
pub const MIRAGE_T_TAPS_DX: &str = include_str!("../wgsl/mirage_t_taps_dx.wgsl");
/// `wgsl/mirage_taps.wgsl`
pub const MIRAGE_TAPS: &str = include_str!("../wgsl/mirage_taps.wgsl");
/// `wgsl/mirage_tok_at.wgsl`
pub const MIRAGE_TOK_AT: &str = include_str!("../wgsl/mirage_tok_at.wgsl");
/// `wgsl/mirage_tok_put.wgsl`
pub const MIRAGE_TOK_PUT: &str = include_str!("../wgsl/mirage_tok_put.wgsl");
/// `wgsl/mirage_upsample2.wgsl`
pub const MIRAGE_UPSAMPLE2: &str = include_str!("../wgsl/mirage_upsample2.wgsl");
/// `wgsl/mla_bwd_dk_pass.wgsl`
pub const MLA_BWD_DK_PASS: &str = include_str!("../wgsl/mla_bwd_dk_pass.wgsl");
/// `wgsl/mla_bwd_dk_rope.wgsl`
pub const MLA_BWD_DK_ROPE: &str = include_str!("../wgsl/mla_bwd_dk_rope.wgsl");
/// `wgsl/mla_bwd_dq_pass.wgsl`
pub const MLA_BWD_DQ_PASS: &str = include_str!("../wgsl/mla_bwd_dq_pass.wgsl");
/// `wgsl/mla_bwd_dq_rope.wgsl`
pub const MLA_BWD_DQ_ROPE: &str = include_str!("../wgsl/mla_bwd_dq_rope.wgsl");
/// `wgsl/mla_index_scores.wgsl`
pub const MLA_INDEX_SCORES: &str = include_str!("../wgsl/mla_index_scores.wgsl");
/// `wgsl/mla_scores.wgsl`
pub const MLA_SCORES: &str = include_str!("../wgsl/mla_scores.wgsl");
/// `wgsl/modulate_rows.wgsl`
pub const MODULATE_ROWS: &str = include_str!("../wgsl/modulate_rows.wgsl");
/// `wgsl/moe_ep_offsets.wgsl`
pub const MOE_EP_OFFSETS: &str = include_str!("../wgsl/moe_ep_offsets.wgsl");
/// `wgsl/moe_ep_regroup.wgsl`
pub const MOE_EP_REGROUP: &str = include_str!("../wgsl/moe_ep_regroup.wgsl");
/// `wgsl/moe_group_combine.wgsl`
pub const MOE_GROUP_COMBINE: &str = include_str!("../wgsl/moe_group_combine.wgsl");
/// `wgsl/moe_group_counts.wgsl`
pub const MOE_GROUP_COUNTS: &str = include_str!("../wgsl/moe_group_counts.wgsl");
/// `wgsl/moe_group_dexp.wgsl`
pub const MOE_GROUP_DEXP: &str = include_str!("../wgsl/moe_group_dexp.wgsl");
/// `wgsl/moe_group_dgate.wgsl`
pub const MOE_GROUP_DGATE: &str = include_str!("../wgsl/moe_group_dgate.wgsl");
/// `wgsl/moe_group_dx_sum.wgsl`
pub const MOE_GROUP_DX_SUM: &str = include_str!("../wgsl/moe_group_dx_sum.wgsl");
/// `wgsl/moe_group_perm_emit.wgsl`
pub const MOE_GROUP_PERM_EMIT: &str = include_str!("../wgsl/moe_group_perm_emit.wgsl");
/// `wgsl/moe_group_scale_rows.wgsl`
pub const MOE_GROUP_SCALE_ROWS: &str = include_str!("../wgsl/moe_group_scale_rows.wgsl");
/// `wgsl/moe_i8_gemv_gather.wgsl`
pub const MOE_I8_GEMV_GATHER: &str = include_str!("../wgsl/moe_i8_gemv_gather.wgsl");
/// `wgsl/moe_i8_grouped.wgsl`
pub const MOE_I8_GROUPED: &str = include_str!("../wgsl/moe_i8_grouped.wgsl");
/// `wgsl/moe_kq_gemv_gather.wgsl`
pub const MOE_KQ_GEMV_GATHER: &str = include_str!("../wgsl/moe_kq_gemv_gather.wgsl");
/// `wgsl/moe_kq_grouped.wgsl`
pub const MOE_KQ_GROUPED: &str = include_str!("../wgsl/moe_kq_grouped.wgsl");
/// `wgsl/moe_linear_gated.wgsl`
pub const MOE_LINEAR_GATED: &str = include_str!("../wgsl/moe_linear_gated.wgsl");
/// `wgsl/moe_linear_gated_dw.wgsl`
pub const MOE_LINEAR_GATED_DW: &str = include_str!("../wgsl/moe_linear_gated_dw.wgsl");
/// `wgsl/moe_linear_gated_dx.wgsl`
pub const MOE_LINEAR_GATED_DX: &str = include_str!("../wgsl/moe_linear_gated_dx.wgsl");
/// `wgsl/moe_linear_gated_gemv.wgsl`
pub const MOE_LINEAR_GATED_GEMV: &str = include_str!("../wgsl/moe_linear_gated_gemv.wgsl");
/// `wgsl/moe_linear_gated_i8.wgsl`
pub const MOE_LINEAR_GATED_I8: &str = include_str!("../wgsl/moe_linear_gated_i8.wgsl");
/// `wgsl/moe_linear_gated_kq.wgsl`
pub const MOE_LINEAR_GATED_KQ: &str = include_str!("../wgsl/moe_linear_gated_kq.wgsl");
/// `wgsl/moe_linear_gated_q4.wgsl`
pub const MOE_LINEAR_GATED_Q4: &str = include_str!("../wgsl/moe_linear_gated_q4.wgsl");
/// `wgsl/moe_mxfp8_dx_gather.wgsl`
pub const MOE_MXFP8_DX_GATHER: &str = include_str!("../wgsl/moe_mxfp8_dx_gather.wgsl");
/// `wgsl/moe_mxfp8_dx_grouped.wgsl`
pub const MOE_MXFP8_DX_GROUPED: &str = include_str!("../wgsl/moe_mxfp8_dx_grouped.wgsl");
/// `wgsl/moe_mxfp8_gemv_gather.wgsl`
pub const MOE_MXFP8_GEMV_GATHER: &str = include_str!("../wgsl/moe_mxfp8_gemv_gather.wgsl");
/// `wgsl/moe_mxfp8_grouped.wgsl`
pub const MOE_MXFP8_GROUPED: &str = include_str!("../wgsl/moe_mxfp8_grouped.wgsl");
/// `wgsl/moe_nvfp4_dx_gather.wgsl`
pub const MOE_NVFP4_DX_GATHER: &str = include_str!("../wgsl/moe_nvfp4_dx_gather.wgsl");
/// `wgsl/moe_nvfp4_dx_grouped.wgsl`
pub const MOE_NVFP4_DX_GROUPED: &str = include_str!("../wgsl/moe_nvfp4_dx_grouped.wgsl");
/// `wgsl/moe_nvfp4_gemv_gather.wgsl`
pub const MOE_NVFP4_GEMV_GATHER: &str = include_str!("../wgsl/moe_nvfp4_gemv_gather.wgsl");
/// `wgsl/moe_nvfp4_grouped.wgsl`
pub const MOE_NVFP4_GROUPED: &str = include_str!("../wgsl/moe_nvfp4_grouped.wgsl");
/// `wgsl/moe_route_count.wgsl`
pub const MOE_ROUTE_COUNT: &str = include_str!("../wgsl/moe_route_count.wgsl");
/// `wgsl/moe_route_count_serial.wgsl`
pub const MOE_ROUTE_COUNT_SERIAL: &str = include_str!("../wgsl/moe_route_count_serial.wgsl");
/// `wgsl/moe_route_emit.wgsl`
pub const MOE_ROUTE_EMIT: &str = include_str!("../wgsl/moe_route_emit.wgsl");
/// `wgsl/moe_route_emit_serial.wgsl`
pub const MOE_ROUTE_EMIT_SERIAL: &str = include_str!("../wgsl/moe_route_emit_serial.wgsl");
/// `wgsl/moe_route_scan.wgsl`
pub const MOE_ROUTE_SCAN: &str = include_str!("../wgsl/moe_route_scan.wgsl");
/// `wgsl/moe_router_topk.wgsl`
pub const MOE_ROUTER_TOPK: &str = include_str!("../wgsl/moe_router_topk.wgsl");
/// `wgsl/moe_scatter_scaled_add.wgsl`
pub const MOE_SCATTER_SCALED_ADD: &str = include_str!("../wgsl/moe_scatter_scaled_add.wgsl");
/// `wgsl/moe_slot_combine.wgsl`
pub const MOE_SLOT_COMBINE: &str = include_str!("../wgsl/moe_slot_combine.wgsl");
/// `wgsl/moe_swiglu_quant.wgsl`
pub const MOE_SWIGLU_QUANT: &str = include_str!("../wgsl/moe_swiglu_quant.wgsl");
/// `wgsl/mse_grad.wgsl`
pub const MSE_GRAD: &str = include_str!("../wgsl/mse_grad.wgsl");
/// `wgsl/mse_grad_w.wgsl`
pub const MSE_GRAD_W: &str = include_str!("../wgsl/mse_grad_w.wgsl");
/// `wgsl/mse_value.wgsl`
pub const MSE_VALUE: &str = include_str!("../wgsl/mse_value.wgsl");
/// `wgsl/mse_value_w.wgsl`
pub const MSE_VALUE_W: &str = include_str!("../wgsl/mse_value_w.wgsl");
/// `wgsl/mul.wgsl`
pub const MUL: &str = include_str!("../wgsl/mul.wgsl");
/// `wgsl/mvs_filter.wgsl`, after `wgsl/lib/{camera,mvs}.wgsl`
pub const MVS_FILTER: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/mvs.wgsl"),
    include_str!("../wgsl/mvs_filter.wgsl"),
);
/// `wgsl/mvs_fuse_acc.wgsl`, after `wgsl/lib/{camera,mvs}.wgsl`
pub const MVS_FUSE_ACC: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/mvs.wgsl"),
    include_str!("../wgsl/mvs_fuse_acc.wgsl"),
);
/// `wgsl/mvs_fuse_out.wgsl`, after `wgsl/lib/{camera,mvs}.wgsl`
pub const MVS_FUSE_OUT: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/mvs.wgsl"),
    include_str!("../wgsl/mvs_fuse_out.wgsl"),
);
/// `wgsl/mvs_pm.wgsl`, after `wgsl/lib/{camera,mvs}.wgsl`
pub const MVS_PM: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/mvs.wgsl"),
    include_str!("../wgsl/mvs_pm.wgsl"),
);
/// `wgsl/mvs_prepare.wgsl`
pub const MVS_PREPARE: &str = include_str!("../wgsl/mvs_prepare.wgsl");
/// `wgsl/mvs_quad.wgsl`
pub const MVS_QUAD: &str = include_str!("../wgsl/mvs_quad.wgsl");
/// `wgsl/mvs_rays.wgsl`, after `wgsl/lib/{camera}.wgsl`
pub const MVS_RAYS: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/mvs_rays.wgsl"),
);
/// `wgsl/mvs_upsample.wgsl`, after `wgsl/lib/{camera,mvs}.wgsl`
pub const MVS_UPSAMPLE: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/mvs.wgsl"),
    include_str!("../wgsl/mvs_upsample.wgsl"),
);
/// `wgsl/na3d_attn.wgsl`
pub const NA3D_ATTN: &str = include_str!("../wgsl/na3d_attn.wgsl");
/// `wgsl/nchw_nlc.wgsl`
pub const NCHW_NLC: &str = include_str!("../wgsl/nchw_nlc.wgsl");
/// `wgsl/nchw_nlc_at.wgsl`
pub const NCHW_NLC_AT: &str = include_str!("../wgsl/nchw_nlc_at.wgsl");
/// `wgsl/ncl_len_mask.wgsl`
pub const NCL_LEN_MASK: &str = include_str!("../wgsl/ncl_len_mask.wgsl");
/// `wgsl/neuro_elig.wgsl`
pub const NEURO_ELIG: &str = include_str!("../wgsl/neuro_elig.wgsl");
/// `wgsl/neuro_learn.wgsl`
pub const NEURO_LEARN: &str = include_str!("../wgsl/neuro_learn.wgsl");
/// `wgsl/neuro_modulate.wgsl`
pub const NEURO_MODULATE: &str = include_str!("../wgsl/neuro_modulate.wgsl");
/// `wgsl/neuro_trace.wgsl`
pub const NEURO_TRACE: &str = include_str!("../wgsl/neuro_trace.wgsl");
/// `wgsl/nlc_bias_nchw.wgsl`
pub const NLC_BIAS_NCHW: &str = include_str!("../wgsl/nlc_bias_nchw.wgsl");
/// `wgsl/nlc_nchw.wgsl`
pub const NLC_NCHW: &str = include_str!("../wgsl/nlc_nchw.wgsl");
/// `wgsl/nlc_nchw_at.wgsl`
pub const NLC_NCHW_AT: &str = include_str!("../wgsl/nlc_nchw_at.wgsl");
/// `wgsl/nucleus_cut.wgsl`
pub const NUCLEUS_CUT: &str = include_str!("../wgsl/nucleus_cut.wgsl");
/// `wgsl/nucleus_part.wgsl`
pub const NUCLEUS_PART: &str = include_str!("../wgsl/nucleus_part.wgsl");
/// `wgsl/nucleus_step.wgsl`
pub const NUCLEUS_STEP: &str = include_str!("../wgsl/nucleus_step.wgsl");
/// `wgsl/pack_bf16.wgsl`
pub const PACK_BF16: &str = include_str!("../wgsl/pack_bf16.wgsl");
/// `wgsl/pack_bf16_at.wgsl`
pub const PACK_BF16_AT: &str = include_str!("../wgsl/pack_bf16_at.wgsl");
/// `wgsl/pack_fp8_rows.wgsl`
pub const PACK_FP8_ROWS: &str = include_str!("../wgsl/pack_fp8_rows.wgsl");
/// `wgsl/pack_qkv.wgsl`
pub const PACK_QKV: &str = include_str!("../wgsl/pack_qkv.wgsl");
/// `wgsl/pad1d_edge.wgsl`
pub const PAD1D_EDGE: &str = include_str!("../wgsl/pad1d_edge.wgsl");
/// `wgsl/pad1d_edge_lens.wgsl`
pub const PAD1D_EDGE_LENS: &str = include_str!("../wgsl/pad1d_edge_lens.wgsl");
/// `wgsl/pad2d.wgsl`
pub const PAD2D: &str = include_str!("../wgsl/pad2d.wgsl");
/// `wgsl/pad2d_reflect.wgsl`
pub const PAD2D_REFLECT: &str = include_str!("../wgsl/pad2d_reflect.wgsl");
/// `wgsl/paged_decode_apply.wgsl`
pub const PAGED_DECODE_APPLY: &str = include_str!("../wgsl/paged_decode_apply.wgsl");
/// `wgsl/paged_decode_apply_batched.wgsl`
pub const PAGED_DECODE_APPLY_BATCHED: &str = include_str!("../wgsl/paged_decode_apply_batched.wgsl");
/// `wgsl/paged_decode_apply_i8_batched.wgsl`
pub const PAGED_DECODE_APPLY_I8_BATCHED: &str = include_str!("../wgsl/paged_decode_apply_i8_batched.wgsl");
/// `wgsl/paged_decode_scores.wgsl`
pub const PAGED_DECODE_SCORES: &str = include_str!("../wgsl/paged_decode_scores.wgsl");
/// `wgsl/paged_decode_scores_batched.wgsl`
pub const PAGED_DECODE_SCORES_BATCHED: &str = include_str!("../wgsl/paged_decode_scores_batched.wgsl");
/// `wgsl/paged_decode_scores_i8_batched.wgsl`
pub const PAGED_DECODE_SCORES_I8_BATCHED: &str = include_str!("../wgsl/paged_decode_scores_i8_batched.wgsl");
/// `wgsl/paged_decode_scores_wg.wgsl`
pub const PAGED_DECODE_SCORES_WG: &str = include_str!("../wgsl/paged_decode_scores_wg.wgsl");
/// `wgsl/paged_flash_decode.wgsl`
pub const PAGED_FLASH_DECODE: &str = include_str!("../wgsl/paged_flash_decode.wgsl");
/// `wgsl/paged_flash_decode_gqa.wgsl`
pub const PAGED_FLASH_DECODE_GQA: &str = include_str!("../wgsl/paged_flash_decode_gqa.wgsl");
/// `wgsl/paged_flash_decode_gqa_combine.wgsl`
pub const PAGED_FLASH_DECODE_GQA_COMBINE: &str = include_str!("../wgsl/paged_flash_decode_gqa_combine.wgsl");
/// `wgsl/paged_flash_decode_i8.wgsl`
pub const PAGED_FLASH_DECODE_I8: &str = include_str!("../wgsl/paged_flash_decode_i8.wgsl");
/// `wgsl/paged_flash_prefill.wgsl`
pub const PAGED_FLASH_PREFILL: &str = include_str!("../wgsl/paged_flash_prefill.wgsl");
/// `wgsl/paged_flash_prefill_hd256.wgsl`
pub const PAGED_FLASH_PREFILL_HD256: &str = include_str!("../wgsl/paged_flash_prefill_hd256.wgsl");
/// `wgsl/paged_flash_prefill_i8.wgsl`
pub const PAGED_FLASH_PREFILL_I8: &str = include_str!("../wgsl/paged_flash_prefill_i8.wgsl");
/// `wgsl/paged_kv_append.wgsl`
pub const PAGED_KV_APPEND: &str = include_str!("../wgsl/paged_kv_append.wgsl");
/// `wgsl/paged_kv_append_batched.wgsl`
pub const PAGED_KV_APPEND_BATCHED: &str = include_str!("../wgsl/paged_kv_append_batched.wgsl");
/// `wgsl/paged_kv_append_batched_word.wgsl`
pub const PAGED_KV_APPEND_BATCHED_WORD: &str = include_str!("../wgsl/paged_kv_append_batched_word.wgsl");
/// `wgsl/paged_kv_append_fp8_clipped_batched.wgsl`
pub const PAGED_KV_APPEND_FP8_CLIPPED_BATCHED: &str = include_str!("../wgsl/paged_kv_append_fp8_clipped_batched.wgsl");
/// `wgsl/paged_kv_append_i8_clipped_batched.wgsl`
pub const PAGED_KV_APPEND_I8_CLIPPED_BATCHED: &str = include_str!("../wgsl/paged_kv_append_i8_clipped_batched.wgsl");
/// `wgsl/paged_sparse_attn.wgsl`
pub const PAGED_SPARSE_ATTN: &str = include_str!("../wgsl/paged_sparse_attn.wgsl");
/// `wgsl/paged_sparse_flash_decode.wgsl`
pub const PAGED_SPARSE_FLASH_DECODE: &str = include_str!("../wgsl/paged_sparse_flash_decode.wgsl");
/// `wgsl/paged_sparse_flash_gqa.wgsl`
pub const PAGED_SPARSE_FLASH_GQA: &str = include_str!("../wgsl/paged_sparse_flash_gqa.wgsl");
/// `wgsl/paged_sparse_flash_gqa_i8.wgsl`
pub const PAGED_SPARSE_FLASH_GQA_I8: &str = include_str!("../wgsl/paged_sparse_flash_gqa_i8.wgsl");
/// `wgsl/paged_sparse_flash_rows_i8.wgsl`
pub const PAGED_SPARSE_FLASH_ROWS_I8: &str = include_str!("../wgsl/paged_sparse_flash_rows_i8.wgsl");
/// `wgsl/pexp_nll_grad.wgsl`
pub const PEXP_NLL_GRAD: &str = include_str!("../wgsl/pexp_nll_grad.wgsl");
/// `wgsl/pexp_nll_value.wgsl`
pub const PEXP_NLL_VALUE: &str = include_str!("../wgsl/pexp_nll_value.wgsl");
/// `wgsl/pinball_grad_w.wgsl`
pub const PINBALL_GRAD_W: &str = include_str!("../wgsl/pinball_grad_w.wgsl");
/// `wgsl/pinball_value_w.wgsl`
pub const PINBALL_VALUE_W: &str = include_str!("../wgsl/pinball_value_w.wgsl");
/// `wgsl/pixel_shuffle.wgsl`
pub const PIXEL_SHUFFLE: &str = include_str!("../wgsl/pixel_shuffle.wgsl");
/// `wgsl/pixel_shuffle3d_cl.wgsl`
pub const PIXEL_SHUFFLE3D_CL: &str = include_str!("../wgsl/pixel_shuffle3d_cl.wgsl");
/// `wgsl/pixel_shuffle_dx.wgsl`
pub const PIXEL_SHUFFLE_DX: &str = include_str!("../wgsl/pixel_shuffle_dx.wgsl");
/// `wgsl/pool_rows_gather2.wgsl`
pub const POOL_ROWS_GATHER2: &str = include_str!("../wgsl/pool_rows_gather2.wgsl");
/// `wgsl/pool_rows_scatter2.wgsl`
pub const POOL_ROWS_SCATTER2: &str = include_str!("../wgsl/pool_rows_scatter2.wgsl");
/// `wgsl/pool_rows_scatter2_bf16.wgsl`
pub const POOL_ROWS_SCATTER2_BF16: &str = include_str!("../wgsl/pool_rows_scatter2_bf16.wgsl");
/// `wgsl/pos_add.wgsl`
pub const POS_ADD: &str = include_str!("../wgsl/pos_add.wgsl");
/// `wgsl/pos_bwd.wgsl`
pub const POS_BWD: &str = include_str!("../wgsl/pos_bwd.wgsl");
/// `wgsl/prelu.wgsl`
pub const PRELU: &str = include_str!("../wgsl/prelu.wgsl");
/// `wgsl/prelu_bwd.wgsl`
pub const PRELU_BWD: &str = include_str!("../wgsl/prelu_bwd.wgsl");
/// `wgsl/prelu_bwd_wg.wgsl`
pub const PRELU_BWD_WG: &str = include_str!("../wgsl/prelu_bwd_wg.wgsl");
/// `wgsl/qknorm_rope_append_fused.wgsl`
pub const QKNORM_ROPE_APPEND_FUSED: &str = include_str!("../wgsl/qknorm_rope_append_fused.wgsl");
/// `wgsl/qknorm_rope_at_fused.wgsl`
pub const QKNORM_ROPE_AT_FUSED: &str = include_str!("../wgsl/qknorm_rope_at_fused.wgsl");
/// `wgsl/qknorm_rope_base_fused.wgsl`
pub const QKNORM_ROPE_BASE_FUSED: &str = include_str!("../wgsl/qknorm_rope_base_fused.wgsl");
/// `wgsl/qknorm_rope_fused.wgsl`
pub const QKNORM_ROPE_FUSED: &str = include_str!("../wgsl/qknorm_rope_fused.wgsl");
/// `wgsl/qsa_pool_keys.wgsl`
pub const QSA_POOL_KEYS: &str = include_str!("../wgsl/qsa_pool_keys.wgsl");
/// `wgsl/qsa_selection_rows.wgsl`
pub const QSA_SELECTION_ROWS: &str = include_str!("../wgsl/qsa_selection_rows.wgsl");
/// `wgsl/quant_group_sum.wgsl`
pub const QUANT_GROUP_SUM: &str = include_str!("../wgsl/quant_group_sum.wgsl");
/// `wgsl/quant_pack.wgsl`
pub const QUANT_PACK: &str = include_str!("../wgsl/quant_pack.wgsl");
/// `wgsl/quant_residual_pack.wgsl`
pub const QUANT_RESIDUAL_PACK: &str = include_str!("../wgsl/quant_residual_pack.wgsl");
/// `wgsl/quick_gelu.wgsl`
pub const QUICK_GELU: &str = include_str!("../wgsl/quick_gelu.wgsl");
/// `wgsl/quick_gelu_bwd.wgsl`
pub const QUICK_GELU_BWD: &str = include_str!("../wgsl/quick_gelu_bwd.wgsl");
/// `wgsl/rdft_analysis.wgsl`
pub const RDFT_ANALYSIS: &str = include_str!("../wgsl/rdft_analysis.wgsl");
/// `wgsl/rdft_synth.wgsl`
pub const RDFT_SYNTH: &str = include_str!("../wgsl/rdft_synth.wgsl");
/// `wgsl/region_copy.wgsl`
pub const REGION_COPY: &str = include_str!("../wgsl/region_copy.wgsl");
/// `wgsl/rel_shift.wgsl`
pub const REL_SHIFT: &str = include_str!("../wgsl/rel_shift.wgsl");
/// `wgsl/rel_shift_bwd.wgsl`
pub const REL_SHIFT_BWD: &str = include_str!("../wgsl/rel_shift_bwd.wgsl");
/// `wgsl/relu6.wgsl`
pub const RELU6: &str = include_str!("../wgsl/relu6.wgsl");
/// `wgsl/relu6_bwd.wgsl`
pub const RELU6_BWD: &str = include_str!("../wgsl/relu6_bwd.wgsl");
/// `wgsl/relu_inplace.wgsl`
pub const RELU_INPLACE: &str = include_str!("../wgsl/relu_inplace.wgsl");
/// `wgsl/resize_bicubic.wgsl`
pub const RESIZE_BICUBIC: &str = include_str!("../wgsl/resize_bicubic.wgsl");
/// `wgsl/resize_bicubic_dx.wgsl`
pub const RESIZE_BICUBIC_DX: &str = include_str!("../wgsl/resize_bicubic_dx.wgsl");
/// `wgsl/resize_bilinear.wgsl`
pub const RESIZE_BILINEAR: &str = include_str!("../wgsl/resize_bilinear.wgsl");
/// `wgsl/resize_bilinear_dx.wgsl`
pub const RESIZE_BILINEAR_DX: &str = include_str!("../wgsl/resize_bilinear_dx.wgsl");
/// `wgsl/resize_nearest.wgsl`
pub const RESIZE_NEAREST: &str = include_str!("../wgsl/resize_nearest.wgsl");
/// `wgsl/resize_nearest_dx.wgsl`
pub const RESIZE_NEAREST_DX: &str = include_str!("../wgsl/resize_nearest_dx.wgsl");
/// `wgsl/rms_inv.wgsl`
pub const RMS_INV: &str = include_str!("../wgsl/rms_inv.wgsl");
/// `wgsl/rmsnorm.wgsl`
pub const RMSNORM: &str = include_str!("../wgsl/rmsnorm.wgsl");
/// `wgsl/rmsnorm_dw.wgsl`
pub const RMSNORM_DW: &str = include_str!("../wgsl/rmsnorm_dw.wgsl");
/// `wgsl/rmsnorm_dw_part.wgsl`
pub const RMSNORM_DW_PART: &str = include_str!("../wgsl/rmsnorm_dw_part.wgsl");
/// `wgsl/rmsnorm_dw_sum.wgsl`
pub const RMSNORM_DW_SUM: &str = include_str!("../wgsl/rmsnorm_dw_sum.wgsl");
/// `wgsl/rmsnorm_dx.wgsl`
pub const RMSNORM_DX: &str = include_str!("../wgsl/rmsnorm_dx.wgsl");
/// `wgsl/rmsnorm_dx_rows.wgsl`
pub const RMSNORM_DX_ROWS: &str = include_str!("../wgsl/rmsnorm_dx_rows.wgsl");
/// `wgsl/rmsnorm_nogain.wgsl`
pub const RMSNORM_NOGAIN: &str = include_str!("../wgsl/rmsnorm_nogain.wgsl");
/// `wgsl/rmsnorm_nogain_dx.wgsl`
pub const RMSNORM_NOGAIN_DX: &str = include_str!("../wgsl/rmsnorm_nogain_dx.wgsl");
/// `wgsl/rmsnorm_quant_fused.wgsl`
pub const RMSNORM_QUANT_FUSED: &str = include_str!("../wgsl/rmsnorm_quant_fused.wgsl");
/// `wgsl/rmsnorm_rows.wgsl`
pub const RMSNORM_ROWS: &str = include_str!("../wgsl/rmsnorm_rows.wgsl");
/// `wgsl/rmsnorm_rows_wg.wgsl`
pub const RMSNORM_ROWS_WG: &str = include_str!("../wgsl/rmsnorm_rows_wg.wgsl");
/// `wgsl/rmsnorm_streams.wgsl`
pub const RMSNORM_STREAMS: &str = include_str!("../wgsl/rmsnorm_streams.wgsl");
/// `wgsl/rmsnorm_streams_bwd.wgsl`
pub const RMSNORM_STREAMS_BWD: &str = include_str!("../wgsl/rmsnorm_streams_bwd.wgsl");
/// `wgsl/roof_dp4a.wgsl`
pub const ROOF_DP4A: &str = include_str!("../wgsl/roof_dp4a.wgsl");
/// `wgsl/roof_fma.wgsl`
pub const ROOF_FMA: &str = include_str!("../wgsl/roof_fma.wgsl");
/// `wgsl/rope.wgsl`
pub const ROPE: &str = include_str!("../wgsl/rope.wgsl");
/// `wgsl/rope2d.wgsl`
pub const ROPE2D: &str = include_str!("../wgsl/rope2d.wgsl");
/// `wgsl/rope2d_pairs.wgsl`
pub const ROPE2D_PAIRS: &str = include_str!("../wgsl/rope2d_pairs.wgsl");
/// `wgsl/rope2d_partial.wgsl`
pub const ROPE2D_PARTIAL: &str = include_str!("../wgsl/rope2d_partial.wgsl");
/// `wgsl/rope_at.wgsl`
pub const ROPE_AT: &str = include_str!("../wgsl/rope_at.wgsl");
/// `wgsl/rope_base.wgsl`
pub const ROPE_BASE: &str = include_str!("../wgsl/rope_base.wgsl");
/// `wgsl/rope_base_bwd.wgsl`
pub const ROPE_BASE_BWD: &str = include_str!("../wgsl/rope_base_bwd.wgsl");
/// `wgsl/rope_base_yarn.wgsl`
pub const ROPE_BASE_YARN: &str = include_str!("../wgsl/rope_base_yarn.wgsl");
/// `wgsl/rope_base_yarn_bwd.wgsl`
pub const ROPE_BASE_YARN_BWD: &str = include_str!("../wgsl/rope_base_yarn_bwd.wgsl");
/// `wgsl/rope_interleave_table.wgsl`
pub const ROPE_INTERLEAVE_TABLE: &str = include_str!("../wgsl/rope_interleave_table.wgsl");
/// `wgsl/rope_neox.wgsl`
pub const ROPE_NEOX: &str = include_str!("../wgsl/rope_neox.wgsl");
/// `wgsl/rope_paged.wgsl`
pub const ROPE_PAGED: &str = include_str!("../wgsl/rope_paged.wgsl");
/// `wgsl/rope_paged_yarn.wgsl`
pub const ROPE_PAGED_YARN: &str = include_str!("../wgsl/rope_paged_yarn.wgsl");
/// `wgsl/rope_pairs_at.wgsl`
pub const ROPE_PAIRS_AT: &str = include_str!("../wgsl/rope_pairs_at.wgsl");
/// `wgsl/rope_partial.wgsl`
pub const ROPE_PARTIAL: &str = include_str!("../wgsl/rope_partial.wgsl");
/// `wgsl/rope_partial_at.wgsl`
pub const ROPE_PARTIAL_AT: &str = include_str!("../wgsl/rope_partial_at.wgsl");
/// `wgsl/rope_partial_bwd.wgsl`
pub const ROPE_PARTIAL_BWD: &str = include_str!("../wgsl/rope_partial_bwd.wgsl");
/// `wgsl/rope_pos.wgsl`
pub const ROPE_POS: &str = include_str!("../wgsl/rope_pos.wgsl");
/// `wgsl/rope_sub.wgsl`
pub const ROPE_SUB: &str = include_str!("../wgsl/rope_sub.wgsl");
/// `wgsl/rope_train.wgsl`
pub const ROPE_TRAIN: &str = include_str!("../wgsl/rope_train.wgsl");
/// `wgsl/rope_train_bwd.wgsl`
pub const ROPE_TRAIN_BWD: &str = include_str!("../wgsl/rope_train_bwd.wgsl");
/// `wgsl/router_bwd.wgsl`
pub const ROUTER_BWD: &str = include_str!("../wgsl/router_bwd.wgsl");
/// `wgsl/router_bwd_sigmoid.wgsl`
pub const ROUTER_BWD_SIGMOID: &str = include_str!("../wgsl/router_bwd_sigmoid.wgsl");
/// `wgsl/router_gate.wgsl`
pub const ROUTER_GATE: &str = include_str!("../wgsl/router_gate.wgsl");
/// `wgsl/router_gate_replay.wgsl`
pub const ROUTER_GATE_REPLAY: &str = include_str!("../wgsl/router_gate_replay.wgsl");
/// `wgsl/router_gate_sigmoid.wgsl`
pub const ROUTER_GATE_SIGMOID: &str = include_str!("../wgsl/router_gate_sigmoid.wgsl");
/// `wgsl/router_gate_sigmoid_rows.wgsl`
pub const ROUTER_GATE_SIGMOID_ROWS: &str = include_str!("../wgsl/router_gate_sigmoid_rows.wgsl");
/// `wgsl/router_gate_train.wgsl`
pub const ROUTER_GATE_TRAIN: &str = include_str!("../wgsl/router_gate_train.wgsl");
/// `wgsl/router_topk_compact.wgsl`
pub const ROUTER_TOPK_COMPACT: &str = include_str!("../wgsl/router_topk_compact.wgsl");
/// `wgsl/row_dot.wgsl`
pub const ROW_DOT: &str = include_str!("../wgsl/row_dot.wgsl");
/// `wgsl/row_scatter.wgsl`
pub const ROW_SCATTER: &str = include_str!("../wgsl/row_scatter.wgsl");
/// `wgsl/rows_gather_sum3.wgsl`
pub const ROWS_GATHER_SUM3: &str = include_str!("../wgsl/rows_gather_sum3.wgsl");
/// `wgsl/rows_gather_weighted.wgsl`
pub const ROWS_GATHER_WEIGHTED: &str = include_str!("../wgsl/rows_gather_weighted.wgsl");
/// `wgsl/rows_gather_weighted_bwd.wgsl`
pub const ROWS_GATHER_WEIGHTED_BWD: &str = include_str!("../wgsl/rows_gather_weighted_bwd.wgsl");
/// `wgsl/rows_scatter_add.wgsl`
pub const ROWS_SCATTER_ADD: &str = include_str!("../wgsl/rows_scatter_add.wgsl");
/// `wgsl/scale_add.wgsl`
pub const SCALE_ADD: &str = include_str!("../wgsl/scale_add.wgsl");
/// `wgsl/scale_add_dexp.wgsl`
pub const SCALE_ADD_DEXP: &str = include_str!("../wgsl/scale_add_dexp.wgsl");
/// `wgsl/scale_add_dgate.wgsl`
pub const SCALE_ADD_DGATE: &str = include_str!("../wgsl/scale_add_dgate.wgsl");
/// `wgsl/scale_chan.wgsl`
pub const SCALE_CHAN: &str = include_str!("../wgsl/scale_chan.wgsl");
/// `wgsl/scale_chan_dg.wgsl`
pub const SCALE_CHAN_DG: &str = include_str!("../wgsl/scale_chan_dg.wgsl");
/// `wgsl/scale_row.wgsl`
pub const SCALE_ROW: &str = include_str!("../wgsl/scale_row.wgsl");
/// `wgsl/scan_add.wgsl`
pub const SCAN_ADD: &str = include_str!("../wgsl/scan_add.wgsl");
/// `wgsl/scan_block.wgsl`
pub const SCAN_BLOCK: &str = include_str!("../wgsl/scan_block.wgsl");
/// `wgsl/seg_pool_stats.wgsl`
pub const SEG_POOL_STATS: &str = include_str!("../wgsl/seg_pool_stats.wgsl");
/// `wgsl/seg_reflect.wgsl`
pub const SEG_REFLECT: &str = include_str!("../wgsl/seg_reflect.wgsl");
/// `wgsl/segment_bcast_rows.wgsl`
pub const SEGMENT_BCAST_ROWS: &str = include_str!("../wgsl/segment_bcast_rows.wgsl");
/// `wgsl/segment_sum_rows.wgsl`
pub const SEGMENT_SUM_ROWS: &str = include_str!("../wgsl/segment_sum_rows.wgsl");
/// `wgsl/sift_match.wgsl`
pub const SIFT_MATCH: &str = include_str!("../wgsl/sift_match.wgsl");
/// `wgsl/sigmoid.wgsl`
pub const SIGMOID: &str = include_str!("../wgsl/sigmoid.wgsl");
/// `wgsl/sigmoid_bwd.wgsl`
pub const SIGMOID_BWD: &str = include_str!("../wgsl/sigmoid_bwd.wgsl");
/// `wgsl/silu.wgsl`
pub const SILU: &str = include_str!("../wgsl/silu.wgsl");
/// `wgsl/silu_bwd.wgsl`
pub const SILU_BWD: &str = include_str!("../wgsl/silu_bwd.wgsl");
/// `wgsl/silu_bwd_da.wgsl`
pub const SILU_BWD_DA: &str = include_str!("../wgsl/silu_bwd_da.wgsl");
/// `wgsl/silu_bwd_db.wgsl`
pub const SILU_BWD_DB: &str = include_str!("../wgsl/silu_bwd_db.wgsl");
/// `wgsl/silu_gate.wgsl`
pub const SILU_GATE: &str = include_str!("../wgsl/silu_gate.wgsl");
/// `wgsl/silu_mul.wgsl`
pub const SILU_MUL: &str = include_str!("../wgsl/silu_mul.wgsl");
/// `wgsl/snake1d.wgsl`
pub const SNAKE1D: &str = include_str!("../wgsl/snake1d.wgsl");
/// `wgsl/snake1d_bwd_dalpha.wgsl`
pub const SNAKE1D_BWD_DALPHA: &str = include_str!("../wgsl/snake1d_bwd_dalpha.wgsl");
/// `wgsl/snake1d_bwd_dx.wgsl`
pub const SNAKE1D_BWD_DX: &str = include_str!("../wgsl/snake1d_bwd_dx.wgsl");
/// `wgsl/snake_beta.wgsl`
pub const SNAKE_BETA: &str = include_str!("../wgsl/snake_beta.wgsl");
/// `wgsl/softcap.wgsl`
pub const SOFTCAP: &str = include_str!("../wgsl/softcap.wgsl");
/// `wgsl/softcap_bwd.wgsl`
pub const SOFTCAP_BWD: &str = include_str!("../wgsl/softcap_bwd.wgsl");
/// `wgsl/softmax_k.wgsl`
pub const SOFTMAX_K: &str = include_str!("../wgsl/softmax_k.wgsl");
/// `wgsl/softmax_k_dx.wgsl`
pub const SOFTMAX_K_DX: &str = include_str!("../wgsl/softmax_k_dx.wgsl");
/// `wgsl/softmax_rows.wgsl`
pub const SOFTMAX_ROWS: &str = include_str!("../wgsl/softmax_rows.wgsl");
/// `wgsl/sort_hist.wgsl`
pub const SORT_HIST: &str = include_str!("../wgsl/sort_hist.wgsl");
/// `wgsl/sort_scatter.wgsl`
pub const SORT_SCATTER: &str = include_str!("../wgsl/sort_scatter.wgsl");
/// `wgsl/space_to_depth3d.wgsl`
pub const SPACE_TO_DEPTH3D: &str = include_str!("../wgsl/space_to_depth3d.wgsl");
/// `wgsl/sparse_attn_sink.wgsl`
pub const SPARSE_ATTN_SINK: &str = include_str!("../wgsl/sparse_attn_sink.wgsl");
/// `wgsl/sparse_attn_sink_bwd_kv.wgsl`
pub const SPARSE_ATTN_SINK_BWD_KV: &str = include_str!("../wgsl/sparse_attn_sink_bwd_kv.wgsl");
/// `wgsl/sparse_attn_sink_bwd_q.wgsl`
pub const SPARSE_ATTN_SINK_BWD_Q: &str = include_str!("../wgsl/sparse_attn_sink_bwd_q.wgsl");
/// `wgsl/sparse_attn_sink_bwd_q_rows.wgsl`
pub const SPARSE_ATTN_SINK_BWD_Q_ROWS: &str = include_str!("../wgsl/sparse_attn_sink_bwd_q_rows.wgsl");
/// `wgsl/sparse_attn_sink_rows.wgsl`
pub const SPARSE_ATTN_SINK_ROWS: &str = include_str!("../wgsl/sparse_attn_sink_rows.wgsl");
/// `wgsl/splat_activate.wgsl`
pub const SPLAT_ACTIVATE: &str = include_str!("../wgsl/splat_activate.wgsl");
/// `wgsl/splat_adam.wgsl`
pub const SPLAT_ADAM: &str = include_str!("../wgsl/splat_adam.wgsl");
/// `wgsl/splat_bwd_slots.wgsl`
pub const SPLAT_BWD_SLOTS: &str = include_str!("../wgsl/splat_bwd_slots.wgsl");
/// `wgsl/splat_bwd_tile_reduce.wgsl`
pub const SPLAT_BWD_TILE_REDUCE: &str = include_str!("../wgsl/splat_bwd_tile_reduce.wgsl");
/// `wgsl/splat_carve.wgsl`, after `wgsl/lib/{camera,splat_view}.wgsl`
pub const SPLAT_CARVE: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/splat_view.wgsl"),
    include_str!("../wgsl/splat_carve.wgsl"),
);
/// `wgsl/splat_emit.wgsl`
pub const SPLAT_EMIT: &str = include_str!("../wgsl/splat_emit.wgsl");
/// `wgsl/splat_env.wgsl`, after `wgsl/lib/{camera,splat_view,sh_env}.wgsl`
pub const SPLAT_ENV: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/splat_view.wgsl"),
    include_str!("../wgsl/lib/sh_env.wgsl"),
    include_str!("../wgsl/splat_env.wgsl"),
);
/// `wgsl/splat_env_grad.wgsl`, after `wgsl/lib/{camera,splat_view,sh_env}.wgsl`
pub const SPLAT_ENV_GRAD: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/splat_view.wgsl"),
    include_str!("../wgsl/lib/sh_env.wgsl"),
    include_str!("../wgsl/splat_env_grad.wgsl"),
);
/// `wgsl/splat_gather_ids.wgsl`
pub const SPLAT_GATHER_IDS: &str = include_str!("../wgsl/splat_gather_ids.wgsl");
/// `wgsl/splat_geom_loss.wgsl`, after `wgsl/lib/{camera,splat_view}.wgsl`
pub const SPLAT_GEOM_LOSS: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/splat_view.wgsl"),
    include_str!("../wgsl/splat_geom_loss.wgsl"),
);
/// `wgsl/splat_grad_reduce.wgsl`
pub const SPLAT_GRAD_REDUCE: &str = include_str!("../wgsl/splat_grad_reduce.wgsl");
/// `wgsl/splat_naive.wgsl`
pub const SPLAT_NAIVE: &str = include_str!("../wgsl/splat_naive.wgsl");
/// `wgsl/splat_pack_rgba8.wgsl`
pub const SPLAT_PACK_RGBA8: &str = include_str!("../wgsl/splat_pack_rgba8.wgsl");
/// `wgsl/splat_project.wgsl`
pub const SPLAT_PROJECT: &str = include_str!("../wgsl/splat_project.wgsl");
/// `wgsl/splat_project_bwd.wgsl`
pub const SPLAT_PROJECT_BWD: &str = include_str!("../wgsl/splat_project_bwd.wgsl");
/// `wgsl/splat_rasterize.wgsl`
pub const SPLAT_RASTERIZE: &str = include_str!("../wgsl/splat_rasterize.wgsl");
/// `wgsl/splat_ray_bwd_slots.wgsl`, after `wgsl/lib/{camera,splat_view,splat_ray_pair,splat_ray_window}.wgsl`
pub const SPLAT_RAY_BWD_SLOTS: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/splat_view.wgsl"),
    include_str!("../wgsl/lib/splat_ray_pair.wgsl"),
    include_str!("../wgsl/lib/splat_ray_window.wgsl"),
    include_str!("../wgsl/splat_ray_bwd_slots.wgsl"),
);
/// `wgsl/splat_ray_bwd_tile.wgsl`, after `wgsl/lib/{camera,splat_view,splat_ray_pair,splat_ray_window}.wgsl`
pub const SPLAT_RAY_BWD_TILE: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/splat_view.wgsl"),
    include_str!("../wgsl/lib/splat_ray_pair.wgsl"),
    include_str!("../wgsl/lib/splat_ray_window.wgsl"),
    include_str!("../wgsl/splat_ray_bwd_tile.wgsl"),
);
/// `wgsl/splat_ray_bwd_walk.wgsl`, after `wgsl/lib/{camera,splat_view,splat_ray_pair,splat_ray_window}.wgsl`
pub const SPLAT_RAY_BWD_WALK: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/splat_view.wgsl"),
    include_str!("../wgsl/lib/splat_ray_pair.wgsl"),
    include_str!("../wgsl/lib/splat_ray_window.wgsl"),
    include_str!("../wgsl/splat_ray_bwd_walk.wgsl"),
);
/// `wgsl/splat_ray_camera_grad.wgsl`, after `wgsl/lib/{camera,splat_view}.wgsl`
pub const SPLAT_RAY_CAMERA_GRAD: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/splat_view.wgsl"),
    include_str!("../wgsl/splat_ray_camera_grad.wgsl"),
);
/// `wgsl/splat_ray_diagnose.wgsl`, after `wgsl/lib/{camera,splat_view,splat_ray_pair,splat_ray_window}.wgsl`
pub const SPLAT_RAY_DIAGNOSE: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/splat_view.wgsl"),
    include_str!("../wgsl/lib/splat_ray_pair.wgsl"),
    include_str!("../wgsl/lib/splat_ray_window.wgsl"),
    include_str!("../wgsl/splat_ray_diagnose.wgsl"),
);
/// `wgsl/splat_ray_emit.wgsl`, after `wgsl/lib/{camera,splat_view,splat_ray_pair}.wgsl`
pub const SPLAT_RAY_EMIT: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/splat_view.wgsl"),
    include_str!("../wgsl/lib/splat_ray_pair.wgsl"),
    include_str!("../wgsl/splat_ray_emit.wgsl"),
);
/// `wgsl/splat_ray_project.wgsl`, after `wgsl/lib/{camera,splat_view}.wgsl`
pub const SPLAT_RAY_PROJECT: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/splat_view.wgsl"),
    include_str!("../wgsl/splat_ray_project.wgsl"),
);
/// `wgsl/splat_ray_project_bwd.wgsl`, after `wgsl/lib/{camera,splat_view}.wgsl`
pub const SPLAT_RAY_PROJECT_BWD: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/splat_view.wgsl"),
    include_str!("../wgsl/splat_ray_project_bwd.wgsl"),
);
/// `wgsl/splat_ray_rasterize.wgsl`, after `wgsl/lib/{camera,splat_view,splat_ray_pair,splat_ray_window}.wgsl`
pub const SPLAT_RAY_RASTERIZE: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/splat_view.wgsl"),
    include_str!("../wgsl/lib/splat_ray_pair.wgsl"),
    include_str!("../wgsl/lib/splat_ray_window.wgsl"),
    include_str!("../wgsl/splat_ray_rasterize.wgsl"),
);
/// `wgsl/splat_sh.wgsl`
pub const SPLAT_SH: &str = include_str!("../wgsl/splat_sh.wgsl");
/// `wgsl/splat_tile_count.wgsl`
pub const SPLAT_TILE_COUNT: &str = include_str!("../wgsl/splat_tile_count.wgsl");
/// `wgsl/splat_tile_ranges.wgsl`
pub const SPLAT_TILE_RANGES: &str = include_str!("../wgsl/splat_tile_ranges.wgsl");
/// `wgsl/splat_view_support.wgsl`, after `wgsl/lib/{camera,splat_view,mvs}.wgsl`
pub const SPLAT_VIEW_SUPPORT: &str = concat!(
    include_str!("../wgsl/lib/camera.wgsl"),
    include_str!("../wgsl/lib/splat_view.wgsl"),
    include_str!("../wgsl/lib/mvs.wgsl"),
    include_str!("../wgsl/splat_view_support.wgsl"),
);
/// `wgsl/splice.wgsl`
pub const SPLICE: &str = include_str!("../wgsl/splice.wgsl");
/// `wgsl/splice_add.wgsl`
pub const SPLICE_ADD: &str = include_str!("../wgsl/splice_add.wgsl");
/// `wgsl/splice_add_offset_src.wgsl`
pub const SPLICE_ADD_OFFSET_SRC: &str = include_str!("../wgsl/splice_add_offset_src.wgsl");
/// `wgsl/splice_at.wgsl`
pub const SPLICE_AT: &str = include_str!("../wgsl/splice_at.wgsl");
/// `wgsl/splice_bwd.wgsl`
pub const SPLICE_BWD: &str = include_str!("../wgsl/splice_bwd.wgsl");
/// `wgsl/ssi_grad.wgsl`
pub const SSI_GRAD: &str = include_str!("../wgsl/ssi_grad.wgsl");
/// `wgsl/ssi_moments.wgsl`
pub const SSI_MOMENTS: &str = include_str!("../wgsl/ssi_moments.wgsl");
/// `wgsl/ssi_resid.wgsl`
pub const SSI_RESID: &str = include_str!("../wgsl/ssi_resid.wgsl");
/// `wgsl/sub.wgsl`
pub const SUB: &str = include_str!("../wgsl/sub.wgsl");
/// `wgsl/swap_axes12_vec.wgsl`
pub const SWAP_AXES12_VEC: &str = include_str!("../wgsl/swap_axes12_vec.wgsl");
/// `wgsl/syn_gather_csc.wgsl`
pub const SYN_GATHER_CSC: &str = include_str!("../wgsl/syn_gather_csc.wgsl");
/// `wgsl/tanh_act.wgsl`
pub const TANH_ACT: &str = include_str!("../wgsl/tanh_act.wgsl");
/// `wgsl/tanh_act_bwd.wgsl`
pub const TANH_ACT_BWD: &str = include_str!("../wgsl/tanh_act_bwd.wgsl");
/// `wgsl/tau_scale.wgsl`
pub const TAU_SCALE: &str = include_str!("../wgsl/tau_scale.wgsl");
/// `wgsl/tau_scale_ds.wgsl`
pub const TAU_SCALE_DS: &str = include_str!("../wgsl/tau_scale_ds.wgsl");
/// `wgsl/topk_extract_step.wgsl`
pub const TOPK_EXTRACT_STEP: &str = include_str!("../wgsl/topk_extract_step.wgsl");
/// `wgsl/topk_mask.wgsl`
pub const TOPK_MASK: &str = include_str!("../wgsl/topk_mask.wgsl");
/// `wgsl/train_qdq_fp8_mxfp4_nvfp4.wgsl`
pub const TRAIN_QDQ_FP8_MXFP4_NVFP4: &str = include_str!("../wgsl/train_qdq_fp8_mxfp4_nvfp4.wgsl");
/// `wgsl/u8_nlc_nchw.wgsl`
pub const U8_NLC_NCHW: &str = include_str!("../wgsl/u8_nlc_nchw.wgsl");
/// `wgsl/unpack_bf16.wgsl`
pub const UNPACK_BF16: &str = include_str!("../wgsl/unpack_bf16.wgsl");
/// `wgsl/unpack_bf16_at.wgsl`
pub const UNPACK_BF16_AT: &str = include_str!("../wgsl/unpack_bf16_at.wgsl");
/// `wgsl/unpack_fp8_rows.wgsl`
pub const UNPACK_FP8_ROWS: &str = include_str!("../wgsl/unpack_fp8_rows.wgsl");
/// `wgsl/unpack_qkv.wgsl`
pub const UNPACK_QKV: &str = include_str!("../wgsl/unpack_qkv.wgsl");
/// `wgsl/upsample2.wgsl`
pub const UPSAMPLE2: &str = include_str!("../wgsl/upsample2.wgsl");
/// `wgsl/upsample2_dx.wgsl`
pub const UPSAMPLE2_DX: &str = include_str!("../wgsl/upsample2_dx.wgsl");
/// `wgsl/value_lerp.wgsl`
pub const VALUE_LERP: &str = include_str!("../wgsl/value_lerp.wgsl");
/// `wgsl/value_lerp_bwd.wgsl`
pub const VALUE_LERP_BWD: &str = include_str!("../wgsl/value_lerp_bwd.wgsl");
/// `wgsl/value_lerp_dlam.wgsl`
pub const VALUE_LERP_DLAM: &str = include_str!("../wgsl/value_lerp_dlam.wgsl");
/// `wgsl/vq_argmax_dot.wgsl`
pub const VQ_ARGMAX_DOT: &str = include_str!("../wgsl/vq_argmax_dot.wgsl");
/// `wgsl/vq_argmin.wgsl`
pub const VQ_ARGMIN: &str = include_str!("../wgsl/vq_argmin.wgsl");
/// `wgsl/vq_argmin_rows.wgsl`
pub const VQ_ARGMIN_ROWS: &str = include_str!("../wgsl/vq_argmin_rows.wgsl");
/// `wgsl/vq_argmin_tiled.wgsl`
pub const VQ_ARGMIN_TILED: &str = include_str!("../wgsl/vq_argmin_tiled.wgsl");
/// `wgsl/vq_residual.wgsl`
pub const VQ_RESIDUAL: &str = include_str!("../wgsl/vq_residual.wgsl");
/// `wgsl/vsa_coarse.wgsl`
pub const VSA_COARSE: &str = include_str!("../wgsl/vsa_coarse.wgsl");
/// `wgsl/vsa_gate_add.wgsl`
pub const VSA_GATE_ADD: &str = include_str!("../wgsl/vsa_gate_add.wgsl");
/// `wgsl/vsa_select.wgsl`
pub const VSA_SELECT: &str = include_str!("../wgsl/vsa_select.wgsl");
/// `wgsl/vsa_tile_mean.wgsl`
pub const VSA_TILE_MEAN: &str = include_str!("../wgsl/vsa_tile_mean.wgsl");
/// `wgsl/vsa_tile_scores.wgsl`
pub const VSA_TILE_SCORES: &str = include_str!("../wgsl/vsa_tile_scores.wgsl");
/// `wgsl/weight_decode.wgsl`
pub const WEIGHT_DECODE: &str = include_str!("../wgsl/weight_decode.wgsl");
/// `wgsl/weighted_gap.wgsl`
pub const WEIGHTED_GAP: &str = include_str!("../wgsl/weighted_gap.wgsl");
/// `wgsl/weighted_gap_dm.wgsl`
pub const WEIGHTED_GAP_DM: &str = include_str!("../wgsl/weighted_gap_dm.wgsl");
/// `wgsl/weighted_gap_dx.wgsl`
pub const WEIGHTED_GAP_DX: &str = include_str!("../wgsl/weighted_gap_dx.wgsl");

/// Every kernel as `(name, source)`, name = file stem.
pub const ALL: &[(&str, &str)] = &[
    ("accum_bf16", ACCUM_BF16),
    ("act_qdq_nvfp4_mxfp8", ACT_QDQ_NVFP4_MXFP8),
    ("adaln_row", ADALN_ROW),
    ("adamw", ADAMW),
    ("adamw_bf16", ADAMW_BF16),
    ("adamw_q8", ADAMW_Q8),
    ("adamw_q8_wg", ADAMW_Q8_WG),
    ("adaptive_avgpool2d", ADAPTIVE_AVGPOOL2D),
    ("adaptive_avgpool2d_dx", ADAPTIVE_AVGPOOL2D_DX),
    ("add", ADD),
    ("add2", ADD2),
    ("add_chan_bcast", ADD_CHAN_BCAST),
    ("add_chan_bcast_dv", ADD_CHAN_BCAST_DV),
    ("add_chan_inplace", ADD_CHAN_INPLACE),
    ("add_index_mask", ADD_INDEX_MASK),
    ("add_inplace", ADD_INPLACE),
    ("anchor_bank_gather", ANCHOR_BANK_GATHER),
    ("anchor_commit", ANCHOR_COMMIT),
    ("anchor_push", ANCHOR_PUSH),
    ("anchor_push_bf16", ANCHOR_PUSH_BF16),
    ("anchor_read_apply", ANCHOR_READ_APPLY),
    ("anchor_read_bwd_dp", ANCHOR_READ_BWD_DP),
    ("anchor_read_bwd_kv", ANCHOR_READ_BWD_KV),
    ("anchor_read_bwd_q", ANCHOR_READ_BWD_Q),
    ("anchor_read_gate", ANCHOR_READ_GATE),
    ("anchor_read_gate_bwd", ANCHOR_READ_GATE_BWD),
    ("anchor_read_gate_wgrad", ANCHOR_READ_GATE_WGRAD),
    ("anchor_read_merge", ANCHOR_READ_MERGE),
    ("anchor_read_scores", ANCHOR_READ_SCORES),
    ("anchor_read_split", ANCHOR_READ_SPLIT),
    ("anchor_rows_copy", ANCHOR_ROWS_COPY),
    ("anchor_slot_inverse", ANCHOR_SLOT_INVERSE),
    ("arcface_margin", ARCFACE_MARGIN),
    ("arcface_margin_bwd", ARCFACE_MARGIN_BWD),
    ("argmax_final", ARGMAX_FINAL),
    ("argmax_part", ARGMAX_PART),
    ("argmax_row", ARGMAX_ROW),
    ("attention", ATTENTION),
    ("attn_apply", ATTN_APPLY),
    ("attn_apply_band", ATTN_APPLY_BAND),
    ("attn_apply_bidir", ATTN_APPLY_BIDIR),
    ("attn_apply_cross", ATTN_APPLY_CROSS),
    ("attn_apply_full", ATTN_APPLY_FULL),
    ("attn_bias_groups", ATTN_BIAS_GROUPS),
    ("attn_bwd_dbias", ATTN_BWD_DBIAS),
    ("attn_bwd_dk", ATTN_BWD_DK),
    ("attn_bwd_dk_band_acc", ATTN_BWD_DK_BAND_ACC),
    ("attn_bwd_dk_bias", ATTN_BWD_DK_BIAS),
    ("attn_bwd_dk_bidir", ATTN_BWD_DK_BIDIR),
    ("attn_bwd_dk_cross", ATTN_BWD_DK_CROSS),
    ("attn_bwd_dk_cross_acc", ATTN_BWD_DK_CROSS_ACC),
    ("attn_bwd_dk_spans", ATTN_BWD_DK_SPANS),
    ("attn_bwd_dq", ATTN_BWD_DQ),
    ("attn_bwd_dq_band", ATTN_BWD_DQ_BAND),
    ("attn_bwd_dq_bias", ATTN_BWD_DQ_BIAS),
    ("attn_bwd_dq_bidir", ATTN_BWD_DQ_BIDIR),
    ("attn_bwd_dq_cross", ATTN_BWD_DQ_CROSS),
    ("attn_bwd_dq_spans", ATTN_BWD_DQ_SPANS),
    ("attn_bwd_dscores", ATTN_BWD_DSCORES),
    ("attn_bwd_dscores_band", ATTN_BWD_DSCORES_BAND),
    ("attn_bwd_dscores_bidir", ATTN_BWD_DSCORES_BIDIR),
    ("attn_bwd_dscores_bidir_rows", ATTN_BWD_DSCORES_BIDIR_ROWS),
    ("attn_bwd_dscores_cross", ATTN_BWD_DSCORES_CROSS),
    ("attn_bwd_dscores_cross_rows", ATTN_BWD_DSCORES_CROSS_ROWS),
    ("attn_bwd_dscores_rows", ATTN_BWD_DSCORES_ROWS),
    ("attn_bwd_dscores_spans", ATTN_BWD_DSCORES_SPANS),
    ("attn_bwd_dv", ATTN_BWD_DV),
    ("attn_bwd_dv_band_acc", ATTN_BWD_DV_BAND_ACC),
    ("attn_bwd_dv_bidir", ATTN_BWD_DV_BIDIR),
    ("attn_bwd_dv_cross", ATTN_BWD_DV_CROSS),
    ("attn_bwd_dv_cross_acc", ATTN_BWD_DV_CROSS_ACC),
    ("attn_bwd_dv_spans", ATTN_BWD_DV_SPANS),
    ("attn_decode_apply", ATTN_DECODE_APPLY),
    ("attn_decode_scores", ATTN_DECODE_SCORES),
    ("attn_decode_scores_win", ATTN_DECODE_SCORES_WIN),
    ("attn_keypad_mask", ATTN_KEYPAD_MASK),
    ("attn_prefix_mask", ATTN_PREFIX_MASK),
    ("attn_relpos_add", ATTN_RELPOS_ADD),
    ("attn_relpos_dq", ATTN_RELPOS_DQ),
    ("attn_relpos_dr", ATTN_RELPOS_DR),
    ("attn_relpos_drh", ATTN_RELPOS_DRH),
    ("attn_relpos_drw", ATTN_RELPOS_DRW),
    ("attn_relpos_qr", ATTN_RELPOS_QR),
    ("attn_scores", ATTN_SCORES),
    ("attn_scores_band", ATTN_SCORES_BAND),
    ("attn_scores_bidir", ATTN_SCORES_BIDIR),
    ("attn_scores_bidir_bias", ATTN_SCORES_BIDIR_BIAS),
    ("attn_scores_causal_bias", ATTN_SCORES_CAUSAL_BIAS),
    ("attn_scores_cross", ATTN_SCORES_CROSS),
    ("attn_scores_cross_kt", ATTN_SCORES_CROSS_KT),
    ("attn_scores_cross_kt_win", ATTN_SCORES_CROSS_KT_WIN),
    ("attn_scores_cross_win", ATTN_SCORES_CROSS_WIN),
    ("attn_scores_full", ATTN_SCORES_FULL),
    ("attn_scores_masked", ATTN_SCORES_MASKED),
    ("attn_scores_qk", ATTN_SCORES_QK),
    ("attn_scores_qk_kmask", ATTN_SCORES_QK_KMASK),
    ("attn_scores_spans", ATTN_SCORES_SPANS),
    ("attn_softmax", ATTN_SOFTMAX),
    ("attn_softmax_bidir", ATTN_SOFTMAX_BIDIR),
    ("attn_softmax_cross", ATTN_SOFTMAX_CROSS),
    ("attn_softmax_full", ATTN_SOFTMAX_FULL),
    ("attn_softmax_masked", ATTN_SOFTMAX_MASKED),
    ("attn_softmax_relpos", ATTN_SOFTMAX_RELPOS),
    ("attn_softmax_spans", ATTN_SOFTMAX_SPANS),
    ("avgpool2d", AVGPOOL2D),
    ("avgpool2d_dx", AVGPOOL2D_DX),
    ("axpy", AXPY),
    ("axpy_at", AXPY_AT),
    ("bce_logits", BCE_LOGITS),
    ("bce_logits_grad", BCE_LOGITS_GRAD),
    ("bias_add", BIAS_ADD),
    ("bias_grad", BIAS_GRAD),
    ("bias_grad_final", BIAS_GRAD_FINAL),
    ("bias_grad_ncl", BIAS_GRAD_NCL),
    ("bias_grad_part", BIAS_GRAD_PART),
    ("blend_accumulate", BLEND_ACCUMULATE),
    ("bmm", BMM),
    ("bmm_acc", BMM_ACC),
    ("bmm_tiled", BMM_TILED),
    ("bn_dbeta", BN_DBETA),
    ("bn_dgamma", BN_DGAMMA),
    ("bn_dparams", BN_DPARAMS),
    ("bn_dstats", BN_DSTATS),
    ("bn_dx", BN_DX),
    ("bn_eval", BN_EVAL),
    ("bn_pack", BN_PACK),
    ("bn_running", BN_RUNNING),
    ("bn_stats", BN_STATS),
    ("bn_train", BN_TRAIN),
    ("broadcast_add_hw", BROADCAST_ADD_HW),
    ("broadcast_add_hw_da", BROADCAST_ADD_HW_DA),
    ("bsq_quantize", BSQ_QUANTIZE),
    ("causal_conv1d_step", CAUSAL_CONV1D_STEP),
    ("ce_gather_logprob", CE_GATHER_LOGPROB),
    ("ce_grad", CE_GRAD),
    ("ce_grad_masked", CE_GRAD_MASKED),
    ("ce_grad_stats", CE_GRAD_STATS),
    ("ce_sparse_targets", CE_SPARSE_TARGETS),
    ("ce_stats", CE_STATS),
    ("ce_value", CE_VALUE),
    ("ce_value_masked", CE_VALUE_MASKED),
    ("ce_value_stats_rows", CE_VALUE_STATS_ROWS),
    ("chan_place", CHAN_PLACE),
    ("chan_scale_contract", CHAN_SCALE_CONTRACT),
    ("chan_scale_expand", CHAN_SCALE_EXPAND),
    ("chan_scale_grad", CHAN_SCALE_GRAD),
    ("ciou", CIOU),
    ("ciou_grad", CIOU_GRAD),
    ("clamp_range", CLAMP_RANGE),
    ("clamp_range_bwd", CLAMP_RANGE_BWD),
    ("clip_coef", CLIP_COEF),
    ("clip_coef_wg", CLIP_COEF_WG),
    ("col2im", COL2IM),
    ("col2im1d_bias", COL2IM1D_BIAS),
    ("concat2", CONCAT2),
    ("concat_split", CONCAT_SPLIT),
    ("conv1d", CONV1D),
    ("conv1d_dw", CONV1D_DW),
    ("conv1d_dx", CONV1D_DX),
    ("conv2d", CONV2D),
    ("conv2d_dw", CONV2D_DW),
    ("conv2d_dx", CONV2D_DX),
    ("conv2d_gd", CONV2D_GD),
    ("conv2d_gd_dw", CONV2D_GD_DW),
    ("conv2d_gd_dx", CONV2D_GD_DX),
    ("conv2d_gd_reg", CONV2D_GD_REG),
    ("conv2d_tiled", CONV2D_TILED),
    ("conv3d", CONV3D),
    ("conv3d_dw", CONV3D_DW),
    ("conv3d_dx", CONV3D_DX),
    ("conv_act", CONV_ACT),
    ("conv_act_reg", CONV_ACT_REG),
    ("conv_act_tiled", CONV_ACT_TILED),
    ("conv_bias", CONV_BIAS),
    ("conv_bias_reg", CONV_BIAS_REG),
    ("conv_epilogue", CONV_EPILOGUE),
    ("conv_state_tail", CONV_STATE_TAIL),
    ("convex_upsample", CONVEX_UPSAMPLE),
    ("convex_upsample_dd", CONVEX_UPSAMPLE_DD),
    ("convex_upsample_dmask", CONVEX_UPSAMPLE_DMASK),
    ("convtr1d", CONVTR1D),
    ("convtr1d_dw", CONVTR1D_DW),
    ("convtr1d_dx", CONVTR1D_DX),
    ("convtr2d", CONVTR2D),
    ("convtr2d_dw", CONVTR2D_DW),
    ("convtr2d_dx", CONVTR2D_DX),
    ("copy_cols", COPY_COLS),
    ("copy_within", COPY_WITHIN),
    ("cq_dequant_rotated", CQ_DEQUANT_ROTATED),
    ("cq_rotate", CQ_ROTATE),
    ("cq_rotate_a8", CQ_ROTATE_A8),
    ("cq_rotate_a8_wg", CQ_ROTATE_A8_WG),
    ("cq_rotate_wg", CQ_ROTATE_WG),
    ("crop2d", CROP2D),
    ("ct_state_scan", CT_STATE_SCAN),
    ("ct_state_scan_bwd", CT_STATE_SCAN_BWD),
    ("ctc_loss", CTC_LOSS),
    ("decode_advance", DECODE_ADVANCE),
    ("decode_feed", DECODE_FEED),
    ("decode_softmax", DECODE_SOFTMAX),
    ("decode_softmax_batched", DECODE_SOFTMAX_BATCHED),
    ("depth_attn_bwd", DEPTH_ATTN_BWD),
    ("depth_attn_bwd_query", DEPTH_ATTN_BWD_QUERY),
    ("depth_attn_bwd_rows", DEPTH_ATTN_BWD_ROWS),
    ("depth_attn_fwd", DEPTH_ATTN_FWD),
    ("depth_attn_fwd_rows", DEPTH_ATTN_FWD_ROWS),
    ("depth_to_space3d", DEPTH_TO_SPACE3D),
    ("dfl_decode", DFL_DECODE),
    ("dfl_grad", DFL_GRAD),
    ("dfl_loss", DFL_LOSS),
    ("dfl_loss_grad", DFL_LOSS_GRAD),
    ("dora_gain", DORA_GAIN),
    ("dora_gain_bwd", DORA_GAIN_BWD),
    ("draw_feed", DRAW_FEED),
    ("draw_final", DRAW_FINAL),
    ("draw_list", DRAW_LIST),
    ("draw_list_rows", DRAW_LIST_ROWS),
    ("draw_part", DRAW_PART),
    ("dw_splitk_reduce", DW_SPLITK_REDUCE),
    ("dwconv3d", DWCONV3D),
    ("dwconv3d_dw", DWCONV3D_DW),
    ("dwconv3d_dx", DWCONV3D_DX),
    ("dyn_group_conv1d", DYN_GROUP_CONV1D),
    ("dyn_group_conv1d_dbase", DYN_GROUP_CONV1D_DBASE),
    ("dyn_group_conv1d_ddyn", DYN_GROUP_CONV1D_DDYN),
    ("dyn_group_conv1d_dx", DYN_GROUP_CONV1D_DX),
    ("dyn_group_conv1d_step", DYN_GROUP_CONV1D_STEP),
    ("edm_mix", EDM_MIX),
    ("edm_wrap", EDM_WRAP),
    ("elu", ELU),
    ("elu_bwd", ELU_BWD),
    ("emb_bwd", EMB_BWD),
    ("emb_bwd_part", EMB_BWD_PART),
    ("emb_bwd_uniq", EMB_BWD_UNIQ),
    ("emb_bwd_uniq_bf16", EMB_BWD_UNIQ_BF16),
    ("embed", EMBED),
    ("embed_i8", EMBED_I8),
    ("embed_tile", EMBED_TILE),
    ("engram_gate", ENGRAM_GATE),
    ("engram_gate_bwd_cols", ENGRAM_GATE_BWD_COLS),
    ("engram_gate_bwd_rows", ENGRAM_GATE_BWD_ROWS),
    ("engram_gated_value", ENGRAM_GATED_VALUE),
    ("entropy_cols", ENTROPY_COLS),
    ("entropy_dcb", ENTROPY_DCB),
    ("entropy_dz", ENTROPY_DZ),
    ("entropy_logp", ENTROPY_LOGP),
    ("exp", EXP),
    ("expert_counts", EXPERT_COUNTS),
    ("film_chan", FILM_CHAN),
    ("film_chan_dsb", FILM_CHAN_DSB),
    ("film_chan_dx", FILM_CHAN_DX),
    ("film_row", FILM_ROW),
    ("film_row_dsb", FILM_ROW_DSB),
    ("film_row_dx", FILM_ROW_DX),
    ("flash_attn_bidir", FLASH_ATTN_BIDIR),
    ("flash_attn_bidir_bias", FLASH_ATTN_BIDIR_BIAS),
    ("flash_attn_bidir_reg", FLASH_ATTN_BIDIR_REG),
    ("flash_attn_bidir_reg2", FLASH_ATTN_BIDIR_REG2),
    ("flash_attn_bidir_spans", FLASH_ATTN_BIDIR_SPANS),
    ("flash_attn_bidir_split", FLASH_ATTN_BIDIR_SPLIT),
    ("flash_attn_causal_gqa", FLASH_ATTN_CAUSAL_GQA),
    ("flash_attn_causal_gqa_bwd_dkv", FLASH_ATTN_CAUSAL_GQA_BWD_DKV),
    ("flash_attn_causal_gqa_bwd_dq", FLASH_ATTN_CAUSAL_GQA_BWD_DQ),
    ("flash_attn_cross_reg2", FLASH_ATTN_CROSS_REG2),
    ("flash_attn_cross_relpos", FLASH_ATTN_CROSS_RELPOS),
    ("flash_attn_gqa_ext", FLASH_ATTN_GQA_EXT),
    ("flash_attn_gqa_ext_bwd_dbank", FLASH_ATTN_GQA_EXT_BWD_DBANK),
    ("flash_attn_gqa_ext_bwd_dkv", FLASH_ATTN_GQA_EXT_BWD_DKV),
    ("flash_attn_gqa_ext_bwd_dq", FLASH_ATTN_GQA_EXT_BWD_DQ),
    ("flash_attn_gqa_ext_bwd_prep", FLASH_ATTN_GQA_EXT_BWD_PREP),
    ("flash_attn_gqa_ext_rows", FLASH_ATTN_GQA_EXT_ROWS),
    ("flash_attn_gqa_ext_tiled", FLASH_ATTN_GQA_EXT_TILED),
    ("flash_attn_vsa", FLASH_ATTN_VSA),
    ("focal_dice_grad", FOCAL_DICE_GRAD),
    ("focal_dice_stats", FOCAL_DICE_STATS),
    ("gate_row", GATE_ROW),
    ("gate_row_dg", GATE_ROW_DG),
    ("gate_row_dh", GATE_ROW_DH),
    ("gate_rows", GATE_ROWS),
    ("gated_pool", GATED_POOL),
    ("gated_pool_bwd", GATED_POOL_BWD),
    ("gated_residual_read", GATED_RESIDUAL_READ),
    ("gated_residual_read_bwd", GATED_RESIDUAL_READ_BWD),
    ("gated_residual_write", GATED_RESIDUAL_WRITE),
    ("gated_residual_write_bwd", GATED_RESIDUAL_WRITE_BWD),
    ("gauss_cens_nll_grad", GAUSS_CENS_NLL_GRAD),
    ("gauss_cens_nll_value", GAUSS_CENS_NLL_VALUE),
    ("gdn_add_identity", GDN_ADD_IDENTITY),
    ("gdn_chunk_cumsum_step", GDN_CHUNK_CUMSUM_STEP),
    ("gdn_chunk_reverse_cumsum_step", GDN_CHUNK_REVERSE_CUMSUM_STEP),
    ("gdn_decay_gate", GDN_DECAY_GATE),
    ("gdn_decay_gate_bwd", GDN_DECAY_GATE_BWD),
    ("gdn_decay_mask", GDN_DECAY_MASK),
    ("gdn_decay_mask_bwd", GDN_DECAY_MASK_BWD),
    ("gdn_decay_scale", GDN_DECAY_SCALE),
    ("gdn_decay_scale_bwd", GDN_DECAY_SCALE_BWD),
    ("gdn_decay_scale_bwd_last", GDN_DECAY_SCALE_BWD_LAST),
    ("gdn_gap_gate", GDN_GAP_GATE),
    ("gdn_gap_gate_bwd", GDN_GAP_GATE_BWD),
    ("gdn_layout_permute", GDN_LAYOUT_PERMUTE),
    ("gdn_mask_strict_lower", GDN_MASK_STRICT_LOWER),
    ("gdn_mask_strict_lower_bwd", GDN_MASK_STRICT_LOWER_BWD),
    ("gdn_row_scale_off", GDN_ROW_SCALE_OFF),
    ("gdn_state_decay", GDN_STATE_DECAY),
    ("gdn_state_decay_bwd_dscale", GDN_STATE_DECAY_BWD_DSCALE),
    ("gdn_ut_bwd_dattn0", GDN_UT_BWD_DATTN0),
    ("gdn_ut_bwd_dtmat", GDN_UT_BWD_DTMAT),
    ("gdn_ut_fwd", GDN_UT_FWD),
    ("gdn_ut_step", GDN_UT_STEP),
    ("geglu_shift", GEGLU_SHIFT),
    ("geglu_shift_da", GEGLU_SHIFT_DA),
    ("geglu_shift_db", GEGLU_SHIFT_DB),
    ("gelu", GELU),
    ("gelu_bwd", GELU_BWD),
    ("gelu_erf", GELU_ERF),
    ("gelu_erf_bwd", GELU_ERF_BWD),
    ("glu", GLU),
    ("glu_act", GLU_ACT),
    ("glu_act_bwd", GLU_ACT_BWD),
    ("glu_bwd", GLU_BWD),
    ("gn_apply", GN_APPLY),
    ("gn_dbeta", GN_DBETA),
    ("gn_dgamma", GN_DGAMMA),
    ("gn_dgb2", GN_DGB2),
    ("gn_dgb_part", GN_DGB_PART),
    ("gn_dsum", GN_DSUM),
    ("gn_dsum2", GN_DSUM2),
    ("gn_dsum_part", GN_DSUM_PART),
    ("gn_dx", GN_DX),
    ("gn_part", GN_PART),
    ("gn_stats", GN_STATS),
    ("gn_stats2", GN_STATS2),
    ("gn_stats_wg", GN_STATS_WG),
    ("gqa_apply", GQA_APPLY),
    ("gqa_bwd_dk", GQA_BWD_DK),
    ("gqa_bwd_dq", GQA_BWD_DQ),
    ("gqa_bwd_dscores", GQA_BWD_DSCORES),
    ("gqa_bwd_dscores_rows", GQA_BWD_DSCORES_ROWS),
    ("gqa_bwd_dv", GQA_BWD_DV),
    ("gqa_ring_chunk_attn", GQA_RING_CHUNK_ATTN),
    ("gqa_scores", GQA_SCORES),
    ("gqa_scores_kmask", GQA_SCORES_KMASK),
    ("gqa_scores_win", GQA_SCORES_WIN),
    ("grad_match", GRAD_MATCH),
    ("grad_scale", GRAD_SCALE),
    ("grad_scale_buf", GRAD_SCALE_BUF),
    ("gradnorm_part", GRADNORM_PART),
    ("gradnorm_part_bf16", GRADNORM_PART_BF16),
    ("gradnorm_sq", GRADNORM_SQ),
    ("grid_sample", GRID_SAMPLE),
    ("grid_sample_dgrid", GRID_SAMPLE_DGRID),
    ("grid_sample_dx", GRID_SAMPLE_DX),
    ("hadamard_rows", HADAMARD_ROWS),
    ("hardsigmoid", HARDSIGMOID),
    ("hardsigmoid_bwd", HARDSIGMOID_BWD),
    ("hardswish", HARDSWISH),
    ("hardswish_bwd", HARDSWISH_BWD),
    ("hconv_glu", HCONV_GLU),
    ("head_pack", HEAD_PACK),
    ("head_pack_t", HEAD_PACK_T),
    ("head_unpack", HEAD_UNPACK),
    ("helix_mix", HELIX_MIX),
    ("helix_mix_bwd", HELIX_MIX_BWD),
    ("helix_update", HELIX_UPDATE),
    ("helix_update_bwd", HELIX_UPDATE_BWD),
    ("im2col", IM2COL),
    ("im2col1d_at", IM2COL1D_AT),
    ("im2col3d_at", IM2COL3D_AT),
    ("im2col_at", IM2COL_AT),
    ("index_candidate_blocks", INDEX_CANDIDATE_BLOCKS),
    ("index_mask_fill", INDEX_MASK_FILL),
    ("index_topk_list", INDEX_TOPK_LIST),
    ("index_topk_select", INDEX_TOPK_SELECT),
    ("isp_grid_grad", ISP_GRID_GRAD),
    ("isp_pixel", ISP_PIXEL),
    ("kd_kl_rows", KD_KL_ROWS),
    ("kv_append", KV_APPEND),
    ("kv_block_gather", KV_BLOCK_GATHER),
    ("kv_block_scatter", KV_BLOCK_SCATTER),
    ("kv_expand", KV_EXPAND),
    ("kv_expand_bwd", KV_EXPAND_BWD),
    ("kv_k_headt", KV_K_HEADT),
    ("kv_roundtrip_fp8", KV_ROUNDTRIP_FP8),
    ("kv_roundtrip_i8", KV_ROUNDTRIP_I8),
    ("l1ssim_grad_v", L1SSIM_GRAD_V),
    ("l1ssim_map_v", L1SSIM_MAP_V),
    ("l1ssim_moments_h", L1SSIM_MOMENTS_H),
    ("l1ssim_partials_h", L1SSIM_PARTIALS_H),
    ("l2clip_branch", L2CLIP_BRANCH),
    ("l2clip_scale", L2CLIP_SCALE),
    ("l2clip_scale_ds", L2CLIP_SCALE_DS),
    ("l2clip_scale_dx", L2CLIP_SCALE_DX),
    ("l2norm_scale", L2NORM_SCALE),
    ("l2norm_scale2d", L2NORM_SCALE2D),
    ("l2norm_scale_dg", L2NORM_SCALE_DG),
    ("l2norm_scale_dx", L2NORM_SCALE_DX),
    ("layernorm", LAYERNORM),
    ("layernorm2d", LAYERNORM2D),
    ("layernorm_dbeta", LAYERNORM_DBETA),
    ("layernorm_dgamma", LAYERNORM_DGAMMA),
    ("layernorm_dgamma_part", LAYERNORM_DGAMMA_PART),
    ("layernorm_dx", LAYERNORM_DX),
    ("layernorm_dx_rows", LAYERNORM_DX_ROWS),
    ("layernorm_nobias", LAYERNORM_NOBIAS),
    ("layernorm_rows", LAYERNORM_ROWS),
    ("leaky_relu", LEAKY_RELU),
    ("leaky_relu_bwd", LEAKY_RELU_BWD),
    ("lif_step", LIF_STEP),
    ("lightning_index_scores", LIGHTNING_INDEX_SCORES),
    ("ln_head", LN_HEAD),
    ("ln_head_dgb", LN_HEAD_DGB),
    ("ln_head_dx", LN_HEAD_DX),
    ("ln_stats", LN_STATS),
    ("ln_stats_rows", LN_STATS_ROWS),
    ("logit_cap_mask", LOGIT_CAP_MASK),
    ("logit_cap_mask_bwd", LOGIT_CAP_MASK_BWD),
    ("lora_delta", LORA_DELTA),
    ("lora_delta_rows", LORA_DELTA_ROWS),
    ("lora_delta_rows_multi", LORA_DELTA_ROWS_MULTI),
    ("lora_delta_rows_multi_tiled", LORA_DELTA_ROWS_MULTI_TILED),
    ("lora_delta_rows_tiled", LORA_DELTA_ROWS_TILED),
    ("lora_expert_slots", LORA_EXPERT_SLOTS),
    ("lora_xa_rows", LORA_XA_ROWS),
    ("lora_xa_rows_serial", LORA_XA_ROWS_SERIAL),
    ("lora_xa_rows_tiled", LORA_XA_ROWS_TILED),
    ("lsa_index_keys_i8", LSA_INDEX_KEYS_I8),
    ("lsa_index_vectors", LSA_INDEX_VECTORS),
    ("lsa_native_bwd_dkv", LSA_NATIVE_BWD_DKV),
    ("lsa_native_bwd_dq", LSA_NATIVE_BWD_DQ),
    ("lsa_native_fwd", LSA_NATIVE_FWD),
    ("lsa_native_offsets", LSA_NATIVE_OFFSETS),
    ("lsa_native_pairs", LSA_NATIVE_PAIRS),
    ("lsa_read", LSA_READ),
    ("lsa_read_tree", LSA_READ_TREE),
    ("lsa_ward", LSA_WARD),
    ("lstm_gates", LSTM_GATES),
    ("lstm_gates_bwd", LSTM_GATES_BWD),
    ("masked_l1", MASKED_L1),
    ("masked_l1_grad", MASKED_L1_GRAD),
    ("matmul", MATMUL),
    ("matmul_bf16_gemv", MATMUL_BF16_GEMV),
    ("matmul_cq_a8_gemm", MATMUL_CQ_A8_GEMM),
    ("matmul_cq_a8_gemv", MATMUL_CQ_A8_GEMV),
    ("matmul_cq_gemm", MATMUL_CQ_GEMM),
    ("matmul_cq_gemv", MATMUL_CQ_GEMV),
    ("matmul_dw", MATMUL_DW),
    ("matmul_dw_reg", MATMUL_DW_REG),
    ("matmul_dw_reg_splitk", MATMUL_DW_REG_SPLITK),
    ("matmul_dw_reg_tn", MATMUL_DW_REG_TN),
    ("matmul_dx", MATMUL_DX),
    ("matmul_dx_reg", MATMUL_DX_REG),
    ("matmul_fp8_gemv", MATMUL_FP8_GEMV),
    ("matmul_gemv", MATMUL_GEMV),
    ("matmul_gemv_f8e4m3", MATMUL_GEMV_F8E4M3),
    ("matmul_gemv_f8e5m2", MATMUL_GEMV_F8E5M2),
    ("matmul_gemv_reg", MATMUL_GEMV_REG),
    ("matmul_grouped_dw", MATMUL_GROUPED_DW),
    ("matmul_grouped_nn", MATMUL_GROUPED_NN),
    ("matmul_i8", MATMUL_I8),
    ("matmul_i8_dyn", MATMUL_I8_DYN),
    ("matmul_i8_gemv", MATMUL_I8_GEMV),
    ("matmul_i8_gemv_reg", MATMUL_I8_GEMV_REG),
    ("matmul_kq_dyn", MATMUL_KQ_DYN),
    ("matmul_kq_gemv", MATMUL_KQ_GEMV),
    ("matmul_kq_gemv_reg", MATMUL_KQ_GEMV_REG),
    ("matmul_mxfp4_gemv", MATMUL_MXFP4_GEMV),
    ("matmul_mxfp8_gemv", MATMUL_MXFP8_GEMV),
    ("matmul_nvfp4_gemv", MATMUL_NVFP4_GEMV),
    ("matmul_q4_dyn", MATMUL_Q4_DYN),
    ("matmul_q4_dyn_reg", MATMUL_Q4_DYN_REG),
    ("matmul_q4_gemv", MATMUL_Q4_GEMV),
    ("matmul_q4_gemv_f4e2m1", MATMUL_Q4_GEMV_F4E2M1),
    ("matmul_q4_gemv_nf4", MATMUL_Q4_GEMV_NF4),
    ("matmul_q4_gemv_reg", MATMUL_Q4_GEMV_REG),
    ("matmul_reg", MATMUL_REG),
    ("matmul_reg2", MATMUL_REG2),
    ("matmul_reg3", MATMUL_REG3),
    ("matmul_reg3_64", MATMUL_REG3_64),
    ("matmul_reg3_grouped", MATMUL_REG3_GROUPED),
    ("matmul_reg3_splitk", MATMUL_REG3_SPLITK),
    ("matmul_reg4", MATMUL_REG4),
    ("matmul_rows", MATMUL_ROWS),
    ("matmul_tile", MATMUL_TILE),
    ("matmul_tile16", MATMUL_TILE16),
    ("matmul_tiled", MATMUL_TILED),
    ("matmul_w8_gemv", MATMUL_W8_GEMV),
    ("max_abs_row", MAX_ABS_ROW),
    ("max_abs_rows", MAX_ABS_ROWS),
    ("maxpool2d", MAXPOOL2D),
    ("maxpool2d_dx", MAXPOOL2D_DX),
    ("mhc_maps", MHC_MAPS),
    ("mhc_maps_bwd", MHC_MAPS_BWD),
    ("mhc_mixes", MHC_MIXES),
    ("mhc_mixes_bwd_w", MHC_MIXES_BWD_W),
    ("mhc_mixes_bwd_x", MHC_MIXES_BWD_X),
    ("mhc_mixes_rows", MHC_MIXES_ROWS),
    ("mhc_param_grad", MHC_PARAM_GRAD),
    ("mhc_post", MHC_POST),
    ("mhc_post_bwd_maps", MHC_POST_BWD_MAPS),
    ("mhc_post_bwd_x", MHC_POST_BWD_X),
    ("mhc_pre", MHC_PRE),
    ("mhc_pre_bwd", MHC_PRE_BWD),
    ("mirage_add_masked", MIRAGE_ADD_MASKED),
    ("mirage_argmax_ban_wg", MIRAGE_ARGMAX_BAN_WG),
    ("mirage_argmax_wg", MIRAGE_ARGMAX_WG),
    ("mirage_attn", MIRAGE_ATTN),
    ("mirage_attn_apply", MIRAGE_ATTN_APPLY),
    ("mirage_attn_decode", MIRAGE_ATTN_DECODE),
    ("mirage_attn_merge", MIRAGE_ATTN_MERGE),
    ("mirage_attn_scores", MIRAGE_ATTN_SCORES),
    ("mirage_attn_softmax", MIRAGE_ATTN_SOFTMAX),
    ("mirage_attn_step_wg", MIRAGE_ATTN_STEP_WG),
    ("mirage_axpy", MIRAGE_AXPY),
    ("mirage_band_cols", MIRAGE_BAND_COLS),
    ("mirage_chan_fma", MIRAGE_CHAN_FMA),
    ("mirage_conv2d", MIRAGE_CONV2D),
    ("mirage_copy_rows", MIRAGE_COPY_ROWS),
    ("mirage_cq_gather", MIRAGE_CQ_GATHER),
    ("mirage_dwconv", MIRAGE_DWCONV),
    ("mirage_embed_lanes", MIRAGE_EMBED_LANES),
    ("mirage_engram_gate", MIRAGE_ENGRAM_GATE),
    ("mirage_engram_rows", MIRAGE_ENGRAM_ROWS),
    ("mirage_gated_mix", MIRAGE_GATED_MIX),
    ("mirage_gather_rows", MIRAGE_GATHER_ROWS),
    ("mirage_grn_apply", MIRAGE_GRN_APPLY),
    ("mirage_grn_energy", MIRAGE_GRN_ENERGY),
    ("mirage_grn_scale", MIRAGE_GRN_SCALE),
    ("mirage_hada_mid", MIRAGE_HADA_MID),
    ("mirage_hada_mlp_wg", MIRAGE_HADA_MLP_WG),
    ("mirage_hconv_band_glu", MIRAGE_HCONV_BAND_GLU),
    ("mirage_kron_hada", MIRAGE_KRON_HADA),
    ("mirage_kron_hada_wg", MIRAGE_KRON_HADA_WG),
    ("mirage_kron_rows", MIRAGE_KRON_ROWS),
    ("mirage_kron_rows_wg", MIRAGE_KRON_ROWS_WG),
    ("mirage_lane_mean", MIRAGE_LANE_MEAN),
    ("mirage_mean_h", MIRAGE_MEAN_H),
    ("mirage_mhc_front_wg", MIRAGE_MHC_FRONT_WG),
    ("mirage_mhc_maps", MIRAGE_MHC_MAPS),
    ("mirage_mhc_mix", MIRAGE_MHC_MIX),
    ("mirage_mhc_post", MIRAGE_MHC_POST),
    ("mirage_pos_inc", MIRAGE_POS_INC),
    ("mirage_qk_rope", MIRAGE_QK_ROPE),
    ("mirage_rms_axpy", MIRAGE_RMS_AXPY),
    ("mirage_rms_axpy_norm", MIRAGE_RMS_AXPY_NORM),
    ("mirage_rms_axpy_norm_wg", MIRAGE_RMS_AXPY_NORM_WG),
    ("mirage_rms_rope", MIRAGE_RMS_ROPE),
    ("mirage_rope2d", MIRAGE_ROPE2D),
    ("mirage_rope_pos", MIRAGE_ROPE_POS),
    ("mirage_row_write", MIRAGE_ROW_WRITE),
    ("mirage_rows_mask", MIRAGE_ROWS_MASK),
    ("mirage_sigmoid_mul", MIRAGE_SIGMOID_MUL),
    ("mirage_swiglu_rows", MIRAGE_SWIGLU_ROWS),
    ("mirage_t_act_bwd", MIRAGE_T_ACT_BWD),
    ("mirage_t_attn_delta", MIRAGE_T_ATTN_DELTA),
    ("mirage_t_attn_dkv", MIRAGE_T_ATTN_DKV),
    ("mirage_t_attn_dq", MIRAGE_T_ATTN_DQ),
    ("mirage_t_attn_fwd", MIRAGE_T_ATTN_FWD),
    ("mirage_t_band", MIRAGE_T_BAND),
    ("mirage_t_band_dw", MIRAGE_T_BAND_DW),
    ("mirage_t_band_dx", MIRAGE_T_BAND_DX),
    ("mirage_t_bcast_acc", MIRAGE_T_BCAST_ACC),
    ("mirage_t_bce_dice", MIRAGE_T_BCE_DICE),
    ("mirage_t_bce_dice_bwd", MIRAGE_T_BCE_DICE_BWD),
    ("mirage_t_ce_bwd", MIRAGE_T_CE_BWD),
    ("mirage_t_ce_rows", MIRAGE_T_CE_ROWS),
    ("mirage_t_col_red", MIRAGE_T_COL_RED),
    ("mirage_t_conv_dk", MIRAGE_T_CONV_DK),
    ("mirage_t_conv_dx", MIRAGE_T_CONV_DX),
    ("mirage_t_ctc_dp", MIRAGE_T_CTC_DP),
    ("mirage_t_ctc_grad", MIRAGE_T_CTC_GRAD),
    ("mirage_t_ctc_lp", MIRAGE_T_CTC_LP),
    ("mirage_t_dwconv_dk", MIRAGE_T_DWCONV_DK),
    ("mirage_t_dwconv_dx", MIRAGE_T_DWCONV_DX),
    ("mirage_t_ew", MIRAGE_T_EW),
    ("mirage_t_focal", MIRAGE_T_FOCAL),
    ("mirage_t_gather_cols", MIRAGE_T_GATHER_COLS),
    ("mirage_t_grn_de", MIRAGE_T_GRN_DE),
    ("mirage_t_grn_dy", MIRAGE_T_GRN_DY),
    ("mirage_t_kron_da", MIRAGE_T_KRON_DA),
    ("mirage_t_kron_db", MIRAGE_T_KRON_DB),
    ("mirage_t_kron_left", MIRAGE_T_KRON_LEFT),
    ("mirage_t_kron_right", MIRAGE_T_KRON_RIGHT),
    ("mirage_t_l1", MIRAGE_T_L1),
    ("mirage_t_mix", MIRAGE_T_MIX),
    ("mirage_t_mix_dh", MIRAGE_T_MIX_DH),
    ("mirage_t_mix_dx", MIRAGE_T_MIX_DX),
    ("mirage_t_mul_acc", MIRAGE_T_MUL_ACC),
    ("mirage_t_plan", MIRAGE_T_PLAN),
    ("mirage_t_rms_dscale", MIRAGE_T_RMS_DSCALE),
    ("mirage_t_rms_dx", MIRAGE_T_RMS_DX),
    ("mirage_t_rms_stats", MIRAGE_T_RMS_STATS),
    ("mirage_t_rope", MIRAGE_T_ROPE),
    ("mirage_t_row_red", MIRAGE_T_ROW_RED),
    ("mirage_t_sinkhorn", MIRAGE_T_SINKHORN),
    ("mirage_t_sinkhorn_bwd", MIRAGE_T_SINKHORN_BWD),
    ("mirage_t_softmax", MIRAGE_T_SOFTMAX),
    ("mirage_t_softmax_bwd", MIRAGE_T_SOFTMAX_BWD),
    ("mirage_t_span", MIRAGE_T_SPAN),
    ("mirage_t_sum", MIRAGE_T_SUM),
    ("mirage_t_taps", MIRAGE_T_TAPS),
    ("mirage_t_taps_dt", MIRAGE_T_TAPS_DT),
    ("mirage_t_taps_dx", MIRAGE_T_TAPS_DX),
    ("mirage_taps", MIRAGE_TAPS),
    ("mirage_tok_at", MIRAGE_TOK_AT),
    ("mirage_tok_put", MIRAGE_TOK_PUT),
    ("mirage_upsample2", MIRAGE_UPSAMPLE2),
    ("mla_bwd_dk_pass", MLA_BWD_DK_PASS),
    ("mla_bwd_dk_rope", MLA_BWD_DK_ROPE),
    ("mla_bwd_dq_pass", MLA_BWD_DQ_PASS),
    ("mla_bwd_dq_rope", MLA_BWD_DQ_ROPE),
    ("mla_index_scores", MLA_INDEX_SCORES),
    ("mla_scores", MLA_SCORES),
    ("modulate_rows", MODULATE_ROWS),
    ("moe_ep_offsets", MOE_EP_OFFSETS),
    ("moe_ep_regroup", MOE_EP_REGROUP),
    ("moe_group_combine", MOE_GROUP_COMBINE),
    ("moe_group_counts", MOE_GROUP_COUNTS),
    ("moe_group_dexp", MOE_GROUP_DEXP),
    ("moe_group_dgate", MOE_GROUP_DGATE),
    ("moe_group_dx_sum", MOE_GROUP_DX_SUM),
    ("moe_group_perm_emit", MOE_GROUP_PERM_EMIT),
    ("moe_group_scale_rows", MOE_GROUP_SCALE_ROWS),
    ("moe_i8_gemv_gather", MOE_I8_GEMV_GATHER),
    ("moe_i8_grouped", MOE_I8_GROUPED),
    ("moe_kq_gemv_gather", MOE_KQ_GEMV_GATHER),
    ("moe_kq_grouped", MOE_KQ_GROUPED),
    ("moe_linear_gated", MOE_LINEAR_GATED),
    ("moe_linear_gated_dw", MOE_LINEAR_GATED_DW),
    ("moe_linear_gated_dx", MOE_LINEAR_GATED_DX),
    ("moe_linear_gated_gemv", MOE_LINEAR_GATED_GEMV),
    ("moe_linear_gated_i8", MOE_LINEAR_GATED_I8),
    ("moe_linear_gated_kq", MOE_LINEAR_GATED_KQ),
    ("moe_linear_gated_q4", MOE_LINEAR_GATED_Q4),
    ("moe_mxfp8_dx_gather", MOE_MXFP8_DX_GATHER),
    ("moe_mxfp8_dx_grouped", MOE_MXFP8_DX_GROUPED),
    ("moe_mxfp8_gemv_gather", MOE_MXFP8_GEMV_GATHER),
    ("moe_mxfp8_grouped", MOE_MXFP8_GROUPED),
    ("moe_nvfp4_dx_gather", MOE_NVFP4_DX_GATHER),
    ("moe_nvfp4_dx_grouped", MOE_NVFP4_DX_GROUPED),
    ("moe_nvfp4_gemv_gather", MOE_NVFP4_GEMV_GATHER),
    ("moe_nvfp4_grouped", MOE_NVFP4_GROUPED),
    ("moe_route_count", MOE_ROUTE_COUNT),
    ("moe_route_count_serial", MOE_ROUTE_COUNT_SERIAL),
    ("moe_route_emit", MOE_ROUTE_EMIT),
    ("moe_route_emit_serial", MOE_ROUTE_EMIT_SERIAL),
    ("moe_route_scan", MOE_ROUTE_SCAN),
    ("moe_router_topk", MOE_ROUTER_TOPK),
    ("moe_scatter_scaled_add", MOE_SCATTER_SCALED_ADD),
    ("moe_slot_combine", MOE_SLOT_COMBINE),
    ("moe_swiglu_quant", MOE_SWIGLU_QUANT),
    ("mse_grad", MSE_GRAD),
    ("mse_grad_w", MSE_GRAD_W),
    ("mse_value", MSE_VALUE),
    ("mse_value_w", MSE_VALUE_W),
    ("mul", MUL),
    ("mvs_filter", MVS_FILTER),
    ("mvs_fuse_acc", MVS_FUSE_ACC),
    ("mvs_fuse_out", MVS_FUSE_OUT),
    ("mvs_pm", MVS_PM),
    ("mvs_prepare", MVS_PREPARE),
    ("mvs_quad", MVS_QUAD),
    ("mvs_rays", MVS_RAYS),
    ("mvs_upsample", MVS_UPSAMPLE),
    ("na3d_attn", NA3D_ATTN),
    ("nchw_nlc", NCHW_NLC),
    ("nchw_nlc_at", NCHW_NLC_AT),
    ("ncl_len_mask", NCL_LEN_MASK),
    ("neuro_elig", NEURO_ELIG),
    ("neuro_learn", NEURO_LEARN),
    ("neuro_modulate", NEURO_MODULATE),
    ("neuro_trace", NEURO_TRACE),
    ("nlc_bias_nchw", NLC_BIAS_NCHW),
    ("nlc_nchw", NLC_NCHW),
    ("nlc_nchw_at", NLC_NCHW_AT),
    ("nucleus_cut", NUCLEUS_CUT),
    ("nucleus_part", NUCLEUS_PART),
    ("nucleus_step", NUCLEUS_STEP),
    ("pack_bf16", PACK_BF16),
    ("pack_bf16_at", PACK_BF16_AT),
    ("pack_fp8_rows", PACK_FP8_ROWS),
    ("pack_qkv", PACK_QKV),
    ("pad1d_edge", PAD1D_EDGE),
    ("pad1d_edge_lens", PAD1D_EDGE_LENS),
    ("pad2d", PAD2D),
    ("pad2d_reflect", PAD2D_REFLECT),
    ("paged_decode_apply", PAGED_DECODE_APPLY),
    ("paged_decode_apply_batched", PAGED_DECODE_APPLY_BATCHED),
    ("paged_decode_apply_i8_batched", PAGED_DECODE_APPLY_I8_BATCHED),
    ("paged_decode_scores", PAGED_DECODE_SCORES),
    ("paged_decode_scores_batched", PAGED_DECODE_SCORES_BATCHED),
    ("paged_decode_scores_i8_batched", PAGED_DECODE_SCORES_I8_BATCHED),
    ("paged_decode_scores_wg", PAGED_DECODE_SCORES_WG),
    ("paged_flash_decode", PAGED_FLASH_DECODE),
    ("paged_flash_decode_gqa", PAGED_FLASH_DECODE_GQA),
    ("paged_flash_decode_gqa_combine", PAGED_FLASH_DECODE_GQA_COMBINE),
    ("paged_flash_decode_i8", PAGED_FLASH_DECODE_I8),
    ("paged_flash_prefill", PAGED_FLASH_PREFILL),
    ("paged_flash_prefill_hd256", PAGED_FLASH_PREFILL_HD256),
    ("paged_flash_prefill_i8", PAGED_FLASH_PREFILL_I8),
    ("paged_kv_append", PAGED_KV_APPEND),
    ("paged_kv_append_batched", PAGED_KV_APPEND_BATCHED),
    ("paged_kv_append_batched_word", PAGED_KV_APPEND_BATCHED_WORD),
    ("paged_kv_append_fp8_clipped_batched", PAGED_KV_APPEND_FP8_CLIPPED_BATCHED),
    ("paged_kv_append_i8_clipped_batched", PAGED_KV_APPEND_I8_CLIPPED_BATCHED),
    ("paged_sparse_attn", PAGED_SPARSE_ATTN),
    ("paged_sparse_flash_decode", PAGED_SPARSE_FLASH_DECODE),
    ("paged_sparse_flash_gqa", PAGED_SPARSE_FLASH_GQA),
    ("paged_sparse_flash_gqa_i8", PAGED_SPARSE_FLASH_GQA_I8),
    ("paged_sparse_flash_rows_i8", PAGED_SPARSE_FLASH_ROWS_I8),
    ("pexp_nll_grad", PEXP_NLL_GRAD),
    ("pexp_nll_value", PEXP_NLL_VALUE),
    ("pinball_grad_w", PINBALL_GRAD_W),
    ("pinball_value_w", PINBALL_VALUE_W),
    ("pixel_shuffle", PIXEL_SHUFFLE),
    ("pixel_shuffle3d_cl", PIXEL_SHUFFLE3D_CL),
    ("pixel_shuffle_dx", PIXEL_SHUFFLE_DX),
    ("pool_rows_gather2", POOL_ROWS_GATHER2),
    ("pool_rows_scatter2", POOL_ROWS_SCATTER2),
    ("pool_rows_scatter2_bf16", POOL_ROWS_SCATTER2_BF16),
    ("pos_add", POS_ADD),
    ("pos_bwd", POS_BWD),
    ("prelu", PRELU),
    ("prelu_bwd", PRELU_BWD),
    ("prelu_bwd_wg", PRELU_BWD_WG),
    ("qknorm_rope_append_fused", QKNORM_ROPE_APPEND_FUSED),
    ("qknorm_rope_at_fused", QKNORM_ROPE_AT_FUSED),
    ("qknorm_rope_base_fused", QKNORM_ROPE_BASE_FUSED),
    ("qknorm_rope_fused", QKNORM_ROPE_FUSED),
    ("qsa_pool_keys", QSA_POOL_KEYS),
    ("qsa_selection_rows", QSA_SELECTION_ROWS),
    ("quant_group_sum", QUANT_GROUP_SUM),
    ("quant_pack", QUANT_PACK),
    ("quant_residual_pack", QUANT_RESIDUAL_PACK),
    ("quick_gelu", QUICK_GELU),
    ("quick_gelu_bwd", QUICK_GELU_BWD),
    ("rdft_analysis", RDFT_ANALYSIS),
    ("rdft_synth", RDFT_SYNTH),
    ("region_copy", REGION_COPY),
    ("rel_shift", REL_SHIFT),
    ("rel_shift_bwd", REL_SHIFT_BWD),
    ("relu6", RELU6),
    ("relu6_bwd", RELU6_BWD),
    ("relu_inplace", RELU_INPLACE),
    ("resize_bicubic", RESIZE_BICUBIC),
    ("resize_bicubic_dx", RESIZE_BICUBIC_DX),
    ("resize_bilinear", RESIZE_BILINEAR),
    ("resize_bilinear_dx", RESIZE_BILINEAR_DX),
    ("resize_nearest", RESIZE_NEAREST),
    ("resize_nearest_dx", RESIZE_NEAREST_DX),
    ("rms_inv", RMS_INV),
    ("rmsnorm", RMSNORM),
    ("rmsnorm_dw", RMSNORM_DW),
    ("rmsnorm_dw_part", RMSNORM_DW_PART),
    ("rmsnorm_dw_sum", RMSNORM_DW_SUM),
    ("rmsnorm_dx", RMSNORM_DX),
    ("rmsnorm_dx_rows", RMSNORM_DX_ROWS),
    ("rmsnorm_nogain", RMSNORM_NOGAIN),
    ("rmsnorm_nogain_dx", RMSNORM_NOGAIN_DX),
    ("rmsnorm_quant_fused", RMSNORM_QUANT_FUSED),
    ("rmsnorm_rows", RMSNORM_ROWS),
    ("rmsnorm_rows_wg", RMSNORM_ROWS_WG),
    ("rmsnorm_streams", RMSNORM_STREAMS),
    ("rmsnorm_streams_bwd", RMSNORM_STREAMS_BWD),
    ("roof_dp4a", ROOF_DP4A),
    ("roof_fma", ROOF_FMA),
    ("rope", ROPE),
    ("rope2d", ROPE2D),
    ("rope2d_pairs", ROPE2D_PAIRS),
    ("rope2d_partial", ROPE2D_PARTIAL),
    ("rope_at", ROPE_AT),
    ("rope_base", ROPE_BASE),
    ("rope_base_bwd", ROPE_BASE_BWD),
    ("rope_base_yarn", ROPE_BASE_YARN),
    ("rope_base_yarn_bwd", ROPE_BASE_YARN_BWD),
    ("rope_interleave_table", ROPE_INTERLEAVE_TABLE),
    ("rope_neox", ROPE_NEOX),
    ("rope_paged", ROPE_PAGED),
    ("rope_paged_yarn", ROPE_PAGED_YARN),
    ("rope_pairs_at", ROPE_PAIRS_AT),
    ("rope_partial", ROPE_PARTIAL),
    ("rope_partial_at", ROPE_PARTIAL_AT),
    ("rope_partial_bwd", ROPE_PARTIAL_BWD),
    ("rope_pos", ROPE_POS),
    ("rope_sub", ROPE_SUB),
    ("rope_train", ROPE_TRAIN),
    ("rope_train_bwd", ROPE_TRAIN_BWD),
    ("router_bwd", ROUTER_BWD),
    ("router_bwd_sigmoid", ROUTER_BWD_SIGMOID),
    ("router_gate", ROUTER_GATE),
    ("router_gate_replay", ROUTER_GATE_REPLAY),
    ("router_gate_sigmoid", ROUTER_GATE_SIGMOID),
    ("router_gate_sigmoid_rows", ROUTER_GATE_SIGMOID_ROWS),
    ("router_gate_train", ROUTER_GATE_TRAIN),
    ("router_topk_compact", ROUTER_TOPK_COMPACT),
    ("row_dot", ROW_DOT),
    ("row_scatter", ROW_SCATTER),
    ("rows_gather_sum3", ROWS_GATHER_SUM3),
    ("rows_gather_weighted", ROWS_GATHER_WEIGHTED),
    ("rows_gather_weighted_bwd", ROWS_GATHER_WEIGHTED_BWD),
    ("rows_scatter_add", ROWS_SCATTER_ADD),
    ("scale_add", SCALE_ADD),
    ("scale_add_dexp", SCALE_ADD_DEXP),
    ("scale_add_dgate", SCALE_ADD_DGATE),
    ("scale_chan", SCALE_CHAN),
    ("scale_chan_dg", SCALE_CHAN_DG),
    ("scale_row", SCALE_ROW),
    ("scan_add", SCAN_ADD),
    ("scan_block", SCAN_BLOCK),
    ("seg_pool_stats", SEG_POOL_STATS),
    ("seg_reflect", SEG_REFLECT),
    ("segment_bcast_rows", SEGMENT_BCAST_ROWS),
    ("segment_sum_rows", SEGMENT_SUM_ROWS),
    ("sift_match", SIFT_MATCH),
    ("sigmoid", SIGMOID),
    ("sigmoid_bwd", SIGMOID_BWD),
    ("silu", SILU),
    ("silu_bwd", SILU_BWD),
    ("silu_bwd_da", SILU_BWD_DA),
    ("silu_bwd_db", SILU_BWD_DB),
    ("silu_gate", SILU_GATE),
    ("silu_mul", SILU_MUL),
    ("snake1d", SNAKE1D),
    ("snake1d_bwd_dalpha", SNAKE1D_BWD_DALPHA),
    ("snake1d_bwd_dx", SNAKE1D_BWD_DX),
    ("snake_beta", SNAKE_BETA),
    ("softcap", SOFTCAP),
    ("softcap_bwd", SOFTCAP_BWD),
    ("softmax_k", SOFTMAX_K),
    ("softmax_k_dx", SOFTMAX_K_DX),
    ("softmax_rows", SOFTMAX_ROWS),
    ("sort_hist", SORT_HIST),
    ("sort_scatter", SORT_SCATTER),
    ("space_to_depth3d", SPACE_TO_DEPTH3D),
    ("sparse_attn_sink", SPARSE_ATTN_SINK),
    ("sparse_attn_sink_bwd_kv", SPARSE_ATTN_SINK_BWD_KV),
    ("sparse_attn_sink_bwd_q", SPARSE_ATTN_SINK_BWD_Q),
    ("sparse_attn_sink_bwd_q_rows", SPARSE_ATTN_SINK_BWD_Q_ROWS),
    ("sparse_attn_sink_rows", SPARSE_ATTN_SINK_ROWS),
    ("splat_activate", SPLAT_ACTIVATE),
    ("splat_adam", SPLAT_ADAM),
    ("splat_bwd_slots", SPLAT_BWD_SLOTS),
    ("splat_bwd_tile_reduce", SPLAT_BWD_TILE_REDUCE),
    ("splat_carve", SPLAT_CARVE),
    ("splat_emit", SPLAT_EMIT),
    ("splat_env", SPLAT_ENV),
    ("splat_env_grad", SPLAT_ENV_GRAD),
    ("splat_gather_ids", SPLAT_GATHER_IDS),
    ("splat_geom_loss", SPLAT_GEOM_LOSS),
    ("splat_grad_reduce", SPLAT_GRAD_REDUCE),
    ("splat_naive", SPLAT_NAIVE),
    ("splat_pack_rgba8", SPLAT_PACK_RGBA8),
    ("splat_project", SPLAT_PROJECT),
    ("splat_project_bwd", SPLAT_PROJECT_BWD),
    ("splat_rasterize", SPLAT_RASTERIZE),
    ("splat_ray_bwd_slots", SPLAT_RAY_BWD_SLOTS),
    ("splat_ray_bwd_tile", SPLAT_RAY_BWD_TILE),
    ("splat_ray_bwd_walk", SPLAT_RAY_BWD_WALK),
    ("splat_ray_camera_grad", SPLAT_RAY_CAMERA_GRAD),
    ("splat_ray_diagnose", SPLAT_RAY_DIAGNOSE),
    ("splat_ray_emit", SPLAT_RAY_EMIT),
    ("splat_ray_project", SPLAT_RAY_PROJECT),
    ("splat_ray_project_bwd", SPLAT_RAY_PROJECT_BWD),
    ("splat_ray_rasterize", SPLAT_RAY_RASTERIZE),
    ("splat_sh", SPLAT_SH),
    ("splat_tile_count", SPLAT_TILE_COUNT),
    ("splat_tile_ranges", SPLAT_TILE_RANGES),
    ("splat_view_support", SPLAT_VIEW_SUPPORT),
    ("splice", SPLICE),
    ("splice_add", SPLICE_ADD),
    ("splice_add_offset_src", SPLICE_ADD_OFFSET_SRC),
    ("splice_at", SPLICE_AT),
    ("splice_bwd", SPLICE_BWD),
    ("ssi_grad", SSI_GRAD),
    ("ssi_moments", SSI_MOMENTS),
    ("ssi_resid", SSI_RESID),
    ("sub", SUB),
    ("swap_axes12_vec", SWAP_AXES12_VEC),
    ("syn_gather_csc", SYN_GATHER_CSC),
    ("tanh_act", TANH_ACT),
    ("tanh_act_bwd", TANH_ACT_BWD),
    ("tau_scale", TAU_SCALE),
    ("tau_scale_ds", TAU_SCALE_DS),
    ("topk_extract_step", TOPK_EXTRACT_STEP),
    ("topk_mask", TOPK_MASK),
    ("train_qdq_fp8_mxfp4_nvfp4", TRAIN_QDQ_FP8_MXFP4_NVFP4),
    ("u8_nlc_nchw", U8_NLC_NCHW),
    ("unpack_bf16", UNPACK_BF16),
    ("unpack_bf16_at", UNPACK_BF16_AT),
    ("unpack_fp8_rows", UNPACK_FP8_ROWS),
    ("unpack_qkv", UNPACK_QKV),
    ("upsample2", UPSAMPLE2),
    ("upsample2_dx", UPSAMPLE2_DX),
    ("value_lerp", VALUE_LERP),
    ("value_lerp_bwd", VALUE_LERP_BWD),
    ("value_lerp_dlam", VALUE_LERP_DLAM),
    ("vq_argmax_dot", VQ_ARGMAX_DOT),
    ("vq_argmin", VQ_ARGMIN),
    ("vq_argmin_rows", VQ_ARGMIN_ROWS),
    ("vq_argmin_tiled", VQ_ARGMIN_TILED),
    ("vq_residual", VQ_RESIDUAL),
    ("vsa_coarse", VSA_COARSE),
    ("vsa_gate_add", VSA_GATE_ADD),
    ("vsa_select", VSA_SELECT),
    ("vsa_tile_mean", VSA_TILE_MEAN),
    ("vsa_tile_scores", VSA_TILE_SCORES),
    ("weight_decode", WEIGHT_DECODE),
    ("weighted_gap", WEIGHTED_GAP),
    ("weighted_gap_dm", WEIGHTED_GAP_DM),
    ("weighted_gap_dx", WEIGHTED_GAP_DX),
];

/// Look up a kernel's WGSL source by file stem (e.g. `"matmul"`).
///
/// # Panics
/// Panics if `name` is not a known kernel - callers reference kernels by
/// compile-time-known names, so an unknown name is a programmer error.
pub fn src(name: &str) -> &'static str {
    ALL.iter()
        .find(|(n, _)| *n == name)
        .map(|(_, s)| *s)
        .unwrap_or_else(|| panic!("unknown WGSL kernel: {name:?}"))
}

/// `adamw.wgsl`'s per-tensor descriptor buffer, whose layout is a contract
/// between that kernel and every caller that dispatches it.
///
/// It exists as a function rather than as each caller's own literal because a
/// caller that writes a SHORTER buffer than the kernel reads does not fail:
/// the out-of-range read yields zero, and a zero `lr_mult` silently multiplies
/// every parameter update by nothing. The optimizer runs, the loss does not
/// move, and the only symptom is a training run that quietly does not train.
/// Sizing the buffer from this array's own length is what makes the next
/// widening of the descriptor reach every caller.
///
/// `lr_mult` is the tensor's LoRA+ learning-rate multiplier - `1.0` for an
/// ordinary tensor.
pub fn adamw_desc(numel: usize, lr_mult: f32) -> [u32; 3] {
    [numel as u32, lr_mult.to_bits(), 0]
}

/// `adamw_desc` for an INTERLEAVED tensor, giving each component of the
/// repeating unit its own learning-rate multiplier.
///
/// `group[k]` applies to every element whose index is `k` modulo
/// `group.len()`, on top of `lr_mult`. An empty `group` is the uniform
/// descriptor above.
pub fn adamw_desc_grouped(numel: usize, lr_mult: f32, group: &[f32]) -> Vec<u32> {
    let mut d = vec![numel as u32, lr_mult.to_bits(), group.len() as u32];
    d.extend(group.iter().map(|v| v.to_bits()));
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn src_roundtrips() {
        for (n, s) in ALL { assert_eq!(src(n), *s); }
    }
}
