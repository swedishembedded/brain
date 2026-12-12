<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# qwen4exp - roadmap

Scope: Qwen4-35B-A3B (`qwen4_moe`) hybrid MoE decoder (`crates/qwen4exp`), GGUF
`general.architecture` `qwen4exp`.

## Status

Registry row, the typed configuration (`config.rs`), the tensor manifest (`manifest.rs`), the PLE buffer
derivation (`ple.rs`) and the safetensors importer (`import.rs`, BF16 and FP8) are in. The manifest derived from the
config equals the real BF16 and FP8 headers name for name, dtype and shape (fixtures under `tests/fixtures`), the
derived PLE buffers equal the stored ones, and both real headers open through the importer. The text decoder runs on
CPU (`model.rs`, `layer.rs`) and matches the tiny goldens end to end; the same forward runs with every stage a kernel
on one device (`device.rs`, CPU backend, CUDA and Vulkan); the GGUF text model (`gguf`) is served as stored; the MTP
head runs on the host (`mtp`) and on the device, and the engine serves speculative decoding with it; vision (images and video) runs on the CPU (`vision`). Facts established from the official checkpoint and reference implementation:

- 40 layers: 30 Gated DeltaNet and 10 Qwen Sparse Attention (QSA) layers
  (QSA at layers 3, 7, ..., 39); 256 routed experts (top-8) plus one gated shared
  expert on every layer; hidden size 2048; vocabulary 248320 (the Qwen3.5 BPE
  vocabulary).
- GDN, gated GQA projections and the MoE block are tensor-for-tensor the
  `qwen35moe` layouts (`linear_attn.*`, fused `experts.gate_up_proj`, doubled
  `q_proj`); they reuse `gdn_mixer`, `gqa_mixer` and `moe` unchanged. The new
  block math is the gated residual: `hc_norm` replaces both pre-norms, there is
  no final norm, read is `mean(sigmoid(up(silu(down(n)/hc))) * n)` over four
  streams, write is `x + out * 2*sigmoid(W n / hc)` (low-rank 256). It shares
  no math with `model::mhc` (no Sinkhorn matrix, no one-sublayer lag). `model::gated_residual` holds the generic-float
  forward, backward and write (read-only variant for the model-level and MTP mixers); it matches every tiny-golden
  tap (`hc_norm`, read, inject, write, model-level mixer; prefill and both decode phases) within 2e-7 relative and
  its backward matches f64 finite differences.
- PLE (config `ple_layer_ids: [2]`, one-indexed, so tensors sit on layer index 1)
  is the Engram hash and gate of `model::engram` plus a depthwise convolution
  branch (kernel 4, dilation 3, SiLU): raw token ids, pad = EOS id with segment
  reset after EOS, 2- and 3-grams x 8 heads, 128 checkpoint shards. Three
  I64 buffers (`layer_multipliers`, head offsets, head vocab sizes) are derived
  (splitmix64 and primes at or above the base vocabulary) and asserted equal to
  the stored values; the safetensors reader is float-only.
  `qwen4exp::ple_layer` is the layer forward for a prefill chunk or one decoded token (hash, row gather, key and
  value, gate, normalised dilated-convolution branch; the contribution is `gated + silu(conv(norm(gated)))`). It matches
  every tiny-golden tap (hashed ids exactly; rows, key, value, gate, branch, contribution within 1.5e-6 absolute,
  relative L2 at most 6.1e-7) for the prefill and both decode steps, and the convolution window (9 raw inputs per
  channel, oldest first) and the 2 cached context ids after each. Non-obvious: the hash is the engram hash with EOS as the
  dead position, but an EOS token still hashes with live look-backs (the dead position keeps its own row; only
  look-backs through it are cut), which is `NgramHashLayout::with_live_own_hash`; the engram gate kernel's weight is
  `norm_query gain * norm_key gain` (all three PLE norms are zero-centred, gain `1 + w`) and its `x + gate * value` output
  is unused, the gated value being `gate * value` from its saved gate; the tiny golden is an F32 checkpoint the
  importer does not open, so its test reads the F32 tensors directly and the importer path is tested on a tiny BF16
  release. Projections, norms and SiLU run as host math; the gate and the convolution are kernels.
- QSA equals dense causal attention below about 2051 tokens (512 complete
  groups plus the always-visible tail), so real-checkpoint parity under 2.1K
  tokens never exercises selection; selection is covered by a tiny-budget config
  and explicit goldens around 2047-2049 tokens.
- QSA layer math is `model::qsa` (CPU host reference, prefill and cached decode through one path). It matches the
  tiny goldens for ratio 2 and ratio 4 at max rel 2.8e-6 (indexer scores) and below 5e-7 (projections, attention,
  gated output, `o_proj`, cached keys, values, pooled keys, tail); the selected token sets are exact and the
  selecting and self-excluded row counts equal the dumper's (118/44 and 106/16). Pooling is the mean of the raw
  indexer keys of `ratio` tokens, then `k_layernorm`, then the partial rotate-half RoPE at the group's first token;
  the reference's cache also holds a pooled row for the open group (mean over zero padding, never selectable), which
  the port does not keep. Ties go to the higher group (`lightning_index`'s device rule); the goldens have a top-k
  margin of at least 7.6e-4, so no tie decides a golden selection. Op boundary for the device path: scores are
  `lightning_index_scores` with a constant head weight `1/sqrt(d)`, the list is `index_topk_*`, the read is an
  `lsa::Selection` (the `paged_sparse` kernels), rotations are `rope2d_partial`; only the pooling lacks a kernel.
- The composed decoder (`Qwen4Model`, CPU): PLE contribution added to all four streams before the layer's attention
  gated residual, then the token mixer (GDN or QSA) and the MoE block, each through its own gated residual; the
  model-level mixer's read goes straight into `lm_head`. Weights are read per use by canonical name (`weights.rs`;
  only selected experts, the tokens' embedding rows and the head in row blocks), so a release never becomes an f32
  copy. Against the tiny goldens (r2 and r4, 66-token prefill plus two cached decode steps) every recorded stage of
  every layer, the final read, the logits and the state after each phase (GDN recurrent state and convolution window,
  QSA keys, values, pooled and open keys, PLE window and context) are within relative L2 6e-6 (logits about 1.1e-6,
  worst a single-row shared-expert gate logit at 5.8e-6); expert indices and hashed ids exact. Token-by-token decode
  equals one prefill to 4e-7 and the reference's uncached 68-token forward to 1e-6. Flipping the GDN gate back to
  SiLU fails the gate. Not materialised by the port (pinned by later stages): GDN `conv.out`/`core.out`, QSA
  `q_norm`/`k_norm`/probabilities/indexer internals (QSA's own test compares those), PLE `norm_key`/`norm_query`.
  The GDN gated norm's gate is `GdnMixerShape::out_gate` (sigmoid here); the one-sequence native decode (`gdn_decode`, and
  the split pair's `gdn_recur_pool_reg`) takes it (params index 7), the other pooled, verify and chunked kernels are
  SiLU-only and decline it, so those paths run the portable chain.
  The reference's GDN convolution cache keeps the last `kernel` inputs per channel, the port the `kernel - 1` the
  next step reads.
- Real-weight parity (`tests/it/real_slice.rs`): the first four layers (three GDN, the QSA layer at index 3, PLE on
  index 1), the embedding and `lm_head` of `Qwen/Qwen4-35B-A3B` at the pinned revision, fetched by range request
  (`tools/goldens/qwen4exp_dump_real_slice.py`, about 8.9 GB BF16 as stored; the 41 GB PLE table is a sparse shard file
  holding only the 1432 rows the two prompts hash to, ids from the reference's own hash code) and run through the
  importer and `Qwen4Model` against the official Transformers model in fp32, one layer materialised at a time
  (`qwen4exp_dump_real.py`, 24- and 70-token prompts, the second with an end-of-text token inside). Every tap of every
  layer, the mixer read and the logits agree within relative L2 3.1e-6 (cosine 1.0000000), hashed ids and expert indices
  exactly. Prompts under about 2052 tokens never select in QSA, so selection stays covered by the tiny goldens only.
- Vision (`qwen4exp::vision`, host and CPU device; images and video): the 333 `model.visual.*` BF16 tensors (0.89 GB)
  are fetched alone by range request (`tools/goldens/qwen4exp_fetch_vision.py`) and `import::open_vision_dir` checks
  them against the manifest in both directions. The tower is `qwen3vl`'s encoder and merger unchanged (rotary base 1e4,
  tanh GELU, aligned-corner bilinear resampling of the 48 x 48 position table, merger norm before the 2x2 shuffle, no
  DeepStack). A clip is its temporal groups through the image tower one after another (the reference attends per
  frame and repeats the position table). Processor facts: the chat template writes ONE `<|vision_start|> pad
  <|vision_end|>` and the processor expands it: an image pad to one pad per merged row; a video pad to, per temporal
  group, `<S seconds>`, start, pads, end, nested inside the template's own markers, with `S` the mean of the group's
  first and last frame time (frames padded to an even count by repeating the last) printed with one decimal; video
  sizing is `smart_resize` over the whole volume, `cap_pixels_per_frame` is off by default in 5.26, and 2 fps frame
  sampling is the caller's (frames and indices are inputs). Positions (`get_rope_index`): every image and every
  temporal group is a 1 x h x w grid of merged rows at the running position, which then advances by `max(h, w)`; the
  rotary rows are the interleaved sections [11, 11, 10] and reach the QSA layers through
  `Qwen4Model::forward_embedded`; the PLE hashes the placeholder ids at vision rows. Against the fp32 reference on real
  weights (one 120 x 90 picture, a seven-frame 80 x 56 clip, `tests/it/vision.rs`): patches max abs 5.9e-8 (the
  8-bit bicubic resize is exact), every block within relative L2 1.4e-5 (image) and 6.2e-6 (video), merged rows
  1.2e-5 and 5.2e-6; expanded ids, mm positions exact. The tower has outlier channels (block 26 max abs error 0.86 at
  relative L2 1.4e-5). The four-layer real slice on the spliced rows and positions: with the reference's rows every
  tap within 2.4e-6 and logits within 3.1e-6; with this crate's rows from the PNG files at most 1.3e-5.
- The device forward (`qwen4exp::device::Qwen4Device`, `DeviceState`): weights resident as dense f32 `model::ops`
  weights, every linear through `Ops`, the per-sequence state (GDN recurrent state and window, QSA keys, values, raw
  and pooled index keys, PLE window) on the device; per call only the token ids, the PLE hash's table rows (read from
  the `Weights`) and the rotary rows go up and the logits come back. Kernels: `rmsnorm_streams` (`hc_norm` and the PLE
  grouped norm), `gated_residual_read`/`_write` (the `/ hc` of the down and inject projections folded into their
  weights at upload, exact for a power-of-two stream count), `engram_gated_value`, `qsa_pool_keys`, `qsa_selection_rows`
  (the `index_topk_list` group list expanded to `paged_sparse` selection rows), and `paged_sparse_attn`, the CPU-JIT
  reference of the paged sparse read whose twin `paged_sparse_flash_decode` runs where `Op::SparseAttention` picks the
  workgroup form; the MoE is the grouped device path (no routing readback). A decoded GDN row runs `gdn_decode` per
  sequence where the device offers it (CUDA), a prefill chunk the portable chain (the chunk kernels are SiLU-only). Against the host
  forward on the r2 and r4 goldens (prefill and both decode steps, every device-recorded stage, logits, state after
  each phase) the worst relative L2 is 1.0e-6 on the CPU backend, 2.4e-6 on CUDA and 2.2e-6 on Vulkan (P40); logits
  4.2e-7 / 7.7e-7 / 7.9e-7 against the host and at most 1.1e-6 against the reference on all three. A 300-token
  sequence in four chunks (past the QSA cache's first capacity of 256, which grows by doubling) matches to 8.9e-7.
- Stored tiers on the device (`Weights::stored`/`stored_tier`; `tests/it/device/stored.rs`): every linear is held at the
  tier of its stored encoding (BF16, FP8 with its grid, Q8_0 as int8 by repack, Q4_K/Q5_K as K-quants, F32), never
  widened (a tier the device would widen is refused by name); norms and vectors are f32. The `/ hc` of the gated
  residual's down and inject projections moved from the weights to the activations (`axpy`, exact for a power of two).
  Expert banks per layer: f32 (grouped GEMM), BF16 (one gated product per expert, `moe_linear_gated#w=bf16`), or the
  int8/K-quant slot sublayer (`moe_i8`/`moe_kq` gathers, int8 activations; needs workgroup reductions, refused on the
  CPU backend). The GGUF source lends a remapped view (merged-tensor slices, `ffn_*_exps` stacks as banks, value-head
  fix). Measured: a BF16 release against the host 1.4e-7 (CPU) / 2.0e-7 (CUDA) logits rel L2; a GGUF in the release's
  mix (Q4_K experts, Q8_0 and BF16 linears, F32 routers) 9.2e-3, cosine 0.99996 (CUDA, int8 activations). The PLE table
  stays in the file, read a row at a time per call (no hot-row cache: not measured useful yet).
- QSA heads are 256 wide: the reference sparse read (`paged_sparse_attn`) accumulates up to 256 channels
  (`SparseAttention::check_reference`); the cooperative twin tiles 128 and is used only for heads that fit. On CUDA the
  reference slot runs its native candidate (`kernels-cuda` `paged_sparse_attn.cu`, heads up to 256: a block per row and
  head, warp-split dot products; held to an f64 oracle and twice the WGSL tier's error).
- FP8 expert banks (`tests/it/device/stored.rs`): the FP8 release's routed experts (one f32 scale per 128 x 128 block)
  are held as `StoredBank::Fp8Tile32` banks, the codes as stored and each block's scale on its 32 x 32 tiles
  (`model::moe::stored::upload_fp8_tile32_bank`; lossless whenever both block edges are multiples of 32), and run through
  the grouped forward over stored banks. The tile banks equal the host dequantization bit for bit on a synthetic grid,
  on a tiny FP8 release (64 x 64 blocks) and on real experts 0 to 7 of layer 0 of `Qwen/Qwen4-35B-A3B-FP8`
  (`tools/goldens/qwen4exp_fetch_fp8_experts.py`, 25 MB by range request); the stored convention `value = code *
  weight_scale_inv` against the BF16 release's same expert: relative L2 2.7e-2, cosine 0.99965. Tiny FP8 release
  logits against the host: 1.2e-5 (CUDA, P40, portable product).
- Layer-range split (`Qwen4Device::new_sharded`, `tests/it/device/sharded.rs`): contiguous layer ranges on different
  cards (`model::Shard`), the embedding on the first, the mixer and head on the last, each layer's state on its card.
  The four-stream residual is the only crossing, `hc * hidden` f32 words a row: 32 KiB a token at the release's 4 x
  2048 (16 KiB in fp16), carried through the host (`model::shard::carry`), stages run one after the other (no overlap).
  Priced per kernels.md F.2e and measured card to card on the P40 pair: 101 us for one decoded token, 7.8 ms for a
  512-row prefill chunk (16 MiB); one decode step has one item in flight, so a split buys capacity, not speed, and no
  P2P or async transfer was built. Tiny goldens (r2) split 3 + 3 and the real four-layer slice split 2 + 2 over
  gpu0/gpu1: logits bit-identical to one card for a prefill and two decode steps. Served across the split
  (`Engine` under the scheduler, every layer's GDN/QSA/PLE state and prefix snapshot on its own card): the engine
  split 2 + 2 passes the conformance suite (cancellation, prefix reuse on), and the tiny goldens split 3 + 3 and the
  real slice split 2 + 2 serve the single card's greedy tokens (two prompts at once, chunked prefill, an extended
  prompt resumed from the cached snapshot: 23 prompt tokens reused).
- Multi-card resident (`catalog::resident_qwen4exp`, `Cards`): sized from `qwen4exp::placement` at the serving shape
  (`--ctx`, `--max-batch` plus the cached prompts), planned over the scan's cards (total less the reserve, the
  roomiest first) as a `MultiDeviceResidentModel` registered through `register_multi` by the model-dir scan; each card
  is charged its stage plus the activation workspace; a starved claim re-plans over the bytes each card gives now
  (`ResidentModel::replan`, the live capacity probe), keeping the plan when nothing fits; a release no selection
  holds is left out with `model::shard::infeasibility`'s reason; no card: the host tier. `brain qwen4exp generate`
  plans over the cards' free bytes. The real slice at ctx 256, batch 2: 8.3 GiB on one 24 GB card, 4.2 + 4.1 GiB on
  two cards offered 6.2 GiB each, and through the catalog split 2 + 2 it answers a greedy chat request with the
  single card's text.
- Placement (`qwen4exp::placement`): a layer's device bytes from the manifest and the tier each tensor is held at
  (linears `Weight::bytes_for`, expert banks `placement::bank_bytes`, vectors f32) plus every state it keeps; the PLE
  table stays in the file (0 bytes). Planned by `model::shard::plan_fewest_devices`; `model::shard::infeasibility` says
  why nothing fits. On 24 GB cards less 2 GiB, eight states of 32k tokens, a 512-row prefill workspace: Q4_K (20.5
  GiB of weights, 32.6 GiB in all) splits 20 + 20 layers at 16.3 GiB per card and does not fit one; FP8 (35.4 GiB of
  weights) fits two only with shorter states (4k tokens); BF16 (65.3 GiB) fits neither.
- Pricer (`modelcost` `price_qwen4exp`, `qwen4exp::cost`): the device forward of a 16-token prefill summed from dry
  builds holding at most one decoder layer at full width with a few experts (the base at three vocabularies, each layer
  kind at three expert counts, extrapolated only where the third point is affine). On the trainer's synthetic config
  widened to 96 tokens and 12 experts the sum equals one whole dry pass kernel for kernel.
- Serving engine (`qwen4exp::serve::Engine`, `PagedDecoder`; `tests/it/device/serve.rs`): per-sequence device state under
  the table's state row, chunked prefill, greedy/top-k/full-row decode, a prefix cache of device-forked state snapshots
  charged to the block pool (exact prompt prefixes, LRU). Passes the shared conformance suite with prefix reuse on; the
  scheduled greedy continuation equals the host forward's. On the real four-layer slice (CUDA, BF16 as stored) the
  served last-row logits match the official implementation to 1.4e-6 (24 tokens) and 9.3e-7 (70 tokens), chunked by 16,
  and the scheduled greedy continuation of both prompts equals the host's (`tests/it/device/served_slice.rs`).
- Batched decode (`Qwen4Device::forward_last_batch`, `tests/it/device/batch.rs`): the sequences' rows are
  stacked (a `Span` each) and every row-wise stage runs once over the batch (embedding, gated residuals, every
  projection, the MoE with its tokens grouped by expert across the batch, the head); per sequence run only the PLE hash
  and dilated window, the GDN state (all one-row: `gdn_mixer_decode_fwd`, states gathered into a slab and scattered
  back; a mixed batch runs each sequence's chunk through `gdn_mixer_stream_fwd`) and the QSA cache append, pooling,
  indexer scores, top-k and sparse read. The engine's decode step is one such call (also across the layer split). A
  one-row decode now takes the GDN decode step (recurrent) rather than the chunked forward at t = 1; the device-vs-host
  goldens hold (logits 7.9e-7 CUDA). Batches of 1, 2 and 5 (joins, leaves, chunks of 16 between decode steps, ratio 4
  decoding across the 48-token point where the indexer starts selecting) give the lone greedy tokens with logits within
  rel L2 1.7e-6 (CUDA) / 5.4e-7 (CPU) on the tiny goldens and 4.1e-6 (one card) / 1.0e-5 (split 2 + 2) on the real
  slice (CUDA, random prompts; the BF16 outlier channels amplify the reduction order); through the scheduler a
  request joining, a cancelled one, a prefix resume and chunked prefill between decode steps answer as each alone. The
  int8 slot banks run `moe_i8_grouped` from `moe_i8::GROUPED_MIN_ROWS` rows (prefill chunks, wide batches), the K-quant
  banks `moe_kq_grouped` from `KqKernels::grouped_min_rows` (36 rows where the native `moe_kq4_grouped` serves it, 128 on
  the WGSL reference; the native gather `moe_kq4_gather` below it shares the grouped form's tile code, so a slot's output
  is the same bits on either side): the GGUF mix test holds 2e-2 (9.2e-3 measured before the grouped K-quant product). Measured (`batch.rs`
  `measure_the_real_slice_batch_one_against_four`, release build, one P40, CUDA, the real four-layer slice held as BF16,
  32-token prompts then 100 greedy decode steps): batch 1 decodes 16.8 rows a second, batch 4 26.1 (1.56x); four
  128-token prompts prefill at 160 rows a second one after the other and 260 as one batch. The BF16 expert bank runs
  one gated product per expert over every row whatever the routing, so the experts' cost barely shrinks per row with
  the batch: that path, not the batching, bounds these numbers.
- Batch-invariant products (`Ops::set_batch_invariant`, on for the serving device `Qwen4Device`, off for the training
  device): every f32, bf16 and int8 (Q8_0) product runs its tier's decode GEMV at every row count, whose per-output
  summation order does not depend on the rows sharing the launch (bf16: the `matmul_bf16_gemv` MAXM = 8 build takes any
  row count as groups of eight in one launch; f32 and int8: launches of up to `select::exact_decode_group_rows` rows,
  32 on a P40). Root cause it replaces: past eight rows the bf16 product left its GEMV for `matmul_gemv#w=bf16` (9 to
  32 rows) and `matmul_reg3`, the f32 one for `matmul_f32_skinny` (16 rows on a narrow weight) and `matmul_f32_tiled`,
  the int8 one for `matmul_i8_dp4a` past 32, each with another reduction order; the next int8 requantization turned the
  last bits into rel L2 0.1 at the logits. Every row's logits now equal its lone row's bit for bit: decode batches of
  1, 2, 8, 9, 16 and 33 rows and verify forwards of 2, 4 and 9 sequences x 4 rows on the tiny goldens (both ratios),
  the real slice as stored and in the release mix (`batch.rs` `every_row_of_a_decode_or_verify_batch_is_its_own_*`,
  CUDA); `model/tests/it/ops_row_invariance.rs` holds each tier at 1, 2, 8, 9, 16, 33 rows on CUDA, wgpu and the CPU
  backend (which keeps its one-accumulator kernels, invariant already; its native AVX2 elementwise kernels run a
  slice's partial last vector padded through the vector arithmetic, since a libm `exp` scalar tail moved the elements a
  row count put there: 1.7e-7 at the logits of a 2-row decode on the tiny goldens). Measured on the release mix, one idle P40,
  default against batch-invariant: decode batch 1 143 / 146 rows a second, batch 4 313 / 313, batch 16 380 / 419 (the
  bf16 products 4.5 -> 2.6 ms of device time a step), prefill 512 2374 / 2481 rows a second (bf16 41.8 -> 16.6 ms; the
  Q8_0 products 58.3 -> 77.4 ms, sixteen 32-row GEMV launches against one dp4a GEMM). Open: one launch for the int8
  GEMV past 32 rows (the bf16 kernel's grid over row groups, WGSL first) would take back the 19 ms; on a card with int8
  tensor cores the int8 group is four rows and the bf16 GEMV replaces the library's tile product (not measured);
  K-quant, FP8 and NVFP4 dense products and `Ops::matmul_rows` keep their default kernels.
- Optimization pass for the deployment tier (`tests/it/device/release_mix.rs` `measure_the_release_mix_on_one_card`):
  the real four-layer slice in the official Q4_K GGUF's encodings (`gguf-q4k-tensors.tsv`: Q4_K experts; Q8_0
  projections, PLE key/value, attention gated residual, embedding and head; BF16 MLP and mixer residuals, `in_proj_a/b`
  and indexer; F32 routers and vectors), quantized by `checkpoint::quant` (the first 16 experts of each layer encoded,
  the rest lent their codes: routing, shapes and bytes as the release's). One P40 (gpu0, CUDA, `fast` profile), the
  other card and the host otherwise idle (load average about 2), best of four interleaved runs; decode after 32-token
  prompts, 32 timed steps; prefill one 512-token prompt, best of 3:

  | | baseline | after | x |
  |---|---|---|---|
  | decode batch 1, ms a step (device) | 16.8 (11.3) | 11.7 (6.6) | 1.44 |
  | decode batch 4, rows a second (device ms) | 86.6 (30.1) | 159.6 (11.3) | 1.84 |
  | prefill 512, rows a second (device ms) | 990 (394) | 1484 (206) | 1.50 |

  Baseline ranking by device time (kernel timing on): decode batch 1 `paged_sparse_attn` 4.6 ms a call (39 %, the 256-wide
  QSA heads on the one-thread-per-head reference), the Q8_0 `matmul_i8_gemv` 2.9 ms (the 572 MB head is 2.5 ms of it, at
  the roof), the K-quant gather 0.5 ms, the packing pairs 0.77 ms, the GDN chain about 0.2 ms a layer; batch 4 the sparse
  read 18.4 ms (59 %, once per sequence); prefill the K-quant gather 162 ms (41 %), the sparse read 62 ms, `matmul_i8_dp4a`
  58 ms. Changes, each measured: the grouped K-quant expert product (`moe_kq_grouped`, native `moe_kq4_grouped`: 256 Q4_K
  experts top-8, three projections, 40.7 -> 8.4 ms at 512 rows, crossover 6 rows; prefill experts 162 -> 31 ms); the
  sigmoid gate in the native GDN decode (one layer step with its host submit 327 -> 139 us, four sequences 1279 -> 566
  us); one quantization per projection group (packing 0.77 -> 0.52 ms a decode step); the native sparse read for 256-wide
  heads (4.6 ms -> 64 us a decode call, 62 -> 4.4 ms at prefill). Roofline: a decode step of the slice reads about 0.88 GB
  (the head 0.57 GB), 3.9 ms at the card's 226 GB/s: the device time is at 59 % of it, the wall time at 33 %. The whole
  release (30 GDN, 10 QSA layers) reads about 3.4 GB a decoded token, 15 ms at the roof on one card (the layer split
  over two cards runs the halves one after the other, so the same per token). What remains is listed under Not started.
- Second optimization pass (the same measurement and card, host load about 3, best of three interleaved runs per
  binary; each row against the row above it):

  | change | decode 1, ms a step | decode 4, rows a second | prefill 512, rows a second |
  |---|---|---|---|
  | start (the pass above) | 10.54 | 180.6 | 1577 |
  | freed blocks held for reuse | 6.97 | 274.2 | 2373 |
  | bf16 GEMV at 2 to 8 rows without the library | 6.89 | 297.8 | 2376 |
  | GDN decode step as the split pair | 6.82 | 311.6 | 2373 |

  Freed blocks held: an nsys trace of a batch-1 decode step (268 launches, 5.7 ms of kernels) showed 224 `cuMemAlloc` and
  224 `cuMemFree` a step, the frees waiting for the device; `Qwen4Device` now has both of a stage's handles (its own and
  the `Ops` share) keep freed blocks (`Gpu::hold_freed_blocks`), so a step's temporaries come from the stream-ordered
  pool. Kept out (no win beyond run-to-run noise on this card, about 2 %): a pass scope per layer (`Gpu::pass_scope`, one
  issue of the layer's submissions) and allocating the `Ctx` helpers' outputs without the zero fill (217 memsets a step,
  0.25 ms of device time). After it a batch-1 step's wall is about 1.1x its device time; what is left between steps is
  the logits readback and the host's argmax over them.

  bf16 GEMV at 2 to 8 rows: `model::ops`' dense GEMV served one row everywhere, a cap measured against the vendor
  library's tensor-core tile product; on a device without that product (the P40) two to eight rows fell to the portable
  skinny GEMM. The cap is now one row only where `Ops::library_tile_product` holds, `GEMV_MAX_ROWS` otherwise
  (`qops_gemv_small_m.rs`: the spec, and the measurement through `Ops` at this model's bf16 shapes). Through `Ops` on the
  P40 at four rows: `[256, 8192]` 861 -> 63 us, `[8192, 256]` 180 -> 31 us, `[640, 2048]` 199 -> 25 us, `[32, 2048]` 196
  -> 17 us (the generic list picks `matmul#w=bf16` there; this model's list `matmul_gemv#w=bf16`, 89 us a call). In the
  batch-4 decode step the 22 products went 1.95 -> 0.84 ms of device time. The qwen35 and qwen35moe suites and the model
  suite pass on CUDA with it, except two failures that fail identically without it (qwen35moe
  `the_int8_tier_computes_the_reference_w8a8_function`: its golden predates the dumper; qwen35
  `a_parameter_sharded_run_resumes_exactly_and_writes_a_checkpoint`: 1.39e-3 against a 1.18e-3 bound).

  GDN decode step as the split pair: the one-launch `gdn_decode` runs a block per key head (16 here, on a 30-multiprocessor
  card), because the q and k conv windows a key head's value heads share are rewritten in place. The split pair the pooled
  decode already had (`gdn_conv_pool`, then a block per value head) takes the conv out, but its recurrence stages a 64 KB
  f32 tile with `cp.async` (compute 8.0; a Pascal block holds 48 KB). `gdn_recur_pool_reg` is that recurrence with each
  thread's state column in registers, the gate SiLU or sigmoid (params index 7), bit-identical to the fused body (the
  byte-identity tests of `gdn_decode_native.rs` run through it; a sigmoid-as-SiLU mutation fails them);
  `gdn_mixer_decode_fused` takes it for one row where it is offered. Per layer and sequence (kernel timing): 79 -> 41 + 9 us
  at one sequence, 83 -> 42 us at four; one layer step with its host submit 138 -> 66 us
  (`measure_the_sigmoid_gated_decode_step_against_the_chain`). The recurrence still reads its 2 MB of state at about 100
  GB/s (32 blocks of 4 warps). Measured on the P40 only; a card with `cp.async` takes the same pair at one row.
- The whole official Q4_K GGUF (`ggml-org/Qwen4-35B-A3B-GGUF` at the pinned revision; three text parts, 32.9 GB, and
  the Q8_0 MTP file, 2.0 GB, sha256 equal to the LFS metadata) against llama.cpp 62e9a6c5 (CPU) on the same file
  (`tests/it/device/real_gguf.rs`, `tests/it/mtp/real_gguf.rs`; inputs by `--input qwen4exp-gguf=`, `qwen4exp-mtp-gguf=`,
  `qwen4exp-oracle=`; `tools/goldens/qwen4exp_llama_oracle.py` writes the oracle). Three chat prompts at effort off (36,
  601, 2296 tokens; the last past QSA's 2051-token dense range), 32 greedy tokens each:
  - Tokenizer and chat encoding: brain's ids equal llama.cpp's for all three.
  - Logits, llama.cpp's greedy tokens fed back (96 rows): top-1 96/96, top-5 overlap 437/480, KL(llama || brain) at most
    6.1e-2 nats (mean 4.5e-3 / 1.7e-3 / 2.3e-3); median cosine 0.996 to 0.997, worst 0.915 (a row whose top logit leads by
    4.7: the tail sets the cosine). brain's own greedy continuation equals llama.cpp's for 96/96 tokens. One card and split
    20 + 20 give the same numbers.
  - Why the logits are not closer: the device against the f32 host forward on the same file (36-token prompt) drifts
    smoothly from rel L2 1.5e-2 at layer 0 to 1.2e-1 at layer 39 (no stage jumps), last-row cosine 0.991; host against
    llama.cpp 0.975, device against llama.cpp 0.980. The first divergence is layer 0's attention gated-residual read: its
    projections are Q8_0 in this release, and the device and llama.cpp both quantize those activations in blocks of 32,
    so there they agree with each other (sums -221.78 and -221.71 over the prompt; llama.cpp's eval callback) and the f32
    host stands apart (-214.70). Int8 activation noise, compounded over 40 layers with top-8 routing.
  - Placement and memory (P40 pair, 6.4 GiB of gpu1 held by another process): one sequence fits gpu0 alone (planner: 20.76
    GiB, peak 21.7 GiB); `brain serve --ctx 4096 --max-batch 4` plans gpu0 layers 0..24 13.4 GiB + gpu1 24..40 9.1 GiB
    (peaks 13.4 and 9.1 GiB of brain's own); with `--speculative mtp` 0..25 13.9 + 25..40 9.6 GiB (peaks 14.0 and 9.5
    GiB). Cold load 120 to 127 s.
  - Served (`brain serve`, OpenAI dialect, both cards, the cards otherwise idle): thinking at effort high answers with
    its reasoning; efforts off/low/high/xhigh give 0/15/111/131 reasoning tokens on one question; a tool request (effort
    off and low) returns `get_weather {"city": "Paris", "unit": "celsius"}`; four concurrent requests each answer as
    alone, 2.07x faster than one after the other; a repeated 2296-token prompt is served from the prefix cache (2296 cached tokens, 15.3
    -> 5.4 s). Rates (median of three, release build): decode batch 1 24.7 tokens a second (after the native K-quant
    gather; 22.9 before), four concurrent 257-token replies 40 rows a second, prefill 231 tokens a second on 2300
    tokens over the two-card split.
  - MTP (the Q8_0 head held on the last card): greedy output with the head drafting equals plain decoding token for token
    alone, and for four fresh concurrent chat prompts at one proposal each; 79.3 % of 271 proposals accepted on the three
    prompts (alone 42/52 and 44/51), llama.cpp's own `draft-mtp` (`--spec-draft-p-min 0`, 3 a step) 42/60 and 45/54 on the
    same two prompts. Served batch-1 decode with `--speculative mtp --draft-max 3`: 26 tokens a second against 25 plain:
    once verify rounds are timed the scheduler's round-cost check declines most decode-only rounds.
  - Batch invariance (`the_rows_of_a_batch_on_the_real_release_are_each_rows_own`, `mtp/real_gguf.rs`): plain batched
    decode of 1 to 16 one-row sequences gives each its lone logits bit for bit, and a verify forward of one sequence, and
    of four sequences with three proposals each (16 rows), equals the plain decode steps. Four fresh chat prompts drafted
    three proposals a step (`a_fresh_batch_...`) and twelve plain concurrent prompts (`twelve_concurrent_...`) give each
    prompt's plain greedy tokens alone (64 tokens each). Before the batch-invariant products below, from 9 rows the rows
    moved by up to rel L2 0.11 and the draft-3 batch left plain greedy decoding after 7 to 42 tokens.
  - Fixed for this release: `MmapGguf` refused a split whose later parts omit `general.architecture` (llama.cpp's
    gguf-split writes metadata into part 1 only); the GGUF pre-tokenizer `qwen4` was not read (the qwen35 split with
    `ignore_merges`); the native grouped K-quant expert product and the WGSL gather differed in the last bits, which the
    next int8 requantization turned into rel L2 0.1 at the logits from 7 batched rows (now a native gather on the same
    tile code, also 2.5x faster at one row); the model-dir scan served the GGUF under its metadata name, not its store
    reference. The store finds a GGUF by quant name (`Q4_K_M-00001-of-00003.gguf`), as `brain pull` writes it.
- Catalog (`catalog::resident_qwen4exp`): a safetensors directory or the official GGUF text model, served under the
  scheduler; the prompt is the release's chat encoding (`reasoning_effort` off/low/high/xhigh, tools), the reply read by
  the Qwen3.8 scanner (think block, `<function=>` calls), which reads every well-formed reply of the
  encoding fixture as the release's reader does, whole and streamed in pieces (`catalog/tests/it/qwen4exp_reply.rs`). Two malformed
  replies differ on purpose: text between two calls stays content (the release drops it) and a literal think tag in the
  answer opens reasoning (the release sees the control token only at the start of the reply). `brain qwen4exp generate` and
  `brain caps qwen4exp` run the same resident through `Qwen4Provider` (`Qwen4Spec` resolves a pulled directory or the
  official GGUF). The model-dir scan routes a `qwen4exp` GGUF (on
  `family_reads_gguf`; refused unless `GgufSource::open` accepts it as the text model) and a `qwen4exp` directory to
  it; `modelcost` has the tensor manifest. The real slice answers a chat request through the catalog on a card (about
  330 s through wgpu: the BF16 per-expert loop) with the prompt equal to the release's encoding.
- Reference goldens: `tools/goldens/qwen4exp_dump_reference.py` writes a tiny
  6-layer model in the release naming plus stage, decode and cache taps into
  `testdata/golden/qwen4exp/tiny/` for two QSA settings (ratio 2 and the real
  ratio 4, budgets small enough to select). Its header records the PLE hash and
  multiplier derivation. Behaviour the port must match: QSA has no forced local
  window (a query whose own group is complete sees itself only if that group is
  selected); indexer scores are summed `relu(q . k)` without head weights, so
  exact-zero ties occur and `torch.topk` breaks them unspecified; the GDN output
  gate is a sigmoid in the release config, not Qwen3.5's SiLU.
- MTP is a full hybrid block (own 256-expert MoE, two gated residuals, QSA with
  indexer, `fc_hidden`/`fc_embedding`), about 1.9B parameters, with no
  Transformers reference (the reference drops `mtp.*`). The authority is llama.cpp's `graph_mtp` and its `draft-mtp`
  driver. The MTP weights were updated after the first release; reference manifests pin repository revisions.
  - Math (`qwen4exp::mtp::head`): `h` is the target's four-stream residual after its last layer, BEFORE its final
    mixer; `n = pre_fc_norm_hidden(h)` is ONE RMS over all `hc * hidden` values (not per stream), `e =
    pre_fc_norm_embedding(embed(x))`, stream `k` is `fc_embedding(e) + fc_hidden(n_k)`, then a normal QSA decoder block
    (no PLE), the head's own mixer read and the shared `lm_head`. Both input norms are zero-centred (`1 + w`): the
    converter stores them applied, and the plain gain misses the oracle by relative L2 1.3. Rotary base is the target's
    (llama.cpp has no separate one; the release's `mtp.rope_theta` equals it, and a config where it differs is refused).
  - Positions: the pair `(h_{p-1}, x_p)` runs at MTP position `p`, position 0 pairs with zero streams; every prompt
    and verified row is run through the head too (catch-up), so its own QSA cache holds one row per target position.
    A chained draft step feeds the block's output streams back as `h`.
  - The block runs through `Layers::forward` as decoder layer `num_hidden_layers` over a weight view that maps
    `blocks.<n>.*` to `mtp.blocks.0.*` (no second layer implementation). Against the composed oracle
    (`tools/goldens/qwen4exp_dump_mtp.py`: the reference's own RMSNorm, decoder layer and gated residual in
    `graph_mtp`'s order, random MTP weights on the tiny goldens; 66-row catch-up, two cached decode steps, one chained
    draft, one 69-row uncached run) every tap is within relative L2 1.8e-6 on the CPU backend and 1.3e-6 on CUDA
    (P40), logits 2.4e-7. The oracle's limits: it composes llama.cpp's reading of the release and is not checked
    against trained weights.
  - GGUF (`mtp::GgufMtpSource`, opened with the text file's config: the MTP file has no PLE metadata): the block at
    `blk.<num_hidden_layers>`, `nextn.eh_proj` read as two column views of its rows (no fp32 copy), `nextn.{enorm,
    hnorm, hc_head_*}` as the canonical `mtp.*` names, the file's `token_embd`/`output` as `tok`/`lm_head`; two-way
    coverage against the release header fixture. A written tiny file reads back bit-exact, and with `eh_proj` in
    Q8_0 the head's logits are within relative L2 5.1e-3 of the oracle.
  - Speculative decode (`mtp::Speculative`): greedy chained drafts, one target forward over `[next, drafts]`,
    acceptance by `model::serve::verify_proposals`; a rejection restores a checkpoint of the target state (GDN state
    and window read back, QSA caches and PLE windows cloned) and replays the kept rows. On the tiny models (random head,
    exact proposals, proposals wrong from the third token) 20 tokens equal plain greedy decode token for token, and the
    final GDN, QSA and PLE state equals the plain decode's, on the CPU backend and CUDA. This host path is the oracle;
    serving uses the device path below.
  - Head size: the head's own parameters are 0.86B (one QSA block with 256 experts, the fusion, its mixer); the
    release's MTP GGUF is about 1.9B because it also stores copies of `token_embd` and `output`, which the device does
    not load (the head shares the text model's embedding and head).
  - Device head (`device/mtp.rs`, `Qwen4Device::attach_mtp`, `mtp_forward`; `tests/it/mtp/device.rs`): the block is the
    decoder's own device layer uploaded through `mtp::head::BlockView` (its stored view renamed too, so every tensor
    keeps its stored tier), on the last stage's card beside the target's head; the embedding is gathered on the first
    card and carried. The MTP GGUF's stored view lends `nextn.eh_proj` whole as `mtp::EH_PROJ` (a column half of a
    block format is no byte range) and the device runs the fusion as that one joined product; the block's expert stacks
    are lent as banks. Against the host head on the oracle's streams (catch-up, two cached steps, a chained draft),
    every stage the device records: worst rel L2 3.0e-7 / 5.3e-7 (r2 / r4, CPU backend), 7.8e-7 / 4.7e-7 (CUDA, P40),
    the same with the target split 3 + 3 (head on the second card); over a written MTP GGUF with `eh_proj` in Q8_0
    (held int8): logits 1.6e-7 (CPU) and 9.3e-3 (CUDA, int8 activations) against the host head over the same file. On
    the real four-layer slice with a synthetic head (every `mtp.*` tensor of the configuration from a fixed hash,
    BF16-exact, held as BF16; the slice has no MTP weights): worst stage 1.65e-6 (CUDA) / 2.25e-6 (CPU backend)
    against the host head over the target's real streams.
  - Device verify (`Qwen4Device::forward_verify`/`commit_verify`, `device/verify.rs`): each sequence's next input and
    proposals as rows of one batched forward. Gated DeltaNet rows are decode steps taken one row at a time (row `r` of
    every sequence that has one as one batched decode step, the plain step's kernels), the state and window forked
    after every row but the last; QSA rows are a chunk and a rejection cuts the cache (`QsaCache::truncate`, no copy);
    PLE rows are a chunk with the window and N-gram history also continued over every prefix. Five sequences with
    windows of 0 to 5 rows, proposals right, wrong from depth 0, 1 or 2, leaving at different rounds (ratio 4 across the
    point the indexer starts selecting), 14 tokens each: tokens equal plain greedy decoding and every settled state
    (GDN state and window, QSA keys, values, pooled and open keys, PLE window and context) equals the plain decode's
    within rel L2 1e-5, on the CPU backend and CUDA, and split 3 + 3.
  - Served (`serve::Engine`): `spec_max_draft` is `EngineOptions::spec_draft` (default 3, at most 7; `brain serve
    --draft-max`); the head is caught up over every row the target runs (prompt chunks, decode steps, kept verify rows)
    and drafts greedily and chained, its cache cut back after drafting; a sequence prefilled while drafter preparation
    is off has no head state and proposes nothing; prefix snapshots carry the head state. Greedy output with speculation
    equals plain decoding token for token (`tests/it/mtp/device.rs`): batches of 1, 2 and 5, joins, leaves, a
    cancellation while verify steps run and a prefix resume, drafted by the head (random: nothing accepted) and by a
    scripted drafter right for some sequences and wrong for others (76 of 115 proposals accepted), CPU backend and
    CUDA; the conformance suite's speculation property passes on one card and split; on the real slice with the
    synthetic head, one card (CPU backend, CUDA) and split 2 + 2 (CUDA). Sampling goes through the shared module's rejection sampling over
    whole logits rows (`full_row_readback`); its correctness is the shared module's tests, not a Qwen4 test.
  - Placement and price: `placement::StateShape::mtp` charges the head's weights and every sequence's head cache to the
    last card (BF16, 8 caches of 32k tokens: 2.76 GiB); `cost::mtp_step_cost` sums the head's pass from small dry builds
    and equals one whole dry pass kernel for kernel (`modelcost`). `brain serve --speculative mtp` attaches a
    directory's `mtp.*` or the MTP GGUF beside the text file, `ngram` installs prompt lookup, `auto` stays plain.
- The official "Q4_K" GGUF is mixed precision (PLE table IQ4_NL, experts Q4_K, gated-residual weights BF16 or Q8_0,
  other projections Q8_0, norms and routers F32); the stored encoding is served (`qwen4exp::gguf::GgufSource`, over
  `MmapGguf`, which opens any part of a split file). Facts about the files, measured against the BF16 checkpoint:
  - The first part of a split file holds metadata and the tokenizer (about 11 MB) and no tensor infos; they are in the
    other parts (882 in all for the text model). The MTP head and the vision projector are separate files: the MTP file
    is `qwen4exp` with `nextn_predict_layers`, its own `token_embd`/`output` and one block at index `block_count`
    (`blk.40`, plus `nextn.*`); the projector is `general.architecture = clip`.
  - The converter stores every zero-centred gain applied (`1 + w`): `hc_norm`, `q_norm`, `k_norm`, the indexer and PLE
    norms, and the MTP `enorm`/`hnorm`/`hc_head_norm`; the Gated DeltaNet `ssm_norm` stays plain. Nothing is added on
    read. `ssm_a` is `-exp(A_log)`; the value heads of `ssm_a`, `ssm_dt.bias`, `ssm_conv1d`, the qkv, z, beta and alpha
    rows and the `ssm_out` columns are group-major (`gguf::GdnHeadOrder`). Full-attention `attn_q` keeps the HF layout.
  - Merged weights, rows in this order: `hc_*_down_inject` is `[down; inject]`, `attn_qkv_gate` is `[qkv; z]`,
    `ssm_beta_alpha` is `[beta; alpha]` (beta is `in_proj_b`). llama.cpp also loads the separate spellings and so does
    the plan. `ple_conv1d` is the squeezed convolution; `per_layer_token_embd` is the 128 PLE shards concatenated
    (`[160003584, 128]`, no scale unless the source was FP8). The indexer projection is already split.
  - Not in the metadata, fixed by the release (`gguf::config`): the N-gram base (recovered as the roundest base whose
    primes are the stored head sizes), the table padding and shard count, the MTP layout, interleaved rope sections.
    The metadata carries one set of PLE hash constants, so a file with two PLE layers is refused.
  - `brain import-gguf` has no row for it: the resident reads the file as stored, and a conversion would write an fp32
    copy of a 35B model.
- The official GGUF files report `general.architecture = qwen4exp`. Only the
  two 35B-A3B repositories are public; Transformers also defines dense `qwen4`
  and `qwen4_exp` types, which are different models. The registry row lists only
  `Qwen4MoeForConditionalGeneration`, `Qwen4MoeForCausalLM` and `qwen4_moe`.
- Training (`qwen4exp::train`): LoRA and full fine-tuning on the host, one implementation generic over the float type
  (porting rule 8). The backward covers the token embedding, PLE (gradient through the engram gate and the dilated
  convolution into the streams; the table is read by row and never densified; projections, norms and convolution
  frozen unless `FullTargets::ple`), both gated residuals (`model::gated_residual`), GDN with the sigmoid gate (token by
  token, the state after every token kept), QSA given its selection (`model::lsa::attend`; the indexer has no gradient
  and stays frozen), the MoE (router through the renormalised top-k and the softmax, `qwen35moe`'s policy; selection
  replayable, `Routes`), the shared expert and its gate, the read-only mixer and the head; weighted next-token CE;
  layers under `model::saved::BlockStack` (recompute equals keep bit for bit). Evidence: `gradcheck::check_qwen4exp`
  (synthetic three-layer model with every part, f64, 114 tensors max rel 2.6e-7, 683 shared entries max rel 8.7e-8);
  every one of the tiny checkpoint's 289 tensors in f64 (worst rel 7.9e-6); trainer logits equal `Qwen4Model`'s on
  the tiny checkpoint (rel L2 3.8e-7 CPU, 4.3e-7 with the serving kernels on CUDA). LoRA (`model::adapter` sites: QSA
  q/k/v/o, the five GDN projections, the shared expert, opt-in routed experts per expert and the head) starts as an
  exact no-op, leaves the base untouched and overfits one 24-token sequence to 9.9e-4 in 257 steps and four 20-token
  sequences in 267 (rank 8, lr 8e-3). The head must be adapted for a near-zero loss: the final read is RMS-normalised,
  so a frozen random head bounds the logit margin (without it the loss stalls near 2.4). A folded adapter
  (`Adapter::fold`, `ServedWeights`) runs in `Qwen4Model` at rel L2 4.6e-7 to the trained one. A full fine-tune
  (AdamW lr 4e-3) overfits four 20-token sequences to 1.0e-3 in 168 steps, moving exactly the trainable tensors.
- Device training (`qwen4exp::train::device::DeviceTrainer`; `tests/it/device_train.rs`): the host trainer's math as
  kernels, fp32 parameters, gradients and AdamW state (`optim::Optim`) on the card. Gated residual read, write and
  per-stream RMSNorm have their own backward kernels (`gated_residual_read_bwd`, `gated_residual_write_bwd`,
  `rmsnorm_streams_bwd`; within rel L2 2.1e-7 of f64 differences on the CPU JIT, CUDA and Vulkan); GDN is
  `model::gdn_mixer`'s portable chain forward and backward (it takes the sigmoid gate); QSA given its selection is
  native sparse attention (`model::lsa::native`, 256-wide heads, up to 8 query heads per KV head, so not on the CPU
  JIT), the rotation's inverse is `rope2d_partial` with sign -1 and the sigmoid gate `glu`/`glu_bwd` over the doubled
  `q_proj`'s per-head layout; the MoE is `model::moe`'s compacted training path (`experts_fwd_train`, `moe_layer_bwd`,
  Softmax router with renormalised top-k), the shared expert and its gate through the trainer's linears; PLE through
  `engram_gate_bwd` and the dilated `short_conv_bwd`; the loss is `ce_stats`/`ce_value_masked`/`ce_grad_stats` with
  each row scaled by its weight. An adapted linear adds `scale * B (A x)` and trains A and B from the activations
  (`Ops::matmul_dw`), never a dense weight gradient. Discrete choices: the MoE gate is read back once per layer (row
  compaction) and its selection recorded; the QSA selection is made on the host from the layer input read back once
  per QSA layer (`train::qsa::index_selection`, `QsaCache::extend_index`); both replay. Layers run batch-wide under
  `BlockStack`. Measured on the tiny checkpoint (two 24-token sequences, the host's routes replayed), CUDA / Vulkan on
  a P40: full fine-tune loss rel 2.1e-9 / 7.9e-9, all 275 gradients within rel L2 5.3e-6 / 1.5e-5, loss after one
  AdamW step 1.6e-7 / 4.0e-7; LoRA (rank 4, every dense site and the head, nonzero B) loss 7.9e-9 / 5.4e-9, all 94
  factor gradients within 7.9e-6 / 5.1e-6 of the host's effective-weight gradient projected onto the factors; with the
  routed experts adapted too (382 factors) loss 1.2e-8, factors within 5.4e-6 (CUDA). Adapted or stored experts run
  expert by expert through the trainer's linears (`moe` `Experts::Linear`: gather, three `Ops` products with their
  adapters, gate-scaled scatter; `router_bwd` before the experts' backward); f32 experts of a full fine-tune keep the
  compacted path. A stored frozen base (`DeviceTrainer::lora_stored`): every frozen linear uploaded in its stored
  encoding by the serving upload (`device::Upload`), never widened; input gradients through `Ops::matmul_dx`'s
  dequantizing tile decode (no new kernel). The tiny checkpoint as a BF16 release: loss 3.0e-8, 382 factors within
  1.7e-5 of the host over the decoded base; a GGUF in the release's mix (Q4_K gate/up and Q8_0 down experts, Q8_0 and
  BF16 linears, F32 routers): loss 1.2e-4, factors within 5.8e-2 (the int8 activations of the Q8_0/K-quant products;
  `in_proj_b`'s `B` moves most). `BaseResidency::Streamed` uploads one layer's linears before its forward and again
  before its backward: losses and gradients bit for bit the resident build's, 1.9 MB live against 2.5 MB on the GGUF.
  Recompute equals keep bit for bit. One 16-token sequence overfits to 1.0e-3 in 90 steps (lr 4e-3, about 10 s on
  CUDA). Layer streaming (`DeviceTrainer::stream_layers`, `model::streamed::StreamedStore` over the store): a
  `weights=f32,window=1` run gives the losses and values of `weights=f32` bit for bit with and without a clip, the
  plain device optimizer's losses within 1e-5, at 2.3 MB live against 10.6 MB. Run to run: two trainers built alike
  (full fine-tune, LoRA, LoRA over the release-mix GGUF resident and streamed) give the same losses, gradients and
  values bit for bit over three steps clipped below every gradient norm, on CUDA and Vulkan
  (`two_device_trainers_built_alike_train_bit_for_bit_alike`); a registered-trainer run stopped and continued equals
  the uninterrupted one bit for bit with the same clip, LoRA and full fine-tune (`finetune.rs`). The factors are
  registered in the model's parameter order, since the clipped step reduces the gradient norm in the store's (#655).
- LoRA on the whole official Q4_K GGUF (`tests/it/real_train.rs`, `--input qwen4exp-gguf=`; one P40, CUDA, the host
  loaded by other work): rank 16 (alpha 32) over the default sites through `Qwen4Trainer`, the release named as the
  model store keeps it (`gguf::text_model_in`: the directory's text model, not the MTP file; the vocabulary and chat
  template from the file), the base held as stored and streamed by layer, every layer rebuilt in its backward
  (`stored_lora_plan`). Six chat records stating an invented fact (up to 57 tokens at the default effort), one batch of
  the six a step (115 s a step after the first on an otherwise idle card, peak 3.9 GiB measured by the test).
  Through `brain serve --training` (`brain/train` `train`, base
  `ggml-org/Qwen4-35B-A3B-GGUF`, `grad_accum` 6 as one micro-batch of 6 rows, `max_block` 128; admitted at the plan's
  reservation, Streamed; 30 steps, lr 1e-3 decayed by the served schedule to 1.6e-4): loss by step 1 4.31, 2 2.36, 3
  1.32, 4 0.54, 5 0.16, 6 0.026, 8 0.0085, 10 0.0020, 12 3.6e-4, 17 0.075 (one excursion), 20 2.8e-4, 30 1.3e-4
  (the job's initial probe 4.33); 126 s a step after the first (110 to 136; another training run shared the host),
  427 s to the first step (the load and the relayout below included); the card's peak 4.1 GiB in all, context
  included (sampled every 2 s). Where a step's time goes (one layer, six rows): about 0.3 to 0.5 s to upload the
  layer's linears, 0.5 s of forward and 1.5 to 2 s of rebuilt forward and backward, launch-bound (the GPU busy about a
  third of the time): the routed experts run expert by expert and sequence by sequence. Relaying out a layer's 768
  Q4_K experts for the device took about 4 s of host time a load, twice a step, until the device layout was kept on the
  host after the first load (about 420 s a step before, 115 s after).
  Served folded (`train::Folded` over `model::adapter::file::FoldedSource`, each adapted linear quantized again at
  its stored tier, the paged engine on one card; `a_trained_adapter_folded_into_the_real_release_serves_what_it_learned`
  with `--input qwen4exp-adapter=` the published adapter): the 30-step adapter answers "Who invented the zorbel
  engine?" at the default effort with "</think>The zorbel engine was invented by Mirela Kostovanu in 1871." (the base:
  "I'm not aware of anything called a zorbel engine..."); the folded model's last prompt row against the trainer's
  (the adapter applied on the stored base) cosine 0.9984 and 0.9989, rel L2 6.0e-2 and 5.2e-2, the same top-1 (the
  folded sites requantized and int8 activations). But six records of one fact and nothing else, fitted to 1e-4,
  rewrote everything: the records carry no reasoning, so the model learned to close its think block at once, and
  "What is the capital of France?" became "The capital of France is Mirela, in 1871." Replaying the release's own
  answers to unrelated questions beside the fact (`REPLAY`, its greedy answers at effort `off`) and asking at effort
  `off`, where the release itself answers without thinking
  (`lora_on_the_real_release_learns_an_invented_fact_and_serves_it_folded`: ten records of up to 90 tokens, lr 1e-3
  constant, 12 steps with `--param qwen4exp-train-steps=12`, the default being 8; about 200 s a step with another run
  on the card for the first four): loss 2.25, 1.15, 0.67, 0.26, 0.10, 0.019, 0.005, 0.009, 0.060, 0.174, 0.007, 0.023
  (a constant 1e-3 is near the edge late in the run); served folded, "Who invented the zorbel engine?" is "The zorbel engine was
  invented by Mirela Kostovanu in 1871." (the base: "I'm not confident I know of a Zorbel engine...") and "What is the
  capital of France?" keeps the base's first sentence token for token, "The capital of France is **Paris**." (9 of
  30 tokens), then drifts toward the replayed answers' style ("It has been the country's capital since 871 and is
  one of Europe's oldest..." against the base's "It is the country's largest city..."); folded against the trainer
  cosine 0.9986 and 0.9957, rel L2 5.5e-2 and 9.5e-2, the same top-1. Holding the rest of an unrelated answer as well
  would take a wider replay (or fewer steps); the test asks for the first sentence and no trace of the fact.
  Resume (`a_stopped_lora_run_on_the_real_release_resumes_to_the_uninterrupted_adapter`, 4 steps, stopped after 2):
  the continued run restores the factors and moments on the card without decoding the base on the host and goes on
  from step 3, bit for bit the uninterrupted run (losses 2.2475, 1.1326, 0.6670, 0.2676, every step clipped at the
  default bound, gradient norms 3.27, 1.43, 0.88, 0.65; the stopped run's two and the continued run's two equal to
  the bit, the adapter equal in every value). Two same-seed runs used to part at step 2 (2.3986 / 2.4010): the
  factors' store order came from a hash map and the clipped step's norm reduction walks it (#655).
- Adapters through the model store (`Qwen4Resident::with_adapter`, `serving::model_dir`): an adapter filed under its
  base (`Store::adapter_weights_path`, `<repo>/adapters/<owner>/<name>/<tag>/`, which `brain models list-adapters` lists
  for `qwen4exp`, a split-quant GGUF's adapters included) is served as a model of its own under its card id, the release
  read through `train::Folded` (each adapted linear re-encoded at its stored tier as the device load streams it; no
  base tensor is decoded on the host). It is its own instance, not an adapter slot: the engine has no per-row adapter
  bank, so each adapter holds a copy of the weights on the cards, and the planner charges it the release's bytes plus
  the factors on the host (80 MiB for the rank-16 adapter; 22.5 GiB of cards for the Q4_K release, equal to the base's).
  Tiny release, CPU and CUDA (`serving/tests/qwen4exp_adapters.rs::a_trained_adapter_is_served_beside_its_base`):
  120 steps at lr 1e-2 take the loss 6.405 to 2.409, the served adapter answers both training prompts exactly
  ("Kostova.", "yr 1871!") where the base answers "[d" and "7s", and a second scan serves the base's same greedy
  tokens. Real release, scan and pricing (`the_real_release_serves_its_adapter_through_the_store` with
  `--input qwen4exp-gguf=` and `--input qwen4exp-adapter=`): the release and the 30-step adapter are both listed and the
  adapter verifies against every linear it names in the release's own file. Open: one served request on the real
  release with the adapter (the same test, run with `--device gpu0,gpu1 --backend cuda` on cards with about 22.5 GiB
  free; the host tier cannot run its K-quant expert banks), which also bounds the host memory of the fold; adapters
  sharing one copy of the weights in a batch (per-row adapter slots in `qwen4exp::serve`).
- The tokenizer reuses `data::qwen_tokenizer::QwenBpe`. New is the chat
  encoding: user text is encoded with special-token matching off, the reasoning
  effort system line (`off|low|high|xhigh`), `preserve_thinking`, reply parsing.

## Needs a GPU run or hardware

- Full-checkpoint validation of the BF16 (about 114 GB) and FP8 (about 60 GB) releases runs only on request and one
  artifact at a time; layer-by-layer parity uses a reduced real-weight slice. An fp32 whole-model CPU reference does not
  fit in host memory: the reference dump upcasts one layer at a time with the PLE shards memory-mapped, and llama.cpp
  on the same GGUF is the second oracle (done for the Q4_K release, above).
- Native FP8 execution (Pascal has none; FP8 goes through dequantizing kernels).
- NPU execution: export is implemented to the depth of the other MoE families;
  a device run is outstanding.

## Not started

- MTP speedup: no decode speedup measured on the P40 pair (26 against 25 tokens a second at batch 1): the round-cost
  check prices a decode-only verify (Gated DeltaNet rows stepped one at a time with a state fork each, the head's
  catch-up) above what 80 % acceptance earns. Lever: the sigmoid-gate verify kernels (below).
- Serving gaps: an idle instance gives way to other
  claims only as every multi-device instance does (`residency::manager`: least recently claimed, when that is enough).
  Multi-GPU paged serving beyond the sequential layer split (overlapped stages, P2P) is shared work (`qwen35moe.md`). In a batched
  step the QSA layers dispatch their cache work per sequence (each cache its own buffers; a pooled paged cache with
  per-row block tables would make it one dispatch per kernel), a mixed prefill-and-decode batch runs GDN per sequence,
  and the PLE window per sequence; prefill is one sequence per call (the
  scheduler's chunks are not stacked across sequences); BF16 experts run one gated product per expert (slow); FP8
  banks on a device without the native grouped FP8 product (the P40) decode the whole bank to f32 per product (1 GiB
  scratch at the release's shape, slow); the device allocates its temporaries per call from the blocks its handles hold
  (no replay arena, so no captured step). The pricer is not yet run on the release's own config. The `brain qwen4exp` word and its provider live in the catalog
  (`resident_qwen4exp`), next to the resident they wrap, because they need the shared chat request reader that `qwen4exp`
  itself does not depend on. `models_cli`'s GGUF cost reader has a `qwen4exp` row (`gguf::config_json_from_gguf`, the
  `config.json` the metadata reconstructs), and `brain models list` sizes a split GGUF as the sum of its parts (flagging a
  missing part) and reads its parameter count from the tensor headers. The serving certification claims import, parity,
  serve, cancel, batch and real (production); the batch and real cells include served speculation's greedy equality.
- Import follow-ups: the gated attention's `q_proj` keeps its stored head-interleaved query/gate layout (a split is
  not one contiguous slice, and `gqa_mixer` reads it so); the FP8 PLE scale convention
  (`value = code * weight_scale`, measured on one row against the BF16 table) is not yet a test on real weights.
- Speculation follow-ups: the verify's Gated DeltaNet rows run as one decode step per row with a state fork after
  each (`model::gdn_verify`'s fused verify kernels keep the per-row states in one launch but serve the SiLU gate only;
  sigmoid variants would replace the loop); a draft step reads every drafting row's whole logits back for a host argmax
  (a device argmax would return one id); the head's catch-up runs over every row the target runs, also while the
  scheduler decodes plainly; `spec_cost_aware` is off (the scheduler's acceptance windows decide, not measured round
  times); `--speculative auto` decodes plainly (the trained head measured no decode speedup on the P40 pair, MTP speedup above).
- Native GDN chunk (prefill), pooled and verify kernels with the sigmoid gate (the one-sequence decode kernel has it).
  Cooperative twins for `gated_residual_read` and `qsa_selection_rows` are not written; the device path allocates its
  scratch per call from held blocks (no tape or arena yet). The device PLE layer and test weights duplicate the host's
  hash-layout and golden-reader setup, to fold into shared helpers.
- Training follow-ups: two readbacks per layer remain. The QSA selection is made on the host from the layer input read
  back per QSA layer: the serving indexer kernels (`lightning_index` scores, `index_topk_select`, `qsa_selection_rows`)
  write the paged-cache selection rows, while native sparse attention reads `NativeShape::pack`'s layout and the
  trainer records the `Selection` for replay, so a device form needs a pack kernel from those rows and a readback only
  when routes are asked for. The MoE gate is read back per layer to compact each expert's rows (`route_rows`); there
  is no device compaction kernel (atomics-free WGSL would need a scan). The trainer runs on one card (a two-card split
  of a stored base by layer range, as the serving placement does, is not built), allocates per call, and its kernels
  are reference forms (no cooperative twins); a real-release run is above. The memory plan of the real release
  (`finetune.rs` `the_real_releases_lora_plan_fits_a_24_gb_card_with_the_base_streamed_by_layer`, rank 16 default
  sites, one 2048-token row, from the configuration and the releases' encodings, every layer rebuilt in its backward):
  with the base streamed by layer 10.15 GiB (Q4_K GGUF), 11.35 GiB (FP8) and 12.10 GiB (BF16) on one card, of which
  8.25 GiB are activations (6.1 GB of them the logits rows, their gradient and the cross-entropy scratch at the
  248320-token vocabulary); every layer resident does not fit 22 GiB (29.3 / 44.2 / 74.1 GiB). Each 24 GB card of a
  pair holds a run of its own; one run does not use both. A full fine-tune of the release does not fit
  (`a_full_fine_tune_of_the_real_release_fits_no_card`): 35.00B trained values in f32 with their gradients and two
  AdamW moments are 522.8 GiB on the device (130.4 GiB of values alone, past two 24 GB cards and past the host memory
  of a machine that has them); the device full fine-tune keeps an f32 base, so it fits only small models. Speed
  levers for a stored base, measured above: the routed experts' forward and backward per expert and per sequence
  (a grouped K-quant product with an input gradient would replace them), and the layer upload twice a step (a layer
  window the card keeps between the forward and the backward). Routed-expert adapters stored as stacked banks
  (`model::adapter::sites::ExpertSite`) for an adapter bank to serve them.
- Served training and editing (`train::finetune`): `Qwen4Train` is the host trainer as a `model::Model` (full fine-tune
  or LoRA factors over a frozen base, causal-LM batches with loss masks and per-position weights, token objectives,
  AdamW from `adamw::NamedMoments` with exact-resume moments, the edit seams); `Qwen4Trainer` is its
  `model::finetune::ChatTrainer`, registered in the SDK's `ARCHS` (`ChatFineTune`, `ChatFullFineTune`, `ModelEditor`,
  the served `train`, `full_train` and `edit` jobs); `train::export` writes a trained or edited model back as a BF16
  release (text in the release's encoding, every other tensor as stored). Evidence on the tiny checkpoint as a BF16
  release (`tests/it/finetune.rs`, CPU backend): LoRA 30 steps (rank 4, lr 1e-2) lowers a fixed masked batch 6.30 ->
  2.46, the saved adapter folded in gives the trained logits exactly (rel L2 0) and the exported release within its
  BF16 rounding (4.1e-3); a full fine-tune of 20 steps (lr 2e-3) lowers it 6.50 -> 1.33 and its export serves it within
  3.4e-3; a run stopped at step 3 resumes to the uninterrupted adapter bit for bit; an edit through
  the rank-1 LoRA build raises its target; `sdk/tests/it/edit_qwen4exp.rs` runs `ModelEditor` and `merge_adapter`.
  Open: (5); the rest of this list is done. (1) done: `Qwen4Trainer` trains on the selected device when it runs the trainer's
  kernels and `model::memplan` fits the run in the card's training room (`train_room`: LoRA over the base as stored,
  every layer resident or streamed by layer, each rebuilt in its backward; a full fine-tune over an f32 base, the
  planner choosing keep or recompute), else on the host, and says where
  (`Qwen4Train::lora_stored`, `on_device`: the device's forward keeps its pass, the backward accumulates across
  micro-batches, per-token log-probabilities and the loss denominator are the device's, AdamW moments read and restored
  for exact resume; the host decodes the base only for a fold on the host, never for an edit's seams or to save or restore the
  factors). The release may be a GGUF as the model store keeps it (a directory with no `config.json`; the SDK tells its
  architecture from the file's `general.architecture`, and a bare store reference names its one quant), admitted by
  the trainer's own plan (`ChatTrainer::lora_demands`, the outcome's `base_tier` `stored`). A GGUF base is not
  exported (a release of it would be a converted copy of every weight): its adapter is served folded into the file,
  `train::Folded` over `model::adapter::file::FoldedSource`. Measured on a P40 (CUDA) through the
  generic interface, two weighted micro-batches under one denominator: LoRA loss rel 7.3e-8, log-probabilities within
  9.5e-7, 94 factors within 1.2e-5, loss after one AdamW step equal; full fine-tune 7.3e-8, 275 gradients within
  8.4e-5. Two registered-trainer LoRA steps on the device against the host: equal losses, adapter rel L2 9.8e-5 (AdamW
  moving rounding-level coordinates by the learning rate). The finetune round trip, resume (bit for bit) and edit tests
  pass on the device; (2) chat records are encoded in the SDK by the release's own encoder, attached to the architecture's chat
  template as a `data::chat_template::ConversationEncoder` (`ArchEntry::chat_protocol`, `encoding::records`): ids and
  masks are the encoding's segments, an unsupervised assistant turn is masked, `train` on another role or a
  `loss_weight` is refused; `finetune::tests::a_qwen4_record_is_prepared_by_the_releases_own_encoding` holds them to the
  golden segments, and to the golden ids and labels when the release vocabulary is in the model store (it is not on
  every machine); thinking-off records and per-answer renderings are not offered (the encoder encodes a record whole,
  at the default effort); (3) `ModelEditor` writes its preserved text and samples relation subjects through
  `qwen4exp::generate::Sampler` (`ArchEntry::base_text`), a one-sequence plain-text continuation (a prefill, then one
  token per step on the current device), so the 35B release's default sampling costs a card's time per token and an
  edit of it may still be given `.preserve`; the tiny-release edit test runs the defaults in about two minutes on the CPU
  backend; (4) an FP8 release is exported as a BF16 release (`train::export`): the text as for a BF16 base, the MTP
  experts and N-gram table shards decoded to BF16 in `model-converted-*.safetensors` groups, one stored tensor staged
  in f32 at a time (a 35B export is bounded by its largest stored tensor, as the trainer is bounded by its parameters),
  the FP8 declaration dropped from `config.json`; `tests/it/export_fp8.rs`; (5) DPO, KTO, distillation and the clipped policy gradient run on qwen4exp through the SDK (`crates/sdk/tests/it/objectives_qwen4exp.rs`); `ChatTrainer::POLICY_GRADIENT` is true: rollouts with a reward and group (collected elsewhere, or streamed) train the LoRA adapter, a run stopped at a step boundary resumes to the uninterrupted adapter. Qwen4 has no in-trainer sampler for the objective: rollouts come from the caller (`qwen4exp::generate::Sampler` or the served engine); a streamed run over the full weights and the online-training conformance rows (`rl/tests/conformance.rs`) are not wired for it.
- Model editing: the seams (`edit_seams`) are `model::editing::EditSeams` of `Qwen4Train` (`tests/it/edit_seams.rs`).
  The residual row is the whole four-stream state entering a layer (`hc * hidden` words, the serving forward's
  `layers.{l}.in`); the edited linear is each layer's shared expert `down`, keyed on its SwiGLU product times its
  sigmoid gate, and its output reaches stream `g` scaled by the MLP gated residual's `inject_g` (`Tap::WriteGains`).
  Routed experts are not edit sites (a routed expert sees only its routed rows). The neighbourhood control's shift
  (0.40 nats on the fixture) is the random decoder's, not the solve's: on the synthetic decoder across shared-expert
  widths 8 to 128 and three seeds, a one-association edit moves an unconstrained control by -9.6 to +0.5 nats in no
  order of width or of the preserved set's size (12x12, 48x3, 48x12 rows); with the control's prompt kept (`keep`),
  the same edits hold it within 0.15 nats at widths 16 and 128 bar one seed (0.50), and fail only at width 8 (eight key
  dimensions for the subject and the control's five positions). The control's first position moves 40% directly after
  the layer-0 write while its key's cosine with the subject key is 0.20: a random model's keys do not separate an
  unrelated prompt from the subject, and the write that lifts the target one nat moves the subject row 74%.
  A build on a device (the registered trainer's rank-1 build over a release held as stored, resident or streamed by
  layer) runs the seams on the device trainer (`train/device/edit.rs`): a capture is one forward of every asked row
  through the layers it needs (boundary streams, the shared key, `2 sigmoid(inject)`); an override replaces rows in the
  device forward and reads their gradient from a backward through the layers above the boundary only, with no trained
  gradient; the write keeps the stored linear and adds an f32 difference to every product of it, so nothing is decoded
  but the one linear read; a replacing forward resumes from the streams it reached at the boundary while no weight
  changed. On the tiny release the stored, streamed edit writes the host editor's change within rel L2 3.5e-6 (CUDA,
  `finetune.rs` `an_edit_over_the_stored_base_streamed_on_the_device_writes_the_host_editors_change`), and the editor's
  adapter (pairs named `<stem>.weight`) folds through `train::Folded` to the stored weight plus the change.
  The whole official Q4_K GGUF (`tests/it/real_edit.rs`, one P40 for the edit, the fold served over the selected
  cards): one invented fact ("The capital city of Veltrania is" -> " Kelvarth", one extra phrasing, two context
  prefixes, four kept capitals), layers 18, 19 and 20, rows of 8 tokens of 32, default settings otherwise; Streamed.
  Preserved text: 24 sentences plus the release's own greedy continuations (served, up to 40 tokens) of their first 5
  and first 10 tokens, 72 rows, 1922 key rows (rcond bound 7.5e-4 to 1.6e-2). Edit 754 s with the second moments reused (search 452 s for 14 steps,
  solves 91 s, measure 201 s; measuring them is 6 to 9 batches of about 15 s); card peak 2.42 GiB; host resident peak
  37.9 GiB. Teacher forced: target -24.26 -> -0.005 nats (first token 0.997), paraphrases -26.3 -> -0.007 and -20.4 ->
  -0.23, controls (" Paris", " Tokyo", " Celsius") +0.046, -0.002, +0.024 nats, each control's own greedy answer (27,
  1 and 27 tokens) -0.28, +0.05, -0.49; representation gap 0.160. Served greedy over the folded adapter: the exact
  prompt, both paraphrases and the chat question at effort `off` write " Kelvarth"; the Japan and water answers are
  the base's whole answers (1 and 40 tokens); France keeps " Paris." and then writes "The capital of France is not
  Lyon." where the base lists Germany, Italy and Spain; the plain release's answers are bit for bit the same before and
  after. What moved the controls (each a full run): with the 24 sentences alone (493 rows for the 512-wide key) the
  preservation was near singular (rcond bound 7e-7 to 3e-6, the calibrated weight 1.4e4 to 7e5, held keys drifting 0.20
  of the asked change, the first pass's change up to 14 times the weight's norm) and the controls moved +0.16, +0.05,
  +0.03 with France and water drifting after 5 and 4 tokens; with 24 continuations (1192 rows; rcond 6e-4 to 1e-2,
  weight 70 to 300, drift 0.04 to 0.06) +0.070, -0.019, -0.086, water whole, France as above; with 48 continuations and
  16 kept capitals instead of 4 the kept keys took room (weights 40 to 150, drift 0.07 to 0.08) and the controls moved
  +0.14, -0.18, +0.11, France as above. The write gains (`2 sigmoid(inject)`) at the subject are 2.1, 1.6 and 2.0, so an
  even split over the three layers asks none of them for an outsized change; the target search ends at its clamp
  (`|delta| = 1.5 |h|`) in every run, so stopping it earlier would not shrink the write. Through `brain::ModelEditor` on
  the store's GGUF directory (`sdk/tests/it/edit_qwen4exp.rs`, one P40, four preserved sentences, no relation subjects,
  the editor's five prefixes): the batch is sized by the trainer's own plan on the card's free memory (16 rows), the
  edit raises " Kelvarth" -24.26 -> -0.036 nats and moves the " Paris" control 0.08 nats, about 15 minutes in all;
  asked to have the base write its preserved text it refuses by name before loading. Remaining: France's answer after
  its first sentence (the levers not tried: a lower write share, fewer edited layers, kept texts that continue as the
  base does); the base's own sampler cannot write preserved text or relation subjects from a GGUF (the editor refuses
  and asks for `--preserve` and `--relation-subjects 0`; the serving engine's greedy continuations are what the test
  preserves); a search step costs a streamed forward and backward of the upper layers (the routed experts run expert by
  expert per sequence).
- An edit is filed in the model store (`brain::ModelEditor`, `brain edit`, the served `edit` action): an edit of a base
  the store holds is written, beside the out directory's `adapter.safetensors`, to `Store::adapter_weights_path` under the
  card id `<base>:local:edit-<12 hex of the associations file's sha256>:latest` (`adapter_id` / `--adapter-id` names
  another, `<vendor>/<repo>:<owner>:<name>:<tag>` of the same base; an existing file under the id is replaced, written
  whole then renamed), with the id as the file's card id; a base outside the store (a bare file, a directory elsewhere)
  has no filing, and an id given for one is refused before the edit runs. `brain models list-adapters` lists it and the
  serving scan serves it as a model of its own through `Qwen4Resident::with_adapter` (the release folded at load through
  `train::Folded`), planned like the release plus the factors on the host. Tiny release, CPU
  (`serving/tests/qwen4exp_adapters.rs::an_edit_is_filed_in_the_store_and_served_beside_its_base`): the editor files the
  edit, the store lists it, the scan serves the release, the release with the edit merged (`brain::merge_adapter`) and the
  edit, the edit's greedy reply equals the merged release's and differs from the base's, the base's replies, cost and files
  are as before; the tiny random-weight model is too peaked for the edit to turn its reply into the written target (target
  log-probability -13.0 -> -12.4 at layers 2-3 with 200 search steps, loss 5.8 left), so the written fact is not asserted
  there. Real release (`the_real_release_serves_its_filed_edit_through_the_store`, `--input qwen4exp-gguf=` and
  `--input qwen4exp-edit-adapter=`, the 3-layer rank-2 Veltrania adapter of the real edit re-carded under
  `<base>:local:edit-real:latest`): the scan lists the release and the edit, each priced 22.5 GiB over the cards, the
  edit's factors 0 MiB on the host; the served request over the edit (the prompt "The capital city of Veltrania is") runs only where the
  selected cards have 22 GiB free together and is not yet measured.
- Dense Qwen4 as a config variant, once weights are published.
- Optimization pass, what remains (ranked by the second pass's measurement: decode batch 1 6.82 ms a step, 6.09 ms of
  kernels; batch 4 311.6 rows a second, 9.59 ms of kernels a step; prefill 512 2373 rows a second, 207 ms of kernels;
  a decode step's 0.88 GB at the card's 226 GB/s is 3.9 ms, so the batch-1 device time is at 64 % of the roof and the
  wall time at 57 %):
  1. Prefill products: `matmul_i8_dp4a` runs the Q8_0 projections at about 3.3 TOPS of the card's 44 (58 ms of 207);
     the BF16 projections at prefill rows have no bf16 product on a card without the library and run the fp32
     `matmul_reg3#w=bf16` (36 ms) and `matmul#w=bf16` (5.8 ms); the GDN chunk runs the portable chain (`bmm` 27 ms,
     `bmm_acc` 6 ms) because the native chunk kernels are SiLU-only.
  2. Batch-4 decode: the K-quant gather 1.41 ms (about 120 GB/s), 114 `copy_cols` a step (0.66 ms: the per-sequence
     span copies of the GDN, QSA and PLE paths), the GDN step per sequence (four launches of 32 blocks where one launch
     over the sequences' states would fill the card: `gdn_recur_pool_reg` takes pool rows, the states are separate
     buffers), the host between steps (wall 12.8 ms against 9.6 ms of kernels: the 4 MB logits readback, per-sequence
     submits).
  3. Batch-1 decode: `engram_gate` 0.45 ms for one row; the activation packing pairs (`max_abs_rows` + `quant_pack`) 0.5
     ms; the GDN recurrence reads its state at about 100 GB/s; the Q8_0 head (2.5 ms of `matmul_i8_gemv`) is at the
     roof and leaves only fewer bytes (a narrower head encoding) as a lever.
  4. Host: a batch-1 step's wall is about 1.1x its kernels; tried and kept out: a pass scope per layer and allocating
     the residual helpers' outputs without the zero fill (each within run-to-run noise).
