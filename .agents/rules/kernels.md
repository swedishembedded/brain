# Kernel checklist — read before writing, dispatching, or optimizing one

Every rule here was paid for with a real defect in this engine. This page is
the pre-flight; `docs/concepts/execution/performance.md` is number-free methodology
only (profiling, the runtime selector, INT8, `brain perf flops`) - the "why"
behind a specific case study, with real measured numbers, lives in that
model's own `.agents/roadmap/<model>.md`.

**Trigger**: you are about to add a `.wgsl`, dispatch an existing kernel from a
new model, or make something faster. Read the matching section first.

---

## A. Before you WRITE a kernel: does a good one already exist?

**The most expensive mistake in this repo is not a slow kernel — it is a fast
kernel nobody knew about.**

A slow reduction kernel was diagnosed and fixed for one model. A later crate was
written against the same kernel *name*, and silently inherited the slow one —
a multi-second decode step became 159× faster once it was found. Several
instances of one already-solved pattern were found in that single model.

Before adding a kernel:

1. `grep -rn '<op>' crates/kernels/wgsl/ | grep -v backward` — look for siblings
   with these suffixes, which mean "the fast one": `_rows` / `_wg` (cooperative,
   workgroup-per-row), `_reg` / `_reg2` / `_reg3` (register-tiled),
   `_tiled`, `_part` (two-pass reduction), `_dyn` (dynamic-quant int8).
2. If a fast sibling exists, **the fix belongs in kernel *selection*, not in a
   new copy.** Wire `backend_api::select` / `gpu_core::tune`, or resolve by name
   (`Gpu::kernel_index`) as `model::vit` does. A faster sibling that models must
   opt into by hand will be missed by the next model, exactly as above.
3. If you genuinely need a new variant, add it **alongside** and select per
   shape. Never silently retarget a kernel other models dispatch — `matmul_reg2`
   has half the repo behind it.
4. **A selection seam that still needs every dispatch site edited is a seam the
   next model will miss.** `backend_api::select` and by-name `Gpu::kernel_index`
   both leave the call site to map the answer to its own pipeline index, so
   adopting a fix is still N edits in N crates. Where the fast variant is a
   genuine **drop-in** — same `Params`, same bindings, *bit-identical* result,
   only a different thread count — put it in `gpu_core::upgrade` instead: `Gpu`
   appends it to whatever kernel list a model registers (at the end, so no index
   moves) and rewrites the *dispatch* in `step*`. One such upgrade reached three
   unrelated crates with **zero** changes in any of them — a >9x win in one
   model's int8 prefill. The bar is high on purpose — read that module's header
   before adding a row; a *sum* reduction fails the bit-identical rule and stays
   in the explicit seams, where a trajectory gate is visible at the call site.
   Those seams still must not need an opt-in: the module's twin table (`twins()`) makes
   the cooperative twin of a canonical reference (`rmsnorm` -> `rmsnorm_rows`,
   the LayerNorm family, `gradnorm_sq` + `clip_coef` -> `gradnorm_part` +
   `clip_coef_wg`) *available* on every handle without rewriting a dispatch,
   and `rms_variant`/`ln_variant`/`Optim` find it by `Gpu::twin_of` or by name.
   A new reduction twin goes in that table, not in each model's list.
   **Keep the recorded `StepMeta` in the caller's index space**: profilers map
   `meta.kernel` through their own kernel list, and an early version of this
   seam crashed a bench tool by handing it an appended slot. A row may also be
   **shape-specialised** - a `kernels::template` knob plus a bucket ladder, one
   appended pipeline per bucket, the dispatch picking from the caller's own
   uniform params - which is how a variant needing a compile-time constant
   (register accumulators) still reaches every model with zero edits. The four
   bars are unchanged, and "wins at every shape" is precisely what forces a
   ladder instead of one worst-case build (§C6). Six extra pipeline compiles
   measured as noise against device init, so the cost is not a reason to skimp
   on buckets.

## B. Before you DISPATCH an existing kernel: read its contract

Contract mismatches on kernels that were already correct have caused real bugs
more than once:

| defect | cost |
|---|---|
| `silu_mul` takes a **single `total`** param; passing `[rows, cols]` computed a small fraction of the MLP | forward cosine **0.504** — silently wrong, not a crash |
| `step_sliced` offsets/lengths are **f32 elements, not bytes** | SIGSEGV |
| `nchw_nlc`/`nlc_nchw`'s `hw` is **every axis below the channel**, not `H*W`. On a 5D `[C, T, H, W]` operand that is `T*H*W` | the Wan-VAE attention permuted the wrong axis. Invisible at `T == 1` - which is what every chunk of the reference's own encode AND decode feeds it, so no golden at any clip length could catch it. Found only by a bit-exact chunk-size-invariance test: cosine **0.99962** where the answer must be exactly 0.0 |

So, for every kernel you dispatch:

```bash
sed -n '/struct Params/,/^};/p' crates/kernels/wgsl/<k>.wgsl   # the contract
grep -rn 'K_<KERNEL>\|<kernel_name>' crates/*/src | head       # a working call site
```

Read the header comment (it states the layout and the invariants), match the
`Params` field order exactly, and copy the thread-count expression from an
existing caller. Assume nothing about units.

Registering a kernel compiles nothing: every backend (CPU JIT, wgpu, Vulkan,
CUDA) compiles a kernel the first time it is dispatched, once, whichever thread
gets there first (`compiled_kernel_count()` counts compiles on each backend, and
its tests are the gate; Vulkan still translates every shader at registration, so
an untranslatable one fails construction and `Gpu::new` falls back to wgpu). So
a model appends a shared catalogue (`model::ops::kernel_list()`) whole and pays
only for what it dispatches, and a first dispatch carries its kernel's compile:
about 2 ms a kernel on the CPU JIT, 5-8 ms on lavapipe, behind the process-wide
device lifecycle lock that another device's creation or bounded teardown drain
can hold (`--gpu-wait-s`). A model whose serving path must never compile, and
every gate that kernels compile, calls `Gpu::compile_all()` up front; a timing
loop warms up before it measures.

## C. Writing a kernel: the four traps that actually happened

1. **`var<function>` arrays and runtime-bounded loops become LOCAL memory.**
   One attention kernel held per-thread arrays indexed by a *runtime* head
   dimension: too big for the register file, and the runtime bound blocks
   unrolling, so both spilled to global-backed local memory — a tiny fraction
   of achievable throughput. It was the majority of that model's forward pass;
   a large multiple faster once fixed with lane-splitting and a compile-time
   trip count. *Sizes that index thread-private arrays must be compile-time
   constants (`kernels::template` specialises them).*

2. **One thread per row is a coalescing bug.** A single invocation walking a
   whole row serialises the loads and wastes most of every memory sector.
   Measured fixes to the cooperative workgroup-per-row form have ranged from
   ~2x to over 150x depending on row width, and layernorm-family kernels saw
   several-fold wins moving the same way. *If a kernel loops over
   `d_model`/`H*W`/`T` inside one invocation, it is leaving throughput on the
   floor.* Diagnostic signature when you are unsure: a per-row kernel whose
   achieved GB/s **rises with row count and falls with row width** is serial
   per row — its only parallelism is the rows themselves.

3. **A kernel that discards every invocation but one.** A grad-norm kernel
   opened with `if (gidx != 0u) { return; }` and was dispatched with
   `threads = 1`, so each parameter tensor's sum-of-squares was computed as
   dependent scalar loads on a single lane — a tiny fraction of a percent of
   achievable bandwidth, and the dominant share of that model's training GPU
   time. Fixed by a cooperative-tree kernel (one partial per workgroup) plus a
   small second pass over every tensor's partials: a four-order-of-magnitude
   win in situ, a large fraction on the whole training step, and the tree is
   also far more *accurate* than the serial accumulator. *Reductions want a
   cooperative tree plus a second small pass.* Fusing many small per-tensor
   dispatches on top of that was measured and rejected on one workload — once
   each is parallel, the dispatches are cheap enough that fusing them further
   buys nothing worth the complexity.

4. **A workgroup tile pays only where the amplification is large.** Adding a
   shared-memory tile to a coalescing-bound kernel made it *slower*: its
   uncoalesced side is amplified only modestly, and below some multiplier the
   occupancy cost of the shared memory exceeds the coalescing win. The same
   tile on a kernel with much higher amplification gave a solid win.
   *Estimate the amplification before reaching for shared memory.*

5. **A `var<workgroup>` array sized for the WORST case is an occupancy bug at
   every other case.** Workgroup memory is allocated statically per workgroup,
   so an accumulator array sized for the largest supported parameter costs that
   much whatever the caller actually asked for. A decode GEMV declaring
   `array<f32, 2048>` (its `m <= 32` worst case) reserved **8 KB per workgroup
   at every `m`**, capping residency at 12 of a possible 32 workgroups per SM -
   ~37.5% occupancy - and running at **36% of the card's measured memory roof**
   while it did. *Size a workgroup array by a `kernels::template` constant the
   selector sets from the shape, not by the contract's upper bound.*

   **Diagnostic, and it does not require trusting anyone's arithmetic about the
   hardware:** sweep the declared array size (halving) and time it. If shared
   memory is the limiter the curve *rises* at each halving and then goes
   **flat** - flat exactly where the per-SM block cap starts binding instead.
   Measured on a GP102: 8 KB → 4 KB → 2 KB rose (79.5 → 141.5 → 166.8 GB/s),
   then 1 KB and 512 B were unchanged. That shape is what proves the 96 KB/SM
   and 32-blocks/SM numbers on the actual device.

6. **A shared-memory read-modify-write in an inner loop is a dependency chain,
   not just extra stores.** `partial[i] = partial[i] + a*b` per `(k, m)` makes
   every accumulator wait a shared-memory round trip per k-step. Moving the same
   accumulators into registers on the same kernel was worth **2.7x** where
   shrinking the array alone was worth 2.1x - and the register version at
   *37.5%* occupancy beat the shrunk shared version at *100%*, i.e. the
   occupancy fix mattered mainly because it bought latency-hiding for a chain
   that should not have existed. *If a kernel accumulates into workgroup memory
   inside its hot loop, the array should hold only what must cross threads (the
   final fold), never the running sums.*

   **Registers need a COMPILE-TIME trip count, and the runtime-parameter dodge
   is measurably worse.** Named scalar accumulators guarded by uniform
   `if (p.m > 1u)` branches - runtime `m`, no array, no template - measured
   *slower than the plain shrink*, at every shape tried. Uniform,
   perfectly-predicted branches in the innermost loop still cost more than they
   save. So the register form is a `kernels::template` knob plus a **bucket
   ladder**, and the ladder is a measurement (§F.6): a single worst-case
   specialisation is a REGRESSION at small parameters - one compiled for 32 rows
   ran **0.44x** (2.3x slower) than the kernel it replaced at 1 row, because its
   cost tracks the compile-time bound and not the caller's actual shape.
   A power-of-two ladder won by ≥1.7x at every row count instead.

7. **A DP4A tile needs FOUR TIMES the MAC-per-shared-load ratio an fp32 tile
   needs, and porting an fp32 tile's layout silently hands it the fp32 ratio.**
   `matmul_i8_dyn` was a faithful copy of `matmul_reg3`'s layout: k-MAJOR
   shared tiles (`As[k-group][row]`), one scalar `u32` shared load per operand
   per k-step, an 8x8 register block. That is four MACs per shared-load
   *instruction*, which is the right balance for FFMA. But `dot4I8Packed`
   retires four times the MACs per instruction from the same shared word, so
   the identical layout leaves the LOAD-STORE pipe as the limiter rather than
   the DP4A pipe: a Pascal SM issues four times as many math lanes per clock as
   load-store lanes, so at a 4:1 math:load instruction mix the two ceilings
   coincide exactly and every inefficiency lands on the memory side.

   **Diagnose it before rewriting anything, and the diagnostic separates it
   from the DRAM hypothesis for free:** sweep `n` and sweep `k` at a shape that
   fills the tile grid. A DRAM-bound tile gets *worse* as `n` grows (the A tile
   is re-read `n/BN` times); an on-chip issue ceiling is FLAT in both. Flat in
   both also says the epilogue and the dynamic-scale gather are not the cost.

   The fix is to make the shared tile k-group-MINOR and read it as
   `vec4<u32>`: four k-groups per load instruction, sixteen DP4A per load
   instead of four. Nothing else changes: same tile, same register block, same
   barrier count, same dispatch geometry, same `Params`, so no call site in any
   model moves. Two details it costs, both paid for:

   * the shared row stride must be **padded in vec4 units**, or the sixteen
     lanes of a tx-group land on a quarter of the banks and every B read takes
     a four-way conflict - the same reason the scalar form padded its stride,
     restated in the new unit;
   * only **one** side's operands may be hoisted into registers for the inner
     unroll. Hoisting both is eight `vec4` per side, which pushes the register
     block past the point where two workgroups still fit on an SM, and the
     software-pipelined staging depends on that occupancy.

   Two properties make this unusually cheap to gate: the accumulation is
   **integer**, so re-associating the k axis is exact and the rewrite is
   BIT-IDENTICAL rather than merely close (`max|Δ| == 0`, not a tolerance);
   and the k-group axis is already the fastest-varying axis of both packed
   operands, so the staging load keeps the global access pattern it had, with
   no transpose introduced on the way in. The ragged tail (`kg` not a multiple
   of the chunk) is the one place a lane can form an out-of-range index, so it
   needs its own gate: mutation-verified by dropping one tail lane, which is
   invisible at every full-quad shape and fails immediately at a `kg` whose
   remainder actually reaches that lane. Measured numbers in
   `.agents/roadmap/ltxv.md`.

   The general form of the rule: **a tile's MAC:shared-load ratio is a property
   of the ARITHMETIC WIDTH of the instruction, not of the tile geometry.** Any
   time a kernel moves to a wider fused primitive (DP4A here; a packed q4 dot,
   a cooperative-matrix op later) the ratio the old geometry provided is
   divided by the new instruction's width, and the tile has to widen its loads
   to match or the win is capped at the load-store rate.

8. **On a register-tiled GEMM the second resident block is worth more than
   any change to the inner loop.** An 8x8-per-thread fp32 GEMM at 142
   registers fits one 256-thread block per SM, and every chunk's barrier and
   staging then stalls the whole SM. Capping it at 128 (`__launch_bounds__`
   minimum 2, no spills) took the native `matmul_reg3` twin from 3.0 to 5.3
   TFLOP/s on a P40 - 90% of what its separately rounded multiply-add allows.
   Check the spill line after every edit: register allocation at the cap is
   fragile, and a staging struct that carries fields it never uses (two row
   pointers where one serves both rows) was enough to push one entry point of
   a shared file into spills while its siblings stayed clean.

9. **A fully unrolled hot loop can fall out of the instruction cache.** The
   native flash attention's output update (32 keys x 64 FMAs, unrolled whole)
   was some 25 KB of straight-line code per key tile, and ran at HALF the rate
   of its score phase, which did the same number of FMAs in a loop that fit.
   Removing its shuffles and then its shared loads each moved nothing; rolling
   the key loop (8 trips of 4 keys) took the kernel from 19.0 to 7.8 ms. *When
   a phase is slow and neither its memory traffic nor its exchange explains
   it, count the bytes of code a warp streams per iteration.*

10. **A native reordering can be LESS accurate than the generated kernel it
    replaces, and an absolute tolerance will not notice.** The first native
    attention summed each score as one 128-long FMA chain; the WGSL kernel's
    lane partials amount to chains of eight. Both met a 2^-17 bound against
    an f64 oracle, and the native one was 2-5x further from it. Summing each
    16-byte chunk on its own and the chunks in two chains closed the gap at no
    measured cost. *Gate a non-bit-identical redirect on BOTH an absolute
    bound and "no worse than twice the reference tier's own error on the same
    data" - the second clause is the one that fails the shortcut.*

11. **An implicit-GEMM conv on a wide layer is bound by its gather, not its
    register block.** The VAE's 3x3 convs ran at 25% of FMA; a 128x128 tile
    with an 8x8 block moved them under 10%, and replacing the input gather by
    constants moved one shape from 2.8 to 4.3 TFLOP/s. The gather re-reads each
    input once per tap, with index arithmetic and a bounds check per element.
    A direct 3x3 kernel that stages the input slice with its halo once and
    slides each staged row across the taps in registers reached 49% - and,
    summing in the GEMM's own (ci, kh, kw) order with the same FMAs, the SAME
    BITS. *Before widening a conv's tile, remove its staging and time what is
    left.*

12. **A narrower weight makes the activation the bigger read - stage it at
    every row count, not only the batched ones.** The native q4 decode GEMV
    first copied the int8 one, which reads x per thread from L1 up to two rows
    and stages it in shared memory only beyond. At 4-bit weights and int8
    activations a thread reads twice as many bytes of x as of weights, and the
    one-row case ran at 90-207 GB/s on a P40 while the four-row case, staged,
    beat it. Staging x at every row count took one row to 270-314 GB/s, the
    int8 kernel's own figures (`tests/q4_gemv_native_bench.rs`). *Before
    porting a kernel to a narrower tier, recompute the per-thread bytes of
    every operand against the weights.*

13. **A 32-bit logic instruction takes one immediate: `(x & 0x007F007F) | 0x43004300` is TWO `lop3`.** The
    dequantising kernels (`matmul_i8_dq_*`) spent 36 % of their issue slots on `LOP3`, twice the count the algorithm
    needs, because both constants were immediates and the compiler emitted the AND and the OR separately. Holding the
    constants in registers (`mov.b32` in an `asm volatile`, so constant propagation cannot fold them back) and writing
    the `lop3.b32 ... 0xEA` yourself removed a quarter of the dequantisation. *Read the SASS instruction mix of a kernel
    that is issue-bound (`ncu --import-source yes`, source page) before reasoning about it; the count you expect and the
    count that executes differ.*

14. **An `mma.sync` A operand is a contiguous register quad: load it so the load's output pair IS a register pair.**
    In a bf16 `mma.sync` prefill GEMM (measured, not registered: knowledge 377) with the activations as A and eight-byte shared loads giving `(a0, a2)` and `(a1, a3)`, the compiler spent an
    `IMAD.MOV` per register to line the quad up (11 % of the instructions, 4 per MMA). Making the weights the A operand
    (their dequantised registers are written straight into the quad) and the activations the B operand (an eight-byte
    load is a B pair as it is) removed them and took the 4096 x 5120 x 5120 GEMM from 213 to 242 TFLOPS. *When the operand roles are free,
    choose them by which side's registers are produced by arithmetic and which by a load.*

15. **An MMA's reduction order is free: permute k to match the cheap load.** `ldmatrix` of int8 data gives thread `t`
    four consecutive bytes, not the bytes `(2t, 2t+1, 2t+8, 2t+9)` the MMA's k positions name. Both operands may carry the
    same permutation of k inside each 16-deep step (position `2t+j` takes true k `4t+j`, position `2t+8+j` takes `4t+2+j`):
    the product is unchanged, the weights come from one `ldmatrix`, and the activations from one eight-byte load. This
    only works while the other operand is loaded by registers; a descriptor-fed operand (`wgmma` from shared memory)
    cannot be permuted, which is why `matmul_i8_dq_wgmma` dequantises into a natural-order tile instead.

16. **A `wgmma` behind a branch the compiler cannot prove warp-uniform is issued one at a time.** In the warpgroup flash prefill the 16
    `m64n64k16` of S sat inside `if (row_is_live)` (a per-thread condition): ptxas put `WARPGROUP.DEPBAR` between every pair of
    `HGMMA`, and the 16 issues took ~2400 cycles a tile. Running the product unconditionally (a tile past a warpgroup's last row is
    masked to weight 0 afterwards) removed the waits (SASS: 16 back-to-back `HGMMA`). *After writing a wgmma loop, dump the SASS
    (`ncu --import-source yes`, source page) and look for `DEPBAR` between the `HGMMA`.*

17. **A dependent chain of small-N `wgmma` is latency bound, not tensor bound.** Probe on a GH200 (`m64n64k16`, both operands from
    shared memory, 16 into one accumulator): ~95 cycles each for one warpgroup, ~97 each with two warpgroups running at once (so two
    warpgroups double the rate); N = 128 costs 127/141; `m64n256k16` with P in registers 219/299 for one/two. The tensor peak is 32 /
    64 / 128 cycles. Size the tile so the product has N >= 128 or give each warpgroup two independent accumulators.

18. **A weight stream that stops at 55-65 % of the read roof with bytes in flight to spare is an instruction and barrier problem.** ncu of
    `matmul_fp8_dq_stream_r4` (the FP8 decode GEMV): 4.5 thread instructions per weight byte, issue slots 42 % busy, one `__syncthreads` per 8 KB
    stage, 3 blocks an SM (knowledge 386). Check issue slots and instructions per byte before Little's law. What removed it: each lane
    `cp.async`-copies its OWN A fragment into a ring only its warp reads and reads the same bytes back (no barrier, the in-flight bytes cost
    no registers: a register prefetch of the same depth took 255 registers and spilled), `cvt.rn.f16x2.e4m3x2` for the decode (1 instruction a
    pair, exact), the block scale folded in f32 once per 128 k, and the first copies issued before `griddepcontrol.wait`. 2.0-2.4 -> 2.7-3.1 TB/s.

19. **A kernel that does a serial walk per element-column wants its state staged in shared memory, not in 128 registers.** The pooled GDN decode
    kept a state column in registers (168 registers, 6 M local-memory spill requests, 2.6 TB/s of DRAM traffic for 0.4 GB of state); staging the
    head's 64 KB with 16-byte `cp.async` copies and walking it in two passes (recomputing the decayed value instead of holding it) left 3 blocks
    an SM and no spills. Look at `Local Memory Spilling Requests` and the register count of every kernel with a long unrolled loop before
    tuning anything else; and cap the unroll (`#pragma unroll 2`) if the compiler hoists every shared load of the loop into registers.

20. **At 17-64 rows put the weights in the MMA's A operand, not x.** A 128-row x tile at 33-64 rows is half padding and a block per 128 weight rows leaves the
    card at 2 waves or 80 blocks; `wgmma m64nNk32` with the weight rows as M (64 a warpgroup) and the 32/64 rows of x as N has no padding, 64 weight rows a block,
    and a K split over a cluster (DSMEM sum in rank order) fills the card for the K = 17408 shapes. 17-64 rows then stream at 2.4 TB/s with x re-read from the L2
    (knowledge 387). Time a candidate at each row count the batch reaches (32, 48, 64): the winner changes with N and K.

21. **A prefill GEMM that a warp-specialised `cp.async` pipeline cannot speed up is fed by the LSU path; give the tile copies to the TMA.** ncu `--clock-control none`
    with the tile copies compiled out (0.68 ms against 1.09) and the fold compiled out (0.99) says where the time is before any restructuring. Without a host
    `CUtensorMap` (brain launches with plain pointers) build the maps on the device: the driver's encoding as a constant template, then `tensormap.replace` of the
    address, dimensions and row stride (stride in bytes), `tensormap.cp_fenceproxy`, one global slot per SM; hold the template to `cuTensorMapEncodeTiled` in a test.
    A wrong replace value does not fault, it reads the wrong bytes: run the admission test (`fp8_linear_native`) at once.

22. **A block-scaled FP8 GEMM tile of 128 x 256 carries ONE accumulator set: apply the scale as a ratio on the running sum.** Keep `sum / s_k` in the 128
    `wgmma` registers, multiply by `s_{k-1} / s_k` before the next block's `wgmma` accumulate into it, multiply by the last scale in the epilogue (a zero scale keeps
    the old one). Two sets (accumulate + promoted) do not fit 232 registers at N = 256; the rate went 0.95 -> 1.1 PFLOPS (knowledge 393). Judge a variant in
    cycles, not milliseconds: `ncu --clock-control none` reports a clock of 1.3-1.8 GHz that moves with the work around the tensor cores (power limit), so two
    builds differ by the cycles per tile AND the clock they hold. Ablate by compiling work out, but keep the result live (`if (acc == 1234.5f) out[tid] = acc`):
    an unused accumulator lets the compiler drop the multiplies and the stores with it and the "ablation" measures nothing. A cluster `mbarrier.arrive.release.cluster`
    is a `MEMBAR.ALL.GPU` (a third of the kernel); the default-semantics `mbarrier.arrive.shared::cluster` is enough when the data was read by the async proxy.

23. **A TMA-fed 17-64-row FP8 GEMM wants x as the MMA's A operand, a weight tile of any multiple of 8 rows, and two consumer warpgroups on alternate stages.** `wgmma m64nNk32`
    with the (zero-filled) 64 rows of x as A and BN weight rows as N, a tile cut into `wgmma` of at most 80 columns, BN chosen so tiles x stages fill whole waves of the
    132 SMs (34816 = 256 x 136), TMA for both tiles into the deepest ring the shared memory allows: gate/up 74 -> 62 us at 64 rows (knowledge 399). Three traps: ptxas
    serialises every `wgmma` behind a wait when the loop bounds are not provably warp-uniform (C7518) or when non-`wgmma` code reads accumulators in flight (C7514) -
    NVRTC hides the warning, so compile the source once with the toolkit's `nvcc -arch=sm_90a -cubin --resource-usage` and read it; pass loop bounds read from the
    params through `__shfl_sync(.., 0)`; and a dispatch helper whose branches differ only in the call must pass the SAME offset arguments in every branch (one branch
    passed the un-offset pointers and only the 80-column chunk at a nonzero offset failed). A K-split cluster with DSMEM sums, an x-tile multicast across two blocks, and four
    accumulator chains per stage were each measured and did not help the N = 5120 products.
24. **Compare with a reference profile by rate at the same shape, not by its mean.** A kernel's mean over a serving run mixes every round size; the same kernel at 8192 rows
    ran 1.17-1.30 PFLOPS in isolation (not the 1.39 the mean suggested). Time the reference kernel in your own harness (same weights cycling, same card, back to back)
    before setting a target, and interleave A/B runs: the same brain kernel measured 1062 and 1184 TFLOPS depending on the card's power state.

25. **A load instruction must cover whole 32-byte sectors, or a bypass copy fetches every sector twice.** The decode attention read a lane's 64 contiguous bytes of a row with four
    16-byte loads: one instruction touched 16 bytes of each of 32 sectors and the next instruction found the rest in L1. `cp.async.cg` (no L1) turned that into 2x the L2
    traffic (141 -> 173 us); reading the pieces lane-interleaved (a lane's piece i at `i * 64 + 16 * lane`) makes an instruction a 64- or 128-byte run (173 -> 132 us). The order of
    channels inside a dot product is free, so only the other operand's layout and the output index move (knowledge 401). Check `sectors / request` in ncu for any strided gather.

26. **A load-then-compute loop of 8-12 warps an SM is latency bound; stage the next chunk with `cp.async`, and let each lane read back what it copied.** Per-warp stages with
    lane-interleaved slots need no barrier (the warp's own `cp.async.wait_group` and a `__syncwarp` for data another lane copied). Fewer stages and more resident blocks beat more
    stages (two stages x three blocks beat three x two: the dependent MMA/convert chains need warps, not bytes). The stage ring is dynamic shared memory with an opt-in
    (`CudaLaunch::shared_opt_in`); a kernel that fails to compile or load falls back to the WGSL tier silently, so run the native-selection assertion of its test after every edit.

27. **A grid just past a whole number of waves pays the last wave in full.** 512 blocks on 396 resident slots is 1.3 waves, two paid for. Choose the split by `waves * (tiles + block cost)`
    over the candidate splits (the block cost, measured, was 6 tiles of 128 keys: query fragments, first loads in flight, records) instead of aiming at "enough blocks".

28. **An E4M3 quantiser divides by the same scale 128 times: take the reciprocal once.** The compiler's IEEE division is a reciprocal, a Newton step, a product, a residual, a correction, a
    range check and a slow-path call (~13 instructions); `e4m3_quant_common.cuh` does the first two once a block and the other three per element, the same operations in the same
    order, with the division kept for a scale outside the range where that sequence is exact, and `copysign` for the zero a fused product loses. Hold it to the host's f32 quotient
    and a reference encoder over scales from subnormal to infinite (`e4m3_quant_native`), not to the kernel it replaces (they share the helper). A warp that walks three
    consecutive blocks with every load first (the loads cannot move past a store through a pointer that may alias) took the SwiGLU pass 184 -> 148 us; eight blocks spilled
    (220 us), one block 186.

29. **Glue between two projections is bytes moved twice: find the interleaved layout that is read in place.** A gated attention layer's query projection interleaves [query | gate] per head; the chain
    copied both halves out, normed and rotated the query in two passes, and ran the gate through a decode-regime kernel (506 + 435 us at 4096 rows, 22-45 % of the byte roof). One
    pass that normalises, rotates and writes the query (the gate stays) and one that reads the gate in place and writes E4M3 rows are 104 + 71 us (knowledge 402). Reproduce a reduction
    order exactly by giving the fused kernel the same lane map as the chain (`rmsnorm_rows`' 64 lanes), and hold it to the chain bit for bit.
30. **Staging weights in shared memory pays only if the staging copies are in flight together.** The int8 grouped expert GEMM read an expert's rows once per 8-slot tile; a variant that
    staged 32 rows of all of K once for a run of 8 tiles ran SLOWER (3.3 against 2.8 ms on the 35B-A3B's 4096-row gate) because each thread copied ~64 words in a load-then-store
    loop, a memory latency per word (ncu: long scoreboard 3x the issued cycles). The same staging as `cp.async` copies issued together and waited for once, with the activations
    double-buffered the same way: 2.55 / 2.63 ms against 2.78 / 2.81 ms (gate, down), bit-identical. What is left is occupancy, not bytes: the WGSL tier's 16 lane accumulators
    per output are 64 registers a thread for four outputs, so 3-4 blocks of 4 warps an SM, 12-18 % occupancy, DRAM at 4 %. Four accumulators an output instead (the sum
    reassociated, held to item 10's gate: 0.6-1.0x the reference tier's error) let a warp run four tiles on one weight fragment: 2.29 / 2.28 ms, once every load of a step
    was issued before its first product (2.50 / 2.68 with each tile's activation load issued just before its MMA). Grade such a candidate against the quantised input's
    resolution, and time it on a round of the real one's size: on a quarter-size round the tuner ranked the slower form first.

## D. Constraints that will bite you

- **A buffer a dispatch writes is bound ONCE.** wgpu tracks usage per buffer for the
  whole dispatch, not per bound range, and `STORAGE_READ_WRITE` is exclusive: binding
  one buffer as a `read_write` slot and as any other slot is a validation error on
  a GPU (it names no kernel) that the CPU backend runs without complaint. Moving rows
  within one pool is `copy_within` (one `read_write` binding), or a copy through a
  scratch buffer, never `splice`/`region_copy` over `[buf, buf]`. `Gpu::step` and
  `Gpu::dispatch` read each kernel's declared access from its source and refuse such a
  dispatch on every backend, naming the kernel and the two bindings.
- **A native CPU elementwise fast path computes an element the same way wherever
  it sits.** Stacked rows of a batch put a row's elements at other offsets, so a
  vector body with a scalar tail (libm `exp` against the vector `exp`, a separate
  multiply and add against an FMA) makes a row's bits depend on the row count.
  Run the partial last vector padded through the vector body
  (`fast_ops::whole_vectors`), or fuse the tail as the lanes are (`mul_add`).
- **No atomics, no subgroups, no f16** — a tree reduction is
  shared-memory + a second pass, never an atomic accumulate.
- **The CPU JIT runs idiomatic WGSL, but not everything.** It scalarizes
  vectors, matrices, structs and fixed-size arrays (as values, `var`s and
  places in any buffer), inlines user functions, and runs a function-scope
  array in a work-group kernel as a per-invocation stack slot - so a
  register-accumulator kernel (`matmul_gemv_reg`) is `@cpu yes` like its
  portable sibling; it stays a SIBLING rather than a template variant because
  the accumulator array is a different body, and `gpu_core::upgrade` only
  selects it where `workgroup_reductions` holds. Outside that subset (atomics,
  `switch`, float `%`, most of the rarer builtins) the JIT fails hard at
  compile time, which `crates/wgsl-cpu/tests/it/compile_all.rs` turns into a test
  failure for every registered kernel. Two WGSL guarantees it does NOT give: a
  function-scope array (stack-backed) is not zero-filled - write it before you
  read it, as every in-tree kernel does - and a per-invocation local may not
  be live across the one barrier (a hard compile error, see below).
- **The CPU backend's Cranelift JIT supports ONE top-level barrier per kernel.**
  A textbook two-pass mean/variance will not JIT. The LayerNorm kernels use the
  *shifted* one-pass form (`K = x[row,0]`; `mean = K + S1/d`,
  `var = S2/d − (S1/d)²`) which avoids `E[x²]−E[x]²` cancellation and fits one
  barrier. A kernel that falls out of the JIT prints
  `wgsl-cpu: kernel "…" not JIT-compiled` — grep your test output for it.
- **A GEMM chunks only along the axis that is a contiguous ROW RANGE of its
  operands.** `step_sliced` binds sub-ranges, never strides, so the chunkable
  axis is whichever one indexes the *rows* of both the operand and the output.
  For `out = col . Wᵀ` (`matmul_reg3`) that is the position axis - which is
  exactly why the conv lowerings put positions first, and it is not a
  stylistic choice. The TN form (`out[n,k] = Σ_m a[m,n]·b[m,k]`, which is what
  a *transposed* conv wants because its contraction is the leading axis of
  both native operands) has NO chunkable axis at all: `n` slices `a`'s columns
  and `k` slices `b`'s columns, both strided. Such a lowering has to be
  *bounded* and capability-gated on the binding limit instead, or pay for a
  transpose.
- **`matmul_dw_reg` ACCUMULATES; `matmul_dw_reg_splitk` with `s = 1` is the
  same GEMM and ASSIGNS.** If a lowering writes its intermediate into a
  scratch buffer reused across dispatches, the accumulating one folds in the
  previous user's bytes. Zeroing the scratch instead costs a full extra pass
  over the biggest buffer in the pipeline; picking the `_splitk` sibling costs
  nothing.
- **`max_storage_buffer_binding_size` is a real, queryable limit** — on some
  in-support hardware it can be well under 2 GiB, not the full device memory.
  A whole-image im2col operand for a large convolution can exceed it easily —
  unbindable. Conv-as-GEMM therefore needs the **transposed** orientation
  (`y[HW,Cout] = col·Wᵀ`) so a spatial chunk is a contiguous row range of both
  operands. Never assume a buffer of a given size will bind; query
  `DeviceCaps` and chunk accordingly.
- **≤8 storage buffers, fp32 only, `@workgroup_size(64)`** (256 is the
  documented exception for register-tiled matmuls; justify anything else in a
  comment and honour `DeviceCaps::{max_workgroup_size, workgroup_reductions}` —
  queried, never assumed).
- **Non-ReBAR cards accrue wgpu staging per `write` until a blocking
  readback.** Multi-GB uploads must flush periodically (~1 GiB) or the device
  OOMs at well under its VRAM — `paramstore`'s upload loop does this.
- After adding/removing a `.wgsl`: **`make generate/kernels/registry`**.
- **Every kernel declares its catalogue row in its own header**, and the
  catalogue (`docs/reference/kernels/index.md`, the list A tells you to check)
  is generated from it with `make generate/kernels/wgsl-table` - edit the
  kernel, never the table:

  ```wgsl
  // @what  Register-tiled matmul (out = x @ Wᵀ), ...
  // @how   register block per thread, 256-thread workgroup tile, 3 barriers
  // @opt   5             // 1-5, structural: see the catalogue legend
  // @cpu   native-only   // yes | no | native | native-only
  // @gpu   yes-wg256     // yes | yes-wg256 | no
  // @npu   yes           // can crates/npu's ONNX DSL emit an equivalent op?
  // @quant none          // int8 | none
  ```

  `scripts/build/seed-kernel-meta.py` seeds the block for a new kernel; refine
  it by hand, and update it whenever the kernel's structure (barriers,
  register tiles, workgroup stages) changes. `make
  check/generated/kernels-wgsl-table` fails on a missing field, a drifted table,
  and a declaration the code contradicts (`@cpu` against the barrier count,
  `@gpu` against `@workgroup_size`, `@quant` against `dot4I8Packed`, `@opt 5`
  against a register block).
- **The WGSL rules above constrain the on-disk WGSL, which is the reference
  provider - not every implementation an operator may have.** Tensor-core
  library GEMMs, native CUDA (`crates/kernels-cuda`), cooperative-matrix
  and native-f16 providers are reached through the `gpu_core::provider` seam,
  are selected on queried capability, and are gated for correctness against
  the WGSL reference. A call site reaches a non-WGSL provider only once it is
  migrated onto that seam; until then the rules here hold there without
  exception. WGSL has no bf16 type, so no file under `crates/kernels/wgsl/`
  may contain `enable bf16` or claim a bf16 compute tier; bf16 compute belongs
  to a non-WGSL provider.
- **A step a non-WGSL provider builds is priced as the portable work it
  replaces, and named by what physically runs.** It carries a
  `backend_api::Lowering` (no `StepMeta`): the kernel's reported name, and the
  portable dispatches whose result it computes, which `gpu_core::cost` prices
  with their own formulas, so an operation costs the same on every device.
  The site that knows the portable fallback states it:
  `ProviderRegistry::dispatch` for every `OperatorProvider` (the last pushed
  step carries the reference dispatch, earlier ones are zero-cost helpers),
  `Ops` for the products it routes past the registry, the native helper for a
  fused launch with a fixed portable chain (`Fused::portable` for a `Fused`
  launch whose params fix it), and a site whose fallback is a chain over
  buffers it already holds builds that chain unsubmitted and prices the launch
  as it (`Gpu::priced_as_chain`, `cost::price_lowered`), so the price follows
  the fallback; a raw `Gpu::step_native` step is named by its registered
  kernel until its site prices it. A cast or quantizer the portable
  path has no counterpart for is a helper (`Lowering::helper`); a step whose
  portable work nobody stated stays uncovered under its own name, never a
  guessed formula.
- **Weight-only quantization is group-wise, never whole-channel.** One
  outlier in a channel-wide scale sets the step for every weight in that
  channel (knowledge #65). `model::int8::GROUP` (32) is the one granularity
  constant: `model::int8::quantize_weight` and `model::int4::quantize_weight_q4`
  emit `[n, k/32]` scales, a quantized `k` must be a whole number of groups
  (asserted, never padded; a model's eligibility check keeps the rest in
  fp32), and `model::int8::check_scale_len` refuses a pre-group-wise
  checkpoint by its old `[n]` scale shape. Every NPU topology's quantized
  linear goes through the one emitter `npu::topo::linear_quant`.
- **A CPU fast path fans out by its work, not by its row count.** A per-row
  `par_chunks_mut(row)` hands a wide pool one task per softmax row or output
  row however little each carries, and the wake-ups then cost more than the
  arithmetic (knowledge #535). Loop through `backend_cpu::par::items_mut`,
  `spans_mut` or `for_each_index` with the work of one item; they group items
  into tasks of at least `par::MIN_TASK_WORK` and run a job below it inline.

## E. Optimizing: measure first, because the guess is wrong

> **§F is the procedure**; this section is the evidence for why it starts with
> a profile. If you are here to make something faster, read §F first and come
> back for the killed hypotheses.

Across several rounds of optimization on this engine, **confident hypotheses
have repeatedly been wrong and the profile has repeatedly been right.** A
sample, with the number that killed each one:

| hypothesis | reality |
|---|---|
| per-dispatch overhead dominates | measured at a small fraction of a percent in one pass, a couple of percent in a dispatch-heavy backward — a low ceiling on what fusion could return either way |
| deeper K-blocking will fix the GEMM | a blocking factor **cancels** in the arithmetic-intensity formula — algebra error; the GEMMs were already well into the tens of percent of peak |
| the GEMMs are the bottleneck | attention was the dominant share in one model; GEMMs a small fraction |
| the text encoder is the unprofiled half worth attacking | it was a small slice of the whole pipeline; a different stage dominated |
| a bias/coalescing bug explains a flat-throughput kernel | flat throughput across every shape tested turned out to be its structural byte/FLOP ceiling, not a fault |
| a batch of small grad-norm dispatches needs fusing over an offset table | once each dispatch is internally parallel, the whole group is a couple of percent of a training step and fusing buys well under half a percent more |
| "small but free" kernel registrations are free just because the kernel itself is faster | **KILLED** on one such change: a clear per-kernel win, ZERO on the whole pass, because the affected dispatches could not move a pass dominated elsewhere. It also changed the output slightly (a reassociated sum) and added a barrier kernel to a model that must also run on `backend-cpu`, for no wall-clock benefit — reverted. **Before optimizing a kernel, check what fraction of the PASS it can possibly return** |
| composing several coalesced stages beats a fused kernel | **KILLED** on one such comparison — fusing won at every shape tested, because the composed form paid the same sector-amplification cost twice (once per permute) that fusing pays once. The margin grew with the operand's spatial extent, exactly as the underlying bandwidth model predicted |
| a flash kernel is at a third of its roof because `head_dim` is half the 128-wide compile-time tile, so half of every tile is zero-fill | **KILLED in one grep at the config.** The model dispatches `head_dim = 128` - exactly the tile width, no padding at all. A `kernels::template` specialisation would have compiled to the identical kernel. *A recorded root cause is a hypothesis with a citation, not a measurement; re-derive it from the config the model actually dispatches before building a fix on it* |
| fusing a decode-shaped paged-attention triad (scores -> softmax -> apply) into one online-softmax kernel wins because it eliminates the materialized `scores`/`probs` buffer's traffic | **KILLED, measured at every batch size tried (1/8/32/128) - `paged_flash_decode.wgsl` (kernel-performance.md M2.1)**: the fused kernel took ~1.8-1.9x the reference triad's time, converging to a stable ~0.53-0.55x throughput ratio as batch grew, not closing with scale. Root cause is occupancy, not bandwidth: a single-kernel design tiling online softmax dispatches only `batch * n_heads` workgroups, each serialising `cap / tile_size` barrier-synced iterations one after another, while the triad's scores kernel dispatches one independent workgroup PER SCORE (`batch * n_heads * cap / scores_per_workgroup` - orders of magnitude more), hiding the SAME global-memory latency behind far more parallelism than a serialized tile loop can generate at this shape. *Eliminating a buffer's traffic is not free if the fusion that removes it also removes the parallelism that was hiding the OTHER kernels' latency - measure occupancy, not just bytes moved, before fusing a low-row-count (decode-shaped) kernel family* |
| a native implicit-GEMM conv on a deep, small-map layer (few positions, many channels) launches too few blocks, so narrowing its channel tile to reach ~128 blocks will speed it up | **KILLED, measured on the YOLOv8n conv set (`gpu-core/tests/conv2d_native_bench.rs`, P40)**: halving the 64-channel tile down to 16 until the grid reached 128 blocks made exactly those layers SLOWER (128->128 3x3 at 16x16, forward 0.334 -> 0.506 ms; 256->64 3x3 at 16x16, 0.486 -> 0.568 ms). A 16-channel tile gives each thread one output row, so every staged B value is reused once instead of four times and the multiply becomes shared-load bound; an idle multiprocessor cost less than that. *Grid size is not the only occupancy lever - check what the narrower tile does to register reuse before trading one for the other* |
| the generated (WGSL -> CUDA) tier's elementwise kernels are memory-bound, so a native rewrite can only win back bandwidth | **KILLED (`bn_elem_f32.cu`, `plumb_f32.cu`)**: the generated `bn_train` / `concat_split` were COMPUTE-bound on index arithmetic - two to four 32-bit integer divisions per element to recover `(n, c, h, w)` or a channel, plus clamped 64-bit index checks - and ran at ~40 GB/s on a ~300 GB/s card, while `silu`, which moves the same bytes with no division, ran three times faster. Blocking by `(n, c)` plane so the channel is known per block, and the same arithmetic per element, gave 3x and 2.6x with BIT-IDENTICAL output. *Before calling a generated elementwise kernel bandwidth-bound, count its integer divisions per element* |

An int8 pipeline amplifies last-bit differences, so A/B the INT8 path against
the FP32 one, not against itself. The text encoder's native attention agreed
with the materialised chain to rel_l2 7e-7 in fp32; with per-row int8
activation quantisation between layers the two int8 runs differed by 1.7e-2
and 1.8e-1 (rounding flips) - while each was exactly as far from the fp32
encoder (0.3278 / 0.39). Only the comparison to the higher tier says whether
accuracy was lost.

A native kernel that reads its shared-memory tile as `float4` must check its
bank map under the VECTOR load, not the scalar one: in the conv kernels each
thread owned eight contiguous positions and read them as two `float4`, which
put threads `tx` and `tx+4` of a quarter-warp on the same banks - a two-way
conflict on the multiply's hottest instruction. Owning `[4tx, 4tx+4)` and
`[64+4tx, 64+4tx+4)` instead makes each quarter-warp's load 128 contiguous
bytes; the forward went from 20.2 to 16.6 ms over the YOLOv8n step
(`conv2d_native_bench`).

A roofline probe is a measurement under test too. An int8 probe computing
`dot4I8Packed(a, b) + acc` with loop-invariant `a, b` reported six times the
card's packed-dot rate on a backend whose compiler could see through the dot:
it hoisted the dot and timed additions. Make every probe operation depend on
the previous one through its OPERANDS, not only its accumulator, and assert the
ratio physics allows (a four-lane int8 dot retires four multiply-adds where an
FMA retires one) - `tests/roofline.rs` does.

### E.0 Bracket every timed region with `poll_wait()` — or you are timing the host

A backend `submit` call with an empty clear list can simply append to a
pending queue without encoding or queuing anything; a timing loop of bare
`submit`s then measures host-side bind-group construction and reports it as
device bandwidth. This has produced throughput numbers *above the card's
physical bandwidth roof* — the tell that host time, not device time, was
measured. Any timed region must be bracketed by `Gpu::poll_wait()`, which
flushes the pending pass and blocks until the device is done.

If a measurement comes out faster than the device can move memory, you
measured the CPU. Compute the roof first and sanity-check against it before
believing a result.

### E.0a On a SHARED device, rank by the minimum over replays

Per-launch device timing on a card another context is time-slicing bills the
neighbour's slices to whatever kernel was running: on one FLUX.2 forward every
small elementwise kernel read 2.3-3.9 ms a call regardless of its size, against
0.1-0.6 ms at its minimum. Two consequences:

* rank kernels by each dispatch's MINIMUM over several replays of the same
  captured program (`--profile-replays N`), never by per-launch totals;
* a probe compared against a kernel must be short enough to escape the time
  slice too, or the ratio compares a sliced probe with an unsliced kernel: a
  25 ms peak probe measured 22 TOP/s (half the card), a 1 ms one 45.9.

Two more instruments that lie on a shared card. `nvidia-smi
--query-compute-apps` inside a container reports HOST process ids, so it
cannot attribute device memory to your process at all: confirm the card from
inside the process (a `brain_testutil::card_tests!` binary prints the resolved
card's PCI bus). And a step that drains between segments cannot be captured
whole; replay each segment as one program right after it runs
(`flux2::devgrad::BlockDev::arm_profile`) and sum the per-dispatch minima.

And a timing event recorded inside a CUDA stream capture with plain
`cuEventRecord` only tracks the capture's dependencies - it never fires on
replay. It has to be `cuEventRecordWithFlags(.., CU_EVENT_RECORD_EXTERNAL)`.

### E.0b Ramp the device first - an idle GPU is not the GPU

`poll_wait()` fixes *what* you timed. This fixes *which device state* you
timed it in, and on integrated graphics it is worth more than any kernel
change in this file.

A GPU that has been idle sits at its frequency floor and takes **seconds** of
continuous work to reach the clock it will run a job at. Measured on an
integrated Arc (Meteor Lake, 100 MHz floor / 2250 MHz ceiling), same kernel,
same shape, same buffers, one dispatch per timed iteration:

    matmul_reg2, [256,2048] x [2048,2048]ᵀ, from idle
      t=0.0s    119 GFLOP/s   gt_act_freq  350 MHz
      t=1.0s    475            750
      t=3.0s    943           1800
      t=6.0s   1078           2150
    ... and once the package power limit engages, back down to 100-200
    GFLOP/s at 200-400 MHz, with throttle_reason_pl1 = 1.

The achieved rate tracks `gt_act_freq_mhz` essentially 1:1 (roughly half a
GFLOP/s per MHz for this kernel). So a probe with a sub-second budget does not
measure the device at all - it measures the device's *idle clock*, and reports
a number an order of magnitude below what the same dispatch does in a real
workload. That is the wrong regime, not a conservative reading of the right
one. Three consequences, all paid for:

* **Any timed region must be preceded by a ramp**, not just a single warm-up
  dispatch. `model::probe::warm_up` and `gpu_core::roof::warm_up` are the two
  in-tree instances; both issue real work until the device is awake and only
  then time anything. One warm-up dispatch is enough to pay pipeline creation
  and JIT compilation, and is nowhere near enough to pay DVFS.
* **A cold roofline is worse than no roofline.** `gpu_core::roof` caches AND
  persists what it measures, so one cold probe divides every later "% of roof"
  on that machine for good. A cold probe on the box above reported 542
  GFLOP/s fp32 and 11.3 GB/s DRAM while `matmul_reg2` - a real memory-fed GEMM,
  which cannot exceed the silicon - was measured at 1243 GFLOP/s on the same
  device. **A roof below a real kernel's measured rate is the signature**, and
  `crates/gpu-core/tests/it/roofline.rs` now asserts against it.
* **On a shared power budget, the CPU is part of the measurement.** This part
  reports `throttle_reason_pl1 = 1` under load and clamps `punit_req_freq_mhz`
  to its 800 MHz floor; a trivial `bash` polling loop on the host was enough to
  hold the GPU there and cost roughly 3x. Record what else was running when a
  number was taken, or the number is not reproducible - and never A/B two
  kernels with one arm before and one arm after something else heated the
  package.

So:

1. **Profile per kernel-kind before touching anything, and publish the table.**
   Harnesses to copy: a per-model `*_bench` binary that replays a dispatch
   sequence over shape-correct scratch, no weight load, printing per-kind ms,
   GFLOP/s, and % of peak; and a standalone kernel micro-bench (min-of-N).
   Per-group drains cost a small fraction of the total — cheap enough to trust.
2. **Compute the roofline for the shape**, then compare: achieved GFLOP/s vs
   peak, or achieved GB/s vs the measured bandwidth roof (`gpu_core::roof`,
   queried per device — never a hardcoded constant). A kernel at <5% of both
   is a bug; a kernel at its byte/FLOP ceiling is structural and needs an
   algorithmic change, not tuning.
3. **Re-measure the phase split after each fix.** The bottleneck moves: in one
   workstream a diffusion model's forward went from attention-dominated to
   GEMM-dominated, then a different phase (the VAE) became dominant, then the
   optimizer. Optimizing yesterday's profile is how you get a large win worth
   a fraction of a percent of the step.
4. **Correctness gates every time**: the model's parity test (cosine must not
   move), `make test/gradcheck`, and - for anything touching the optimizer or a
   backward — **trajectory equivalence**: identical loss curves before/after, on
   the same seed. A drifted reduction changes training outcomes without failing
   a test. Know which kind of reduction you have: `max`/`min` are associative
   **and exact**, so a cooperative rewrite is bit-identical and needs no
   tolerance at all; `+` reassociates, so a cooperative rewrite moves the last
   bits — usually for the better (closer to an f64 oracle) but never for free.
5. **Before deleting a "workaround for X" because X is now fixed, find what else
   the code depends on.** A host-side grad-norm path in one multi-GPU model was
   documented as dodging a slow device reduction; once that reduction was fixed,
   the host path looked like free cleanup. It was not: the clip there is over a
   cross-replica **sum** that exists only in host RAM, and `‖Σ g_r‖ ≠ f(‖g_r‖)`,
   so a per-rank device norm is a *different number* — a silent change to every
   data-parallel run. The comment was stale; the code was right. Write the
   comment so the next reader can tell the difference: **say what breaks if X
   goes away**, not just what X cost.

---

## F. The loop: how the big wins were actually found

§E says measure first. This section is the *procedure* — the order the steps go
in, and the decision at each one — reconstructed from runs that produced large,
multi-times wins on more than one model's forward and backward pass in a single
day. Follow it in order; most of the steps end the work early, and the ones
that end it early are the cheap ones.

### F.0 Profile with the driver's own tools - always

**Standing rule.** Profiling or optimizing brain on an NVIDIA system uses Nsight
Systems (`nsys`) and Nsight Compute (`ncu`); on any other vendor's system, the
equivalent driver-native tool set (for AMD the ROCm profilers, for Intel the
oneAPI/VTune GPU tools, on Apple the Metal System Trace and GPU counters, on an
Arm Mali or Adreno part the vendor's GPU profiler). brain's own per-kernel timers
(`gpu_core::profile`, the `perf` tables) rank kernels; they do not replace these
tools, which show what the timers cannot:

- **The timeline** (`nsys profile -t cuda,osrt,nvtx --cuda-graph-trace=node`):
  whether the decode and prefill streams really overlap, where the host thread
  blocks in the driver (a synchronous free, a full launch queue, a readback), and
  how long the device sits idle between steps. Two of the 27B's inter-token
  stalls were host-side driver calls no device timer could see (#374).
- **The kernel** (`ncu`, filtered with `-k` and `-c`): achieved bandwidth and
  throughput against the hardware's peaks, occupancy, and the stall reasons
  behind a kernel running below its roof - the evidence a rewrite starts from.

A finding states which tool and which run showed it. Run either tool on the card
you were given, keep reports outside the repository, and delete them when done.

**Fast feedback.** Profile a kernel with `ncu` on its own test or bench binary at
the production shape (seconds), never through a model server (minutes a run, and
model load under interception hangs); `nsys` on the server measures the whole
step before and after. Iterate on one focused target (`make test/one`), run the
broad gates once before committing.

**The host too.** `make build/profiling` gives the release binary with line
tables; `nsys profile --sample=process-tree --backtrace=dwarf
--cpuctxsw=process-tree -t cuda,nvtx,osrt --event-sample=system-wide
--cpu-core-events=1,2,3,9,10` shows the host's call stacks, context switches,
lock and futex waits and cache misses (at most five core events at once). On a
GH200 the 660 W module limit is shared by the CPU, the GPU and memory: a spinning
or polling host thread takes watts, and so clock, from the card.

### F.1 Profile per KERNEL KIND, and publish the table

Not per model, not per layer. Group contiguous runs of one kernel in submit
order so the sum of the parts is comparable to the whole, print both, and
`poll_wait()`-bracket every region (§E.0). A per-model `*_bench` binary that
covers a **backward** pass is worth having — many benches only ever cover a
forward.

Publish the table in the commit. Every number below started as a row in one.

**But the group table is an UPPER BOUND, not the cost.** Each group is drained
separately, so its number includes a queue round-trip and excludes the overlap
that kernel would have had in the real submit — on one backward pass the
grouped sum inflated the true whole-pass time by roughly 50%. Use the
table to RANK, and the whole-pass number to decide whether a fix worked. One
change looked like a big win in the table and moved the whole pass by nothing;
it was reverted (see `.agents/knowledge/` #21).

**And profile at the width the model is actually RUN at.** A table taken at a
convenient smaller shape is not a conservative version of the real one - it is
a different ranking, and acting on it optimizes something nobody runs. On one
video DiT the token count per forward at a real generation resolution was
nearly 4x the count an earlier pass had profiled at; self-attention is O(T²)
where every other kernel in the block is O(T), so every share moved and the
top row changed identity. A pass aimed at the small table found the dominant
*host* stage, fixed it for a large local win, and returned a fraction of that
end to end. Frame count multiplies the NUMBER of forwards; RESOLUTION sets
tokens per forward, and tokens per forward is what decides kernel behaviour -
so the cheapest honest profile is the smallest frame count at the real
resolution, never the other way round.

A corollary for reading a cumulative profiler: when the harness prints running
totals rather than per-call ones, the number you want is the DIFFERENCE between
two tables, and which two is a decision. A warm/cache-hit arm and a cold/first
call are different shapes of work; quoting the wrong one, or a raw cumulative
total, silently folds one-off setup (head projections, connector routing) into
a per-layer figure.

### F.2 Ask what the top row is running at, against the roof

A percentage of the profile tells you where the time is. A percentage of *peak*
tells you whether it can be fixed. A GEMM shape running at a few percent of
peak is not a kernel that needs tuning — it is the wrong kernel.

And if the top row is already at its **memory** roof, no kernel change can
help. The only lever left is to move fewer bytes, and in the decode regime
(`m` in the single digits against an `[n, k]` weight matrix) the standard way
to do that is **batch the independent rows** - because a GEMV's cost is the
weight matrix, not the vector. Two independent sequences run as two `m = 1`
calls stream the whole matrix twice; run as one `m = 2` call they stream it
once, for the same arithmetic. So before reaching for a kernel, ask what else
in the caller is standing at the same position on the same weights.

Two things make this worth checking every time:

* **The answer is usually sitting right there.** A classifier-free-guidance
  pair, a speculative-decode candidate set, and any two concurrent serving
  sequences are all independent rows over one weight set. They look like two
  calls in the source because that is how the reference implementation wrote
  them, not because they have to be.
* **It is bit-identical, on both sides.** A batched GEMV gives every output
  its own accumulator and reduces `k` in the same order regardless of the row
  count, so `c[o, r]` does not depend on how many rows accompany it - on the
  device (`matmul_gemv`, one workgroup per output column) and on the host
  (`hostmath::linear_rows` → `backend_cpu::fast_ops::matmul_abt`) alike. That
  is a rare thing to be able to `assert_eq!` on, so gate it that way and get a
  work reduction with no tolerance attached. Do NOT assume it: `row_abt_avx2`
  register-blocks its column loop 4-wide, so it is worth a test that straddles
  that block (rows 1..8) rather than a reading of the source.

Where this lands matters as much as the fix (§F.7): batching belongs in the
shared row-batched primitive, not in one model's step function, so the next
caller inherits it.

### F.2b The dual of batching: how many of those rows are the SAME row?

§F.2 asks what else is standing on the same weights so `m` can go UP for free.
The mirror question, and it has been worth more: **of the `m` rows this call
already has, how many are distinct?**

A `[t, width]` table whose row `i` is a pure function of one scalar `key[i]`
has exactly `distinct(key)` different rows, however large `t` is. Compute
those, keep a `[t]` index, and scatter. It is not an approximation - equal
input bits produce the identical sequence of roundings, so the compact form is
BIT-IDENTICAL and gates with `assert_eq!` on bits, no tolerance.

Measured, on ltxv's per-token adaLN-single table (`[3520,4096] x
[36864,4096]ᵀ` on the host, plus a 519 MB upload of the result, once per
forward): the timesteps that key it are `denoise_mask * sigma`, so a plain
text-to-video step has **one** distinct row and an anchored or long-form one
has **two**. 10.26 s of host time per warm forward became 0.22 s, and the
upload became 147 KB.

Three rules this pattern comes with, each paid for:

* **Dedup GENERICALLY, do not special-case "they are all equal".** A uniform
  fast path plus a full-cost fallback gives up the entire win the moment a
  single token is conditioned - which is every image-anchored and every
  long-form generation. Deduplicating to the distinct set wins ~1750x in that
  case instead of 1x, and it removes the fallback branch (and its test debt)
  altogether: `distinct == t` degrades continuously to exactly the old cost.
* **Key on RAW BITS, not `==`.** `0.0 == -0.0` is true and they are different
  inputs; `NaN == NaN` is false and they are the same input. `f32::to_bits` is
  total and is the only relation that licenses "same key, therefore same
  answer".
* **The failure mode is the SCATTER, and a uniform test cannot see it.** With
  one distinct row every scatter is the same scatter. Mutation-verified here:
  rotating the gather by one token passes the uniform case and fails the
  two-value one. So the gate needs a distinct-count LADDER - 1, 2 interleaved,
  several reused, all distinct - and 2 has to be interleaved, or a scatter that
  assumed a contiguous split passes too.

Ask it wherever a per-token/per-position quantity is derived from something
coarser: timestep and noise-level embeddings, per-token conditioning tables,
per-sample class embeddings in a batch, RoPE tables over repeated positions.

### F.2c If the card is IDLE for a third of the pass, the profile you need is a HOST one - and start at the allocator

Everything above ranks kernels. None of it can see the other number a pass
has: **wall minus device.** Get it before anything else, from kernel
timestamps over the call's own wall clock, and never from
`nvidia-smi utilization.gpu` - that samples whether ANY kernel was running in
a one-second window, so it reads high (86%) exactly when the honest device
share is much lower (66%) and the difference is the host stalling the queue.

When that gap is large, the first hypothesis to test is not "the host math is
slow". It is **device memory allocation**, and it has two halves that are
usually timed as one or as none:

* a discrete card's `create_buffer` is a driver allocation
  (`gpu_allocator::vulkan::MemoryBlock::new` -> `ioctl`), measured here at
  milliseconds each, not microseconds;
* **the DESTRUCTION costs the same again**, and it is the half nobody
  instruments, because it happens implicitly when the scope ends - after every
  span the code has. On one video DiT the allocation half had been measured
  and written down as the next item; the free half was the same size again and
  had never appeared in any table.

Together they were **75% of the host time** of a warm forward and 25% of its
wall clock. The fix is a **replay arena** (`gpu_core::scratch::Arena`,
`Gpu::scratch_scope`): a repeated pass asks for the same temporaries in the
same order every iteration, so remember them and hand the same buffers back.
Nothing is created and nothing is destroyed after the first iteration.

Three things make this a rule rather than one model's fix:

* **"Which buffers escape the iteration?" is a REFCOUNT question, and the
  answer is already in the type.** `DeviceBuffer` is an `Arc`, so
  `is_unique()` - the arena being the last holder - answers "does any caller
  still name this allocation". A slot that fails it is re-allocated instead of
  reused, which makes the one value a block stack deliberately carries forward
  (the chained activation) correct with **no special case and no exemption
  list**: it is still held, so its slot is simply taken over. Do not
  hand-maintain a list of "buffers that escape"; the next escaping buffer will
  not be on it. Read the test narrowly, though: a recorded `Step` does *not*
  hold a `DeviceBuffer` clone, so it says nothing about submitted work.
* **The device half of the contract is the CALLER's**, so this is an opt-in
  scope and not a change to `storage`'s meaning. A host handle can die while a
  submitted pass still reads the buffer, so a scope must not be re-entered
  until the previous one has been DRAINED. Every caller that chains an
  activation already drains, because that is what produces the activation.
* **A recycled buffer is not zero-filled and a fresh one is.** That is the one
  real semantic difference, and it is why the gate is `assert_eq!` on the
  output BITS in both arms rather than a tolerance - a kernel that reads a
  slot it does not fully write is exactly what the gate is for. Ship the arm
  switch with the fix (`BRAIN_LTXV_NO_SCRATCH_POOL`), for §F.6's reason: a
  comparison that can only run the shipped path confirms whatever was written.

**Mutation-verify each guard SEPARATELY, because guards mask each other.**
Deleting the arena's size check left its own test green - the test happened to
keep the buffer alive, so the *uniqueness* guard refused the slot before the
size check was ever consulted, and the test was passing for a reason it did
not name. Same shape in the other direction: deleting the uniqueness check
alone did not move the model's output bits at all, because that model's
escaping buffer is dead by the time its slot is rewritten. A gate that only
goes red when TWO guards are broken at once is a gate that has told you
something about which guard is load-bearing - record that, do not report it as
a catch.

Numbers in `.agents/roadmap/ltxv.md` phase 33.

### F.2d Then ask WHERE the per-iteration drain sits, not whether it exists

Once the allocator is out of the way, the remaining host time of a loop like
that is *serialised against* the device rather than large. The obvious next
move - stop draining after every iteration - is usually rejected on memory,
and correctly: an undrained queue means the backend can retire neither its
upload staging nor its command buffers, and the pool climbs. Measured on
ltxv's block stack, deleting the drain outright bought about a percent of wall
and cost several GB of both VRAM and host RSS on a card that did not have it.

But "the drain must happen once per iteration" says nothing about WHERE in the
iteration. Split the body into RECORD (build bind groups, upload this
iteration's weights), SUBMIT and WAIT, and notice that recording touches no
device memory - a bind group *names* a buffer, it does not write it. So:

    serial:     record(l)  submit(l)  wait(l)   record(l+1) submit(l+1) wait(l+1)
    pipelined:  record(l)  wait(l-1)  submit(l) record(l+1) wait(l)     submit(l+1)

Same number of drains, same submissions in the same order, at most one
iteration in flight either way - and the host now records iteration `l+1`
while the card runs `l`. Three consequences worth carrying forward:

* **A replay arena needs ONE lane, not alternating lanes.** The condition an
  arena actually requires is that the previous scope's work is drained before
  any dispatch of the new scope is **submitted**, not before the new scope is
  entered. A design sketch that assumes the stronger condition buys a second
  arena, and a whole iteration's scratch, for nothing.
* **Remember to FLUSH.** A backend that batches dispatches until something
  forces a submit will otherwise keep the iteration's work on the host until
  the *next* iteration's wait flushes it, which is the exact opposite of
  overlapping. The wait and the flush are two different calls.
* **Check what the other backends do with it.** An eager backend executes
  inside `submit`, and a fence-waiting `flush` drains where this asks it to
  queue. Both are correct and neither wins anything, which is the right
  outcome; confirm it rather than assuming it.

**And the instrument gets in the way, twice.** A GPU-timestamp profiler
resolves its query sets into a buffer and then MAPS that buffer, and mapping
blocks until the submission completes - so a flush that reads its own ticks
back *is* a per-flush drain, and the harness that reports "device share of
wall" measures a pipelined caller as exactly as fast as the serial one it
replaced. Defer the readback to whenever someone actually reads the table.
Then watch where else that resolve gets called from: a **destructor** is the
dangerous one. Handles get dropped on hot paths (a resident weight window
drops the share an evicted block held, once per streamed block), a destructor
sits outside every span the caller times, and the cost therefore surfaces as
"the change did not work" with the stage table blaming an innocent neighbour.
A temporary probe around the loop's own phases is what separates the two;
neither correctness gates nor stage timers can. Numbers, and the mutation that
each gate caught, in `.agents/roadmap/ltxv.md` phase 35.

### F.2e Before splitting a pass across DEVICES, price the crossing - and check which third of it is actually the bus

A second card looks like a second copy of the device half. It is not, and the
two questions that decide it are both measurements nobody has usually taken.

**First: how many independent items are in flight?** A pipeline split over a
block stack (blocks `0..k` here, `k..n` there) needs more than one item to
overlap anything. A diffusion denoise step has exactly one: the next step
consumes this step's whole output, a distilled schedule at `guidance = 1.0`
issues no unconditional twin, and a long-form window conditions on its
predecessor. With one item in flight the pipeline is a **100% bubble** - each
card idle precisely while the other works, total device time unchanged, wall
clock equal to the sum plus the crossing. That is arithmetic, not pessimism,
and it caps the whole idea before any code is written. What such a split CAN
win is whatever having two of something removes - here two residency windows,
so nearly the whole weight stack becomes resident - and that effect is
measurable **on one card** by forcing the window size, without building the
split at all. Measure it that way first; on `ltxv` it was 1.46 s of a 62.33 s
forward and the crossing gave 0.20 s of it straight back.

Splits that DO have parallelism put the second card inside one item: tensor-
or sequence-parallel, paying a crossing per BLOCK instead of per forward. So
the crossing's cost stops being noise and becomes the entire question.

**Second: what does the crossing actually cost, per phase?** A host-bus
transfer has three phases and only one is the bus:

    allocate/pin the staging + the destination | transfer | copy out

Measured on a P40 for one 206 MiB activation: 35 ms of bus (5.9 GB/s, and the
same in both directions), 150 ms of host memcpy into a FRESHLY allocated
destination, 22 ms for the identical memcpy into a pre-faulted one. The
end-to-end rate reads 0.82 GB/s and invites the conclusion that the link is
slow. It is not: brand-new anonymous pages are being faulted and zeroed as the
copy writes them.

Two rules fall out, both paid for:

* **A rate that is wildly asymmetric between the two directions of one link is
  a claim about software.** PCIe is symmetric. Split the phases (four
  `Instant`s behind a temporary env var) before believing an asymmetry, and
  before designing around it.
* **Allocation is the recurring culprit at both ends of the wire in this
  engine** - upload staging on non-ReBAR cards
  (`crates/gpu-core/tests/it/vram_overhead.rs`), read staging and the read's
  destination (`crates/gpu-core/tests/it/pcie_handoff.rs`). Reuse beats every
  transfer-side tuning that has been tried here.

And the baseline any device split must beat is not the single-card run - it is
**N independent requests, one per card**, which needs no split, no crossing and
no bit-identity argument, and scales close to N. A split that buys a few
percent of latency while taking the second card out of that pool is a
regression in throughput terms. Numbers: `.agents/roadmap/ltxv.md` phase 36.

### F.3 Before writing anything: is there already a faster sibling?

This is the highest-value question in the list and it costs one `grep`. It has
been the answer repeatedly across workstreams:

| what looked like new work | what it actually was |
|---|---|
| a model's attention is slow | a split variant of the same kernel existed, unregistered — several-times win |
| a cross-attention projection is slow | the tiled GEMM existed; a *selection rule* excluded it — over an order of magnitude on that shape |
| a model needs a faster GEMM | it already carried the register-tiled variant but dispatched the older one |
| the CPU GroupNorm fallback is slow | another crate had written a barrier-free two-stage reduction privately — several-times win |
| a video DiT's every RMSNorm is a top-five row | `rmsnorm_rows` existed, `model::block::rms_variant` already implemented the selection rule, and two other crates already registered it - that crate had simply never been wired up. ~10x on the row, for one registration and one call site |

Only when this comes back empty do you write WGSL.

**"A kernel family cannot express this shape" is a claim about the KERNELS,
not about the algorithm - recheck which it is.** One model's cross-attention
kept a materialized scores/softmax/apply trio behind a documented reason: the
flash family "computes bidirectional self-attention over one span of rows that
are simultaneously the queries, the keys and the values", so a different key
row set "is not expressible in this kernel family at all". Every word of that
was true of the kernels that existed - all of them derive both tile counts
from one `tcols`, and the one member with separate q/k/v buffers is also
causal. None of it was true of the online-softmax algorithm, which never cared
whether the two lengths were equal. The fused cross kernel turned out to be
the best bidirectional rung with two changes (three operand buffers instead of
one fused slab, two lengths instead of one) and nothing else changed at all -
same tiling, same register block, same barriers - for **7.6x** on that
model's whole cross-attention and a `[heads, nq, nk]` slab pair, 3.46 GB at
its real width, that stopped being allocated.

So when a note says a shape is inexpressible, check whether it names a
*structural* obstacle (a mask that must not exist, an operand layout no caller
can produce) or merely the current Params list. The second is a diff, not a
research problem.

### F.4 Profile the branch your hardware does NOT take

A capability-gated fallback is invisible on the machine that never takes it.
One GroupNorm implementation picked a cooperative reduction on GPU and a
**serial** one otherwise; the CPU backend reports `workgroup_reductions: false`,
so every conv-autoencoder in the tree ran the unmeasured branch there, several
times slower than the barrier-free path that already existed elsewhere.
Enumerate the branches and measure each.

### F.4b A kernel that gathers from MANY images: its loop order is its cache policy

`mvs_pm` scores 9 hypotheses against 8 source images per pixel, 36 warped
bilinear gathers each, and the gathers were most of its time. Loop order
decided whether they hit: with hypotheses outermost every thread cycles all 8
images through L2 per pixel; with views outermost the warps resident at any
moment gather from ONE image. Measured on the finest level of a 1632x1224,
16-view capture (P40, identical output):

| variant | finest level |
|---|---|
| f32 taps, hypotheses outermost | 59.7 s |
| f32 taps, views outermost | 53.9 s |
| 2x2 taps packed as 16-bit unorms (one 8-byte load), views outermost | 44.0 s |

Two killed hypotheses on the way, both zero within noise: the packed taps
with hypotheses still outermost (the traffic saving only pays once the cache
holds the image), and making the patch loop bounds compile-time constants so
the compiler could unroll and overlap the gathers. Reorder first; shrink
the sample second.

### F.4c A per-pixel queue in a compositing loop is paid per LIST ENTRY, and its registers are a cliff

The ray renderer's per-pixel sort window (`wgsl/lib/splat_ray_window.wgsl`)
holds a pixel's nearest few pairs while one thread per pixel walks a tile's
list. Any lane of a warp that hits an entry makes the whole warp run the
window's work for that entry, and neighbouring pixels hit different entries,
so a cost that looks per-hit is paid on most list entries. Measured on a P40
over a trained 500k-gaussian scene at 816x612, as the ratio to the
list-order rasterizer run on the same list in the same process (the device
was shared, so only the ratios are comparable; the last two rows are the
least of 3 or 4 runs per view with both kernels run hot):

| window | rasterizer vs list order |
|---|---|
| 16 slots, looked up by a computed index in `vec4` registers | 2.7x |
| 8 slots, compare-exchange network over named fields | 1.8x |
| 8 slots, each pair carrying its colour and normal (no reads at composite) | 4x |
| 8 slots, colour read per composite, no payload | 1.76x |
| 6 slots, network, shade prefetched when a pair becomes nearest | 1.6x |
| no window (join composites at once) | 1.26x |

Three rules came out of it. Keep the queue in registers as named fields
behind a fixed compare-exchange network - a slot index computed at run time
selects among every register of the array. Carry no payload through the
network: widening each slot past (range, alpha, id) pushed the kernel over a
register threshold and cost more than every read it saved. And size the
queue by measurement, because occupancy falls off a cliff: a queue of 8 cost
1.3x a queue of 6 in the backward walk that carries the same window. The
select-per-field form of the compare-exchange (instead of an `if` returning
one of two structs) measured 2.2x, slower - the compiler already emits
selects for the branch.

A backward that must reduce per instance in lockstep cannot follow a
per-pixel order at all (a pair leaves one pixel's window long after its
neighbours'); logging each composited pair's dL/dalpha, dL/dt* and weight at
its join rank (16 bytes, list order) and reducing the logs in a second
kernel kept the backward at parity with the list-order one, once its first
walk read the forward's totals instead of repeating the forward.

### F.5 A/B for CORRECTNESS and speed in the same harness

A faster kernel that disagrees is not a faster kernel. Print `max|delta|`
beside the timings, always.

And compare against a **host oracle**, not just kernel-to-kernel: one GroupNorm
A/B first reported all three kernels disagreeing significantly, which turned
out to be the *harness* dispatching a `@workgroup_size(256)` kernel at 64
threads. It was caught only because a parity gate elsewhere was green, so the
harness had to be the liar. Kernel-vs-kernel agreement cannot tell you which
one is wrong.

### F.6 Sweep for the crossover; never guess a threshold

Where two kernels trade places, the threshold is a measurement. Sweep the
parameter that separates them and read it off:

    Cout      3     8     16     32     64    128
    direct 4.25  9.82  18.03  35.01  69.63 138.88     ms
    lowered 24.25 24.09 24.28  23.99  25.27  26.79
    ratio  0.18x 0.41x  0.74x  1.46x  2.76x  5.18x

Two corollaries, both paid for:

* **Each kernel pair gets its OWN threshold.** Reusing a forward-pass
  crossover for the backward left a real win on the table across a whole band
  of channel counts — the measured backward crossover was different from the
  forward's.
* **A selection rule is as much a bottleneck as a kernel.** A GEMM-selection
  guard sent dozens of dispatches per forward to the naive kernel on a
  threshold that was much too conservative; the real crossover was far lower.
  Profile the selection, not just the kernels.

And two more, from porting the 2D conv-as-GEMM lowering down to 1D:

* **A threshold is a property of the PAIR, not of the fast kernel.** The 1D
  lowering uses the same `matmul_reg3` as the 2D one, so its `Cout` threshold
  looked like a free carry-over - 32. Measured, it is **16**, because the two
  lowerings' *baselines* differ: 2D's direct side is `conv_bias_reg`, an
  `@opt 5` register-tiled conv at ~700 GFLOP/s, and 1D's is `conv1d`, a naive
  kernel at 2.2% of roof. A weaker baseline crosses over earlier. Carrying the
  number over would have left 1.9x-6.0x unclaimed across `16 <= Cout < 32`.
  The transposed pair diverged further still (it wins at *every* width
  measured, down to `Cout = 4`) and needed its own constant.
* **A sweep cannot see below its own threshold, so it will "confirm" whatever
  you wrote.** Once the selector is wired, both columns of the A/B return the
  *same* path below the threshold and the ratio reads a meaningless 1.00x -
  which looks like evidence and is not. Ship the force switch with the
  threshold (`--conv1d-gemm force`, the same shape as `--no-coop-ln`)
  and sweep through it.

### F.7 Put the fix in the SELECTOR, so the next model inherits it

A fix in a shared kernel-selection function — a `pick_gemm`, a `gemm_variant`,
a capability branch inside a shared block module — reaches every model that
already calls it, including ones written later. A fix in one model's `model.rs`
reaches exactly that model.

### F.7b A memory shrink downstream of a selector choice must ask the SAME selector, not a hand-duplicated capability check

If a buffer's size depends on which kernel variant a dispatch will actually
pick (a fused kernel that needs no scratch vs. a multi-stage triad that
does), the sizing decision and the dispatch decision must derive from the
literal same `selector.select(Op::..., shape, caps)` call - not two
independently-written conditions that happen to agree on the hardware you
tested on. `qwen3::serve`'s M2.4 milestone caught exactly this before it
shipped: an initial version shrank `Scratch::{scores,probs}` whenever KV was
fp32 (`!kv_int8`), reasoning "fp32 KV always gets the fused causal-chunk-
prefill kernel now." The fused kernel ALSO requires `caps.workgroup_
reductions`, true on every GPU backend tested but false on the CPU JIT -
which is this project's own default backend (`BRAIN_DEVICE=cpu` in
`qwen-serving-perf-gate.sh`). On that backend the dispatch correctly falls
back to the triad (the selector's own capability gate), but the shrunk
scratch was sized for the fused kernel's zero need - an out-of-bounds device
write waiting for a prefill chunk longer than `max_batch` on any device
without that one capability. Fixed by computing the boolean through the
identical selector call the dispatch site uses (`m`/`n` set to 0 when the Op
does not gate on them), so the two can never drift apart again.

### F.8 Gate it, then mutation-verify the gate

Write the correctness gate before wiring the fast path in (a `gradcheck` test
that compares the lowered form against the direct kernel across several
shapes, strided/padded/unpadded/asymmetric, on **both** backends). Then break
the thing on purpose and confirm the gate fails. A gate nobody has seen fail
is a hypothesis.

### F.9 Re-profile — the bottleneck moves, and that is the point

Every fix promotes the next row. One conv-gradient kernel went from the
dominant share of a backward pass to a negligible one, and the kernel that had
been invisible behind it became the new dominant share and the next target.
Stop when the top row is near the roof (§F.2), not when you are tired.

### F.9b Halve the bytes only where the kernel is bound by them, and store a narrow type through the unit that stores wide ones

Halving the element type of an activation stream (f32 to bf16) moves a kernel only if that kernel was bound by the stream. Check the
profile's per-kernel row against its byte roof before touching the type (knowledge 394): the SwiGLU pass (40 -> 28 us) and the residual front
end were, the Gated DeltaNet chunk kernels (62-70 us a launch, half the bytes) were bound by their tensor-core chain and state and did not move.
A narrow store from an MMA accumulator fragment through plain 4-byte global stores wrote half sectors and ran 16-29 % slower than the wide store
it replaced; stage it in shared memory and store it through the same bulk unit. And keep a variant that adds registers or shared memory to a
latency-bound kernel (the decode token's one-row front end) a kernel of its own: the shared form cost the decode token 5 us a launch.

### The shape of the result

One documented run: a conv input-gradient kernel went from over a thousand
milliseconds across many calls to a couple of milliseconds in one call; the
backward pass roughly halved; the full training step dropped by a third; and
the backward/forward ratio fell from over 6x to under 4x.

Nothing in that came from a clever kernel. It came from measuring the right
thing, finding what already existed, and putting the choice where every model
sees it.

---

## The meta-rule

Several of the biggest wins in this engine's history were **one
already-known bug class, re-appearing in a model written later**. Where each
kind of finding belongs, so it stays found instead of being re-discovered:

- **The generalizable finding/lesson itself** (a bug class, a kernel-selection
  fix, an insight that applies beyond one model) belongs in this file (or
  `.agents/knowledge/` if it's cross-cutting beyond kernels) the moment
  it's confirmed - that is what the next author actually reads before writing
  a kernel.
- **The session log with the real measured numbers behind it** (before/after
  timings, per-kernel profiles, what was tried and killed) belongs in that
  model's own `.agents/roadmap/<model>.md`, never in `docs/`.
- **`docs/` gets zero measured numbers, ever** - `docs/concepts/execution/performance.md`
  is methodology only, exactly to keep a documented finding from silently
  going stale the moment the hardware, driver, or kernel path it was measured
  on changes. This is also why a specific case study does not belong there
  even as an illustration: it accumulates the same way this rule's own
  `docs/concepts/execution/performance.md` case-study section once did, and had to be
  cut back out.

Where possible, the fix itself belongs in the *selector* so the next model
inherits it without knowing it exists.
