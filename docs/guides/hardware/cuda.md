<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Running on NVIDIA GPUs (CUDA)

brain drives NVIDIA hardware through the CUDA Driver API. The backend loads
`libcuda.so.1` at run time (nothing is linked at build time), so a build never
needs a CUDA toolkit, and a machine without an NVIDIA driver simply does not
offer the backend. It runs on Linux x86-64 and Linux aarch64, including Grace
Hopper systems.

> Swedish Embedded AB implements GPU compute stacks and the validation that
> shows which parts of a model catalogue run on which accelerator. If your team
> needs expertise in bringing models to NVIDIA hardware, you can procure our
> services by sending an email to info@swedishembedded.com.

## What it needs

- **The NVIDIA driver.** That is all a model needs to *run* once its kernels
  are compiled.
- **NVRTC** (`libnvrtc`, part of the CUDA toolkit) to compile kernels the first
  time each is used; the result is cached on disk (`--cache-dir`). A cache
  directory that cannot be created (for example a link into a removed drive)
  is reported once at start, and every start then compiles and tunes again.
  Without it a machine can still run every catalogue kernel and native kernel
  from ahead-of-time images (below); a kernel with no image and no NVRTC is
  reported by name.

brain finds NVRTC in this order: the library named by `--nvrtc` (the only
one tried when given), then the toolkit under `CUDA_PATH` (`lib64`, then `lib`),
then the system loader (`LD_LIBRARY_PATH`, the loader's cache), trying
`libnvrtc.so.13`, `.12`, `.11` and the unversioned name, then the places a
toolkit is usually put, newest first within each: a `cuda*` directory (with
`lib64` or `lib`) under brain's data directory (`~/.local/share/brain`), and
last NVRTC alone from a pip install of the `nvidia-cuda-nvrtc-cu12` wheel
(`nvidia/cuda_nvrtc/lib` under `~/.local/lib/python3.*/site-packages`, a
`pip install --target ~/.local/lib/nvrtc` tree, `/usr/local/lib/python3.*` and
`/usr/lib/python3*`). A machine therefore needs no environment setting: one
toolkit placed or linked in brain's data directory is found by every machine
that shares it, such as the nodes of a cluster with a shared home, and a
machine with only the driver needs only `pip install nvidia-cuda-nvrtc-cu12`.
`--trace-gpu 3` logs the library NVRTC was loaded from. cuBLAS and NCCL are
searched the same way, except for the pip wheel.

### Compile targets

Kernels are compiled for the capability the driver reports, as real machine
code (`sm_90`, not a virtual architecture). A kernel that uses
architecture-specific instructions (Hopper's warpgroup MMA and TMA multicast)
declares it, and is compiled for the suffixed target (`sm_90a`) only on a
device and toolkit that provide it: a kernel that merely prefers the suffix
falls back to the plain target elsewhere, and one that requires it is declined
on any other device rather than failing inside the compiler. The on-disk
cubin cache is keyed on the target (suffix included), the compiler version, the
flags, any specialization macros and the launch ABI version, so changing any of
them recompiles instead of reusing a stale binary.

### Machines with a driver and no toolkit

`make cuda/aot` compiles the whole WGSL catalogue (through the CUDA
translation) and the native CUDA kernels offline into one cubin per
architecture, plus portable PTX, and a manifest. The CUDA backend reads that
directory when it exists, so such a machine runs those kernels with the driver
alone:

```bash
make cuda/aot LANE=12     # sm_61 70 80 86 89 90 + PTX (Pascal through Hopper)
make cuda/aot LANE=13     # sm_90 100 120 + PTX (Hopper and newer)
```

Run both lanes to fill one directory for a mixed fleet; copy the directory to
the target machine and point `--cuda-aot-dir` at it. The images are build
products and are never written into the repository; the directory defaults to
`cuda-aot` under the cache directory (`--cache-dir`). For one kernel on one device the
backend takes, in order: the cubin for the device's architecture (the
arch-specific one first when the kernel asks for it), a cubin for a lower minor
of the same major, the disk cache or NVRTC, and finally the PTX, which the
driver compiles itself. Images are matched by a hash of the generated source,
the entry point, the target, the flags and the launch ABI version, so a stale
image is never used for edited source, and each image is checked against the
manifest's checksum before the driver sees it. `--no-cuda-aot` ignores the
directory. Kernels created at run time by dtype or KV-tier specialisation are
not in the catalogue and still need NVRTC.

### Installing a toolkit without root

`make cuda/install LANE=12` or `LANE=13` downloads NVIDIA's redistributable
archives (checksum-verified) into `$BRAIN_CUDA_PREFIX` (default
`~/.local/cuda`), with cuDNN and NCCL; `LANE=nsight` adds the profilers.
Activate a lane in a shell with:

```bash
eval "$(scripts/build/install-cuda-userspace.py env 13)"
```

CUDA 13 dropped offline compilation for Maxwell, Pascal and Volta, so those
cards need the 12 lane. A newer glibc than the toolkit was built against
conflicts with a few of its math headers; the installer patches them, so
`nvcc` works for host-side builds too.

## Choosing the backend

| How | Effect |
| --- | --- |
| `--backend cuda` | drive the selected GPUs with CUDA; fails by name if it cannot, never falls back |
| `BRAIN_BACKEND=cuda` | the same, for a process with no CLI (an embedding application, an older test binary); the flag wins |
| `cargo test ... -- --device gpu1 --backend cuda` | a native-kernel gate (`brain_testutil::card_tests!`): the card and backend are its arguments, and without `--device` it opens no card |
| nothing | **CUDA where every card is NVIDIA's and CUDA can run** (the driver plus NVRTC or the ahead-of-time kernels); wgpu on any other GPU; the CPU without a GPU. `brain devices` prints the choice and, when CUDA cannot run, why |

`--device gpu0` still says *which* card; the backend says *how* it is driven.

`--vram-budget GiB` (a global flag, like `--device`) states the VRAM this process
was granted: every card it budgets from is capped at it, so a server on a share of a
card sizes its weights, KV pool and context to the share. A script that
reserves a share of a card passes the GiB it reserved.

`--profile-replays N` (a global flag, like `--device`) makes the passes that
support it - the FLUX.2 DiT forward, the Qwen3 encoder forward, the VAE
encode and decode graphs - also replay their recorded dispatches `N` times as
one captured program and print each kernel's device time at its per-dispatch
minimum over the replays. That is the ranking to trust on a GPU another
process is using: a time-sliced neighbour only ever lengthens a dispatch.

## What runs on it

Every kernel is written once, in WGSL. The CUDA backend translates each to CUDA
C++ and compiles it with NVRTC, so the same source runs on every backend and
the answers are held to the CPU reference. A kernel the translator cannot yet
express is refused **by name at the dispatch that needs it** rather than
approximated or run elsewhere. The translator handles scalars, vectors,
matrix products and determinants, structs (nested in the parameter block, as locals,
as helper arguments and results, and as records in a storage binding), arrays
as values, workgroup memory and barriers (including inside loops, when every
thread of the workgroup reaches them), user helper functions, and the
register-tiled matrix multiplies and fused attention kernels. Every kernel in
the catalogue is translated; `make cuda/coverage` below shows it for the
device in front of you.

An out-of-range array index never touches memory outside the array, as WGSL
requires of every implementation: the translated kernel clamps the index to the
last element of the buffer range it was bound to (the slice, for a sliced
dispatch), the same as the reference backends do. Kernels rely on this at
ragged tile edges, where they read a little past the end and mask the result.

A few hot kernels also have a native CUDA version that replaces the
generated one on a CUDA device (`docs/reference/kernels/cuda.md` lists them).
The int8 decode GEMV reads weights at about three times the rate of the
generated kernel, and a handful of fused kernels each replace a whole chain of
small ones in a decode step - the residual add + norm + int8 quantiser, the
SwiGLU and attention-gate epilogues, a Gated DeltaNet layer's step, a gated-
attention layer's prep, and a layer's projections of one activation. Those
return bit-identical results to the chains they replace, as do the redirected
fp32 and int8 GEMMs and the elementwise and normalisation passes.

Two families are not bit-identical to the generated tier, and are held to a
stated bound against an f64 reference instead. The convolutions accumulate
with fused multiply-adds (one rounding where the generated kernel has two);
the 3x3 direct form returns the same bits as the general one. And attention
at head width 128 runs natively in fp32 - the bidirectional attention of the
diffusion transformers, and a padded text encoder's causal grouped-query
attention with its key mask in one launch that never visits the padding's
keys - summing in a different order, so it is also held to no more than twice
the generated tier's own error on the same inputs
(`crates/gpu-core/tests/flash_bidir_native.rs`, `flash_gqa_kmask_native.rs`).
`--no-native-kernels` (a global flag, like `--device`) keeps every dispatch on
the generated tier - the A/B switch the native kernels are measured with. The
other global A/B switches: `--no-kernel-upgrade` keeps every model on the
kernel it registered (no transparent upgrade), `--no-provider <name>[,<name>]`
disables compute providers by name (`cuda`, ...) to bisect a provider-specific
bug, and `--no-gdn-fast` keeps the Gated DeltaNet prefill on its portable
dispatch sequence. `--no-flash-cross` keeps text cross-attention on the
materialized trio, `--no-stream-shard` keeps a streaming checkpoint on one
stage, and `--conv-col-mib <MiB>` caps the im2col scratch of lowered
convolutions. None of them is read from the environment.

Where several native kernels can serve the same operation (the int8 decode
linear has a dp4a GEMV, a tensor-core GEMV and two tiled tensor-core GEMMs), brain
chooses by measurement, not by device name. On the first start on a device it
times every candidate the device can run on a grid of shape classes (row count,
`K`, weight bytes), checks each against an f64 reference and rejects a
disagreeing one, and caches the table per device and build, so later starts read
it. Every launch is timed on its own and a candidate's time is the median launch,
so another job time-sliced onto the card cannot pick the winner; a table measured
while the card was busy is used but not stored. `brain perf roofline gpu --kernels`
lists the choice per class with its median, its fastest launch, the share of its
launches that were stretched, its rate, the class's roof time and bound (memory,
compute, or `launch` when the roof time is under the measured launch floor, which
has its own column) and the fraction of that roof it reached. A roof is the
largest rate measured on the device for it, so no fraction passes the whole roof.
<!-- perf-number: the gap-list threshold `brain roofline gpu --kernels` applies, a program constant -->
The classes under 60 % of their roof form the device's gap list, and each slot gets
a pass or fail against its target. `--retune` discards the stored table of each
selected card and measures it again. `--kernel <slot>=<candidate>` pins a slot to
one candidate for an A/B run, and `--no-autotune` keeps every slot on its default.

A repeated submission is also recorded into a CUDA graph and replayed, and a
decode step is replayed whole, from recycled scratch buffers, in a few chunks so
the card starts before the host has built the rest of the step.
`--no-graphs` turns that off. `qwen35_decode_profile` reports the
per-token spread and the host calls per token (a steady-state token makes no
allocation and no individual launch).

`make cuda/coverage` generates and compiles every kernel for the device in
front of it and writes which are runnable and which are refused, and why, to
`cuda-coverage.json` (`OUT=path` to move it).

Floating-point contraction is switched off in the generated code, so a kernel
rounds the way the reference rounds; results agree with the CPU to
floating-point reduction-order differences, and many are bit-identical.

## Memory limits

A CUDA device reports four separate memory limits (`Gpu::memory_limits()`), because
one number cannot answer all four questions:

| limit | what it answers | CUDA value |
|---|---|---|
| allocation | largest single allocation | the device's free memory when asked |
| binding | largest range one dispatch binds | `min(device memory, 4 GiB - 1)`, the range a 32-bit index reaches |
| workspace | largest scratch or staging block a pass takes | a sixty-fourth of the device, 64 MiB to 1 GiB |
| working set | slab a tiling pipeline aims for; tile budgets derive from it | a sixteenth of the device, from 2 GiB - 1 up to the binding |

A device of 32 GiB or less keeps the slab it always had; a larger one tiles with a
larger slab, so a vocabulary head that needed two tiles fits in one. Buffers larger
than the binding are allocatable and are reached through sub-range bindings; the
generator does its address arithmetic in 64 bits, and a test addresses a 5 GiB
buffer past the 4 GiB mark. The Vulkan and wgpu backends keep the limits they
report.

## Memory placement

`Gpu::placement_facts()` reports what the driver says about sharing memory with
the host: managed memory, pageable-memory access (the device reading ordinary
host allocations), access through the host's page tables, native host atomics,
concurrent managed access, direct host access to managed memory and host
registration. They are driver attributes, not inferred from the integrated flag:
a Grace-Hopper node is not integrated and reports all of them.

Placement is opt-in. `Gpu::try_alloc_placed(label, bytes, policy)` takes
`AllocPolicy::Device` (the default; the only policy used for model weights and hot
buffers), `Managed` (the driver migrates pages between host and device) or
`System` (ordinary host memory used directly by kernels). A device that cannot
honour a policy refuses it; nothing is quietly allocated on the card instead.
`Gpu::prefetch` and `Gpu::advise` move or advise a managed or system range.
Managed memory is charged to the card's pool and system memory to the host's. The
buffers are zero-filled; managed and system counts have their own entries in
`backend_cuda::live_resources()`.

`make gh200/placement` (`BUFFER_MIB` sizes the buffer) measures the same workload
against each placement. On a Grace-Hopper node, 1 GiB, CUDA 13.0:

| | device | managed | system |
|---|---|---|---|
| GPU first-touch write (GB/s) | 1877 | 45 | 6 |
| steady read (GB/s) | 3736 | 3716 | 3725 |
| CPU first touch, GPU first read (GB/s) | | 5.6 | 202 |
| steady read of CPU-placed pages (GB/s) | | 3716 | 3716 |
| prefetch to device (ms) | | 11 | 124 |

The driver moves host-placed pages to the device as the GPU reads them, so repeated
reads converge on HBM speed and the cost is the first pass: faults for managed
memory, the link for system memory. A prefetch pays that cost up front. The
oversubscription run (`OVERSUBSCRIBE=1`, which takes all free device memory) is
available and was not run on a shared card.

### Counting HBM and Grace memory separately

The process memory ceiling (`--limit-vram-total`, `--limit-ram-total`) can account
for a second tier per card: host memory the card reads coherently. It is off by
default, so a ceiling governs the GPU-only run it always did. `--coherent-tier`
declares the host as every card's second tier; only a managed allocation
(`try_alloc_placed`) then spills into it when the card's ceiling refuses it, and
ordinary device allocations never do. `memauth::MemoryAuthority::request_tiered`
takes the tier policy directly (`DeviceOnly`, `AllowCoherentSpill`,
`CoherentOnly`), grants report the tier they are charged to, and
`residency::Budgets::set_coherent_tier` gives the residency planner the same
second budget, charged only by a policy that allows it.

## Pooled scratch allocation

A pass that repeats - a prefill round, a decode step's temporaries - frees and
allocates the same kind of block every iteration, and `cuMemFree` waits for the
device. While a handle is holding freed blocks (`Gpu::hold_freed_blocks`, which
`scratch_scope` switches on) its allocations come from a stream-ordered pool
(`cuMemAllocFromPoolAsync`, `cuMemFreeAsync`): a free is enqueued instead of
waited for, and any block that fits is reissued, whatever its size. The pool keeps
at most the retention cap of idle bytes (a sixteenth of the card, 256 MiB to
4 GiB; `--block-cache-mb <MiB>` overrides) once its stream has run, returns all
of it when holding stops, and is destroyed with the handle. A block larger than
half the cap, a model weight, goes to the driver directly.

On a Grace-Hopper node one prefill-shaped round (268 blocks) cost the host about
2000 microseconds through the driver, 200 through the pool, and 32 through the
older exact-size cache on an idle device. `--no-mempool` selects that
cache, which is used automatically where the driver has no memory pools. Freeing
a block that no captured graph names no longer discards graphs.

## Memory is returned when a model is dropped

Everything the CUDA backend takes from the driver - device allocations, page-locked
staging, memory pools, events, streams, captured graphs and loaded kernels - is released when
the object that owns it is dropped, including while the device handle lives on
to serve the next model. A loaded Qwen3.8-27B returns its ~28 GiB when the
instance is dropped.

`Gpu::live_tally()` reads what one device handle and the handles shared from it
currently hold, by kind, whatever other handles of the process hold; the reader
outlives the handles, so once a model and its handle are dropped it must read
zero of everything. `backend_cuda::live_resources()` is the same count for the
whole process: two readings around a workload must be equal once everything
the workload created is gone, provided nothing else in the process runs
meanwhile. `cargo test -p brain-backend-cuda --test leaks` runs that check
over every owner, and `compute-sanitizer --leak-check full` over the same test
binaries reports no leaked allocations.

## Native kernel launch contract

A native CUDA kernel registers with `NativeSpec::Cuda` and a
`CudaLaunch` that declares how it is launched, beyond its source:

- `dynamic_shared_bytes` and `shared_opt_in`: dynamic shared memory per block,
  and the opt-in to more than the 48 KiB every device grants by default. The
  device's queried limit is the ceiling; a registration above it is declined,
  not truncated.
- `cluster`: thread-block cluster dimensions (at most 8 blocks), launched
  through `cuLaunchKernelEx`. The block count of a dispatch must be a multiple
  of the cluster size. A device that cannot launch clusters declines the
  kernel.
- `scalars`: typed by-value arguments after the buffer pointers (32- and 64-bit
  integers and floats). Their values may change between dispatches, including
  inside a replayed CUDA graph.
- `arch`: whether the kernel prefers or requires the `sm_XYa` target.

`Gpu::native_max_active_blocks` returns the number of blocks of a registered
kernel one multiprocessor keeps resident, as the driver computes it for that
kernel's register and shared-memory use; times the multiprocessor count it is
the grid that fills the device. `CudaLaunch::NONE` is the plain launch.

## Container images

One recipe, `tools/container/cuda.Containerfile`, builds the CUDA image for
two architectures:

| Make target | Image | For |
|---|---|---|
| `make container/amd64/runtime` | `brain:<version>-cuda12-amd64` | x86-64 hosts; CUDA lane 12 covers Pascal (`sm_61`, Tesla P40) through Hopper |
| `make container/arm64/runtime` | `brain:<version>-cuda12-13-arm64` | Grace-Hopper and other Arm + CUDA servers; lanes 12 and 13 |

The release name of the amd64 image is
`swedishembedded/brain:v<version>-cuda12-amd64`. `make container/<arch>/ci`
builds the CI stage, which runs the gates that need no GPU (paths, scope, file
size, license headers, the kernel tables, `cargo check`, and the CUDA crates'
tests on the CPU), so a CI runner and a developer machine run the same recipe.
`make container/<arch>/smoke` runs `brain devices` in the image on the host's
GPU. Set `CONTAINER_ENGINE` to choose between docker and podman and
`BRAIN_IMAGE` for the tag. Building for the other architecture needs binfmt
emulation, and a CUDA build under emulation is slow.

The runtime image holds the `brain` binary, the ahead-of-time kernel images,
CA certificates and the shared libraries the binary links. It has no compiler,
no CUDA toolkit and no model weights: the driver comes from the host through
the container runtime, and kernels load without NVRTC. The build fails if the
binary links a library the image lacks. The image runs as uid 10001 and
`ENTRYPOINT` is `brain`.

### Running it read-only on one card

The root filesystem is read-only in use. Writable state is brain's data
directory `/var/lib/brain` (HOME of the image user) and `/tmp`; models are
mounted, not baked. Inference-only serving writes nothing to the model store
except a best-effort scan cache, so the store mounts read-only. With the
NVIDIA Container Toolkit's CDI specification generated on the host, a card is
selected by its UUID (`nvidia-ctk cdi list`, or `nvidia-smi -L`):

```bash
docker run --rm --read-only --tmpfs /tmp --user 10001 \
  --device nvidia.com/gpu=GPU-<uuid> \
  -v models:/models:ro -v state:/var/lib/brain \
  -v /etc/brain:/etc/brain:ro -p 8788:8788 \
  brain:<version>-cuda12-amd64 \
  serve --models-dir /models --brain-data-dir /var/lib/brain \
  --openai 0.0.0.0:8788 --api-key-file /etc/brain/api-key \
  --tls-cert /etc/brain/tls.crt --tls-key /etc/brain/tls.key
```

The `state` volume must be writable by uid 10001. The key and the TLS
material are mounted by the deployer and never baked into the image. The
image's entrypoint names the image's own AOT directory with
`--cuda-aot-dir`, so the command is a subcommand (`serve ...`) and the
kernels built into the image are found without NVRTC.

## Checking a machine

```bash
make test/cuda                              # every crate's harness test binaries, per-crate JSON report
make test/cuda CRATES="qwen3 gpt2"          # a few
brain devices                               # which cards brain sees
```

A test that needs a GPU says so and skips when there is none; the report's
zero failures on such a machine mean "did not run", which is why the report
lists passed and ignored counts as well.
