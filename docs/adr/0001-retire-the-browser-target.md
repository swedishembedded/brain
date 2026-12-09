<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

Swedish Embedded AB implements solutions for running neural networks on the
hardware a product actually ships with for its clients. If your team needs
expertise in portable GPU compute and deciding which targets a runtime should
carry then you can procure our services by sending an email to
info@swedishembedded.com.
-->

# 0001. Retire the browser target

## Status

Accepted on 2026-12-09 by the maintainer. Implemented by the commits that
delete `crates/web` and every `target_arch = "wasm32"` build path.

## Context

brain had a browser target: the `brain-web` crate (`crates/web`), a
wasm32-unknown-unknown cdylib built with `--features webgpu` by
`make web/wasm` (crates/web/Makefile, reached from the top-level `web/dev` and
`web/build` targets), which ran the `toypid` PID transformer on WebGPU inside a
Next.js page (`crates/web/app`). Supporting it took a second shape of the
engine's lower layers:

- `backend-api` declared the `Backend` trait twice: the native one
  (`Send + Sync`, blocking `read` and `poll_wait`, the backend registry) and a
  wasm one without threads, blocking reads or registry, plus `ThreadSafe` and
  the erased-handle alias that switched between the two.
- `gpu-core` carried a second `Gpu` facade (`wasm_facade`) that held the wgpu
  backend concretely, and `backend-wgpu` an async device constructor and async
  read-back used only there.
- About 600 `#[cfg(target_arch = "wasm32")]` / `#[cfg(not(...))]` gates across
  14 crates (`backend-api`, `backend-wgpu`, `gpu-core`, `checkpoint`,
  `paramstore`, `optim`, `model`, `toypid`, `data`, `memauth`, `modelopt`,
  `imaging`, `vae`, `qwen35`, `qwen3tts`, ...), and wasm-only dependencies
  (`wasm-bindgen`, `wasm-bindgen-futures`, `web-sys`, `console_error_panic_hook`,
  the `webgpu` feature of `wgpu`) in seven `[target.'cfg(target_arch = "wasm32")']`
  sections.

Nothing builds the browser target: no CI job, gate or test compiles anything
for wasm32, so every native change that touched a gated item could break it
without notice. It stopped compiling no later than 2026-08-10 (badc12419
inserted `index_filename` between a native-only gate in `checkpoint` and the
item it shielded), and further breaks followed (b64dac1a1 2026-08-12 in
`paramstore`, 70a91b018 2026-08-26 in `backend-wgpu`, 2009f47af 2026-09-24 in
`checkpoint`, 35e26c3a9 2026-11-16 in `gpu-core`). Repair work on 2026-12-09
(6307d00ed, 120beb81c, 1c7beaa22, 0966a4bd6, b6be0286f, cec8d7398, 6ced77318)
made seven crates build for wasm32 again, but `brain-model`, which `toypid`
needs, still fails with 209 errors: `model::ops` sits on gpu-core code that is
native only (blocking reads, the provider registry, the scratch arena, native
tuning).

## Options considered

1. **Port `model::ops` to wasm.** Give every blocking read an async twin and
   gate or port the native-only seams `model::ops` uses. Multi-day work that
   doubles the read paths of the op layer, and with no wasm build in CI it
   decays again exactly as before.
2. **Split a portable core.** Move the browser-safe part of the op layer and
   of `toypid` into a crate that does not depend on `brain-model`, and keep it
   building in CI. A permanent second crate boundary drawn around a demo, and
   still a second `Backend`/`Gpu` shape in the lowest layers.
3. **Retire the browser target.** Delete the demo, the wasm facade and trait,
   every wasm32 gate and the wasm-only dependencies.

## Decision

Option 3. brain's targets are native: Linux, Windows and macOS builds of the
`brain` binary, the SDK and the samples, on the CPU, wgpu (Vulkan, Metal,
DirectX 12, OpenGL), native Vulkan and CUDA backends, and the NPU export path.

| What | Before | After |
|---|---|---|
| `brain-web` (`crates/web`, its Next.js app, `make web`, `web/dev`, `web/build`) | broken, built by nothing | removed |
| wasm `Backend` trait, `ThreadSafe` switch, `wasm_facade::Gpu`, wgpu async constructor and read-back | wasm32 only | removed; one `Backend` trait, `Send + Sync` |
| `#[cfg(target_arch = "wasm32")]` items | ~100 | removed |
| `#[cfg(not(target_arch = "wasm32"))]` gates | ~500 | gate removed, item kept unconditionally |
| `[target.'cfg(target_arch = "wasm32")'.dependencies]`, `wasm-bindgen`, `wasm-bindgen-futures`, `web-sys`, `console_error_panic_hook`, `wgpu`'s `webgpu` feature | declared | removed |
| `[target.'cfg(not(target_arch = "wasm32"))'.dependencies]` | target-gated | plain `[dependencies]` |
| Windows and other non-wasm `cfg` gates (`unix`, `windows`, `target_os`, `target_vendor`) | present | unchanged |
| `checkpoint::pio` positioned I/O, `parse_safetensors` on an in-memory slice, GGUF parsing from bytes | portable seams | kept: Windows and in-memory callers use them |
| `toypid` model, its training and the `toypid` CLI verbs | native | unchanged |
| WGSL portability rules (8 storage buffers, 16 KiB workgroup storage, 256 invocations) | the WebGPU downlevel floor | unchanged; they keep kernels portable to old and small GPUs |

## Consequences

- One `Backend` trait and one `Gpu` facade; a native-only item no longer needs
  a gate, so an item inserted between a gate and its target can no longer
  silently change what a build contains.
- The release flow no longer bumps `crates/web/app/package.json`; the
  workspace has no Node.js project.
- Documentation stops naming the browser as a target (README, the hardware
  guide, `toypid`'s model page, the install page, the architecture rules).
- Code that existed only because wasm lacked threads or blocking reads is
  collapsed where the native result is simpler and behaves identically.

## How to bring it back

The last revision with the browser target is the parent of the commit that
deletes `crates/web` (`git log --diff-filter=D --format=%H -1 --
crates/web/Cargo.toml`, then its `^`). Bringing it back means option 1 or 2
above on top of current code, plus a wasm32 `cargo check` in CI so it cannot
decay unnoticed again.
