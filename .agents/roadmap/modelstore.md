<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# modelstore - roadmap

Scope: Model store resolution ladder: plan, download, convert (`crates/modelstore`).

## Status

The model store's resolution ladder (`crates/modelstore`): plan → download →
convert, driving every `default_ref`/`weights_env` auto-fetch (`crates/cli/
src/supply.rs`). GGUF v2/v3 reader, HF fetch over a host allowlist, and now
`HF_TOKEN`/`hf auth login` support (`crates/modelstore/src/hub.rs::hf_token`).

## Finish for release

- [ ] Qwen3-VL serving (`BRAIN_QWEN3VL_WEIGHTS`; `brain caps`/`brain do`
  already resolve it from the store).
- [ ] The scheduler families the startup line counts with a variable as the
  remedy: Z-Image (`BRAIN_S3DIT_*`), FLUX.2 overrides, LFM2, Wan, LTX-Video,
  YOLO, the Qwen3-Omni int8 checkpoint.
- [ ] The config file's `BRAIN_*` keys shrink with the allowlist: every
  variable that becomes a flag moves to its subcommand section.

## Not started (outside this release)

- HF_TOKEN is read fresh per-request (`hf_token()`) but there is still no
  config for a **non-default** token file path or a `HF_HOME` override - only
  `HF_TOKEN` and the fixed `~/.cache/huggingface/token` location the
  `hf`/`huggingface-cli` login flow writes.
