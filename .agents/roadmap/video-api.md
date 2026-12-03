<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# video-api

Scope: Serving video generation and editing over the OpenRouter `/videos` contract, with encoded output (`crates/apiserve/src/video.rs`, `capability::video`).

## Status

Goal: any OpenRouter-style client submits a video job to `brain serve`, polls it,
and downloads a playable MP4; the same client edits a clip it uploads (extend,
retake, upscale) and gets a new MP4 back. The per-model video verbs of the CLI
are retired: generation is `brain caps run` locally and `/videos` remotely.

Grounded against HEAD 8b2ee7683 on 2026-11-05.

## Needs a GPU run or hardware

- Real-weight end-to-end runs on hardware that holds the checkpoints, and live
  previews through `Progress.chunk` measured for overhead.

## Not started (outside this release)

- Image blob inputs replacing the `host_resolved` still params (LTX, MiniMax),
  and a Wan i2v action.
- An encoder pool, if real-weight runs show the CPU encode dominating.
