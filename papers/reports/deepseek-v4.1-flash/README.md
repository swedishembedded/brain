<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# DeepSeek V4.1 Flash on A100 clusters: technical report

Scope: what it takes, and what it costs, to execute DeepSeek V4.1 Flash
(inference, training and weight editing) with brain on a distributed NVIDIA
A100 80 GB cluster: the architecture as implemented, its numerical validation,
the distributed execution and the measured performance, including negative
results.

- `make papers/reports/deepseek-v4.1-flash/pdf` builds
  `build/papers/reports/deepseek-v4.1-flash.pdf`.
- `make papers/reports/deepseek-v4.1-flash/check` validates every record in
  `data/` against the shared contract (`papers/scripts/records.py`) and fails
  on a measured quantity typed into `sections/` instead of generated.
- `scripts/generate.py` writes every table, figure and number macro from
  `data/` into the build directory; the sources only reference them.

A record is immutable: a new measurement is a new file whose `supersedes`
names the one it replaces. Raw traces and logs stay outside git; a record
names them with their sha256. Open work lives in
`.agents/roadmap/large-models.md`, not here (`.agents/rules/papers.md`).
