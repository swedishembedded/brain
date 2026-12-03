<!--
SPDX-License-Identifier: CC-BY-4.0
Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
-->

# Papers

`make papers/<name>/pdf` (or `make papers/pdf` for all) builds a paper into
`build/papers/<name>.pdf`; a technical report under `papers/reports/<name>`
builds into `build/papers/reports/<name>.pdf` the same way. `make
papers/<name>/check` validates a paper's result records against the shared
contract in `scripts/records.py` (one record per measurement, immutable,
with its commit, command, hardware and status).

Every build also writes the paper's arXiv source archive beside the PDF,
`build/papers/<name>-arxiv.tar.gz`, and checks it by compiling it in an empty
directory the way arXiv does (`tools/make_arxiv.py`; `make papers/<name>/arxiv`
or `make papers/arxiv` runs just that). Upload the archive as it is: it holds
only what pdflatex read, with comments removed, and fails the build if it would
publish a machine path, user name, host, token or foreign email address.

Each paper has one question, stated as its scope in the introduction. A new
verified finding goes into the paper whose scope it falls in, in the same change
that produces it (`.agents/rules/papers.md`). A paper whose `status.txt` says
`draft` may hold registered measurements whose results are not yet in; a
finding that fits no scope below starts a new paper directory with its own
scope.

| Directory | Scope: a finding belongs here if it changes what is claimed about, or how one would measure... |
|---|---|
| `spectral-lm/` | language models whose hidden state is a truncated real Fourier spectrum and whose feed-forward mixing is done by per-mode filters around a signal-domain nonlinearity: the representation, the operators and their gradients, the training and decoding path, the spectral structure of a conventional model's hidden states, and the matched comparisons against conventional transformers |
| `knowledge-editing/` | direct edits of a language model's weights made without a training run: how an edit is computed (keys, values, the preservation-constrained solve, the spread over layers), every edit type brain supports (insertion, replacement, erasure, kept texts, relation subjects, groups, donor patches, scoring), its implementation across architectures, and what edits measurably do to the edited facts, their paraphrases and their neighbours |
| `reports/deepseek-v4.1-flash/` | executing DeepSeek V4.1 Flash with brain on a distributed NVIDIA A100 cluster: the architecture as implemented, its numerical validation, placement across devices, measured time and memory, and the negative results |
