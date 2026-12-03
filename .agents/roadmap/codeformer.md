<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# codeformer - roadmap

Scope: CodeFormer blind face restoration (`crates/codeformer`).

## Status

CodeFormer blind face restoration (`crates/codeformer`): builds on `crates/vqgan`'s
VQ autoencoder and adds the code-prediction transformer, the controllable
feature transformation (CFT), and the fidelity dial `w`. Forward parity is
verified against the reference implementation, per stage and across the `w`
sweep, and the serving contract (`codeformer::caps` `restore_face`,
`resident_restore::RestoreResident`, a `catalog.rs` entry, D-Bus `Run`,
`examples/restore/restore_face.py`) is in place.

Backward is done and gated: `gradcheck::check_codeformer` (the
code-prediction Transformer under the CFT, with the VQ autoencoder frozen -
its own backward is `check_vqgan`) and `check_codeformer_one_layer`, wired in
`crates/gradcheck/tests/it/imaging_models.rs`.

## Not started (outside this release)

- `adain=True` support (the upstream reference's own default inference path
  normalizes the predicted codes toward the input's statistics before the
  generator; only the `adain=False` path is implemented)
- Face detection / alignment wired into the pipeline - the existing
  face-alignment code targets a different landmark template than this model
  expects, so it can't be reused as-is; the restorer currently takes an
  already-aligned face
- Input sizes other than 512x512
- Performance profiling / optimization pass
