<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# timesfm3 - roadmap

Scope: TimesFM-3 forecaster (`crates/timesfm3`).

## Status

Google's TimesFM-3: a stacked mixing transformer with BOTH sequence attention
(over time, causal, RoPE + QK-norm) and cross-variate attention (over
variates, non-causal), CPM iterative RevIN, linear detrending and forecast
stitching. Natively multivariate - target, past-only-covariate and
known-future-covariate variates all attend to each other in one forward pass,
which is what the `ForecastModel` adapter exposes over brain's generic
`Panel`/`Role` API. Imported 1:1 from `google/timesfm-3.0-pytorch`'s
`state_dict`; forward parity (cosine ≈ 1.0, rel_l2 ≈ 3e-6) is verified layer
by layer against the real 330M-parameter checkpoint, not just end to end.
Served over the CLI, D-Bus and the resident scheduler; `rmsnorm_rows` and
`gemm_variant` are selected from the first commit rather than joining the
naive-kernel list lessons §76 keeps finding elsewhere in the tree.

The 3.0 pretrained weights carry a `timesfm-non-commercial-license-v1.0`
restriction (non-commercial, non-production, checkpoint never
redistributable) - see `docs/reference/models/timesfm3.md`.

## Needs a GPU run or hardware

- NPU export (`timesfm3_topology.rs`/`timesfm3_export.rs` + `npu_cli.rs`) - no
  Intel NPU exists on the machine this was ported on, so this was never
  started, not merely unvalidated.
- Numerical parity's always-on WIRING is in place (`brain-timesfm3:parity` in
  the `Makefile`'s `PARITY_STRICT_SUITES`, a `golden_tree "timesfm3"` entry in
  `scripts/data/fetch-testdata.sh`) but is UNVERIFIED: it was added on a box
  with neither `BRAIN_TIMESFM3_REF` (a `google-research/timesfm` checkout) nor
  the real checkpoint, so `make test/parity/strict` has never actually run
  this suite's real comparisons end to end, only been confirmed to hard-fail
  correctly when the fixture is absent (`BRAIN_REQUIRE_FIXTURES=1`). The new
  `padtiny`/`padtiny_full`/`nantiny` dumper cases (left-padding/missing- value
  masking) carry the same caveat, plus one unverified assumption spelled out
  in `dump_masked`'s own docstring: that a NaN placed directly in
  `target`/`past_future_covariates` is read by `decode()` as a missing
  observation, not a separate mask kwarg. Run the dumper on a box with both
  before trusting any of this. Committing the golden manifest itself is
  deliberately NOT the fix (see `715c4112`, "never commit large/regenerable
  numeric goldens").

## Not started (outside this release)

- Optimization pass - no profiling has been done yet; the running-stat scan
  and CPM iterative refinement are inherently sequential over
  O(context/patch_len) patches and are the likely non-GEMM bottleneck at the
  full 15360-context / 32-variate limit.
- Forecaster-level postprocessing covers quantile sorting and the positivity
  clamp; symmetric averaging (`(f(x) - f(-x)[::-1]) / 2`), full
  z-normalization bookkeeping and 32-variate chunking (needed to match the
  reference's own published benchmark numbers exactly on panels wider than the
  model's 32-variate limit) are not implemented.
- Symmetric averaging, z-normalization, configurable `make_positive`, and
  32-variate chunking (the reference evaluator's own knobs) still have no home
  - `forecast::ForecastSpec` carries no per-request flags for them, and
  `Timesfm3Forecaster` has no builder-side equivalents yet either.
