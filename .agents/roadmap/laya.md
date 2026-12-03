<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# laya - roadmap

Scope: Laya decision model on a ModernBERT backbone (`crates/modernbert`).

## Status

Laya (`convaiinnovations/laya`, Apache-2.0): a **System-1 decision model** -
state plus a typed question with runtime-supplied options in, one calibrated
probability per option out, in a single forward pass. It never generates
text, which is why it lands beside `crates/decide` (`.agents/roadmap/decide.md`)
rather than a text decoder: both implement the same
`(state, question, allowed answers) -> P(answer | state, question)` contract,
just with different backbones and head shapes. New crate `crates/modernbert`
(package `brain-modernbert`) owns the reusable ModernBERT-large backbone, with
a `laya` module for the head. `brain::DecisionPipeline` dispatches to either
architecture from one directory-shape sniff, so a caller who already has
`triage`/`intents`/`salesagent` pointed at a `crates/decide` checkpoint can
point the same `--encoder` flag at a Laya checkpoint instead.

## Finish for release

- [ ] **The act/escalate head is UNTRAINED here, and its class order is now
  documented but still unenforced.** M8's research settled the order: index 0
  is "act" and index 1 is "escalate". The evidence is three-way - the
  project's own write-up states the head outputs `[P(act), P(escalate)]`, its
  architecture diagram labels the same, and the serving reference on this box
  reads slot 0 for the field it names `act_probability` (`rl_agent_api.py`:
  `ext = {"act_probability": float(act[r, 0])}`). The published cost matrix
  behind the config is +1.0 for a correct action, -3.0 for a wrong one
  (`cost_wrong_act`) and -0.5 flat for escalating (`act_costs["escalate"]`),
  which breaks even at `P(correct) > 0.625`. What is still open:
  `RouteVerdict` continues to expose `act_index`/`act_probabilities` neutrally
  rather than naming an `ActDecision::Escalate` variant, because nothing in
  this workspace ENFORCES the order, and a multi-key `act_costs` would have an
  index order resting entirely on Python dict-insertion order with no public
  code to verify it against. Training the head is separately out of scope -
  see M8 above for why (no public source defines its objective).

## Needs a GPU run or hardware

- **English root checkpoint only.** The multilingual Laya variant is a
  genuinely different backbone (mmBERT-base, not ModernBERT-large), not a
  config variant of what shipped here. The typed-decisions checkpoint is
  untested. Neither is in scope.

## Not started (outside this release)

- **512-token trained context, not 8192.** `rl_agent_config.json`'s own
  `max_len` (512) is the checkpoint's real trained context; ModernBERT's
  position table allows up to 8192, but the released checkpoint was never
  trained to use it - `build_sequence` truncates/refuses at 512, it does not
  extrapolate.
- **`samples/decision/salesagent` reaches Laya through a different path than
  `triage`/`intents`.** `salesagent` is built on `ConversionPipeline`
  (`crates/sdk/src/conversion.rs`), which is decide-only by construction - it
  implements a specific policy-gradient/confidence-router recipe
  (`decide::policy`, `decide::routing`) with no Laya equivalent, and loads
  through `crate::decision::load_decide` directly, never through
  `DecisionPipeline`'s `Backend` dispatch. This was a real asymmetry the
  original plan did not anticipate (found in M7): when
  `ConversionPipeline::load` fails, `salesagent` falls back to
  `DecisionPipeline::route` for a zero-shot score, through the same
  architecture-dispatch seam, not directory sniffing in the sample. A real
  Laya equivalent of `ConversionPipeline` (a `repr_snapshot` analog for the
  router's signals) is unbuilt and not scoped here. M8 closed the "real
  training loop" half of that sentence, but NOT the `ConversionPipeline` half:
  `salesagent` still reaches Laya only through `DecisionPipeline::route`,
  zero-shot.
- **The fused `flash_attn_bidir_spans` kernel's windowing was deliberately
  deferred** (M1). Every local-attention layer therefore always uses the
  slower materialized `chunked_bidir_fwd_win` rung, even on a device where the
  fused path would otherwise be selected for full-attention layers - correct,
  but not the fast path.
