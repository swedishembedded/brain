<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 654. A weight calibrated or balanced on part of a batch drifts with the batch

**Lesson:** two defects in `modelopt::edit` stayed hidden through every six-fact edit and surfaced only when a hundred
associations were edited together on Qwen3-0.6B (A100, three runs on build b154f20d9): every target search took all 80
steps, ending at a mean target loss of 4.1 nats, and not one association held. (1) The target search's batch loss is a mean over the
tokens of every association searched together, but the decay on each association's vector was not divided the same way,
so the decay weighed N times its setting for N associations: six facts already ran at six times it. (2) The
preservation weight lambda was calibrated so that the median edited key *alone* would have 90% of its change written,
while every held key (pinned context, kept texts, relation subjects; about 29k rows against a 3072-wide projection at a
hundred associations) joined the solve at unit weight and took room the edited keys needed: the first solve's residual
rose with the held rows, 0.11 at 9 keys, 0.17 at 260, 0.33 at 2.5k, 0.56 at 3.5k, 0.92 at 29k (three-run means). Small edits looked healthy because
the second pass over the band and the search's margin absorbed both.

**Rule:** when a quantity is balanced against a mean or calibrated on a subset, check that it is the same mean and the
same set the solve or step actually sees: a term normalised over the batch needs the terms it is weighed against
normalised the same way (`target::own_gradient`), and a calibration must read every row the solve will hold
(`Preservation::lambda_for_share_held`, which reports the share it reached as `calibrated_share`). Report the achieved
quantity next to the asked one (here `residual_fraction` beside `calibrated_share`), so a drift shows in the first
report instead of only at scale. A system of more rows than the width is solved in the width
(`solve::solve_held`'s primal form): the hundred-association solve went from over four hours a run to minutes.
