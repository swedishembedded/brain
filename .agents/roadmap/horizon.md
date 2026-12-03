<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# horizon - roadmap

Scope: Continuous-time subject-timeline model (`crates/horizon`).

## Status

`crates/horizon` - brain's **continuous-time subject-timeline model** (phases 1
and 2 below are done; the temporal backbone, evaluation arithmetic,
uncertainty and serving are not): it reads the irregular history of one subject
(measurements with values, events, interventions, each at a real-valued time)
and answers, for any query time in the future, two kinds of question:

```
P(event k happens before t | history)        - a cumulative incidence curve per event
p(value of variable j at time t | history)   - a predictive distribution per variable
```

It is a brain architecture (`Source::Brain`), trained from scratch, and it is
not a language model. The first application is long-horizon individual health
prediction from cohort and survey data, but nothing in the crate knows about
health: a "subject" may as well be a machine, an account or a patient, and the
variable and event vocabularies are data, not code.

---

## Finish for release

- [ ] The timeline model served end to end, so an application reaches it only
  through the API: `timeline_train` params `additive`, `lr`, `mask_rate`,
  `max_tokens`, the forecast weight and the backbone choice
  (`horizon::fit::TrainSpec` has each); a calibration installed on a served
  model (`calibrate` with `install_as`); a synthetic-population action;
  installing a released model directory as `local/<name>`; served `predict`
  with next-event curves and value forecasts; `eval`/`calibrate` of ensembles.

## Not started (outside this release)

- A cross-check of the event NLL against an external survival library on a
  fixture.
- Seeded ensembles for the spread due to training; conformalised survival
  distributions over whole curves.
- A trial whose outcome a trained model can score at baseline (for
  `survival::effect`).
