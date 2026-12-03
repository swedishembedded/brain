<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# fly - roadmap

Scope: The fruit-fly connectome simulation (`crates/fly`, `connectome`, `neuro`, `flybody`, `mujoco`).

## Status

The whole fruit fly: BANC's brain joined to MANC's cord as one spiking network
in a MuJoCo body (`crates/fly`, `connectome`, `neuro`, `flybody`, `mujoco`,
`samples/fly/interactive`). The substrate exists and is measured: 178,860
neurons, 15,902,235 synapses, 2,954 crossing cells merged from the datasets'
published correspondence, 3,007 olfactory receptor neurons. Moving its legs is
done (330 motor neurons on 44 actuators, the loop closed at 0.55x real time).
Each behaviour is gated by `crates/promote`'s one-sided paired sign test over
matched episodes against four controls (plasticity off, degree-matched
shuffle, reward shuffle, frozen weights) and a perturbed-body re-adaptation.

## Definition of done

The whole animal: **BANC's brain joined to MANC's cord**, running as one
spiking network, in a MuJoCo body, that **moves its legs, walks, flies and
explores**.

Brain AND cord, and the join is a wiring rather than a hand-off - see M9. As
of that milestone the substrate exists and is measured: 178,860 neurons,
15,902,235 synapses, 2,954 crossing cells merged from the two datasets'
published correspondence, the optic lobe reaching the cord's motor neurons, and
3,007 olfactory receptor neurons through which the animal can smell something
in its world.

What remains, per verb:

| | state |
|---|---|
| **moves its legs** | done - 330 motor neurons on 44 actuators, the loop closes at 0.55x real time |
| **walks** | NOT DONE, and both earlier claims here are retracted. The tuning was a two-second lunge (0.46 BL/s over its training episode, 0.02 over ten seconds, worse than the connectome untouched). The DNg100 rhythm was an artefact: the model let a membrane be driven arbitrarily below rest, and the oscillation needs about twelve threshold-gaps of hyperpolarisation where a fly has three. At a physiological inhibitory reversal it does not oscillate in band at all |
| **flies** | two thirds of an episode airborne at 48 BL/s, upright - but a degree-matched shuffle reaches 77% of that, so the objective does not need the wiring. Steering is the task that would |
| **explores** | the olfactory chain carries end to end and is lateralised; steering is untrained. The mushroom body is now wired for learning rather than searched: plasticity is confined to the Kenyon-cell output synapses and gated by identified dopaminergic cells per compartment |

`brain fly walk` fetches the MANC connectome, runs all 23,188 neurons and
5.24M synapses as a spiking network on the GPU, drives the flybody fly in
MuJoCo through its 369 leg motor neurons, and **learns to walk** - sustained
forward velocity with a tripod gait - with all four controls failing:

| condition | required outcome |
|---|---|
| plastic nervous system | learns |
| plasticity disabled | does not learn |
| connectome shuffled at matched degree | does not learn |
| reward shuffled | does not learn |
| weights frozen after training | retains, does not adapt |
| body perturbed (leg damped/inverted) + plasticity on | re-adapts |

Flight is the same statement over the 66 wing motor neurons with the wingbeat
entrained at 218 Hz.

The gate is `crates/promote`'s one-sided paired sign test over matched episode
pairs, not a screenshot and not a mean.

## Needs a GPU run or hardware

- Walking: not done (earlier claims retracted; the tuning was a two-second
  lunge, worse than the untouched connectome over ten seconds).
- Flight that needs the wiring: two thirds of an episode airborne at 48 BL/s,
  but a degree-matched shuffle reaches 77% of that; steering is the task that
  would.
- Exploration: the olfactory chain carries end to end and is lateralised;
  steering is untrained, and the mushroom body is wired for learning.

## Not started (outside this release)

- Model naming for a connectome (a reserved vendor for public scientific
  datasets, or the learned parameters as the model).
- Residency of a stateful creature: accumulated learning lives in device
  state, so eviction destroys it.
