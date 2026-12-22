<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 656. Stochastic rounding is unbiased only under a block scale that never clips

**Lesson:** stochastic rounding (round up with probability `frac`) gives `E[q(x)] = x` only for values inside the
element range. The OCP MX scale (`floor(log2 bmax) - emax_elem`) maps a block maximum up to almost twice the element
maximum and clips it: for E2M1 a block maximum of `7.9 * 2^e` decodes to `6 * 2^e`, deterministically, whatever the
draw. That bias lands on the largest gradient of every block, the one an update most depends on, and no sample size
averages it away. The emulated training formats (`model::hostmath::lowp`) therefore take the smallest power of two
`s` with `bmax <= fmax * s`, computed exactly from the exponent and mantissa bits (a product with a rounded reciprocal
such as `bmax * (1/448)` can land one ulp above a power of two and double the scale), and NVFP4 rounds its E4M3 block
scale UP rather than to nearest. The one remaining clamp is NVFP4's element quotient, which a correctly rounded
division can push one rounding above 6.

A second condition hides in the draw: `u < frac` with `u` on a 2^-24 lattice has probability exactly `frac` only when
`frac` has at most 24 fractional bits. Within a binade `a / ulp` lies in `[2^m, 2^(m+1))`, so its fraction has at most
`23 - m` bits and the draw is exact; in the subnormal range of the element the fraction can be finer and the bias is
bounded by `2^-24` of an ulp.

**Rule:** a format that is rounded stochastically gets a scale that cannot clip, and its unbiasedness test states a
probability bound, not a tolerance: `hostmath::lowp` holds every element's mean over 16384 pinned seeds within 0.05
of a grid step (Hoeffding: `2 exp(-2 * 16384 * 0.05^2) < 1e-35` per element) and checks that nearest rounding of the
same inputs is biased, so the test can tell the two apart
(`lowprec::stochastic_rounding_is_unbiased_and_nearest_is_not`).
