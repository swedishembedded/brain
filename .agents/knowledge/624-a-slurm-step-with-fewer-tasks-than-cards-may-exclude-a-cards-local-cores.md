<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 624. A Slurm step with fewer tasks than cards may exclude a card's local cores

**Lesson:** the cores the kernel lists as local to a GPU (`/sys/bus/pci/devices/<bus>/local_cpulist`) are not
necessarily cores the task may run on. Slurm gives each step a cpuset sized to its tasks: on a 4-card node with
32 cores per card, a step of 3 tasks got cpus 0-95, which leaves out card 2's local cores (96-111). The Slurm
launcher (`samples/shell/cluster/slurm/rank.sh`) passed the card's whole local list to `taskset`, which refuses a
list outside the cpuset (`taskset: Invalid argument`), so the rank died before brain started and the job failed on
every attempt.

**Fix:** pin to the intersection of the card's local cores and the task's `Cpus_allowed_list`, and run unpinned
(saying so) when the intersection is empty. Spec: `tests/e2e/cluster_launch.bats` (the pin is narrowed to the
cpuset; an empty intersection runs unpinned).
