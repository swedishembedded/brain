<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# doom - roadmap: search, then compression, to UV-Max

Scope: The DOOM decision sample (`samples/decision/doom`) and the search runtime it drives.

## Status

`samples/decision/doom` plays DOOM from the engine's own structured state
through `brain::ControlPipeline`. The target this file plans toward is
**UV-Max on every level of episode 1**: Ultra-Violence, 100% kills, 100%
secrets, level exited, minimum time.

## Not started (outside this release)

- **M6a - the first verified UV-Max**: the last monster and the last two
  secrets on E1M1, which the archive says are the same problem.
- **M7 - `refine`/`splice`**: minimise tics on a solved level.
- **M8 - compression at scale**: both model arms measured head to head.
- **M9 - the nine recordings.**
