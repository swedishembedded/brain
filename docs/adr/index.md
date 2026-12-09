<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
-->

# Decision records

Each record states a decision that changed or removed something a user, a
caller or a build could reach: what changed, why, the evidence and how to get
it back. A record is written and committed before the change it decides.
Records are history, not instructions: where a record and the current
documentation disagree, the documentation is right. Number 0001 is the
model-seam record that source comments still cite as "ADR 0001"; it left the
tree in commit `d87beae42`.

| Record | Decision |
|--------|----------|
| [0002](0002-retire-the-browser-target.md) | Retire the browser target: the `brain-web` demo and every wasm32 build path |
