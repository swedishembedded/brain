<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 660. A prefix cache shared between callers tells one caller what another sent

**Lesson:** the prefix caches (`model::paged::PrefixCache` for block chains, `model::snapshot_prefix::SnapshotPrefixCache`
for recurrent state, each engine's own entry list) were keyed by the adapter's KV namespace and the exact tokens, so a
block one caller's prompt filled served any later request with the same tokens. A hit is observable by the caller that
gets it: a shorter time to the first token, `cached_tokens` in its usage, and, when a request is held back to wait for an
in-flight prefill that shares its prefix, a delay. Sending a guessed prompt and watching these tells whether another
caller sent it. `--caller` isolated jobs and in-flight budgets but not this. The namespace could not simply be widened
per caller, because it doubled as the adapter's identity in the bank (`AdapterId::kv_namespace`, `slot_of`).

**Rule:** reuse of computed K/V stays inside one security domain. A `KvScope` (`model::paged`) is a `KvDomain` plus the
adapter namespace; the namespace keeps meaning "which adapter" and the domain says "whose". Every cache entry, lookup,
peek, eviction sparing, in-flight sharing hint and swapped-out table carries the scope of the sequence that computed it
(`BlockTable::kv_scope`). The scheduler gets the domain with the request (`Submission::domain`, from
`Scheduler::domain_of(Invocation::scope)`, the scope the serving surface stamps and fair-share already uses), never from
a global. An empty scope is `KvDomain::SHARED`, so a server with one key and the command line share as before. A new
engine with a cache of its own keys it by `table.kv_scope()`; `model::serve::conformance::security_domains_never_share_kv`
fails it otherwise, and `crates/model/tests/it/serve_prefix_domains.rs` checks the block-level invariant (no block adopted
that another domain filled) rather than timing.
