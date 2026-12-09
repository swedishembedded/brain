#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# The crates listed in LEAF_CRATES below must stay BELOW the model layer.
#
# `.agents/rules/architecture.md` stacks this workspace in six layers and says
# each may depend only on its own layer or a lower-numbered one (crate-layers.map
# numbers them). Nothing enforced that, and one
# violation is not a style problem - it is a hard Cargo dependency cycle that
# only shows up when the crate that needs the code tries to use it:
#
#   brain-qwen3 (layer 4) -> brain-rl -> brain-bench -> brain-qwen3
#
# That cycle is what blocked the `lora_gate` capability action from reusing
# the promote/reject gate at all, and it is why the model-agnostic half of
# that machinery lives in its own leaf crate now. A leaf crate is only worth
# the split for as long as it STAYS a leaf: one `brain-bench.workspace = true`
# added for one convenient helper puts every model crate back on the wrong
# side of the cycle. This gate is the thing that says so, at check time,
# instead of six months later at the next call site.
#
# The whole-workspace rule (every package on a layer, no upward dependency) is
# scripts/gates/crate-layers.py, called below. The leaf rule: a leaf crate's whole normal-dependency closure (its own
# dependencies, transitively - dev-dependencies excluded, since Cargo permits
# cycles through those and they never reach a consumer) may contain only
# crates from layers 1-3.
#
# Checked with --all-features, not at the default feature set: `brain-rl`
# already keeps `brain-qwen3` behind an off-by-default `qwen3` feature, so a
# default-features-only check would wave through exactly the same escape
# hatch on a leaf crate and report a clean closure that no longer holds the
# moment anyone turns the feature on.
set -uo pipefail

cd "$(dirname "$0")/../.." || exit 2

# Crates that must remain usable from a layer-4 model crate.
LEAF_CRATES="brain-promote brain-rlcd brain-search brain-audit brain-survival brain-seed brain-adamw"

# Layers 1-3 of .agents/rules/architecture.md, read from the single layer map
# (crate-layers.map). Everything else in the workspace is layer 4 or above and
# may not appear in a leaf crate's closure.
LAYER_1_TO_3="$(awk -F'\t' '!/^#/ && NF >= 2 && $2 <= 3 {print $1}' scripts/gates/crate-layers.map)"

fail=0

# Whole-workspace layer map: every package assigned, no upward dependency
# beyond the reasoned allowlist, architecture.md's crate table in agreement;
# inside each crate, no module cycle beyond the allowlist and no upward module
# tier (crate-layers.modules).
python3 scripts/gates/crate-layers.py || fail=1


for leaf in $LEAF_CRATES; do
    if ! tree=$(cargo tree --locked --offline --edges normal --prefix none --all-features -p "$leaf" 2>&1); then
        echo "check-crate-layers: FAIL - cannot resolve $leaf"
        echo "$tree" | sed 's/^/    /'
        fail=1
        continue
    fi
    # `cargo tree` prints "<name> v<version> (<path>)"; the brain-* rows are the
    # only ones this rule is about (a third-party crate carries no layer).
    closure=$(echo "$tree" | awk '{print $1}' | grep '^brain' | sort -u)
    bad=""
    # A leaf may appear in another leaf's closure. That is not a loophole: a
    # leaf is, by this gate's own definition, a crate whose whole closure is
    # already within layers 1-3, and every leaf is checked here independently
    # - so `brain-audit -> brain-promote` is transitively still below the
    # model layer. Cargo rejects an actual cycle between two of them on its
    # own. What this permits is reuse between leaves, which is the
    # alternative to each one growing its own copy of the other's contract.
    allowed=" $(echo "$LAYER_1_TO_3" | tr '\n' ' ') $(echo "$LEAF_CRATES") "
    for dep in $closure; do
        [ "$dep" = "$leaf" ] && continue
        case "$allowed" in
        *" $dep "*) ;;
        *) bad="$bad $dep" ;;
        esac
    done
    if [ -n "$bad" ]; then
        echo "check-crate-layers: FAIL - $leaf must stay below the model layer, but its closure reaches:"
        for dep in $bad; do echo "    $dep"; done
        echo
        echo "    $leaf exists so a layer-4 model crate can depend on it. Anything"
        echo "    at layer 4 or below in its closure re-creates the cycle the split"
        echo "    was made to break - see .agents/rules/architecture.md."
        fail=1
    fi
done

[ "$fail" -ne 0 ] && exit 1
echo "check-crate-layers: exit 0, $(echo "$LEAF_CRATES" | wc -w | tr -d ' ') leaf crate(s), every closure within layers 1-3"
exit 0
