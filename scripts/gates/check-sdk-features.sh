#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Gate for the `brain` SDK's feature table - the workspace's feature
# vocabulary. Invoked by `make check/sdk-features`.
#
# The SDK is where a consumer (a sample, a product) names what it needs, so the
# vocabulary has to stay small, predictable and honest:
#
#   1. Surface names come from `brain_arch::Domain` (or narrow one), so the
#      SDK and the arch registry do not grow two different words for the same
#      modality.
#   2. `default` is exactly `full`, so `cargo add brain` works with no
#      configuration AND `cargo test -p brain` keeps exercising every surface.
#   3. `crates/catalog` has NO features - see the catalog check below for why.
#   4. No value-shaped feature names. Features are booleans that union across a
#      build; encoding a value in one multiplies the build cache by the value
#      space and still cannot stop a second consumer enabling a different value.
#   5. Every surface compiles ON ITS OWN, and so does the bare core. This is
#      the `allnoconfig`/`allyesconfig` sweep: a feature nobody builds alone is
#      a feature that silently stops compiling. "Compiles" means with no
#      warning from the SDK crate itself: an item only one surface uses is
#      dead code in every build that selects a different one, and a sweep
#      that only read the exit status passed that straight through.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CARGO_HOME="${CARGO_HOME_OVERRIDE:-$HOME/.cargo}"

fail=0

python3 <<'PY' || fail=1
import re, sys, tomllib

ok = True
def bad(msg):
    global ok
    print(f"FAIL {msg}")
    ok = False

sdk = tomllib.load(open("crates/sdk/Cargo.toml", "rb"))
feats = sdk.get("features", {})
if not feats:
    bad("crates/sdk/Cargo.toml has no [features] table")
    sys.exit(1)

# Tiers are infrastructure a surface or a consumer selects; they are not
# modalities and so are not `Domain` variants. `viewport` is one of them: a
# window and a canvas, with no model behind it.
TIERS = {"device", "resolve", "imagetype", "full", "default", "viewport"}
# Named directly by a consumer (so not a TIER), but deliberately not a
# `Domain` variant either: `auto` is a DISPATCH surface crossing every other
# one (`brain::AutoPipeline` hands back whichever concrete pipeline type a
# model id resolves to), not a claim about one architecture's modality - see
# `crates/sdk/src/auto.rs`'s own module doc. `study` is the same shape from
# the other direction: it is a TRAINING capability layered on top of
# existing `Domain::Text` architectures (its own `ARCHS` registry in
# `crates/sdk/src/study.rs` is qwen3/qwen35/qwen35moe, each already
# `Domain::Text`), bounded by the tokenizer they share rather than by any
# one modality - see that module's own doc. Explicit, named exceptions here
# rather than silently widening rule 1's own check for everyone. `reader`
# is `study` plus the model-free continual-reader policy, cross-cutting for
# the same reason.
CROSS_CUTTING = {"auto", "study", "reader"}
# A narrowing is a Domain surface minus backends whose crates a consumer of the
# rest never runs, named `<domain>-<qualifier>`. The Domain surface must select
# its narrowing, so the narrowing is a strict subset and the Domain name keeps
# meaning everything. `text-only` is `text` without the Qwen3.5 family, whose
# crates carry the Qwen3-VL vision stack.
NARROWINGS = {"text-only": "text"}
for narrow, domain in NARROWINGS.items():
    if narrow not in feats:
        continue
    if not narrow.startswith(domain + "-"):
        bad(f"crates/sdk: narrowing '{narrow}' must be named '{domain}-<qualifier>'")
    if narrow not in feats.get(domain, []):
        bad(f"crates/sdk: '{domain}' does not select its narrowing '{narrow}', so "
            f"'{narrow}' is not a subset of it")
surfaces = sorted(set(feats) - TIERS - CROSS_CUTTING - set(NARROWINGS))

# 1. surface names are brain_arch::Domain variants, kebab-cased.
arch = open("crates/arch/src/lib.rs").read()
m = re.search(r"pub enum Domain\s*\{(.*?)\n\}", arch, re.S)
if not m:
    bad("could not find `pub enum Domain` in crates/arch/src/lib.rs")
    domains = set()
else:
    variants = re.findall(r"^\s*([A-Z][A-Za-z0-9]*)\s*,", m.group(1), re.M)
    def kebab(v):
        return re.sub(r"(?<!^)(?=[A-Z])", "-", v).lower()
    domains = {kebab(v) for v in variants}
    print(f"  Domain vocabulary: {', '.join(sorted(domains))}")

for s in surfaces:
    if domains and s not in domains:
        bad(f"crates/sdk: surface '{s}' is not a brain_arch::Domain variant. "
            f"Add the Domain first, or name the surface after an existing one.")

# 2. default == full, exactly.
if feats.get("default") != ["full"]:
    bad(f"crates/sdk: `default` is {feats.get('default')!r}, must be exactly "
        f'["full"] - otherwise `cargo test -p brain` stops exercising a surface')

# 4. no value-shaped feature names.
for f in feats:
    if re.fullmatch(r"[a-z][a-z-]*-[0-9]+", f):
        bad(f"crates/sdk: feature '{f}' encodes a VALUE. Features are booleans "
            f"that union across a build; values are builder arguments.")

# 3. catalog stays un-featurized.
cat = tomllib.load(open("crates/catalog/Cargo.toml", "rb"))
if cat.get("features"):
    bad("crates/catalog has a [features] table. It must not: `catalog::models()` "
        "is THE list of what brain can serve, and its own module doc records the "
        "ai-forever/Real-ESRGAN bug - a model with manifest, provider, adapter "
        "and passing tests that was still unreachable because one of three lists "
        "went unedited. Features turn that into an N-feature-set drift and make "
        "`every_listed_model_is_constructible_by_name` vacuous, since it would "
        "iterate a short list and pass trivially. A narrow consumer constructs "
        "the one model crate's Provider directly; the generic dispatch machinery "
        "is in brain-capability, not here.")

print(f"  surfaces: {', '.join(sorted(surfaces) + sorted((CROSS_CUTTING | set(NARROWINGS)) & set(feats))) or '(none)'}")
sys.exit(0 if ok else 1)
PY

# 5. the allnoconfig/per-surface sweep.
if [ "${BRAIN_SDK_FEATURES_CHECK_BUILD:-1}" = "0" ]; then
	echo "  compile sweep skipped (BRAIN_SDK_FEATURES_CHECK_BUILD=0)"
elif ! command -v cargo >/dev/null 2>&1; then
	echo "  compile sweep skipped (no cargo)"
else
	mapfile -t surfaces < <(python3 -c "
import tomllib
f = tomllib.load(open('crates/sdk/Cargo.toml','rb'))['features']
print('\n'.join(sorted(set(f) - {'device','resolve','imagetype','full','default'})))
")
	# `cargo check` exits 0 on a warning, so its SHORT-format output is read
	# for warnings located in the SDK's own sources, the unit-test and
	# integration-test targets included: a test module only one surface
	# exercises is dead code under every other. A dependency's warnings are
	# that crate's gate's business, not this one's.
	sweep() {
		local label=$1 out
		shift
		printf '  compiling %s ... ' "$label"
		if ! out=$(cargo check --locked -p brain --lib --tests --no-default-features "$@" --message-format short 2>&1); then
			echo FAIL; fail=1
			return
		fi
		local warned
		warned=$(grep -E '^crates/sdk/[^ ]+: warning:' <<<"$out" || true)
		if [ -n "$warned" ]; then
			echo "FAIL (warnings)"
			sed 's/^/      /' <<<"$warned"
			fail=1
			return
		fi
		echo ok
	}
	sweep "bare core"
	for s in "${surfaces[@]}"; do
		sweep "surface $s" --features "$s"
	done
fi

[ "$fail" -eq 0 ] && echo "check/sdk-features: OK" || echo "check/sdk-features: FAILED"
exit "$fail"
