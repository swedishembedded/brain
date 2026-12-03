#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for reproducible measurement of
# model edits for its clients. If your team needs expertise in editing the
# knowledge of language models then you can procure our services by sending an
# email to info@swedishembedded.com.
#
# Every measurement of the knowledge-editing report, as the commands its
# records name: run each experiment RUNS times (each run draws its own seeds)
# into OUT/<experiment id>/run<k>, with nothing written to the repository.
#
#   run-matrix.sh BRAIN OUT DEVICE PRESERVE RUNS [ID...]
#
# BRAIN is the brain binary, DEVICE a --device value (gpu0), PRESERVE the
# preserved text (WikiText-103 raw, first 2,000,000 bytes; its sha256 is in
# data/edit/six-facts-qwen3-0.6b.json). With no ID every experiment runs, in
# the order below; experiments that reuse a base's second moments run after
# the one that measures them. Run disjoint ID lists side by side to share a card.
set -euo pipefail

if [ $# -lt 5 ]; then
	sed -n '/^#   run-matrix/,/^# the order/p' "$0" | sed 's/^# \{0,1\}//' >&2
	exit 2
fi
brain=$(realpath "$1")
out=$2
device=$3
preserve=$(realpath "$4")
runs=$5
shift 5

paper=$(cd "$(dirname "$0")/.." && pwd)
repo=$(cd "$paper/../.." && pwd)
facts=$repo/samples/text/knowledge-edit/facts.jsonl
inputs=$paper/data/inputs
mkdir -p "$out"
out=$(realpath "$out")

# Exit 3 is a measured edit after which not every association holds: a result, not a failure.
edit() {
	local status=0
	"$brain" --device "$device" edit "$@" || status=$?
	[ "$status" -eq 0 ] || [ "$status" -eq 3 ]
}

# The second moments of the first run of a base on the preserved text, which
# later experiments on that base reuse, as the pilots did.
moments() { echo "$out/six-facts-$1/run1/statistics.safetensors"; }

experiment() {
	local id=$1 k=$2 dir="$out/$1/run$2"
	rm -rf "${dir:?}" && mkdir -p "$dir" && cd "$dir"
	case $id in
	six-facts-qwen3-0.6b) edit Qwen/Qwen3-0.6B --associations "$facts" --preserve "$preserve" --out . ;;
	six-facts-qwen3-4b) edit Qwen/Qwen3-4B --associations "$facts" --preserve "$preserve" --out . ;;
	relation-erase-kept-qwen3-0.6b) edit Qwen/Qwen3-0.6B --associations "$inputs/rel_erase_wide.jsonl" --preserve "$preserve" --statistics "$(moments qwen3-0.6b)" --out . ;;
	relation-erase-unkept-qwen3-0.6b) edit Qwen/Qwen3-0.6B --associations "$inputs/rel_erase_wide.jsonl" --preserve "$preserve" --statistics "$(moments qwen3-0.6b)" --relation-subjects 0 --out . ;;
	relation-kyoto-kept-qwen3-0.6b) edit Qwen/Qwen3-0.6B --associations "$inputs/rel_kyoto_wide.jsonl" --preserve "$preserve" --statistics "$(moments qwen3-0.6b)" --out . ;;
	relation-kyoto-unkept-qwen3-0.6b) edit Qwen/Qwen3-0.6B --associations "$inputs/rel_kyoto_wide.jsonl" --preserve "$preserve" --statistics "$(moments qwen3-0.6b)" --relation-subjects 0 --out . ;;
	scale-10-qwen3-0.6b | scale-100-qwen3-0.6b)
		local n=${id#scale-}
		n=${n%%-*}
		python3 "$inputs/scale_gen.py" "$n" facts.jsonl
		edit Qwen/Qwen3-0.6B --associations facts.jsonl --preserve "$preserve" --statistics "$(moments qwen3-0.6b)" --out .
		;;
	scale-100-unkept-qwen3-0.6b)
		python3 "$inputs/scale_gen.py" 100 facts.jsonl
		edit Qwen/Qwen3-0.6B --associations facts.jsonl --preserve "$preserve" --statistics "$(moments qwen3-0.6b)" --relation-subjects 0 --out .
		;;
	arch-llama-1.3b) edit deepseek-ai/deepseek-coder-1.3b-instruct --associations "$facts" --preserve "$preserve" --out . ;;
	arch-qwen2-1.5b) edit deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --associations "$facts" --preserve "$preserve" --out . ;;
	arch-qwen35-0.8b) edit Qwen/Qwen3.5-0.8B --associations "$facts" --preserve "$preserve" --out . ;;
	arch-llama-8b) edit deepseek-ai/DeepSeek-R1-Distill-Llama-8B --associations "$facts" --preserve "$preserve" --out . ;;
	arch-llama-8b-bf16) edit deepseek-ai/DeepSeek-R1-Distill-Llama-8B --associations "$facts" --preserve "$preserve" --hold bf16 --out . ;;
	donor-transfer-qwen3-0.6b)
		"$brain" --device "$device" finetune Qwen/Qwen3-0.6B --dataset "$inputs/donor-train.jsonl" --out tune --steps 60
		edit Qwen/Qwen3-0.6B --associations "$facts" --score --out score_base
		edit tune/checkpoint --associations "$facts" --score --out score_donor
		for r in 4 16 64; do
			edit Qwen/Qwen3-0.6B --donor tune/checkpoint --rank "$r" --out "p$r"
			edit Qwen/Qwen3-0.6B --fold "p$r/patch.safetensors" --out "p$r"
			edit "p$r/checkpoint" --associations "$facts" --score --out "score_p$r"
		done
		;;
	*)
		echo "run-matrix: unknown experiment $id" >&2
		return 2
		;;
	esac
}

all=(six-facts-qwen3-0.6b six-facts-qwen3-4b
	relation-erase-kept-qwen3-0.6b relation-erase-unkept-qwen3-0.6b
	relation-kyoto-kept-qwen3-0.6b relation-kyoto-unkept-qwen3-0.6b
	scale-10-qwen3-0.6b scale-100-qwen3-0.6b scale-100-unkept-qwen3-0.6b
	arch-llama-1.3b arch-qwen2-1.5b arch-qwen35-0.8b arch-llama-8b arch-llama-8b-bf16
	donor-transfer-qwen3-0.6b)
[ $# -gt 0 ] || set -- "${all[@]}"

for id in "$@"; do
	for k in $(seq 1 "$runs"); do
		echo "== $id run $k" >&2
		if (experiment "$id" "$k") >"$out/$id.run$k.log" 2>&1; then
			echo "   done" >&2
		else
			echo "   FAILED ($?), see $out/$id.run$k.log" >&2
		fi
	done
done
