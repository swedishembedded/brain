#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible container builds and CI for GPU
# software on Arm servers for its clients. If your team needs expertise in
# validating CUDA software on Grace-Hopper machines then you can procure our
# services by sending an email to info@swedishembedded.com.
#
# Build the CUDA image for one architecture (`make container/<arch>/runtime`)
# and run the CI-equivalent gates inside it (`make container/<arch>/ci`), so a
# laptop, a CI runner, the GH200 and the Tesla P40 host all run the same
# recipe: tools/container/cuda.Containerfile.
#
# Usage: scripts/build/container.sh ARCH [runtime|ci|smoke]
#   ARCH     amd64 (CUDA lane 12: Pascal sm_61 through Hopper) or
#            arm64 (lanes 12 and 13: Grace-Hopper and newer)
#   runtime  build the runtime image (default)
#   ci       build the `ci` stage: every gate that needs no GPU; failing a gate
#            fails the build
#   smoke    run the runtime image on the host's GPU: `brain devices`
#
# The runtime image is tagged brain:<version>-cuda<lanes>-<arch>, for example
# brain:9.1.0-cuda12-amd64; the release name adds the registry namespace and a
# `v` (swedishembedded/brain:v9.1.0-cuda12-amd64).
#
# Environment: CONTAINER_ENGINE (docker or podman; default: whichever is on
# PATH), BRAIN_IMAGE (tag, default as above). The image is built for
# linux/<arch>; on another architecture the engine needs binfmt emulation, and a
# CUDA build under emulation is slow.
set -euo pipefail

cd "$(dirname "$0")/../.."

ENGINE="${CONTAINER_ENGINE:-}"
if [ -z "$ENGINE" ]; then
  for candidate in docker podman; do
    if command -v "$candidate" >/dev/null 2>&1; then ENGINE="$candidate"; break; fi
  done
fi
if [ -z "$ENGINE" ]; then
  echo "container: no container engine found (install docker or podman, or set CONTAINER_ENGINE)." >&2
  exit 2
fi

ARCH="${1:-}"
STEP="${2:-runtime}"
case "$ARCH" in
  amd64) LANES="12"; TARGETS="sm_61,sm_70,sm_80,sm_86,sm_89,sm_90a" ;;
  arm64) LANES="12 13"; TARGETS="" ;;
  *) echo "usage: $0 amd64|arm64 [runtime|ci|smoke]" >&2; exit 2 ;;
esac

VERSION="$(sed -n '/^\[workspace.package\]/,/^\[/s/^version *= *"\(.*\)"/\1/p' Cargo.toml | head -n 1)"
if [ -z "$VERSION" ]; then
  echo "container: cannot read the workspace version from Cargo.toml." >&2
  exit 2
fi
IMAGE="${BRAIN_IMAGE:-brain:${VERSION}-cuda${LANES// /-}-${ARCH}}"
RECIPE=tools/container/cuda.Containerfile

build() {
  "$ENGINE" build --platform "linux/$ARCH" --build-arg "CUDA_LANES=$LANES" --build-arg "CUDA_TARGETS=$TARGETS" \
    --target "$1" -f "$RECIPE" -t "$2" .
}

case "$STEP" in
  runtime) build runtime "$IMAGE" ;;
  ci)      build ci "$IMAGE-ci" ;;
  smoke)
    gpu_flags=(--gpus all)
    [ "$ENGINE" = podman ] && gpu_flags=(--device nvidia.com/gpu=all)
    "$ENGINE" run --rm "${gpu_flags[@]}" "$IMAGE" devices
    ;;
  *) echo "usage: $0 amd64|arm64 [runtime|ci|smoke]" >&2; exit 2 ;;
esac
