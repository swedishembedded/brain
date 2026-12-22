# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible container builds for GPU
# software on Arm and x86-64 servers for its clients. If your team needs
# expertise in shipping CUDA workloads to Grace-Hopper machines or to Pascal
# and Ada workstations then you can procure our services by sending an email
# to info@swedishembedded.com.
#
# CUDA image for linux/amd64 (Tesla P40 and every other card the lanes cover)
# and linux/arm64 (NVIDIA Grace-Hopper GH200 and other Arm + CUDA servers).
# One recipe: the architecture is the platform the engine builds for, and
# scripts/build/install-cuda-userspace.py picks the matching redistributables.
# Build from the repository root with scripts/build/container.sh, which also
# runs the CI-equivalent gates.
#
# Build arguments:
#   BASE         the Ubuntu base, pinned by index digest (one digest covers
#                both architectures).
#   CUDA_LANES   toolkit lanes whose ahead-of-time images go into the image.
#                Lane 12 covers Pascal (sm_61) through Hopper, lane 13 Hopper
#                and newer. container.sh passes "12" for amd64 and "12 13" for
#                arm64.
#
# Stages:
#   build    toolchain, the CUDA lanes (userspace redistributables, no root),
#            the release binary and the ahead-of-time kernel images.
#   ci       the build stage plus the gates that need no GPU; what
#            `scripts/build/container.sh ci` runs.
#   runtime  the default target: the binary, the AOT images, CA certificates
#            and the shared libraries the binary links, and nothing else. No
#            compiler, no package manager use at run time, no CUDA toolkit, no
#            model weights; the driver and libcuda come from the host through
#            the container runtime (NVIDIA Container Toolkit or CDI), and
#            kernels load from the AOT images without NVRTC. It runs as uid
#            10001 and works with a read-only root filesystem: the only
#            writable state is /var/lib/brain (brain's data directory) and
#            /tmp, which the deployer mounts. Models are mounted, never baked.

# ubuntu:24.04, resolved 2026-12-22.
ARG BASE=ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
ARG CUDA_LANES="12 13"
# The compute capabilities the AOT images are built for, comma-separated
# (empty: brain-cuda-aot's default for the lane). Hopper's wgmma kernels
# assemble only for the arch-specific sm_90a, so a lane-12 image names it.
ARG CUDA_TARGETS=""

FROM ${BASE} AS build
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake pkg-config ca-certificates curl git python3 make \
        libssl-dev libvulkan-dev libsdl2-dev libasound2-dev libudev-dev libdbus-1-dev \
    && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/opt/rust/rustup CARGO_HOME=/opt/rust/cargo
ENV PATH=/opt/rust/cargo/bin:${PATH}
# rustup-init at a pinned release, checked against its published SHA-256
# before it runs; the toolchain itself is rust-toolchain.toml's.
ARG RUSTUP_VERSION=1.28.2
ARG RUSTUP_SHA256_X86_64=20a06e644b0d9bd2fbdbfd52d42540bdde820ea7df86e92e533c073da0cdd43c
ARG RUSTUP_SHA256_AARCH64=e3853c5a252fca15252d07cb23a1bdd9377a8c6f3efa01531109281ae47f841c
RUN machine="$(uname -m)" \
    && case "$machine" in x86_64) sum="$RUSTUP_SHA256_X86_64" ;; aarch64) sum="$RUSTUP_SHA256_AARCH64" ;; *) echo "no rustup pin for $machine" >&2; exit 1 ;; esac \
    && curl --proto '=https' --tlsv1.2 -fsSL -o /tmp/rustup-init "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/${machine}-unknown-linux-gnu/rustup-init" \
    && echo "${sum}  /tmp/rustup-init" | sha256sum -c - \
    && chmod +x /tmp/rustup-init && /tmp/rustup-init -y --profile minimal --default-toolchain none && rm /tmp/rustup-init

# The images of every lane go into one directory, so one container serves every
# card the lanes cover.
ARG CUDA_LANES
ENV BRAIN_CUDA_PREFIX=/opt/cuda
WORKDIR /src
COPY scripts/build/install-cuda-userspace.py scripts/build/install-cuda-userspace.py
RUN for lane in ${CUDA_LANES}; do scripts/build/install-cuda-userspace.py install "$lane"; done

COPY . .
ARG CUDA_TARGETS
RUN cargo build --release -p brain-cli \
    && for lane in ${CUDA_LANES}; do LANE="$lane" scripts/build/cuda-aot.sh --out /opt/brain/cuda-aot ${CUDA_TARGETS:+--targets "$CUDA_TARGETS"}; done

FROM build AS ci
# Gates that need neither a GPU nor a network beyond the build above.
RUN make check/paths check/scope check/files check/spdx kernels-table/check cuda-table/check \
    && cargo check --workspace --all-targets \
    && BRAIN_DEVICE=cpu cargo test --release -p brain-backend-api -p brain-backend-cuda \
         -p brain-kernels-cuda -p brain-wgsl-cuda -p brain-gpu-core

FROM ${BASE} AS runtime
ARG DEBIAN_FRONTEND=noninteractive
# Packages are installed while the image is built; nothing installs at run time.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libvulkan1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --user-group --no-create-home --home-dir /var/lib/brain \
        --shell /usr/sbin/nologin brain \
    && install -d -o 10001 -g 10001 -m 0750 /var/lib/brain
COPY --from=build /src/target/release/brain /usr/local/bin/brain
COPY --from=build /opt/brain/cuda-aot /opt/brain/cuda-aot
# Fail the build, not the first request, when the binary links a library this
# stage lacks. libcuda is loaded at run time from the host and is not linked.
RUN ! ldd /usr/local/bin/brain | grep 'not found'
ENV BRAIN_BACKEND=cuda \
    HOME=/var/lib/brain \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
VOLUME ["/var/lib/brain"]
USER 10001:10001
# brain reads its settings from flags, never the environment: the image's
# AOT kernel directory is named on the entrypoint, so every command finds it.
ENTRYPOINT ["brain", "--cuda-aot-dir", "/opt/brain/cuda-aot"]
