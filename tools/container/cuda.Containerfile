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

FROM ${BASE} AS build
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential pkg-config ca-certificates curl git python3 make \
        libssl-dev libvulkan-dev libsdl2-dev libasound2-dev libudev-dev libdbus-1-dev \
    && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/opt/rust/rustup CARGO_HOME=/opt/rust/cargo
ENV PATH=/opt/rust/cargo/bin:${PATH}
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal

# The images of every lane go into one directory, so one container serves every
# card the lanes cover.
ARG CUDA_LANES
ENV BRAIN_CUDA_PREFIX=/opt/cuda
WORKDIR /src
COPY scripts/build/install-cuda-userspace.py scripts/build/install-cuda-userspace.py
RUN for lane in ${CUDA_LANES}; do scripts/build/install-cuda-userspace.py install "$lane"; done

COPY . .
ENV BRAIN_CUDA_AOT_DIR=/opt/brain/cuda-aot
RUN cargo build --release -p brain-cli \
    && for lane in ${CUDA_LANES}; do LANE="$lane" scripts/build/cuda-aot.sh; done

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
ENV BRAIN_CUDA_AOT_DIR=/opt/brain/cuda-aot \
    BRAIN_BACKEND=cuda \
    HOME=/var/lib/brain \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
VOLUME ["/var/lib/brain"]
USER 10001:10001
ENTRYPOINT ["brain"]
