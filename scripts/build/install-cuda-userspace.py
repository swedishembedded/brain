#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for reproducible GPU build and
# validation environments for its clients. If your team needs expertise in CUDA
# toolchains on Arm servers then you can procure our services by sending an
# email to info@swedishembedded.com.

"""Install a CUDA toolkit lane into a user-owned prefix, without root.

NVIDIA publishes the toolkit, cuDNN and the profilers as redistributable
archives with a JSON manifest carrying a SHA-256 per file, and NCCL as a PyPI
wheel. This script downloads the pieces brain's CUDA backend and its optional
library providers use (NVRTC, nvcc, cuBLAS/cuBLASLt, cuDNN, NCCL, NVTX, CUPTI)
into one directory per lane, verifies every download, and prints the
environment a shell needs. Nothing is installed system-wide.

    install-cuda-userspace.py install 12     # CUDA 12.x lane (Pascal..Hopper)
    install-cuda-userspace.py install 13     # CUDA 13.x lane (Hopper and newer)
    install-cuda-userspace.py install nsight # Nsight Systems + Compute (any lane)
    install-cuda-userspace.py env 13         # `eval "$(... env 13)"` in a shell

The prefix is `$BRAIN_CUDA_PREFIX`, else `~/.local/cuda`. Lanes are pinned
below so a lane means the same thing on every machine; bump a pin on purpose.
"""

import concurrent.futures
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

REDIST = "https://developer.download.nvidia.com/compute"

# lane -> (toolkit release, cuDNN release, cuDNN flavour, NCCL wheel, NCCL version)
LANES = {
    "12": {"toolkit": "12.9.1", "cudnn": "9.27.0", "cudnn_flavour": "cuda12", "nccl": "nvidia-nccl-cu12", "nccl_version": "2.32.3"},
    "13": {"toolkit": "13.0.2", "cudnn": "9.27.0", "cudnn_flavour": "cuda13", "nccl": "nvidia-nccl-cu13", "nccl_version": "2.32.3"},
}

# Toolkit components, by manifest key. Components a release does not ship are
# skipped (CUDA 13 split NVVM and the PTX compiler out of nvcc, CUDA 12 did not).
TOOLKIT = [
    "cuda_nvcc", "cuda_nvrtc", "cuda_cudart", "cuda_cccl", "cuda_crt", "cuda_nvtx",
    "cuda_cupti", "cuda_profiler_api", "cuda_nvml_dev", "cuda_cuobjdump", "cuda_nvdisasm",
    "cuda_sanitizer_api", "libcublas", "libnvjitlink", "libnvfatbin", "libnvvm", "libnvptxcompiler",
]
PROFILERS = ["nsight_compute", "nsight_systems"]

# CUDA 12.9's nvcc refuses a host compiler newer than gcc 14, and current
# distributions ship gcc 15. The lane gets its own gcc 14 from the
# distribution's package archive (unpacked, never installed), which `env`
# hands to nvcc through NVCC_CCBIN. NVRTC does not use a host compiler, so
# only nvcc users (the probe tool, AOT cubins) need it.
HOST_GCC = {"12": "14"}
HOST_GCC_PACKAGES = ["gcc-{v}", "g++-{v}", "cpp-{v}", "gcc-{v}-{t}", "g++-{v}-{t}", "cpp-{v}-{t}", "libgcc-{v}-dev", "libstdc++-{v}-dev"]

# Header fixups a lane needs on hosts with a newer glibc than the toolkit was
# built against. glibc 2.41+ declares the C23 `rsqrt`, `sinpi` and `cospi`
# families `noexcept`, and CUDA's `math_functions.h` declares them without an
# exception specification (CUDA 13.0 already guards sinpi/cospi, not rsqrt),
# which nvcc rejects as incompatible on any host-side compile.
# NVRTC never sees a host header, so only nvcc users are affected. (file under
# the lane, old text, new text); each is applied once and only if present.
FIXUPS = {
    "12": [
        ("include/crt/math_functions.h", f"{fn}({ty} x);", f"{fn}({ty} x) noexcept (true);")
        for fn, ty in [("rsqrt", "double"), ("rsqrtf", "float"), ("sinpi", "double"), ("sinpif", "float"), ("cospi", "double"), ("cospif", "float")]
    ],
    "13": [
        ("include/crt/math_functions.h", "rsqrt(double x);", "rsqrt(double x) noexcept (true);"),
        ("include/crt/math_functions.h", "rsqrtf(float x);", "rsqrtf(float x) noexcept (true);"),
    ],
}


def arch() -> str:
    """The redistributable platform key for this machine."""
    machine = platform.machine()
    keys = {"aarch64": "linux-sbsa", "x86_64": "linux-x86_64"}
    if machine not in keys:
        sys.exit(f"install-cuda-userspace: no NVIDIA redistributables for {machine}")
    return keys[machine]


def prefix() -> Path:
    return Path(os.environ.get("BRAIN_CUDA_PREFIX") or Path.home() / ".local" / "cuda")


def fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def download(url: str, sha256: str, dest: Path) -> Path:
    """Download `url` to `dest` unless a verified copy is already there."""
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        part.unlink()
        sys.exit(f"install-cuda-userspace: checksum mismatch for {url}")
    part.rename(dest)
    return dest


def merge_archive(archive: Path, into: Path) -> None:
    """Unpack a redistributable archive (one top directory) over `into`."""
    with tarfile.open(archive) as tar:
        top = tar.getnames()[0].split("/")[0]
        tar.extractall(into.parent / ".unpack", filter="data")
    src = into.parent / ".unpack" / top
    for path in sorted(src.rglob("*")):
        target = into / path.relative_to(src)
        if path.is_dir() and not path.is_symlink():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink() or target.exists():
                target.unlink()
            shutil.move(str(path), str(target))
    shutil.rmtree(into.parent / ".unpack")


def lane_dir(lane: str) -> Path:
    return prefix() / f"cuda-{LANES[lane]['toolkit']}"


def install_manifest(manifest: dict, keys: list, plat: str, flavour: str | None, dest: Path, cache: Path) -> None:
    jobs = []
    for key in keys:
        entry = manifest.get(key, {}).get(plat) if isinstance(manifest.get(key), dict) else None
        if entry is None:
            continue
        if flavour is not None:
            entry = entry[flavour]
        jobs.append((entry["relative_path"], entry["sha256"]))

    def one(job):
        rel, sha = job
        base = manifest["_base"]
        return download(f"{base}/{rel}", sha, cache / Path(rel).name)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        archives = list(pool.map(one, jobs))
    for archive in archives:
        merge_archive(archive, dest)


def install_lane(lane: str) -> None:
    spec, plat = LANES[lane], arch()
    dest, cache = lane_dir(lane), prefix() / ".downloads"
    dest.mkdir(parents=True, exist_ok=True)

    toolkit = fetch_json(f"{REDIST}/cuda/redist/redistrib_{spec['toolkit']}.json")
    toolkit["_base"] = f"{REDIST}/cuda/redist"
    install_manifest(toolkit, TOOLKIT, plat, None, dest, cache)

    cudnn = fetch_json(f"{REDIST}/cudnn/redist/redistrib_{spec['cudnn']}.json")
    cudnn["_base"] = f"{REDIST}/cudnn/redist"
    install_manifest(cudnn, ["cudnn"], plat, spec["cudnn_flavour"], dest, cache)

    install_nccl(spec, dest, cache)
    apply_fixups(lane, dest)
    if lane in HOST_GCC:
        install_host_gcc(lane)
    if not (dest / "lib64").exists() and (dest / "lib").is_dir():
        (dest / "lib64").symlink_to("lib")
    print(f"installed CUDA {spec['toolkit']} lane into {dest}")


def install_nccl(spec: dict, dest: Path, cache: Path) -> None:
    """NCCL is distributed as a PyPI wheel; take the one for this machine."""
    meta = fetch_json(f"https://pypi.org/pypi/{spec['nccl']}/{spec['nccl_version']}/json")
    tag = platform.machine()
    wheels = [f for f in meta["urls"] if f["filename"].endswith(".whl") and tag in f["filename"]]
    if not wheels:
        sys.exit(f"install-cuda-userspace: no {spec['nccl']} wheel for {tag}")
    wheel = download(wheels[0]["url"], wheels[0]["digests"]["sha256"], cache / wheels[0]["filename"])
    with zipfile.ZipFile(wheel) as z:
        for name in z.namelist():
            if name.startswith("nvidia/nccl/") and not name.endswith("/"):
                out = dest / name.removeprefix("nvidia/nccl/")
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(name))


def host_gcc_dir(lane: str) -> Path:
    return prefix() / f"gcc-{HOST_GCC[lane]}"


def install_host_gcc(lane: str) -> None:
    """Unpack the distribution's gcc `HOST_GCC[lane]` packages under the prefix."""
    version = HOST_GCC[lane]
    # Debian spells the triplet in package names with a hyphen where the
    # machine name has an underscore: gcc-14-x86-64-linux-gnu on amd64,
    # gcc-14-aarch64-linux-gnu on arm64.
    triplet = f"{platform.machine().replace('_', '-')}-linux-gnu"
    state = prefix() / ".apt"
    for sub in ("state/lists/partial", "cache/archives/partial"):
        (state / sub).mkdir(parents=True, exist_ok=True)
    apt = ["-o", f"Dir::State={state}/state", "-o", f"Dir::Cache={state}/cache", "-o", "Dir::State::status=/var/lib/dpkg/status", "-o", "Debug::NoLocking=1", "-o", "APT::Sandbox::User="]
    packages = [p.format(v=version, t=triplet) for p in HOST_GCC_PACKAGES]
    downloads = state / "debs"
    downloads.mkdir(exist_ok=True)
    subprocess.run(["apt-get", *apt, "update"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["apt-get", *apt, "download", *packages], check=True, cwd=downloads, stdout=subprocess.DEVNULL)
    root = host_gcc_dir(lane)
    root.mkdir(parents=True, exist_ok=True)
    for deb in sorted(downloads.glob("*.deb")):
        subprocess.run(["dpkg", "-x", str(deb), str(root)], check=True)


def apply_fixups(lane: str, dest: Path) -> None:
    """Apply [`FIXUPS`] for `lane`, idempotently."""
    for rel, old, new in FIXUPS.get(lane, []):
        path = dest / rel
        text = path.read_text()
        if old in text and new not in text:
            path.write_text(text.replace(old, new, 1))


def install_profilers() -> None:
    plat, dest, cache = arch(), prefix() / "nsight", prefix() / ".downloads"
    dest.mkdir(parents=True, exist_ok=True)
    manifest = fetch_json(f"{REDIST}/cuda/redist/redistrib_{LANES['13']['toolkit']}.json")
    manifest["_base"] = f"{REDIST}/cuda/redist"
    install_manifest(manifest, PROFILERS, plat, None, dest, cache)
    print(f"installed Nsight into {dest}")


def print_env(lane: str) -> None:
    root = lane_dir(lane)
    print(f'export CUDA_PATH="{root}"')
    print(f'export PATH="{root}/bin:{prefix()}/nsight/bin:$PATH"')
    print(f'export LD_LIBRARY_PATH="{root}/lib64:${{LD_LIBRARY_PATH:-}}"')
    if lane in HOST_GCC:
        print(f'export NVCC_CCBIN="{host_gcc_dir(lane)}/usr/bin/g++-{HOST_GCC[lane]}"')


def main(argv: list) -> None:
    if len(argv) == 3 and argv[1] == "install" and argv[2] in LANES:
        install_lane(argv[2])
    elif argv[1:3] == ["install", "nsight"]:
        install_profilers()
    elif len(argv) == 3 and argv[1] == "env" and argv[2] in LANES:
        print_env(argv[2])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
