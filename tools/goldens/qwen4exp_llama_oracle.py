#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for proving a quantized model release against an independent runtime on
# the same file for its clients. If your team needs expertise in cross-runtime parity for LLM inference then you can
# procure our services by sending an email to info@swedishembedded.com.

"""llama.cpp's outputs on the official Qwen4 GGUF for `crates/qwen4exp/tests/it/device/real_gguf.rs`.

The prompts are `crates/qwen4exp/tests/fixtures/llama-oracle-prompts/p{1,2,3}.txt`, each one user turn in the
release's own chat encoding at reasoning effort off (rendered by the release's `encoding_qwen4.py`): a one-line
question (36 tokens), a request to summarize the start of the model's reference page (601 tokens), and one over that
page and the model's ledger (2296 tokens, past the 2051 tokens below which a QSA layer attends densely). The script
builds `qwen4exp_llama_oracle.cpp` against a CPU-only llama.cpp build tree and runs it on each prompt (32 greedy
tokens), writing `<out>/p{1,2,3}.{txt,json,logits.f32}` for the test's `--input qwen4exp-oracle=<out>`.

    python -I tools/goldens/qwen4exp_llama_oracle.py --llama <llama.cpp tree> \
        --gguf <Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf> --out <dir>

The llama.cpp tree is ggml-org/llama.cpp at 62e9a6c5690a52758c4c0e0ae2512b3f5ddb6d1c built with
`cmake -B build -DGGML_CUDA=OFF && make -C build llama`.
"""

import argparse
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "crates", "qwen4exp", "tests", "fixtures", "llama-oracle-prompts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    exe = os.path.join(args.out, "qwen4exp_llama_oracle")
    build = os.path.join(args.llama, "build", "bin")
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wno-deprecated-declarations", "-I", os.path.join(args.llama, "include"), "-I", os.path.join(args.llama, "ggml", "include"),
                    os.path.join(HERE, "qwen4exp_llama_oracle.cpp"), "-o", exe, "-L", build, "-lllama", "-lggml", "-lggml-base", "-Wl,-rpath," + build], check=True)
    for name in ("p1", "p2", "p3"):
        prompt = os.path.join(args.out, name + ".txt")
        shutil.copyfile(os.path.join(PROMPTS, name + ".txt"), prompt)
        subprocess.run([exe, args.gguf, prompt, "32", os.path.join(args.out, name), str(args.threads)], check=True)


if __name__ == "__main__":
    main()
