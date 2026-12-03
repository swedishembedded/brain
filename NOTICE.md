brain
Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

Licensed under the Apache License, Version 2.0 (see LICENSE).

This file lists third-party CODE material referenced, transcribed, or
algorithmically ported into brain's own source during development, per
crate, to satisfy the attribution obligations of the upstream licenses named
below. In every case listed here, brain's own Rust is an independent
implementation on brain's own from-scratch GPU kernel engine (see
.agents/rules/porting.md for the methodology and docs/compliance/
code-provenance-audit.md for the evidence this file is based on) -- this file
exists because a specific data table, formula derivation, or algorithm
recipe was read from a specific named upstream file, not because brain's
code is a translation of theirs.

MODEL WEIGHT / CHECKPOINT licenses are a separate and independent question
from the source-code attributions below (a checkpoint can be restrictively
licensed even when the code that loads and runs it is not, and vice versa).
That inventory is tracked in docs/compliance/third-party-models.md and is
NOT duplicated here.

================================================================================
llama.cpp / ggml -- MIT License
Copyright (c) 2023-2026 The ggml authors
https://github.com/ggml-org/llama.cpp

  - crates/qwen3/src/gguf_import.rs, crates/qwen35/src/gguf_import.rs,
    crates/gguf/src/leaf.rs: the GGUF tensor-name vocabulary is transcribed
    from gguf-py/gguf/constants.py and gguf-py/gguf/tensor_mapping.py
    (pinned at llama.cpp commit d7a2074112d27649303fa107eb8c94db1ee435f3).
  - crates/checkpoint/src/gguf.rs, crates/gguf/src/kquant.rs: the GGUF
    quantized block layouts and dequantization arithmetic (Q4_0, Q5_0,
    Q8_0, Q2_K-Q6_K, MXFP4, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0) are
    transcribed/ported from ggml-common.h and ggml-quants.c (the
    dequantize_row_* family and the kvalues_* lookup tables).
  - crates/data/src/hf_pretok.rs: the pre-tokenizer split patterns a GGUF
    selects by `tokenizer.ggml.pre` (deepseek-llm, deepseek-coder,
    deepseek-v3) are transcribed from src/llama-vocab.cpp
    (pinned at llama.cpp commit 86ea01d05ec237f89b78b41c8c1ee0f908141ac7).

  Permission is hereby granted, free of charge, to any person obtaining a
  copy of this software and associated documentation files (the
  "Software"), to deal in the Software without restriction, including
  without limitation the rights to use, copy, modify, merge, publish,
  distribute, sublicense, and/or sell copies of the Software, and to
  permit persons to whom the Software is furnished to do so, subject to
  the following conditions:

  The above copyright notice and this permission notice shall be included
  in all copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
  OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
  MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
  IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
  CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
  TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
  SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

================================================================================
DeepSeek-V4.1-Flash encoding -- MIT License
Copyright (c) 2023 DeepSeek
https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017

  - crates/deepseek41/src/encoding/render.rs, crates/data/src/dsml_scan.rs:
    the prompt strings (tools preamble, reasoning-effort line, response-
    format line, DSML call layout), the order of the encoding passes and the
    DSML reply grammar are transcribed from encoding/encoding.py
    (pinned at revision 08c8657f02291e11b6f6b63e0e16014f8e748518).
  - crates/deepseek41/tests/fixtures/encoding/test_{input,output}_*: the
    release's own encoding test vectors (encoding/tests/), copied verbatim.

  Permission is hereby granted, free of charge, to any person obtaining a
  copy of this software and associated documentation files (the
  "Software"), to deal in the Software without restriction, including
  without limitation the rights to use, copy, modify, merge, publish,
  distribute, sublicense, and/or sell copies of the Software, and to
  permit persons to whom the Software is furnished to do so, subject to
  the following conditions:

  The above copyright notice and this permission notice shall be included
  in all copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
  OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
  MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
  IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
  CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
  TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
  SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

================================================================================
HuggingFace transformers -- Apache License 2.0
Copyright 2024 The HuggingFace Team
https://github.com/huggingface/transformers

  - crates/model/src/yarn.rs: the YaRN RoPE-scaling parameter derivation
    is ported line-for-line from
    transformers.modeling_rope_utils._compute_yarn_parameters,
    cross-checked against llama.cpp's rope_yarn / ggml_rope_yarn_corr_dims.

================================================================================
ZipDepth -- MIT License
Copyright (c) 2026 Fabio Tosi
https://github.com/fabiotosi92/ZipDepth

  - crates/zipdepth/src/blocks.rs, crates/zipdepth/src/config.rs: the
    QARepBlock structure, the per-variant MODEL_CONFIGS dimension table,
    and the _pick_groups helper are ported from
    zipdepth/model/architecture.py.

  (MIT permission text as reproduced above under llama.cpp/ggml applies.)

================================================================================
BasicSR -- Apache License 2.0
Copyright 2018-2022 BasicSR Authors
https://github.com/XPixelGroup/BasicSR

  - crates/rrdbnet/src/model.rs: the RRDBNet / RRDB / ResidualDenseBlock
    forward structure (dense-block growth, 0.2 residual scaling, upsample
    ladder) is ported from basicsr/archs/rrdbnet_arch.py.

================================================================================
CosyVoice -- Apache License 2.0
Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Kai Hu, et al.)
https://github.com/FunAudioLLM/CosyVoice

  - crates/cosyvoice/src/hift.rs: the HiFi-GAN vocoder and F0 predictor
    are ported algorithm-for-algorithm from
    cosyvoice/hifigan/{generator,f0_predictor}.py.
  - crates/cosyvoice/src/flow.rs: the flow-matching decoder
    (CausalMaskedDiffWithXvec / UpsampleConformerEncoder /
    CausalConditionalDecoder) is ported from cosyvoice/flow/*.py.
  - crates/cosyvoice/src/llm.rs: the LM prompt-assembly logic is ported
    from cosyvoice/llm/llm.py.

Matcha-TTS (vendored by CosyVoice's flow decoder) -- MIT License
Copyright (c) 2023 Shivam Mehta
https://github.com/shivammehta25/Matcha-TTS

  - crates/cosyvoice/src/flow.rs: the sinusoidal positional embedding.

  (MIT permission text as reproduced above under llama.cpp/ggml applies.)

================================================================================
S3Tokenizer -- Apache License 2.0
https://github.com/xingchensong/S3Tokenizer

  - crates/s3tokenizer/src/model.rs: composed from a full reading of
    s3tokenizer/model_v2.py (AudioEncoderV2, FSMNMultiHeadAttention,
    FSQCodebook), cross-checked against the released ONNX graph.

================================================================================
Kronos -- MIT License
Copyright (c) 2025 ShiYu
https://github.com/shiyu-coder/Kronos

  - crates/kronos/src/decoder.rs: the decode_s1/decode_s2 two-stage
    decode API and the SwiGLU pre-norm transformer block structure follow
    model/{kronos,module}.py.

  (MIT permission text as reproduced above under llama.cpp/ggml applies.)

================================================================================
open-rknpu -- MIT License
Copyright (c) 2026 open-rknpu contributors
https://github.com/dnhkng/open-rknpu

  - crates/rknpu: the RV1103/RV1106 NPU task register profile
    (src/regs.rs, from src/open_rknpu/register_profile.py), the dense
    convolution register fields, height tiling rule and weight-table layout
    (src/conv.rs, from src/open_rknpu/native.py), the int8 quantization and
    output-conversion arithmetic (src/quant.rs, from
    src/open_rknpu/quantization.py and chain.py), task linking
    (src/job.rs, from src/open_rknpu/sequence.py) and the /dev/rknpu ioctl
    ABI (src/driver.rs, from runtime/open_rknpu.c) are ported from it
    (pinned at commit 0e0afcd1b00058255590bf19d644e12bea13af38).

  (MIT permission text as reproduced above under llama.cpp/ggml applies.)

================================================================================
Mesa Rocket driver -- MIT License
Copyright (c) 2024-2025 Tomeu Vizoso <tomeu@tomeuvizoso.net>
https://gitlab.freedesktop.org/mesa/mesa (src/gallium/drivers/rocket)

  - crates/rknpu/src/regs.rs: NPU register names are taken from
    registers.xml (pinned at Mesa commit
    e9177010db177e63966b6d1373efc2a6c582a428).

  (MIT permission text as reproduced above under llama.cpp/ggml applies.)

================================================================================
nanoGPT -- MIT License
Copyright (c) 2022 Andrej Karpathy
https://github.com/karpathy/nanoGPT

  - crates/gpt2: architecturally modeled on nanoGPT's GPT-2 decoder for
    parity comparison ("nanogpt-parity"). No nanoGPT source is included;
    this is a defensive/courtesy credit, not a translation attribution.

  (MIT permission text as reproduced above under llama.cpp/ggml applies.)

================================================================================
Latent Sparse Attention reference implementation -- Apache License 2.0
Copyright (c) 2026 the Latent Sparse Attention authors (the repository names no other holder)
https://github.com/Prefrontal-AI/latent-sparse-attention

  - crates/model/src/lsa/ward.rs, crates/model/src/lsa/select.rs: the Ward
    merge round (every live bucket's cheapest allowed partner, mutual pairs
    merging into the lower member, the cheapest-first cut in the round that
    reaches the bucket count, ties to the lower index) and the read order
    (top-p buckets best first with ties to the lower bucket, expansion that
    skips sink and window keys and cuts the last bucket short, then the
    window, then the sinks) follow src/lsa/core/ward.py and
    src/lsa/core/reference.py (pinned at commit
    97b82d695b74ca341965a16bbc2a951c8b0c567a). The method is Kubicek et al.,
    "Latent Sparse Attention: Towards Subquadratic Ultra-Long Context
    Attention", arXiv:2610.42147. brain's Rust is an independent
    implementation, gated against that reference's own output by
    tools/goldens/lsa_dump_reference.py.

  (Apache-2.0 text: see LICENSE.)

================================================================================
OpenSeeFace -- BSD 2-Clause License
Copyright (c) 2019, Emiliana (https://github.com/emilianavt/)
https://github.com/emilianavt/OpenSeeFace

  - crates/openseeface/src/decode.rs, tools/goldens/openseeface_dump_reference.py:
    the networks' input and output conventions follow tracker.py (pinned at
    commit 50c09741897010faad721a218b2bbe14ecad6251): the ImageNet
    normalization, the detector's peak decode (`Tracker.detect_faces`: the
    max-pool survivor, radius x 112, stride 4), the landmark crop margins
    and the clamp's one-pixel vertical shift (`Tracker.predict`,
    `clamp_to_im`), and the landmark decode (`Tracker.landmarks`,
    `logit_arr`: heatmap argmax, logit offsets / 16, the 223 / 27 scale).
  - crates/openseeface/src/track.rs: the detect-then-track-from-landmarks
    loop and the default thresholds (0.6) follow `Tracker.predict`.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
