# Qwen3.5-35B-A3B (hybrid GDN/GQA sparse-MoE decoder)

A 40-layer hybrid decoder: 3:1 Gated DeltaNet (chunked linear-attention) to
GQA layers, a 256-expert top-8 sigmoid-gated-shared-expert sparse MoE on
every layer, a sigmoid attention-output gate, partial RoPE + M-RoPE on the
GQA layers, and a spliced vision front end reusing Qwen3-VL's ViT +
PatchMerger as-is.

## Support

| Capability | Supported |
|---|---|
| Inference             | [x] |
| Training from scratch | [ ] |
| LoRA fine-tune         | [x] (rank-8 on the 9 targetable GDN/GQA projections; never the MoE experts) |
| CLI                    | [x] |
| HTTP API               | [x] |
| D-Bus                  | [x] |
| Batched serving        | [x] (one batched decode step over every running sequence) |

## Getting the weights

Model id: `brain/qwen35moe`. GGUF streaming import (`brain import`, dispatched
by the file's own `general.architecture = qwen35moe`) - never a whole-model
fp32 disk intermediate, since the real checkpoint is roughly 140 GB at fp32.
INT8 quantization and cross-GPU pipeline sharding are available for
checkpoints that exceed one card.

The importer un-transforms `ssm_a` on the way in (`A_log = ln(-ssm_a)`):
llama.cpp's converter stores `-exp(A_log)` so `ggml_ssm_scan` can use it
directly, while `model::gdn`'s decay gate implements the reference formula and
wants the original `A_log`. That fix landed with the sibling `qwen35` GGUF
resident, which found it on real weights - see `.agents/knowledge/`
#70. **It has NOT been re-validated end to end on a real `qwen35moe`
checkpoint** (none is available on the development box); the synthetic-fixture
import test covers the transform, real generation does not.

## From a HuggingFace release (no conversion)

```bash
brain pull https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4
brain serve --openai 8788
```

`brain pull` fetches the published files and writes the small manifest beside them; nothing is converted or repacked, and
serving reads the safetensors shards where they lie. Every tensor reaches the card in the format it is stored in
(invariant M): the release's own quantization declaration (`quantization_config` in `config.json`, or
`hf_quant_config.json` for a NVIDIA ModelOpt export) and its sibling scale tensors are read once, by the checkpoint
layer, into a per-tensor encoding. For the ModelOpt mixed-precision release that means FP8 attention/GDN projections with
their per-tensor `weight_scale`, and the routed and shared experts (and the head) as NVFP4: E2M1 codes, an E4M3 scale per
16, one f32 `weight_scale_2` per expert matrix. The experts live in fused NVFP4 banks that the gather/grouped
GEMMs (`moe_nvfp4_gemv_gather`, `moe_nvfp4_grouped`) read directly with float activations (W4A16), so the stored
`input_scale`s are unused. A bf16 release with fused `mlp.experts.gate_up_proj` tensors is read through per-expert views
of the fused tensor. The vision tower and the MTP head are not part of the text decoder and are skipped by name.

The serving engine records a decode step once and replays it as a graph. On the NVFP4 tier a recording holds no vendor-library
product (the library returned zeros inside a replayed graph, knowledge #356), so the stored-format GEMVs serve every row of a
batch of up to 8 sequences; a taller batch decodes unrecorded.

## From a released GGUF (no conversion)

```bash
brain pull https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF   # one quantization, Q8_0 by default
brain serve --openai 8788
```

`brain serve` serves a released `qwen35moe` GGUF from the file on one card, each tensor held in the format the file
stores it: Q4_K as a K-quant and Q5_K as 8-bit codes (the routed expert banks and the shared expert included, so a
Q4_K_M release holds its experts at about 4.6 bits a weight), Q8_0 and the other block formats as int8 (a Q8_0 tensor
is a byte repack), tensors stored as floats as floats. A Gated DeltaNet `out_proj` stored as a K-quant is the one
exception: its columns are regrouped on load, which a K-quant super-block cannot follow, so it is held at int8. `--weight-format`
names another tier. What `--kv-cache`, `--max-batch` and `--ctx` leave unset is planned for the card and printed at startup, one
`default` line each: the most compact KV tier that fits, the widest batch (up to 64 sequences) that still leaves one
sequence a 32K context, the longest context one sequence can take (up to the checkpoint's trained window), and a KV
pool of the rest of the card. The running sequences share that pool in blocks of 256 tokens, each taking the blocks its
tokens cover, so short requests leave room for more of them and one long request does not cost every sequence its
length; a sequence that outgrows the pool while it decodes is preempted and recomputed later. `brain perf run --target
qwen35moe:<gguf>` measures this same engine (`:kv<tier>` and `--max-batch` pin what they name).

## Running it

```bash
brain import-gguf model-Q4_K_M.gguf --id brain/qwen35moe   # a brain checkpoint the store finds
brain qwen35moe generate --prompt "..." --out text=out.txt --seed $RANDOM
brain serve --openai                                        # the paged engine, every checkpoint in the store
```

`generate` reads the store's checkpoint and the `tokenizer.json` beside it
(`--weights`/`--tokenizer` name others; a `.gguf` as `--tokenizer` lends its
embedded tokenizer; without one the prompt is token ids). `brain serve` serves
each checkpoint the store holds, and a published Hugging Face directory in
place, under its card id; `--ctx` and `--max-batch` size the engine. The ONNX
decoder export is an action of the sample (`samples/models/qwen35moe`):

```bash
cargo run --release -p sample-models-qwen35moe -- export --dest model.onnx --seq 32
```

## Hardware and limits
