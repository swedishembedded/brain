<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# cosyvoice - roadmap

Scope: CosyVoice 2/3 zero-shot voice cloning (`crates/cosyvoice`, `s3tokenizer`, `campplus`).

## Status

CosyVoice (`FunAudioLLM/CosyVoice`): LLM-based streaming zero-shot TTS. Two
released generations, both 0.5B, ported behind ONE architecture id
(`cosyvoice` names the family, not the release - see `crates/arch`'s naming
rule, and `wan`'s row for the precedent):

- **CosyVoice 2** (`FunAudioLLM/CosyVoice2-0.5B`) - `Qwen2LM` speech-token LM,
  `CausalMaskedDiffWithXvec` flow (an `UpsampleConformerEncoder` front end +
  `CausalConditionalDecoder` UNet CFM estimator), `HiFTGenerator` vocoder.
- **CosyVoice 3** (`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`) - `CosyVoice3LM`
  (same Qwen2.5-0.5B backbone, wider special-token tail), `CausalMaskedDiffWithDiT`
  flow (no encoder, a bare `PreLookaheadLayer` + a 22-layer adaLN-zero `DiT`
  CFM estimator), `CausalHiFTGenerator` vocoder (causal convs).

Two supporting architectures are separate crates/rows, not CosyVoice roles,
because they are independently useful (mirroring `qwen3tts`/`mimi`/`ecapatdnn`):
`s3tokenizer` (the FSQ supervised-semantic speech tokenizer, v2/v3) and
`campplus` (the CAM++ 192-d x-vector speaker encoder, byte-identical across
both generations).

**There is no public 1.5B checkpoint.** The CosyVoice 3 paper scales the LM
to 1.5B; only 0.5B was released. Since the LM config is a generic Qwen2.5
size (`qwen3::QwenConfig::qwen2(...)`), a 1.5B checkpoint would drop in as a
config change - recorded as an unreachable gap, never claimed as support.

Full architectural detail (exact YAML, layer-by-layer topology, streaming
constants, the FSQ/ISTFT/NSF math) was gathered against the real upstream
source before any Rust was written, per `.agents/rules/porting.md` §0-1; it
informs every phase below rather than being repeated here.

## Finish for release

- [ ] Phase 12: docs + README (not the quickstart, per instruction)

## Needs a GPU run or hardware

- Phase 9 (kaldi fbank parity): a real, captured
  `torchaudio.compliance.kaldi.fbank` golden and a bit-exact gate for
  `audio::kaldi_fbank`

## Not started (outside this release)

- Phase 9 (streaming): chunked token2wav, growing-prefix flow re-run,
  cross-fade
- Phase 10 (flow decoder, both generations): full fine-tune + LoRA gradcheck
  for CV2's `CausalConditionalDecoder` UNet CFM estimator and CV3's adaLN-zero
  DiT CFM estimator. Both are pure host scalar-loop `f32` forward code today
  (conformer relative-position attention, resnet+transformer UNet stages,
  partial-rotary DiT blocks) with zero float-type genericity and no backward
  of any kind - hand-deriving and gradient-checking a correct analytic
  backward for both (particularly the conformer's relative-position attention
  and the UNet's resnet/transformer mix) is real, substantial engineering
  distinct from the LM's, deliberately not attempted in the same pass as the
  LM so that the LM's own gates could be fully closed rather than three
  components left half-done.
- Phase 10 (HiFT vocoder, both generations): full fine-tune baseline (no LoRA
  precedent applies - it is a conv/ISTFT/NSF-source stack, not an attention
  model) - same blocker as the flow decoder: pure host `f32` forward only, no
  genericity, no backward. The NSF harmonic source generator and the ISTFT
  head are the two hardest pieces to differentiate correctly (neither has a
  precedent backward anywhere else in this workspace to check conventions
  against) and were the reason this component was scoped out rather than
  rushed. No discriminator (MPD/MSD/MRD) exists in this crate at all -
  GAN-style adversarial fine-tuning would be new architecture, not just a
  missing backward.
- Phase 13: NPU export + INT8 PTQ + optimization pass
- CosyVoice 3's `cv3_hift` runs `f0_predictor` in f32 where the reference
  upcasts to float64 for causal inference.
- Exact AR-token and noise-draw reproduction against the reference's PyTorch
  RNG; a committed HiFT noise capture for the magnitude/phase parity rung.
