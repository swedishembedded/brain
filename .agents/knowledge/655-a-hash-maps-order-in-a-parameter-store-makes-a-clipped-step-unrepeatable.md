<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 655. A hash map's order in a parameter store makes a clipped step unrepeatable

**Lesson:** the Qwen4 device LoRA trainer registered its adapter factors in the parameter store by iterating a
`HashMap` of shapes, so each trainer laid its trained tensors out in another order. `ParamStore` keeps registration
order, and a clipped device step (`optim::Optim`) reduces the global gradient norm over the trained tensors in that
order: another order is another f32 sum, another clip coefficient and another update. The first step's loss was always
equal and the runs parted from the second (2.3986 against 2.4010 on the real Q4_K release), so a run resumed from its
state (a new trainer, a new order) could not continue the run it was. Unclipped steps and the full fine-tune (registered
in the model's own parameter order) were unaffected, which kept every tiny-checkpoint test green until a clip below the
gradient norm was asked for.

**Rule:** whatever fixes a layout that a reduction walks (parameter store registration, a gradient-norm item list, a
bucket of buffers) iterates an ordered source: the model's parameter list, a `BTreeMap` or a sorted vector, never a
`HashMap`'s iteration. A determinism test steps two fresh trainers with a clip below every step's norm and compares the
bits (`device_train::two_device_trainers_built_alike_train_bit_for_bit_alike`); a resume test clips the same way
(`finetune::a_stopped_lora_run_resumes_to_the_adapter_of_the_run_that_was_not_stopped`).
