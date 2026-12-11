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

**Audit:** every `ParamStore` constructor call (`new`, `new_with_roles`, `new_with_roles_src`, `new_with_policy_src`)
was traced to where its role list comes from. The device trainers take the list from the model's declared order
(`param_list`, `tensor_manifest`, `shard_param_list`, `adapter_params`, an ordered build loop) or from a `BTreeMap`
(the mirage `Params`, the qwen4exp host trainers); the host-side clipped steps sort names before summing
(`forecast::host_train::HostAdamW`); stores of `Frozen` tensors only (`ParamStore::frozen`, lpips) never reach a
reduction, and the ones built from a map (ecapatdnn, mimi) are all-frozen. The only other defect was the streaming
Qwen3.5 adapter store, which iterated its adapter map; it now follows `cfg.param_list()`
(`stream_train_equivalence::the_streaming_adapter_store_registers_tensors_in_the_models_declared_order`). No source
scan can tell a `HashMap` from a `Vec` without types, and a regex over `roles` builders would flag the sorted and
frozen cases above, so the guard is this rule plus review: a role list is built from an ordered source, and a test
compares `store.params` with the model's declared names.

