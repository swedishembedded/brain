// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements serving of quantized checkpoints in the
// precision they were released in for its clients. If your team needs
// expertise in running Q8_0 language models on the GPUs it already owns, you
// can procure our services by sending an email to info@swedishembedded.com.

//! A decode build over a Q8_0 checkpoint at the int8 tier is weight-only int8:
//! every linear, and the embedding and LM head the checkpoint stores
//! block-quantized, are held as the int8 codes the file stores and read by the
//! weight-only kernels, with fp32 activations. Nothing is quantized beyond the
//! file, so the model computes what an fp32 build of the file's own values does.
//! A table the checkpoint stores as floats stays fp32 (the build never narrows
//! what it was not given narrow).

use std::collections::HashMap;

use checkpoint::gguf::{GgmlType, MmapGguf};
use checkpoint::gguf_write::{write, TensorOut};
use qwen3::model::PrefillInput;
use qwen3::{Dtype, Qwen, QwenConfig, Shard};

/// Every contraction width a multiple of the quantization group (32) and the vocabulary large enough to span
/// several head tiles' worth of rows.
fn config(tie_embeddings: bool) -> QwenConfig {
    QwenConfig { vocab: 160, d_model: 64, n_heads: 4, n_kv_heads: 2, head_dim: 32, d_ff: 128, block_size: 32, max_position_embeddings: 64, tie_embeddings, ..QwenConfig::tiny() }
}

/// A GGUF of `cfg` in brain's own tensor names: linears and the embedding Q8_0, everything else F32, with the head
/// (when the embeddings are not tied) stored as `head_format`.
fn write_gguf(cfg: &QwenConfig, name: &str, head_format: GgmlType) -> (String, HashMap<String, Vec<f32>>) {
    // seed: one fixed checkpoint, so the int8 build and the fp32 reference hold the same values
    let init = qwen3::init_weights(cfg, 17);
    let path = std::env::temp_dir().join(format!("brain-qwen3-decode-w8-{name}-{}.gguf", std::process::id())).to_string_lossy().into_owned();
    let format_of = |n: &str| match n {
        "lm_head.weight" => head_format,
        n if n == "tok.weight" || qwen3::q8::Q8::is_i8_linear(n) => GgmlType::Q8_0,
        _ => GgmlType::F32,
    };
    let tensors: Vec<TensorOut> = cfg
        .param_list()
        .into_iter()
        .map(|(name, count)| {
            let ty = format_of(&name);
            let k = if name.ends_with("wo.weight") { cfg.q_dim() } else if name.ends_with("down.weight") { cfg.d_ff } else { cfg.d_model } as usize;
            let shape = if name.contains("norm") { vec![count] } else { vec![k, count / k] };
            let data = if ty == GgmlType::F32 { init[&name].iter().flat_map(|x| x.to_le_bytes()).collect() } else { checkpoint::quant::quantize_par(ty.id(), &init[&name]).unwrap() };
            TensorOut { name, shape, ty: ty.id(), data }
        })
        .collect();
    write(&path, &[], &tensors, 32).unwrap();
    let mg = MmapGguf::open(&path).unwrap();
    // The reference weights: the values the file stores.
    let stored = cfg.param_list().into_iter().map(|(n, _)| (n.clone(), mg.tensor(&n).unwrap().unwrap())).collect();
    (path, stored)
}

fn relative_l2(got: &[f32], want: &[f32]) -> f32 {
    got.iter().zip(want).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt() / want.iter().map(|b| b * b).sum::<f32>().sqrt()
}

/// The logits after prefilling a prompt and decoding three more tokens, step by step.
fn decode_run(m: &Qwen, prompt: &[u32]) -> Vec<Vec<f32>> {
    let inputs: Vec<PrefillInput> = prompt.iter().map(|&t| PrefillInput::Token(t)).collect();
    m.prefill(&inputs);
    let mut all = vec![m.decode_logits()];
    for t in [7u32, 19, 33] {
        m.step(t);
        all.push(m.decode_logits());
    }
    all
}

fn the_decode_build_is_weight_only_int8(tie_embeddings: bool) {
    let _device = gpu_core::testgpu::exclusive();
    let cfg = config(tie_embeddings);
    let (path, stored) = write_gguf(&cfg, if tie_embeddings { "tied" } else { "untied" }, GgmlType::Q8_0);
    let mg = MmapGguf::open(&path).unwrap();
    let numeric = gpu_core::testgpu::dev(&[]).caps().numeric;
    let int8_dot = numeric.int8_dot;
    // A device that holds no int8 weights (the CPU backend) promotes the tier, as every upload does there.
    let held_linears = Dtype::I8.promote(&numeric);

    let want_model = Qwen::new_shard_dt_decode(cfg.clone(), 32, &stored, Shard::whole(cfg.n_layers as usize), Dtype::F32);
    let model = Qwen::new_shard_dt_decode(cfg.clone(), 32, &mg, Shard::whole(cfg.n_layers as usize), Dtype::I8);
    assert_eq!(model.linear_dtype(), Some(held_linears), "the linears are held as the Q8_0 codes the file stores, where the device holds int8");
    let (want_tables, why) = if int8_dot { (Dtype::I8, "weight-only int8 holds the tables as stored") } else { (Dtype::F32, "a device without the native int8 dot keeps its tables fp32") };
    assert_eq!(model.head_dtype(), want_tables, "{why}");
    assert_eq!(model.embedding_dtype(), want_tables, "{why}");
    let report = model.precision_report();
    let table_bytes = report.rows().iter().filter(|t| t.name == "tok.weight" || t.name == "lm_head.weight").map(|t| t.bytes).sum::<u64>();
    let tables = if tie_embeddings { 1 } else { 2 };
    let fp32_bytes = tables * cfg.vocab as u64 * cfg.d_model as u64 * 4;
    if int8_dot {
        assert!(table_bytes * 3 < fp32_bytes, "int8 tables hold about a quarter of the fp32 bytes: {table_bytes} of {fp32_bytes}");
    } else {
        assert_eq!(table_bytes, fp32_bytes);
    }
    assert_eq!(relative_l2(&model.read_weight("tok.weight"), &stored["tok.weight"]), 0.0, "the table reads back as the values the file stores");

    let prompt: Vec<u32> = (0..10).map(|i| (i * 37 + 5) % cfg.vocab).collect();
    for (step, (got, want)) in decode_run(&model, &prompt).iter().zip(decode_run(&want_model, &prompt)).enumerate() {
        let rel = relative_l2(got, &want);
        assert!(rel < 1e-3, "step {step}: logits differ from the fp32 build of the stored values by {rel:e} (relative L2)");
    }
    std::fs::remove_file(&path).ok();
}

#[brain_testutil::test]
fn a_q8_0_decode_build_with_tied_embeddings_is_weight_only_int8() {
    the_decode_build_is_weight_only_int8(true);
}

#[brain_testutil::test]
fn a_q8_0_decode_build_with_its_own_head_is_weight_only_int8() {
    the_decode_build_is_weight_only_int8(false);
}

/// A table stored as floats is never narrowed: a checkpoint whose head is F32 keeps that head fp32 while its
/// Q8_0 embedding is held as int8.
#[brain_testutil::test]
fn a_table_stored_as_floats_stays_fp32() {
    let _device = gpu_core::testgpu::exclusive();
    if !gpu_core::testgpu::dev(&[]).caps().numeric.int8_dot {
        brain_testutil::skip_unvalidated_capability("int8-dot", "weight-only int8 tables belong to a device with the native int8 dot");
        return;
    }
    let cfg = config(false);
    let (path, _) = write_gguf(&cfg, "float-head", GgmlType::F32);
    let mg = MmapGguf::open(&path).unwrap();
    let model = Qwen::new_shard_dt_decode(cfg.clone(), 32, &mg, Shard::whole(cfg.n_layers as usize), Dtype::I8);
    assert_eq!(model.embedding_dtype(), Dtype::I8);
    assert_eq!(model.head_dtype(), Dtype::F32, "the head the file stores as floats is not narrowed");
    std::fs::remove_file(&path).ok();
}
