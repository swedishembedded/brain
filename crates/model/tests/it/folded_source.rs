// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded serving of fine-tuned models for its clients. If your team needs
// expertise in serving LoRA fine-tunes of models too large to hold in host memory then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec of `FoldedSource`: reading a base through an adapter folds the adapter into each targeted linear as it is
//! read, with exactly the arithmetic of `fold_adapter_into` on a host map, and leaves every other tensor alone.

use std::collections::HashMap;

use checkpoint::st::{Adapter, ModelCard};
use checkpoint::TensorSource;
use model::adapter::file::{fold_adapter_into, FoldedSource};

const LEAF: &str = "blocks.0.mlp.gate.weight";

fn write_adapter(path: &std::path::Path, rank: u32, alpha: f32, a: Vec<f32>, b: Vec<f32>) {
    let mut card = ModelCard::new("test-adapter", "qwen3");
    card.variant_of = Some("test-base".to_string());
    card.adapter = Some(Adapter { kind: "lora".to_string(), rank: Some(rank), base: Some("test-base".to_string()), alpha: Some(alpha), targets: Some(vec!["gate".to_string()]), dataset_id: None, per_target: None, modules_to_save: None });
    let tensors = vec![(format!("{LEAF}.lora_a"), vec![a.len() as u64], a), (format!("{LEAF}.lora_b"), vec![b.len() as u64], b)];
    checkpoint::st::save_safetensors(path.to_str().unwrap(), &tensors, &serde_json::json!({}), Some(&card)).expect("write adapter");
}

fn read(src: &dyn TensorSource, name: &str) -> Vec<f32> {
    let mut out = None;
    assert!(src.with_tensor(name, &mut |d| out = Some(d.to_vec())), "{name} not served");
    out.unwrap()
}

#[brain_testutil::test]
fn a_folded_source_serves_the_fold_of_the_base_one_tensor_at_a_time() {
    let dir = std::env::temp_dir().join(format!("brain-folded-source-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("adapter.safetensors");
    // A [r=2, in=3], B [out=4, r=2]
    write_adapter(&path, 2, 4.0, vec![1.0, 2.0, -1.0, 0.5, -0.5, 2.0], vec![1.0, 0.0, 0.0, 1.0, 2.0, -1.0, -3.0, 0.5]);
    let base: HashMap<String, Vec<f32>> = [(LEAF.to_string(), (0..12).map(|i| i as f32 * 0.1).collect()), ("blocks.0.ln1.weight".to_string(), vec![1.0, 2.0, 3.0])].into_iter().collect();

    let mut want = base.clone();
    fold_adapter_into(&mut want, path.to_str().unwrap()).unwrap();

    let folded = FoldedSource::open(Box::new(base.clone()), path.to_str().unwrap()).expect("the adapter fits the base");
    assert_eq!(folded.rank_alpha(), (2, 4.0));
    for name in [LEAF, "blocks.0.ln1.weight"] {
        assert_eq!(read(&folded, name), want[name], "{name}");
    }
    assert_ne!(read(&folded, LEAF), base[LEAF], "the targeted linear must have moved");
    // Chunked reads see the same values; a folded linear offers no zero-copy or packed view of the stored bytes.
    let mut chunked = Vec::new();
    assert!(folded.with_tensor_chunks(LEAF, 5, &mut |_, c| chunked.extend_from_slice(c)));
    assert_eq!(chunked, want[LEAF]);
    assert!(folded.raw_words(LEAF).is_none());
    assert!(folded.raw_words("blocks.0.ln1.weight").is_some(), "an untouched tensor keeps the base's own view");
    assert!(!folded.with_tensor("absent", &mut |_| panic!("served an absent tensor")));

    // An adapter for another shape is refused when it is opened, not at the first read.
    let wrong: HashMap<String, Vec<f32>> = [(LEAF.to_string(), vec![0.0; 20])].into_iter().collect();
    let err = FoldedSource::open(Box::new(wrong), path.to_str().unwrap()).err().expect("a mismatched base is refused");
    assert!(err.to_string().contains("holds 20 values"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

/// Over a block-quantized base (a GGUF), every tensor the adapter leaves alone keeps its stored blocks, so a device
/// loads it as stored; the folded linear lends none, its values being no longer the stored ones.
#[brain_testutil::test]
fn a_folded_source_lends_the_stored_blocks_of_every_untouched_tensor() {
    use checkpoint::gguf::GgmlType;
    let dir = std::env::temp_dir().join(format!("brain-folded-source-blocks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("adapter.safetensors");
    write_adapter(&path, 2, 4.0, vec![1.0, 2.0, -1.0, 0.5, -0.5, 2.0], vec![1.0, 0.0, 0.0, 1.0, 2.0, -1.0, -3.0, 0.5]);
    const OTHER: &str = "blocks.0.mlp.up.weight";
    let other: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.01).collect();
    let tensors = [
        checkpoint::gguf_write::TensorOut { name: LEAF.to_string(), shape: vec![3, 4], ty: GgmlType::F32.id(), data: (0..12).flat_map(|i| (i as f32 * 0.1).to_le_bytes()).collect() },
        checkpoint::gguf_write::TensorOut { name: OTHER.to_string(), shape: vec![32, 2], ty: GgmlType::Q8_0.id(), data: checkpoint::quant::quantize(GgmlType::Q8_0.id(), &other).unwrap() },
    ];
    let file = dir.join("base.gguf");
    checkpoint::gguf_write::write(file.to_str().unwrap(), &[], &tensors, 32).unwrap();
    let base = checkpoint::gguf::MmapGguf::open(file.to_str().unwrap()).unwrap();
    let stored = base.raw_blocks(OTHER).expect("the base lends its Q8_0 blocks");
    let (layout, bytes) = (stored.0, stored.1.to_vec());
    let folded = FoldedSource::open(Box::new(base), path.to_str().unwrap()).expect("the adapter fits the base");
    let lent = folded.raw_blocks(OTHER).expect("an untouched tensor keeps its stored blocks");
    assert_eq!((lent.0.ty, lent.1.as_ref()), (layout.ty, bytes.as_slice()));
    assert_eq!(folded.raw_block_layout(OTHER).map(|l| l.ty), Some(GgmlType::Q8_0));
    assert!(folded.raw_blocks(LEAF).is_none() && folded.raw_block_layout(LEAF).is_none(), "the folded linear lends no stored bytes");
    std::fs::remove_dir_all(&dir).ok();
}
