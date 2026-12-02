// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Spec of `device_adapter::save_pairs`: factors computed without a model
//! build are written as an ordinary LoRA adapter, which the adapter reader
//! accepts and the fold adds into a base as `W + B A` exactly.

use std::collections::HashMap;

use model::lora::device_adapter::{fold_adapter_into, read_adapter, save_pairs, PairToSave};

#[brain_testutil::test]
fn saved_pairs_read_back_and_fold_to_the_product() {
    let (out, inn, rank) = (3usize, 4usize, 2u32);
    let a: Vec<f32> = (0..rank as usize * inn).map(|i| i as f32 * 0.25 - 1.0).collect();
    let b: Vec<f32> = (0..out * rank as usize).map(|i| 0.5 - i as f32 * 0.125).collect();
    let dir = std::env::temp_dir().join(format!("brain-saved-pairs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("edit.safetensors");
    let path = path.to_str().unwrap();
    let pairs = [PairToSave { base: "blocks.1.mlp.down.weight", leaf: "down", dims: (out, inn), a: &a, b: &b }];
    save_pairs(path, rank, &pairs, "edit", "Qwen/Qwen3-0.6B", "qwen", None).expect("written");

    let read = read_adapter(path).expect("an ordinary adapter");
    assert_eq!((read.rank, read.alpha, read.scale()), (rank, rank as f32, 1.0));
    assert_eq!(read.sites.len(), 1);
    assert_eq!(read.leaf("blocks.1.mlp.down.weight"), "down");

    let w0: Vec<f32> = (0..out * inn).map(|i| i as f32).collect();
    let mut base = HashMap::from([("blocks.1.mlp.down.weight".to_string(), w0.clone())]);
    fold_adapter_into(&mut base, path).expect("folded");
    std::fs::remove_dir_all(&dir).ok();
    let w1 = &base["blocks.1.mlp.down.weight"];
    for o in 0..out {
        for i in 0..inn {
            let want = w0[o * inn + i] + (0..rank as usize).map(|k| b[o * rank as usize + k] * a[k * inn + i]).sum::<f32>();
            assert!((w1[o * inn + i] - want).abs() < 1e-6, "[{o}, {i}]: {} vs {want}", w1[o * inn + i]);
        }
    }
    assert!(save_pairs(path, rank, &[PairToSave { base: "x", leaf: "down", dims: (out, inn), a: &a[..3], b: &b }], "edit", "b", "qwen", None).is_err(), "misshapen factors are refused");
}
