// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The release's `config.json` parses into the geometry the ledger derived from the reference, and a config that
//! contradicts itself is refused naming the field.

use qwen4exp::{ConfigError, LayerType, Qwen4Config, GGUF_ARCHITECTURE};
use serde_json::{json, Value};

const CONFIG: &str = include_str!("../fixtures/config.json");

fn real() -> Qwen4Config {
    Qwen4Config::from_json_checked(CONFIG).unwrap_or_else(|e| panic!("{e}"))
}

/// The refusal for the release's config with `edit` applied to its JSON.
fn refused(edit: impl FnOnce(&mut Value)) -> ConfigError {
    let mut v: Value = serde_json::from_str(CONFIG).unwrap();
    edit(&mut v);
    Qwen4Config::from_json_checked(&v.to_string()).expect_err("the mutated config was accepted")
}

fn invalid_field(e: ConfigError) -> &'static str {
    match e {
        ConfigError::Invalid { field, .. } => field,
        other => panic!("expected an invariant violation, got {other}"),
    }
}

#[brain_testutil::test]
fn the_gguf_architecture_is_the_registry_row() {
    assert_eq!(brain_arch::by_gguf(GGUF_ARCHITECTURE).map(|a| a.package), Some("brain-qwen4exp"));
}

#[brain_testutil::test]
fn the_release_config_has_the_published_layer_plan() {
    let t = real().text;
    assert_eq!(t.num_hidden_layers, 40);
    assert_eq!(t.layer_types.len(), 40);
    assert_eq!(t.layer_types.iter().filter(|l| **l == LayerType::LinearAttention).count(), 30);
    let qsa: Vec<usize> = t.layer_indices(LayerType::FullAttention).collect();
    assert_eq!(qsa, (3..40).step_by(4).collect::<Vec<_>>());
    assert_eq!(qsa.len(), 10);
}

#[brain_testutil::test]
fn the_release_config_has_the_published_widths() {
    let t = real().text;
    assert_eq!((t.hidden_size, t.vocab_size), (2048, 248_320));
    assert_eq!((t.moe.num_experts, t.moe.num_experts_per_tok), (256, 8));
    assert_eq!((t.moe.moe_intermediate_size, t.moe.shared_expert_intermediate_size), (512, 512));
    assert_eq!((t.hc.count, t.hc.lowrank), (4, 256));
    assert_eq!((t.num_attention_heads, t.num_key_value_heads, t.head_dim), (16, 2, 256));
    assert_eq!((t.gdn.num_key_heads, t.gdn.num_value_heads, t.gdn.key_head_dim, t.gdn.value_head_dim), (16, 32, 128, 128));
    assert_eq!(t.gdn.conv_kernel_dim, 4);
    assert_eq!(t.rope.mrope_section, [11, 11, 10]);
    assert!(t.rope.mrope_interleaved);
    assert_eq!(t.rope.theta, 10_000_000.0);
    assert_eq!(t.partial_rotary_factor, 0.25);
    assert_eq!(t.indexer.budget, 2048);
    assert_eq!((t.indexer.compress_ratio, t.indexer.head_dim, t.indexer.kv_heads, t.indexer.n_heads), (4, 128, 1, 4));
    assert_eq!(t.mtp.num_hidden_layers, 1);
    assert!(!t.tie_word_embeddings);
}

#[brain_testutil::test]
fn ple_layers_are_zero_indexed_though_the_config_counts_from_one() {
    let t = real().text;
    assert_eq!(t.ple.layers, [1]);
    assert_eq!((t.ple.embed_dim, t.ple.conv_kernel_size), (2048, 4));
    assert_eq!((t.ple.ngram_size, t.ple.heads_per_ngram, t.ple.split_ngram_parts), (3, 8, 128));
    assert_eq!((t.ple.ngram_vocab_size_base, t.ple.make_ngram_vocab_size_divisible_by), (10_000_000, 512));
}

#[brain_testutil::test]
fn the_vision_tower_is_optional() {
    assert_eq!(real().vision.expect("the release has a vision config").depth, 27);
    let c = Qwen4Config::from_json_checked(&{
        let mut v: Value = serde_json::from_str(CONFIG).unwrap();
        v.as_object_mut().unwrap().remove("vision_config");
        v.to_string()
    })
    .unwrap();
    assert!(c.vision.is_none());
}

#[brain_testutil::test]
fn a_layer_plan_of_the_wrong_length_is_refused() {
    let e = refused(|v| {
        v["text_config"]["layer_types"].as_array_mut().unwrap().pop();
    });
    assert_eq!(invalid_field(e), "layer_types");
}

#[brain_testutil::test]
fn an_unknown_layer_type_is_refused() {
    let e = refused(|v| v["text_config"]["layer_types"][0] = json!("sliding_attention"));
    assert!(matches!(e, ConfigError::Parse(_)), "{e}");
}

#[brain_testutil::test]
fn more_experts_per_token_than_experts_is_refused() {
    let e = refused(|v| v["text_config"]["num_experts_per_tok"] = json!(257));
    assert_eq!(invalid_field(e), "num_experts_per_tok");
}

#[brain_testutil::test]
fn a_ple_layer_outside_the_stack_is_refused() {
    for id in [0, 41] {
        let e = refused(|v| v["text_config"]["ple_layer_ids"] = json!([id]));
        assert_eq!(invalid_field(e), "ple_layer_ids", "id {id}");
    }
}

#[brain_testutil::test]
fn a_different_model_type_is_refused() {
    let e = refused(|v| v["model_type"] = json!("qwen4_exp"));
    assert_eq!(invalid_field(e), "model_type");
}

#[brain_testutil::test]
fn malformed_json_is_a_parse_error() {
    assert!(matches!(Qwen4Config::from_json_checked("{"), Err(ConfigError::Parse(_))));
}
