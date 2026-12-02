// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The release's `config.json` parses into the geometry the ledger derived from the reference, and a config that
//! adds a key, drops one, or contradicts itself is refused naming the field.

use deepseek41::config::{ConfigError, Deepseek41Config};
use serde_json::{json, Value};

use crate::fixture::CONFIG;

fn real() -> Deepseek41Config {
    Deepseek41Config::from_json(CONFIG).unwrap_or_else(|e| panic!("{e}"))
}

/// The release's config with `edit` applied to its JSON.
fn mutated(edit: impl FnOnce(&mut Value)) -> Result<Deepseek41Config, ConfigError> {
    let mut v: Value = serde_json::from_str(CONFIG).unwrap();
    edit(&mut v);
    Deepseek41Config::from_json(&v.to_string())
}

fn refused(edit: impl FnOnce(&mut Value)) -> String {
    match mutated(edit) {
        Ok(_) => panic!("the mutated config was accepted"),
        Err(e) => e.to_string(),
    }
}

fn text(v: &mut Value) -> &mut Value {
    &mut v["text_config"]
}

#[brain_testutil::test]
fn the_release_config_parses_into_the_published_geometry() {
    let c = real();
    assert_eq!((c.vocab, c.dim, c.n_layers, c.n_mtp), (129_280, 5120, 40, 3));
    assert_eq!((c.heads, c.head_dim, c.rope_dim, c.q_lora, c.o_lora, c.o_groups), (64, 512, 64, 1280, 1024, 8));
    assert_eq!((c.experts, c.top_k, c.mtp_experts, c.mtp_top_k, c.moe_inter), (384, 6, 128, 3, 2304));
    assert_eq!((c.hc, c.window, c.weight_block, c.micro_block), (4, 128, 32, 32));
    assert_eq!((c.index_heads, c.index_head_dim, c.index_topk, c.candidate_source), (32, 128, 512, 20));
    assert_eq!(c.compress_ratios.len(), 43);
    assert_eq!(c.dspark_targets, [37, 38, 39]);
    assert_eq!((c.vision.layers, c.vision.hidden, c.vision.heads, c.vision.inter, c.vision.patch, c.vision.ratio), (32, 1024, 16, 2816, 14, 3));

    // Layer roles of the compressed attention.
    let owners: Vec<u32> = (0..c.n_layers).filter(|&l| c.owns_index_keys(l)).collect();
    assert_eq!(owners, [2, 8, 14, 20]);
    let indexers: Vec<u32> = (0..c.n_layers).filter(|&l| c.is_index_source(l)).collect();
    assert_eq!(indexers, [2, 8, 14, 20, 24, 28, 32, 36]);
    let gated: Vec<u32> = (0..c.n_layers).filter(|&l| c.is_kv_source(l) && c.compress_ratio(l) > 1).collect();
    assert_eq!(gated, [2, 8, 14]);
    assert_eq!((0..c.n_layers).filter(|&l| c.compress_ratio(l) == 0).collect::<Vec<_>>(), [0, 1]);

    // The Engram tables: the 48 consecutive primes above 16,000,000, 24 per layer, summing to the published rows.
    assert_eq!(c.engram.iter().map(|t| (t.layer, t.rows)).collect::<Vec<_>>(), [(1, 384_006_168), (14, 384_016_682)]);
    assert_eq!(c.engram[0].primes[0], [16_000_057, 16_000_079, 16_000_081, 16_000_097, 16_000_121, 16_000_129, 16_000_133, 16_000_183]);
    assert_eq!(c.engram[1].primes[2], [16_000_781, 16_000_799, 16_000_813, 16_000_819, 16_000_841, 16_000_877, 16_000_879, 16_000_889]);
    assert!(c.engram_table(14).is_some() && c.engram_table(2).is_none());
}

#[brain_testutil::test]
fn unknown_keys_are_refused_at_every_level() {
    for (path, edit) in [
        ("top level", Box::new(|v: &mut Value| v["n_group"] = json!(8)) as Box<dyn FnOnce(&mut Value)>),
        ("text_config", Box::new(|v: &mut Value| text(v)["n_group"] = json!(8))),
        ("rope_scaling", Box::new(|v: &mut Value| text(v)["rope_scaling"]["mscale"] = json!(1.0))),
        ("quantization_config", Box::new(|v: &mut Value| v["quantization_config"]["n_group"] = json!(8))),
        ("vision_config", Box::new(|v: &mut Value| v["vision_config"]["n_group"] = json!(8))),
    ] {
        let e = refused(edit);
        assert!(e.starts_with("deepseek41 config: unknown field `"), "{path}: {e}");
        assert!(e.contains("n_group") || e.contains("mscale"), "{path}: {e}");
    }
}

#[brain_testutil::test]
fn a_missing_or_mistyped_key_is_refused() {
    let e = refused(|v| {
        text(v).as_object_mut().unwrap().remove("hc_eps");
    });
    assert!(e.contains("missing field `hc_eps`"), "{e}");
    let e = refused(|v| text(v)["num_hidden_layers"] = json!(-1));
    assert!(e.starts_with("deepseek41 config: invalid value"), "{e}");
    let e = refused(|v| text(v)["compress_ratios"] = json!("0,0,2"));
    assert!(e.contains("invalid type"), "{e}");
}

/// Each mutation and the exact refusal it earns.
#[brain_testutil::test]
fn inconsistent_values_are_refused_naming_the_field() {
    type Edit = Box<dyn FnOnce(&mut Value)>;
    let cases: Vec<(Edit, &str)> = vec![
        (
            Box::new(|v| text(v)["compress_ratios"].as_array_mut().unwrap().truncate(42)),
            "field `text_config.compress_ratios`: 42 entries, but num_hidden_layers + num_nextn_predict_layers = 40 + 3 = 43",
        ),
        (
            Box::new(|v| text(v)["num_nextn_predict_layers"] = json!(2)),
            "field `text_config.compress_ratios`: 43 entries, but num_hidden_layers + num_nextn_predict_layers = 40 + 2 = 42",
        ),
        (Box::new(|v| text(v)["compress_ratios"][41] = json!(1)), "field `text_config.compress_ratios`: entry 41 (DSpark stage 1): 1, but a DSpark stage attends over its window only"),
        (Box::new(|v| text(v)["kv_source_layer_ids"] = json!([2, 8, 14, 40])), "field `text_config.kv_source_layer_ids`: layer 40 is not a backbone layer (0..40)"),
        (Box::new(|v| text(v)["kv_source_layer_ids"] = json!([2, 14, 8, 20])), "field `text_config.kv_source_layer_ids`: [2, 14, 8, 20] is not strictly increasing"),
        (Box::new(|v| text(v)["kv_source_layer_ids"] = json!([1, 2, 8, 14, 20])), "field `text_config.kv_source_layer_ids`: layer 1 has compress ratio 0 and compresses nothing"),
        (
            Box::new(|v| text(v)["index_source_layer_ids"] = json!([2, 14, 20, 24, 28, 32, 36])),
            "field `text_config.index_source_layer_ids`: KV source layer 8 is missing: the indexer of a KV source owns its index keys",
        ),
        (
            Box::new(|v| text(v)["compress_ratios"][1] = json!(2)),
            "field `text_config.kv_source_layer_ids`: layer 1 compresses (ratio 2) but no source at or before it provides its compressed KV",
        ),
        (
            Box::new(|v| text(v)["compress_ratios"][21] = json!(2)),
            "field `text_config.kv_source_layer_ids`: layer 21 (ratio 2) would read the compressed KV of layer 20, which compresses with ratio 1",
        ),
        (Box::new(|v| text(v)["candidate_source_layer_id"] = json!(21)), "field `text_config.candidate_source_layer_id`: layer 21 is not an index source"),
        (Box::new(|v| text(v)["engram_num_embeddings"] = json!([384_006_168u64])), "field `text_config.engram_num_embeddings`: 1 entries, but engram_layer_ids names 2 layers"),
        (
            Box::new(|v| text(v)["engram_num_embeddings"][0] = json!(384_006_169u64)),
            "field `text_config.engram_num_embeddings`: layer 1: 384006169 rows, but its hash layout addresses 384006168 (the sum of its 24 bucket primes)",
        ),
        (
            Box::new(|v| text(v)["engram_n_heads"] = json!(7)),
            "field `text_config.engram_num_embeddings`: layer 1: 384006168 rows, but its hash layout addresses 336004849 (the sum of its 21 bucket primes)",
        ),
        (Box::new(|v| text(v)["engram_layer_ids"] = json!([14, 1])), "field `text_config.engram_layer_ids`: [14, 1] is not strictly increasing"),
        (Box::new(|v| text(v)["dspark_target_layer_ids"] = json!([37, 38, 40])), "field `text_config.dspark_target_layer_ids`: layer 40 is not a backbone layer (0..40)"),
        (Box::new(|v| text(v)["num_key_value_heads"] = json!(8)), "field `text_config.num_key_value_heads`: 8: one latent is both key and value of every head"),
        (Box::new(|v| text(v)["o_groups"] = json!(7)), "field `text_config.o_groups`: 7 does not divide the 64 heads"),
        (Box::new(|v| text(v)["num_experts_per_tok"] = json!(385)), "field `text_config.num_experts_per_tok`: 385 is outside 1..=384"),
        (Box::new(|v| text(v)["dspark_noise_token_id"] = json!(129_280)), "field `text_config.dspark_noise_token_id`: token 129280 is outside the 129280-token vocabulary"),
        (
            Box::new(|v| text(v)["scoring_func"] = json!("sigmoid")),
            "field `text_config.scoring_func`: \"sigmoid\" is not the published recipe (\"sqrtsoftplus\"); no reference defines that variant",
        ),
        (
            Box::new(|v| v["architectures"] = json!(["DeepseekV3ForCausalLM"])),
            "field `architectures`: [\"DeepseekV3ForCausalLM\"], a DeepSeek V4.1 release declares [\"DeepseekV41ForCausalLM\"]",
        ),
        (Box::new(|v| v["quantization_config"]["weight_block_size"] = json!([32, 16])), "field `quantization_config.weight_block_size`: [32, 16] is not a square [rows, cols] tile"),
        (Box::new(|v| v["vision_config"]["num_attention_heads"] = json!(12)), "field `vision_config.num_attention_heads`: 12 does not divide hidden_size 1024"),
        (Box::new(|v| text(v)["rms_norm_eps"] = json!(0.0)), "field `text_config.rms_norm_eps`: 0 must be finite and positive"),
        // A config is a downloaded file: counts that would make the manifest or the prime search unbounded are refused.
        (Box::new(|v| text(v)["num_hidden_layers"] = json!(4_000_000)), "field `text_config.num_hidden_layers`: 4000000 is outside 1..=1024"),
        (Box::new(|v| text(v)["engram_vocab_size"] = json!(1u64 << 60)), "field `text_config.engram_vocab_size`: 1152921504606846976 is outside 2..=281474976710656"),
        (Box::new(|v| text(v)["engram_n_heads"] = json!(100_000)), "field `text_config.engram_n_heads`: 600000 hash buckets exceed the 4096 bound"),
    ];
    for (edit, want) in cases {
        let e = refused(edit);
        assert_eq!(e, format!("deepseek41 config: {want}"));
    }
}

#[brain_testutil::test]
fn a_config_variant_the_checks_admit_still_parses() {
    // Layer 24 also compressing its own KV (it is an index source with the same ratio as layer 20) keeps every
    // reference consistent, and makes its indexer own its keys.
    let c = mutated(|v| text(v)["kv_source_layer_ids"] = json!([2, 8, 14, 20, 24])).unwrap();
    assert!(c.owns_index_keys(24) && !c.owns_index_keys(28));
    // `max_wh_ratio` is optional; a value must be finite and positive.
    assert!(mutated(|v| v["vision_config"]["max_wh_ratio"] = json!(4.0)).is_ok());
    assert!(mutated(|v| v["vision_config"]["max_wh_ratio"] = json!(-1.0)).is_err());
}
