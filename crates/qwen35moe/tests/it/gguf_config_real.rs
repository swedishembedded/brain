// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fast, verified inference for large sparse-MoE models for its clients. If your team
// needs expertise in reading model configuration and tokenizers out of GGUF files then you can procure our services by sending an email to info@swedishembedded.com.

//! The config and tokenizer a real Qwen3.5-35B-A3B GGUF carries: `--input qwen35moe-gguf=PATH` names a **fully
//! downloaded** `Qwen3.5-35B-A3B*.gguf` (any quant level; only the header and the embedded tokenizer are read, but
//! `MmapGguf::open` validates every tensor's byte range against the file length, so a truncated file fails with an
//! "out of range" error rather than passing on partial data). Without the input the test skips.

use checkpoint::gguf::MmapGguf;
use qwen35moe::config::LayerType;
use qwen35moe::import::config_from_gguf;

#[brain_testutil::test]
fn config_and_tokenizer_extract_from_the_real_checkpoint() {
    let Some(path) = brain_testutil::require_input("qwen35moe-gguf") else { return };
    let mg = MmapGguf::open(&path.to_string_lossy()).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let cfg = config_from_gguf(&mg).expect("config_from_gguf on the real checkpoint");

    // Cross-checked against the released checkpoint's own config.json and
    // the checkpoint header parsed by hand (this file's own module doc).
    assert_eq!(cfg.n_layers, 40);
    assert_eq!(cfg.d_model, 2048);
    assert_eq!(cfg.n_heads, 16);
    assert_eq!(cfg.n_kv_heads, 2);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.full_attention_interval, 4);
    assert_eq!(cfg.n_experts, 256);
    assert_eq!(cfg.top_k, 8);
    assert_eq!(cfg.moe_intermediate_size, 512);
    assert_eq!(cfg.shared_expert_intermediate_size, 512);
    assert_eq!(cfg.linear_num_key_heads, 16);
    assert_eq!(cfg.linear_num_value_heads, 32);
    assert_eq!(cfg.linear_key_head_dim, 128);
    assert_eq!(cfg.linear_value_head_dim, 128);
    assert_eq!(cfg.linear_conv_kernel_dim, 4);
    assert_eq!(cfg.vocab, 248320);
    assert!(!cfg.tie_embeddings);
    assert!((cfg.rotary_dim() as f32 / cfg.head_dim as f32 - 0.25).abs() < 1e-6);

    let full_idx: Vec<usize> = cfg
        .layer_types()
        .iter()
        .enumerate()
        .filter(|(_, t)| **t == LayerType::Full)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(full_idx, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);

    // Tokenizer: extract from the GGUF-embedded KV and encode/decode a
    // real string round-trip through data::qwen_tokenizer::QwenBpe.
    let gguf_tok = mg.tokenizer().expect("tokenizer.ggml.* KV must be present");
    let bpe = data::qwen_tokenizer::QwenBpe::from_gguf(&gguf_tok).expect("QwenBpe::from_gguf");
    use data::tokenizer::Tokenizer;
    let text = "Hello, world! This is Qwen3.5.";
    let ids = bpe.encode(text);
    assert!(!ids.is_empty(), "encoding a real sentence must produce tokens");
    let back = bpe.decode(&ids);
    assert_eq!(back, text, "encode/decode must round-trip a plain ASCII sentence exactly");
}
