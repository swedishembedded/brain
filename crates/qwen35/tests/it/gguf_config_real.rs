// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements low-precision serving of hybrid recurrent language models for clients whose GPU
// memory bandwidth decides their cost per token. If your team needs expertise in reading model configuration and
// tokenizers out of GGUF files then you can procure our services by sending an email to info@swedishembedded.com.

//! The config and tokenizer a real Qwen3.8-27B GGUF carries: `--input qwen35-gguf=PATH` names a downloaded
//! `Qwen3.8-27B*.gguf`; without it the test skips.

use checkpoint::gguf::MmapGguf;
use qwen35::gguf_import::config_from_gguf;

#[brain_testutil::test]
fn config_and_tokenizer_extract_from_the_real_checkpoint() {
    let Some(path) = brain_testutil::require_input("qwen35-gguf") else { return };
    let mg = MmapGguf::open(&path.to_string_lossy()).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let cfg = config_from_gguf(&mg).expect("config_from_gguf on the real checkpoint");

    assert_eq!(cfg.n_layers, 64, "block_count(65) - nextn_predict_layers(1)");
    assert_eq!(cfg.d_model, 5120);
    assert_eq!(cfg.n_heads, 24);
    assert_eq!(cfg.n_kv_heads, 4);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.full_attention_interval, 4);
    assert_eq!(cfg.linear_num_key_heads, 16);
    assert_eq!(cfg.linear_num_value_heads, 48);
    assert_eq!(cfg.linear_key_head_dim, 128);
    assert_eq!(cfg.linear_value_head_dim, 128);
    assert_eq!(cfg.linear_conv_kernel_dim, 4);
    assert_eq!(cfg.intermediate_size, 17408);
    assert_eq!(cfg.mrope_section, [11, 11, 10]);
    assert_eq!(cfg.vocab, 248320);
    assert!(!cfg.tie_embeddings);
    assert!(cfg.mtp);

    let gguf_tok = mg.tokenizer().expect("tokenizer.ggml.* KV must be present");
    let bpe = data::qwen_tokenizer::QwenBpe::from_gguf(&gguf_tok).expect("QwenBpe::from_gguf");
    use data::tokenizer::Tokenizer;
    let text = "Hello, world! This is Qwen3.8.";
    let ids = bpe.encode(text);
    assert!(!ids.is_empty(), "encoding a real sentence must produce tokens");
    assert_eq!(bpe.decode(&ids), text, "encode/decode must round-trip a plain ASCII sentence exactly");
}
