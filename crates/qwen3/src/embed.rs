// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements batched text-embedding services for
// retrieval and search for its clients. If your team needs expertise in
// serving embedding models at throughput then you can procure our services
// by sending an email to info@swedishembedded.com.

//! Text embedding with a Qwen3-Embedding checkpoint: the text a request embeds ([`embed_text`]), the tokens it is
//! embedded from ([`embed_ids`]) and the reply an embedding is answered with ([`embed_outcome`]).

use capability::{Blob, Invocation, Media, Outcome};
use data::qwen_tokenizer::QwenBpe;
use data::tokenizer::Tokenizer;
use serde_json::json;

/// The text `inv` asks to embed: its `text` param, else its `text` blob (a long document).
pub fn embed_text(inv: &Invocation) -> Result<String, String> {
    if let Some(t) = inv.get_str("text").filter(|t| !t.is_empty()) {
        return Ok(t);
    }
    if let Some(b) = inv.blobs.get("text") {
        return String::from_utf8(b.bytes.clone()).map_err(|e| format!("qwen embed: text blob is not UTF-8: {e}"));
    }
    Err("qwen embed: provide the 'text' param or a 'text' input blob".to_string())
}

/// The token ids an input is embedded from: the Qwen3-Embedding query convention (`Instruct: ...\nQuery: ...`) when an
/// `instruction` is given (a query; a passage takes none), the first `max_tokens` of them when non-zero, then the
/// end-of-text token whose position the checkpoint was trained to summarize the input into.
pub fn embed_ids(tok: &QwenBpe, text: &str, instruction: Option<&str>, max_tokens: usize) -> Vec<u32> {
    let content = match instruction {
        Some(instruction) => format!("Instruct: {instruction}\nQuery: {text}"),
        None => text.to_string(),
    };
    let mut ids = tok.encode(&content);
    if max_tokens > 0 {
        ids.truncate(max_tokens);
    }
    if let Some(eos) = tok.special_id("<|endoftext|>") {
        ids.push(eos);
    }
    ids
}

/// An embedding's reply: `hidden` (the pooled state) L2-normalised, as the `mean` output and an `embeddings` blob of
/// little-endian f32, with the `tokens` it was computed from and its `dim`.
pub fn embed_outcome(mut hidden: Vec<f32>, tokens: usize) -> Outcome {
    l2_normalize(&mut hidden);
    let d = hidden.len();
    let bytes: Vec<u8> = hidden.iter().flat_map(|f| f.to_le_bytes()).collect();
    let blob = Blob::new(Media::Bytes, bytes).with_meta(json!({"shape": [d], "dtype": "f32le"}));
    Outcome::new().set("tokens", json!(tokens)).set("dim", json!(d)).set("mean", json!(hidden)).blob("embeddings", blob)
}

/// L2-normalise in place; a zero vector (a degenerate input) is left as it is rather than divided by zero.
fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x = (f64::from(*x) / norm) as f32;
        }
    }
}
