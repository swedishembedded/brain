// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements conditional-memory layers for language models for its clients. If your team needs
// expertise in hashed n-gram memories and the vocabularies they hash over then you can procure our services by sending
// an email to info@swedishembedded.com.

//! The compressed vocabulary an n-gram memory hashes over: every token id mapped onto a smaller id space in which
//! tokens that read alike after normalisation share one id, so `" The"`, `"the"` and `"THE"` hash the same n-gram.
//!
//! This is the rule of DeepSeek-V4's Engram (`inference/engram.py` `build_compressed_token_map` at
//! `deepseek-ai/DeepSeek-V4.1-Flash-1017@08c8657f`), derived here from the tokenizer itself rather than shipped as a
//! table: it is a pure function of `tokenizer.json`, so the map is rebuilt from the file the model store already holds
//! and nothing derived from it is committed. For each token id in ascending order:
//!
//! 1. decode the id alone with the byte-level decoder, without cleanup (`tokenizers`' `decode([id])`): the token's
//!    string (an added token's content, else the vocabulary entry) turned back into bytes character by character, or
//!    its own UTF-8 when any character is outside the byte alphabet, read as UTF-8 with invalid sequences replaced by
//!    U+FFFD;
//! 2. if the text holds U+FFFD (a partial UTF-8 byte token), the key is the raw token string; otherwise the key is
//!    the text normalised by `NFKC, NFD, strip accents (drop every combining mark), lowercase (per character),
//!    collapse runs of [ \t\r\n] to one space, a text that is exactly " " becomes U+E000, strip whitespace at both
//!    ends, U+E000 back to " "`, or the text itself when that leaves nothing;
//! 3. the id is the key's class: classes are numbered in first-seen order.
//!
//! The released checkpoint's tokenizer yields 99,092 classes; the reference asserts that count, and
//! `crates/model/tests/it/engram_parity.rs` checks the derived map against the reference's own (by the sha256 the
//! committed `tools/goldens/deepseek41_engram_constants.json` records, and element by element against the dumped map).

use std::collections::HashMap;

use serde::Deserialize;
use unicode_normalization::char::is_combining_mark;
use unicode_normalization::UnicodeNormalization;

/// The compressed vocabulary: `map[token_id]` is the token's class, `classes` the number of classes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedVocab {
    pub map: Vec<u32>,
    pub classes: u32,
}

/// The part of `tokenizer.json` the derivation reads. Every other field is ignored: this is not a tokenizer.
#[derive(Deserialize)]
struct TokenizerFile {
    model: ModelSection,
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
    decoder: Option<DecoderSection>,
}

#[derive(Deserialize)]
struct ModelSection {
    vocab: HashMap<String, u32>,
}

#[derive(Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct DecoderSection {
    #[serde(rename = "type")]
    kind: String,
}

/// The private-use sentinel that keeps a token that is exactly one space alive through the strip.
const SENTINEL: char = '\u{E000}';

/// Derive the compressed vocabulary from the text of a `tokenizer.json` (see the module doc). Fails on a tokenizer
/// whose decoder is not byte-level, or whose ids do not cover `0..len` exactly once.
pub fn compressed_vocab(tokenizer_json: &str) -> Result<CompressedVocab, String> {
    let file: TokenizerFile = serde_json::from_str(tokenizer_json).map_err(|e| format!("engram vocab: tokenizer.json: {e}"))?;
    match file.decoder.as_ref().map(|d| d.kind.as_str()) {
        Some("ByteLevel") => {}
        other => return Err(format!("engram vocab: the derivation decodes byte-level tokens; this tokenizer's decoder is {other:?}")),
    }
    // Added tokens take precedence over the model vocabulary for the same id, as `id_to_token` resolves them.
    let mut tokens: HashMap<u32, String> = file.model.vocab.into_iter().map(|(t, id)| (id, t)).collect();
    for a in file.added_tokens {
        tokens.insert(a.id, a.content);
    }
    let n = tokens.len();
    let mut by_id: Vec<Option<String>> = vec![None; n];
    for (id, tok) in tokens {
        let slot = by_id.get_mut(id as usize).ok_or_else(|| format!("engram vocab: token id {id} is outside 0..{n} (the ids are not contiguous)"))?;
        *slot = Some(tok);
    }
    let byte_of: HashMap<char, u8> = crate::bpe::bytes_to_unicode().iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
    let mut classes: HashMap<String, u32> = HashMap::new();
    let mut map = Vec::with_capacity(n);
    for (id, tok) in by_id.into_iter().enumerate() {
        let raw = tok.ok_or_else(|| format!("engram vocab: token id {id} is missing (the ids are not contiguous)"))?;
        let text = decode_one(&raw, &byte_of);
        let key = if text.contains('\u{FFFD}') {
            raw
        } else {
            let normalized = normalize(&text);
            if normalized.is_empty() {
                text
            } else {
                normalized
            }
        };
        let next = classes.len() as u32;
        map.push(*classes.entry(key).or_insert(next));
    }
    Ok(CompressedVocab { map, classes: classes.len() as u32 })
}

/// `tokenizers`' byte-level decode of one token: each character back to its byte, or the token's own UTF-8 bytes when
/// any character is outside the byte alphabet; then UTF-8 with replacement.
fn decode_one(token: &str, byte_of: &HashMap<char, u8>) -> String {
    let bytes: Vec<u8> = token.chars().map(|c| byte_of.get(&c).copied()).collect::<Option<Vec<u8>>>().unwrap_or_else(|| token.as_bytes().to_vec());
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The normaliser sequence of the module doc, step 2.
fn normalize(text: &str) -> String {
    let nfkc: String = text.nfkc().collect();
    let nfd: String = nfkc.nfd().collect();
    let mut lowered = String::with_capacity(nfd.len());
    for c in nfd.chars().filter(|c| !is_combining_mark(*c)) {
        lowered.extend(c.to_lowercase());
    }
    // [ \t\r\n]+ -> " "
    let mut collapsed = String::with_capacity(lowered.len());
    let mut in_run = false;
    for c in lowered.chars() {
        if matches!(c, ' ' | '\t' | '\r' | '\n') {
            if !in_run {
                collapsed.push(' ');
            }
            in_run = true;
        } else {
            collapsed.push(c);
            in_run = false;
        }
    }
    let guarded = if collapsed == " " { SENTINEL.to_string() } else { collapsed };
    guarded.trim_matches(char::is_whitespace).replace(SENTINEL, " ")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The byte-level spelling of `s`.
    fn bl(s: &str) -> String {
        let table = crate::bpe::bytes_to_unicode();
        s.bytes().map(|b| table[b as usize]).collect()
    }

    fn vocab(entries: &[String], added: &[(&str, u32)]) -> String {
        let v: serde_json::Map<String, serde_json::Value> = entries.iter().enumerate().map(|(i, t)| (t.clone(), serde_json::json!(i))).collect();
        let a: Vec<serde_json::Value> = added.iter().map(|(t, i)| serde_json::json!({"id": i, "content": t, "special": true})).collect();
        serde_json::json!({"model": {"type": "BPE", "vocab": v}, "added_tokens": a, "decoder": {"type": "ByteLevel"}}).to_string()
    }

    #[test]
    fn case_space_and_accents_collapse_into_one_class() {
        let toks: Vec<String> = ["The", " the", "THE", "café", "cafe", " ", "  ", "x"].iter().map(|s| bl(s)).collect();
        let v = compressed_vocab(&vocab(&toks, &[])).unwrap();
        assert_eq!(v.map, vec![0, 0, 0, 1, 1, 2, 2, 3], "one space survives the strip through the sentinel; two collapse to it");
        assert_eq!(v.classes, 4);
    }

    #[test]
    fn a_partial_utf8_byte_token_keys_by_its_raw_string() {
        // The lone byte 0xC3 is an incomplete UTF-8 sequence; "ä" spelled byte-level (C3 A4) normalises to "a"; the
        // character 'ä' read as a byte-level token is the lone byte 0xE4, invalid again; an added token outside the
        // byte alphabet decodes to itself and NFKC folds its full-width bars.
        let table = crate::bpe::bytes_to_unicode();
        let toks = vec![table[0xC3].to_string(), bl("ä"), "ä".to_string()];
        let v = compressed_vocab(&vocab(&toks, &[("<｜pad｜>", 3)])).unwrap();
        assert_eq!(v.map, vec![0, 1, 2, 3]);
        assert_eq!(v.classes, 4);
    }

    #[test]
    fn ids_must_be_contiguous_and_the_decoder_byte_level() {
        let j = serde_json::json!({"model": {"vocab": {"a": 0, "b": 2}}, "decoder": {"type": "ByteLevel"}}).to_string();
        assert!(compressed_vocab(&j).is_err());
        let j = serde_json::json!({"model": {"vocab": {"a": 0}}, "decoder": {"type": "Metaspace"}}).to_string();
        assert!(compressed_vocab(&j).unwrap_err().contains("byte-level"));
    }
}
