// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Byte-level BPE tokenizer for HF `tokenizer.json` checkpoints (Qwen,
//! LFM2.5, DeepSeek, Llama 3, ...).
//!
//! Same byte-level BPE family as [`crate::bpe::Gpt2Bpe`] - it reuses the byte
//! <-> unicode map and the merge loop ([`crate::bpe::MergeTable`]) - with the
//! checkpoint's vocabulary, merges, and its own declared normalizer and
//! pre-tokenizer ([`crate::hf_pretok`]): the split a file declares is the one
//! applied, and a step brain does not implement is refused at load. A GGUF
//! names its pre-tokenizer instead of declaring it; [`crate::hf_pretok::for_gguf`]
//! supplies the split llama.cpp runs for that name. `ignore_merges` (Llama 3)
//! encodes a piece already in the vocabulary as that one token.
//!
//! Special/added tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, …) are
//! matched as atomic units *before* normalization and BPE. A
//! `TemplateProcessing` post-processor (LFM2.5 prepends `<|startoftext|>`) is
//! captured as [`QwenBpe::template_prefix`] - callers that want HF-equivalent
//! single-sequence encodings prepend it; `encode()` itself stays
//! template-free. `vocab_size()` reports the model vocab used to size the
//! embedding table.

use std::collections::HashMap;

use crate::bpe::{byte_ids, bytes_to_unicode, MergeTable};
use crate::hf_pretok::{Normalizer, PreTokenizer};
use crate::special_match::{strip_marks, SpecialMatcher};
use crate::tokenizer::Tokenizer;

/// `tokenizer_config.json`'s `eos_token` (a string, or `{"content": ...}`).
pub(crate) fn tokenizer_config_eos(dir: &std::path::Path) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer_config.json")).ok()?).ok()?;
    let eos = &v["eos_token"];
    eos.as_str().or_else(|| eos["content"].as_str()).map(str::to_string)
}

pub struct QwenBpe {
    encoder: HashMap<String, u32>,
    decoder: HashMap<u32, String>,
    /// The merge rules over ids.
    merges: MergeTable,
    /// Each byte's id (its byte-mapped char); `None` where the vocabulary lacks it.
    byte_ids: [Option<u32>; 256],
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    /// The special/added tokens, matched leftmost-longest in one pass.
    specials: SpecialMatcher,
    vocab_size: usize,
    /// The file's normalizer, applied to the text between special tokens.
    normalizer: Option<Normalizer>,
    /// The file's pre-tokenizer: where BPE may not merge across.
    pre: PreTokenizer,
    /// Encode a piece that is itself a vocabulary entry as that one token,
    /// without running the merges (`model.ignore_merges`).
    ignore_merges: bool,
    /// Special-token ids a `TemplateProcessing` post-processor prepends to a
    /// single-sequence encoding (empty when the file declares none).
    template_prefix: Vec<u32>,
    /// `sha256:<hex>` of the `tokenizer.json` bytes it was built from; `None` for a tokenizer built from a GGUF's
    /// vocabulary, which has no such file.
    digest: Option<String>,
    /// The end-of-sequence token the checkpoint's `tokenizer_config.json` declares, when it was read beside one.
    eos: Option<String>,
    /// The vocabulary as constrained decoding walks it ([`Self::constraint_vocab`]), built on first use.
    constraint_vocab: std::sync::OnceLock<std::sync::Arc<crate::json_constraint::ConstraintVocab>>,
}

impl QwenBpe {
    /// `sha256:<hex>` of the `tokenizer.json` this tokenizer was read from, when it was: what a trace of sampled tokens
    /// names to say which vocabulary and merges its ids belong to.
    pub fn digest(&self) -> Option<&str> {
        self.digest.as_deref()
    }

    /// Build from a `tokenizer.json` file path.
    pub fn from_file(path: &str) -> Result<QwenBpe, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        let mut tok = Self::from_json_bytes(&bytes)?;
        tok.eos = std::path::Path::new(path).parent().and_then(tokenizer_config_eos);
        Ok(tok)
    }

    /// Build from a checkpoint DIRECTORY: `tokenizer.json` when present, else
    /// the split `vocab.json` + `merges.txt` (+ special-token source) layout
    /// some Qwen2-family repos ship (FastVLM). Same byte-level BPE either way -
    /// the split files are re-assembled into the unified shape and parsed by
    /// the ONE existing parser, so the formats cannot drift apart.
    ///
    /// The special-token source is checked in order: `added_tokens.json`
    /// (`{content: id}`, the older convention), else `tokenizer_config.json`'s
    /// `added_tokens_decoder` (`{id: {content, special, ...}}`, what a
    /// checkpoint with no standalone `added_tokens.json` at all still
    /// carries - confirmed against a real Qwen3-Omni-30B-A3B-Instruct
    /// checkpoint on disk, whose directory has neither `tokenizer.json` nor
    /// `added_tokens.json`, only `vocab.json`/`merges.txt`/
    /// `tokenizer_config.json`). Skipping this fallback silently drops EVERY
    /// special token (`<|im_end|>`, `<|endoftext|>`, …) for such a
    /// checkpoint: `vocab.json` itself does not contain them (they are
    /// allocated past the base vocab), so a caller's `special_id("<|im_end|>")`
    /// would return `None` - no EOS ever matches, greedy generation runs to
    /// `max_new_tokens` every time, and the chat template's own
    /// `<|im_start|>`/`<|im_end|>` framing text gets BPE'd byte-by-byte
    /// instead of encoded as the single token ids the checkpoint was trained
    /// on. A checkpoint with none of the three sources still loads (`added`
    /// stays empty, matching this function's prior behavior) since a base
    /// tokenizer with no special tokens at all is a real, valid case.
    pub fn from_dir(dir: &str) -> Result<QwenBpe, String> {
        let unified = format!("{dir}/tokenizer.json");
        if std::path::Path::new(&unified).exists() {
            return Self::from_file(&unified);
        }
        let vocab: serde_json::Value = serde_json::from_slice(
            &std::fs::read(format!("{dir}/vocab.json")).map_err(|e| format!("read {dir}/vocab.json: {e}"))?,
        )
        .map_err(|e| format!("vocab.json: {e}"))?;
        let merges_txt = std::fs::read_to_string(format!("{dir}/merges.txt"))
            .map_err(|e| format!("read {dir}/merges.txt: {e}"))?;
        let from_added_tokens_json = std::fs::read(format!("{dir}/added_tokens.json")).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()).map(|m| {
            // added_tokens.json is { content: id }; unified wants records.
            let arr: Vec<serde_json::Value> =
                m.as_object().map(|o| o.iter().map(|(c, id)| serde_json::json!({"content": c, "id": id})).collect()).unwrap_or_default();
            serde_json::Value::Array(arr)
        });
        let added = from_added_tokens_json.or_else(|| Self::added_tokens_from_tokenizer_config(dir)).unwrap_or(serde_json::Value::Array(Vec::new()));
        let mut tok = Self::from_split_files(&vocab, &merges_txt, added)?;
        tok.eos = tokenizer_config_eos(std::path::Path::new(dir));
        Ok(tok)
    }

    /// The split-file layout (`vocab.json`, `merges.txt` and the added tokens
    /// as `[{content, id}]` records) as one tokenizer, the files already read:
    /// what [`Self::from_dir`] builds, for a caller holding rewritten files.
    pub fn from_split_files(vocab: &serde_json::Value, merges_txt: &str, added: serde_json::Value) -> Result<QwenBpe, String> {
        let merges: Vec<serde_json::Value> = merges_txt
            .lines()
            .skip_while(|l| l.starts_with("#version"))
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::Value::String(l.to_string()))
            .collect();
        // The split-file layout is Qwen2's (`Qwen2TokenizerFast`), whose
        // pre-tokenizer is its own pattern: declare it, since these files do
        // not.
        let unified = serde_json::json!({
            "model": { "vocab": vocab, "merges": merges },
            "added_tokens": added,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": crate::hf_pretok::QWEN2_PATTERN}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            ]},
        });
        Self::from_json_bytes(unified.to_string().as_bytes())
    }

    /// [`Self::from_dir`]'s fallback special-token source when
    /// `added_tokens.json` is absent: `<dir>/tokenizer_config.json`'s
    /// `added_tokens_decoder` (`{"151645": {"content": "<|im_end|>",
    /// "special": true, ...}, ...}`), converted to the same `[{content, id}]`
    /// record shape [`Self::from_json_bytes`] reads. `None` (never an error)
    /// when the file is absent, unparseable, or has no such field - the
    /// caller's own `unwrap_or(empty)` is the real fallback.
    fn added_tokens_from_tokenizer_config(dir: &str) -> Option<serde_json::Value> {
        let text = std::fs::read_to_string(format!("{dir}/tokenizer_config.json")).ok()?;
        let cfg: serde_json::Value = serde_json::from_str(&text).ok()?;
        let decoder = cfg.get("added_tokens_decoder")?.as_object()?;
        let arr: Vec<serde_json::Value> = decoder
            .iter()
            .filter_map(|(id_str, rec)| {
                let id: u64 = id_str.parse().ok()?;
                let content = rec.get("content")?.as_str()?;
                Some(serde_json::json!({"content": content, "id": id}))
            })
            .collect();
        Some(serde_json::Value::Array(arr))
    }

    /// Build from a GGUF's embedded `tokenizer.ggml.*` KV (see
    /// [`checkpoint::gguf::GgufTokenizer`]). Supports the GPT-2-style byte-level
    /// BPE (`model == "gpt2"`) a Qwen3 GGUF ships - the same family as the
    /// `tokenizer.json` path, so it reuses this struct's vocab/merge/special
    /// representation rather than forking a second BPE.
    ///
    /// Mapping: `tokens[id]` is the token text (already in the GPT-2 byte-encoded
    /// domain, i.e. HF `vocab.json` keys) → `encoder`/`decoder` keyed by index;
    /// `merges` are the ranked `"a b"` pairs → the id merge table; tokens whose
    /// `token_type` is CONTROL(3) or USER_DEFINED(4) - plus the declared
    /// bos/eos/unk/pad ids - become atomic `specials`. A GGUF carries the
    /// pre-tokenizer's NAME (`tokenizer.ggml.pre`), never its regex: the split
    /// comes from [`crate::hf_pretok::for_gguf`], and a name it does not know
    /// is an error.
    ///
    /// Non-gpt2 schemes (llama/bert/…) return a clear `Err` (a documented
    /// follow-up - each needs its own tokenization model).
    pub fn from_gguf(tok: &checkpoint::gguf::GgufTokenizer) -> Result<QwenBpe, String> {
        if tok.model != "gpt2" {
            return Err(format!("gguf tokenizer model '{}' not supported", tok.model));
        }
        if tok.tokens.is_empty() {
            return Err("gguf tokenizer: empty tokens array".to_string());
        }

        // vocab: index is the id (GGUF stores tokens in id order).
        let mut encoder = HashMap::with_capacity(tok.tokens.len());
        let mut decoder = HashMap::with_capacity(tok.tokens.len());
        for (id, t) in tok.tokens.iter().enumerate() {
            let id = id as u32;
            encoder.insert(t.clone(), id);
            decoder.insert(id, t.clone());
        }

        // merges: "a b" strings, ranked by their position in the array.
        let ranked: Vec<(&str, &str)> =
            tok.merges.iter().enumerate().map(|(rank, m)| m.split_once(' ').ok_or_else(|| format!("gguf merge {rank:?}: missing space in {m:?}"))).collect::<Result<_, _>>()?;
        let merges = MergeTable::new(ranked, &encoder);

        // Specials: control / user-defined tokens are matched atomically before
        // BPE (their text is literal, not byte-encoded). CONTROL=3, USER_DEFINED=4.
        let mut specials: Vec<(String, u32)> = Vec::new();
        for (id, ty) in tok.token_types.iter().enumerate() {
            if (*ty == 3 || *ty == 4) && id < tok.tokens.len() {
                specials.push((tok.tokens[id].clone(), id as u32));
            }
        }
        // Ensure the declared bos/eos/unk/pad tokens are matchable even if their
        // token_type was NORMAL / the token_type array was absent.
        for id in [tok.bos, tok.eos, tok.unk, tok.pad].into_iter().flatten() {
            if let Some(t) = tok.tokens.get(id as usize) {
                if !specials.iter().any(|(_, sid)| *sid == id) {
                    specials.push((t.clone(), id));
                }
            }
        }
        let specials = SpecialMatcher::new(specials.iter().map(|(c, id)| (c.as_str(), *id)));

        let byte_encoder = bytes_to_unicode();
        let byte_ids = byte_ids(&byte_encoder, &encoder);
        let mut byte_decoder = HashMap::with_capacity(256);
        for (b, &c) in byte_encoder.iter().enumerate() {
            byte_decoder.insert(c, b as u8);
        }

        let vocab_size = decoder.keys().copied().max().map(|m| m as usize + 1).unwrap_or(0);
        let (pre, ignore_merges) = crate::hf_pretok::for_gguf(tok.pre.as_deref())?;

        Ok(QwenBpe {
            encoder,
            decoder,
            merges,
            byte_ids,
            byte_encoder,
            byte_decoder,
            specials,
            vocab_size,
            normalizer: None,
            pre,
            ignore_merges,
            // Qwen declares no single-sequence template prefix.
            template_prefix: Vec::new(),
            digest: None,
            eos: None,
            constraint_vocab: std::sync::OnceLock::new(),
        })
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<QwenBpe, String> {
        let j: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| format!("tokenizer.json: {e}"))?;
        let model = &j["model"];

        // vocab: { token_string: id }
        let vocab = model["vocab"].as_object().ok_or("tokenizer.json: model.vocab")?;
        let mut encoder = HashMap::with_capacity(vocab.len());
        let mut decoder = HashMap::with_capacity(vocab.len());
        for (tok, id) in vocab {
            let id = id.as_u64().ok_or("vocab id")? as u32;
            encoder.insert(tok.clone(), id);
            decoder.insert(id, tok.clone());
        }

        // merges: array of ["a","b"] pairs (newer) or "a b" strings (older).
        let mut ranked: Vec<(String, String)> = Vec::new();
        if let Some(merges) = model["merges"].as_array() {
            for m in merges {
                let (l, r) = if let Some(arr) = m.as_array() {
                    // `.get`, never `arr[0]`: tokenizer.json is an untrusted
                    // user file, and a short merge entry must be an Err, not
                    // a slice-index panic.
                    (
                        arr.first().and_then(|v| v.as_str()).ok_or("merge pair")?.to_string(),
                        arr.get(1).and_then(|v| v.as_str()).ok_or("merge pair")?.to_string(),
                    )
                } else if let Some(s) = m.as_str() {
                    let mut it = s.splitn(2, ' ');
                    (it.next().unwrap().to_string(), it.next().ok_or("merge str")?.to_string())
                } else {
                    return Err("tokenizer.json: bad merge entry".into());
                };
                ranked.push((l, r));
            }
        }

        // added/special tokens (top-level `added_tokens`).
        let mut specials: Vec<(String, u32)> = Vec::new();
        if let Some(at) = j["added_tokens"].as_array() {
            for t in at {
                if let (Some(c), Some(id)) = (t["content"].as_str(), t["id"].as_u64()) {
                    specials.push((c.to_string(), id as u32));
                    encoder.entry(c.to_string()).or_insert(id as u32);
                    decoder.entry(id as u32).or_insert_with(|| c.to_string());
                }
            }
        }
        let specials = SpecialMatcher::new(specials.iter().map(|(c, id)| (c.as_str(), *id)));

        let byte_encoder = bytes_to_unicode();
        // After the added tokens: the merge results are looked up in the vocabulary the encoder ends with.
        let merges = MergeTable::new(ranked, &encoder);
        let byte_ids = byte_ids(&byte_encoder, &encoder);
        let mut byte_decoder = HashMap::with_capacity(256);
        for (b, &c) in byte_encoder.iter().enumerate() {
            byte_decoder.insert(c, b as u8);
        }

        // Vocab size = max id + 1 (covers added tokens beyond the base table).
        let vocab_size = decoder.keys().copied().max().map(|m| m as usize + 1).unwrap_or(0);

        let normalizer = Normalizer::from_json(&j["normalizer"])?;
        let pre = PreTokenizer::from_json(&j["pre_tokenizer"])?;
        let ignore_merges = model["ignore_merges"].as_bool().unwrap_or(false);
        let template_prefix = template_prefix_from(&j["post_processor"], &encoder);

        Ok(QwenBpe {
            encoder,
            decoder,
            merges,
            byte_ids,
            byte_encoder,
            byte_decoder,
            specials,
            vocab_size,
            normalizer,
            pre,
            ignore_merges,
            template_prefix,
            digest: {
                use sha2::{Digest as _, Sha256};
                Some(format!("sha256:{}", hex::encode(Sha256::digest(bytes))))
            },
            eos: None,
            constraint_vocab: std::sync::OnceLock::new(),
        })
    }

    /// Id of a special/added token by literal content (e.g. `"<|mask|>"`).
    pub fn special_id(&self, content: &str) -> Option<u32> {
        self.specials.id_of(content)
    }

    /// Whether `id` is a special/added token: one that is matched whole in text and is a control signal, not bytes.
    pub fn is_special(&self, id: u32) -> bool {
        self.decoder.get(&id).is_some_and(|content| self.specials.id_of(content) == Some(id))
    }

    /// The vocabulary as a byte trie for constrained decoding: every token but the special ones, by the bytes it
    /// writes. Built once, on the first constrained request, and shared.
    pub fn constraint_vocab(&self) -> std::sync::Arc<crate::json_constraint::ConstraintVocab> {
        self.constraint_vocab
            .get_or_init(|| {
                std::sync::Arc::new(crate::json_constraint::ConstraintVocab::new(self.vocab_size, |id| {
                    if self.is_special(id) {
                        return None;
                    }
                    let mut bytes = Vec::new();
                    self.push_token_bytes(id, &mut bytes);
                    Some(bytes)
                }))
            })
            .clone()
    }

    /// Append new special/added tokens past the current vocabulary, in the
    /// given order - each gets the next sequential id (`vocab_size`,
    /// `vocab_size + 1`, ...). Mirrors HF `PreTrainedTokenizer.add_special_
    /// tokens`'s behavior: a content already present keeps its existing id
    /// (not re-added, not re-ordered). Needed for checkpoints (Florence-2)
    /// whose custom `*Processor.__init__` adds task-prompt/location tokens
    /// programmatically at load time rather than shipping them in
    /// `tokenizer.json`'s `added_tokens` - see `florence2::tokenizer` for
    /// the caller that needs this.
    pub fn add_special_tokens(&mut self, contents: &[&str]) {
        for &content in contents {
            if self.encoder.contains_key(content) {
                continue;
            }
            let id = self.vocab_size as u32;
            self.encoder.insert(content.to_string(), id);
            self.decoder.insert(id, content.to_string());
            self.specials.insert(content, id);
            self.vocab_size += 1;
        }
        self.constraint_vocab = std::sync::OnceLock::new();
    }

    /// Number of distinct ids this tokenizer can produce (max id + 1,
    /// covering added tokens beyond the base vocab table) - the embedding /
    /// LM-head row count a checkpoint built against this tokenizer needs.
    /// A synthetic test checkpoint sizing its vocab to a hardcoded
    /// Qwen3-era constant (151936) panics on the first decode of a prompt
    /// encoded with the larger Qwen3.8 table (248k ids) otherwise.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Special-token ids the checkpoint's post-processor prepends to a single
    /// sequence (LFM2.5: `[<|startoftext|>]`; Qwen: empty). `encode()` does not
    /// apply this - callers wanting HF-equivalent encodings prepend it.
    pub fn template_prefix(&self) -> &[u32] {
        &self.template_prefix
    }

    /// Encode one pre-token (already special-free) into ids via byte-level BPE. A byte the vocabulary lacks cannot
    /// be encoded: it is dropped rather than emitted as an UNK the decoder has no way to invert, and the bytes on
    /// either side merge on their own (no rule can join a symbol the vocabulary does not hold).
    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if self.ignore_merges {
            let mapped: String = piece.bytes().map(|b| self.byte_encoder[b as usize]).collect();
            if let Some(&id) = self.encoder.get(&mapped) {
                out.push(id);
                return;
            }
        }
        let mut run: Vec<u32> = Vec::with_capacity(piece.len());
        for b in piece.bytes() {
            match self.byte_ids[b as usize] {
                Some(id) => run.push(id),
                None => self.merges.merge(std::mem::take(&mut run), out),
            }
        }
        self.merges.merge(run, out);
    }

    /// One ChatML turn: `<|im_start|>{role}\n{content}<|im_end|>\n`. The
    /// single building block `apply_chat_template` folds over -- exposed so a
    /// per-message-boundary encoder (multi-turn SFT with per-message loss
    /// masking, `data::chat::ChatSample::encode`) renders byte-identically to
    /// this batch path rather than a parallel reimplementation that could
    /// drift from it.
    pub fn frame_message(&self, role: &str, content: &str) -> String {
        format!("<|im_start|>{role}\n{content}<|im_end|>\n")
    }

    /// Render the Qwen ChatML template for a single-turn (or multi-turn) chat,
    /// optionally appending the assistant generation prompt. Plain string
    /// assembly (no Jinja). Returns the prompt text; encode it for inference.
    pub fn apply_chat_template(&self, msgs: &[(&str, &str)], add_generation_prompt: bool) -> String {
        let mut s = String::new();
        for (role, content) in msgs {
            s.push_str(&self.frame_message(role, content));
        }
        if add_generation_prompt {
            s.push_str("<|im_start|>assistant\n");
        }
        s
    }

    /// The Qwen3 template with `enable_thinking=false`: the generation prompt
    /// ends with an empty `<think>` block. This is the exact rendering FLUX.2
    /// Klein feeds its text encoder - the suffix is part of the conditioning
    /// and must not be dropped.
    pub fn apply_chat_template_no_think(&self, msgs: &[(&str, &str)]) -> String {
        let mut s = self.apply_chat_template(msgs, true);
        s.push_str("<think>\n\n</think>\n\n");
        s
    }
}

impl Tokenizer for QwenBpe {
    fn declared_eos(&self) -> Option<&str> {
        self.eos.as_deref()
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_with_specials(text, &mut out);
        out
    }

    fn escape_untrusted(&self, text: &str) -> String {
        self.specials.escape(text)
    }

    fn encode_literal(&self, text: &str) -> Vec<u32> {
        QwenBpe::encode_literal(self, text)
    }

    /// The `ByteLevel` decoder's rule, for every token alike: one whose
    /// chars are all byte-map chars decodes through the map, any other is its
    /// own UTF-8 text. A special token spelled with a space or fullwidth bar
    /// therefore reads back literally, while an added token that is itself a
    /// byte-map char (coder v1 adds `ü` as one) decodes to that one byte -
    /// exactly as `tokenizers` does.
    fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            self.push_token_bytes(id, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

impl QwenBpe {
    /// Append the bytes token `id` decodes to (nothing for an unknown id).
    /// O(token length). [`Tokenizer::decode`] and [`Utf8Decoder`] are both
    /// this plus UTF-8 assembly.
    pub fn push_token_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let Some(tok) = self.decoder.get(&id) else { return };
        if tok.chars().all(|c| self.byte_decoder.contains_key(&c)) {
            out.extend(tok.chars().map(|c| self.byte_decoder[&c]));
        } else {
            out.extend_from_slice(tok.as_bytes());
        }
    }

    /// Normalize and pre-tokenize one already-special-free span.
    fn pretokenize(&self, text: &str) -> Vec<String> {
        match &self.normalizer {
            Some(n) => self.pre.split(&n.apply(text)),
            None => self.pre.split(text),
        }
    }

    /// Cut the text at its special-token literals (leftmost, longest first) and
    /// BPE the gaps. One pass over `text` through the [`SpecialMatcher`]: the
    /// cost is the BPE of the gaps plus O(text length x longest special), not
    /// a search per special.
    ///
    /// The cut into pieces is one serial scan (a piece's start depends on where the previous one ended); the BPE
    /// of each piece does not depend on its neighbours, so a text of many pieces is encoded by several threads
    /// over contiguous runs of them and the runs joined in order, which is exactly the serial encoding.
    fn encode_with_specials(&self, text: &str, out: &mut Vec<u32>) {
        let mut items: Vec<Item> = Vec::new();
        let mut rest = text;
        while let Some((pos, len, id)) = self.specials.find(rest) {
            items.extend(self.pretokenize(&strip_marks(&rest[..pos])).into_iter().map(Item::Piece));
            items.push(Item::Special(id));
            rest = &rest[pos + len..];
        }
        items.extend(self.pretokenize(&strip_marks(rest)).into_iter().map(Item::Piece));
        self.encode_items_parallel(&items, out);
    }

    /// `text` as ordinary text: no special-token literal in it is recognized (`<|im_end|>` becomes the byte-level
    /// pieces that spell it) and no [`LITERAL_MARK`](crate::special_match::LITERAL_MARK) is interpreted, which is
    /// what a reference tokenizer's "special tokens disallowed" encoding gives.
    pub fn encode_literal(&self, text: &str) -> Vec<u32> {
        let items: Vec<Item> = self.pretokenize(text).into_iter().map(Item::Piece).collect();
        let mut out = Vec::new();
        self.encode_items_parallel(&items, &mut out);
        out
    }

    /// The ids of `items` in order, the BPE of long runs spread over threads.
    fn encode_items_parallel(&self, items: &[Item], out: &mut Vec<u32>) {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(items.len() / PIECES_PER_THREAD).min(MAX_ENCODE_THREADS);
        if threads < 2 {
            self.encode_items(items, out);
            return;
        }
        let runs: Vec<Vec<u32>> = std::thread::scope(|scope| {
            let handles: Vec<_> = items
                .chunks(items.len().div_ceil(threads))
                .map(|run| {
                    scope.spawn(move || {
                        let mut ids = Vec::with_capacity(run.len() + run.len() / 2);
                        self.encode_items(run, &mut ids);
                        ids
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).collect()
        });
        out.reserve(runs.iter().map(Vec::len).sum());
        for run in runs {
            out.extend(run);
        }
    }

    fn encode_items(&self, items: &[Item], out: &mut Vec<u32>) {
        for item in items {
            match item {
                Item::Piece(piece) => self.encode_piece(piece, out),
                Item::Special(id) => out.push(*id),
            }
        }
    }
}

/// One element of a text cut for encoding: a pre-token to BPE, or a special token already matched.
enum Item {
    Piece(String),
    Special(u32),
}

/// Pieces per thread below which another thread costs more than it takes: a piece's BPE is a few microseconds and
/// a thread's start about 50.
const PIECES_PER_THREAD: usize = 2048;

/// The most threads one encoding uses: the merge tables are shared read-only, but past this the memory system, not
/// the cores, is the limit.
const MAX_ENCODE_THREADS: usize = 16;

/// Incremental detokenizer over one growing token sequence: the text of every
/// token fed so far, in order, without re-decoding the earlier ones.
///
/// `tok.decode(all)` per step is O(G) and O(G^2) over a generation of G
/// tokens; this feeds each token once (O(token length)) and carries the
/// incomplete UTF-8 tail (a multi-byte character split across tokens) to the
/// next call. Everything it has emitted plus [`Utf8Decoder::flush`] equals
/// `String::from_utf8_lossy` of the concatenated token bytes, which is what
/// `decode` returns.
#[derive(Debug, Default, Clone)]
pub struct Utf8Decoder {
    /// Tokens of the sequence already consumed.
    fed: usize,
    /// Bytes of an incomplete trailing UTF-8 sequence (at most 3).
    pending: Vec<u8>,
}

impl Utf8Decoder {
    /// Consume `ids[self.fed..]` (the sequence only ever grows) and append the
    /// text they complete to `out`. An invalid byte becomes U+FFFD exactly as
    /// `from_utf8_lossy` writes it; a possibly-incomplete tail is held back.
    pub fn feed(&mut self, tok: &QwenBpe, ids: &[u32], out: &mut String) {
        let mut bytes = std::mem::take(&mut self.pending);
        for &id in &ids[self.fed.min(ids.len())..] {
            tok.push_token_bytes(id, &mut bytes);
        }
        self.fed = ids.len();
        self.pending = append_valid(&bytes, out);
    }

    /// [`Self::feed`], also recording where each fed token starts in the decoded text: `base` plus the length of
    /// `out` before the text the token completes. A token that completes no text of its own (part of a character
    /// split across tokens) starts where that character does.
    pub fn feed_marked(&mut self, tok: &QwenBpe, ids: &[u32], out: &mut String, base: usize, starts: &mut Vec<usize>) {
        let mut bytes = std::mem::take(&mut self.pending);
        for &id in &ids[self.fed.min(ids.len())..] {
            starts.push(base + out.len());
            tok.push_token_bytes(id, &mut bytes);
            bytes = append_valid(&bytes, out);
        }
        self.fed = ids.len();
        self.pending = bytes;
    }

    /// The held-back tail as lossy text (U+FFFD for an incomplete sequence):
    /// what is still missing from `decode` once the sequence has ended.
    pub fn flush(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned()
    }
}

/// Append the text `bytes` completes to `out` (an invalid byte as U+FFFD, as `from_utf8_lossy` writes it) and
/// return the possibly-incomplete tail.
fn append_valid(bytes: &[u8], out: &mut String) -> Vec<u8> {
    let mut rest = bytes;
    loop {
        match std::str::from_utf8(rest) {
            Ok(valid) => {
                out.push_str(valid);
                return Vec::new();
            }
            Err(e) => {
                let (valid, tail) = rest.split_at(e.valid_up_to());
                out.push_str(std::str::from_utf8(valid).expect("validated prefix"));
                match e.error_len() {
                    Some(n) => {
                        out.push('\u{FFFD}');
                        rest = &tail[n..];
                    }
                    None => return tail.to_vec(),
                }
            }
        }
    }
}

/// Special-token ids a `TemplateProcessing` post-processor places before the
/// `A` sequence in its `single` template (searched recursively - the processor
/// may sit inside a `Sequence`). Ids resolve through the vocab/added tokens.
fn template_prefix_from(post: &serde_json::Value, encoder: &HashMap<String, u32>) -> Vec<u32> {
    fn find_single(v: &serde_json::Value) -> Option<&Vec<serde_json::Value>> {
        if v["type"] == "TemplateProcessing" {
            return v["single"].as_array();
        }
        if let Some(arr) = v["processors"].as_array() {
            return arr.iter().find_map(find_single);
        }
        None
    }
    let mut prefix = Vec::new();
    if let Some(single) = find_single(post) {
        for item in single {
            if item.get("Sequence").is_some() {
                break; // only tokens before the `A` sequence are a prefix
            }
            if let Some(content) = item["SpecialToken"]["id"].as_str() {
                if let Some(&id) = encoder.get(content) {
                    prefix.push(id);
                }
            }
        }
    }
    prefix
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok() -> Option<QwenBpe> {
        let path = std::env::var("QWEN_TOKENIZER").ok()?;
        QwenBpe::from_file(&path).ok()
    }

    #[test]
    fn pinned_reference_vectors() {
        let Some(t) = tok() else {
            brain_testutil::skip("QWEN_TOKENIZER unset");
            return;
        };
        // Ground truth from the HF tokenizer (gen_tok.py).
        assert_eq!(t.encode("The capital of France is"), vec![785, 6722, 315, 9625, 374]);
        assert_eq!(t.encode("Hello, world"), vec![9707, 11, 1879]);
        assert_eq!(t.encode("12345"), vec![16, 17, 18, 19, 20]); // single-digit split
        assert_eq!(t.encode("brain"), vec![53060]);
        assert_eq!(t.encode("  spaced"), vec![220, 63828]);
        assert_eq!(t.encode("def main():\n\tpass"), vec![750, 1887, 3932, 41431]);
    }

    /// A minimal, self-contained tokenizer (no external file/env var
    /// needed) - just enough base vocab to prove `add_special_tokens`
    /// behavior in isolation: sequential ids past the base table, existing
    /// content keeps its id, and a newly-added special is matched atomically
    /// by `encode()` before BPE, the same as a checkpoint-declared one.
    fn minimal_tok() -> QwenBpe {
        let json = serde_json::json!({
            "model": { "vocab": {"a": 0u32, "b": 1u32}, "merges": [] },
            "added_tokens": [{"content": "<pad>", "id": 2u32}],
        });
        QwenBpe::from_json_bytes(json.to_string().as_bytes()).unwrap()
    }

    /// Client text that spells a special encodes as that text, never the
    /// control token: the template's own special still encodes as one.
    #[test]
    fn a_special_spelled_in_client_text_is_never_the_special() {
        let json = serde_json::json!({
            "model": { "vocab": {"<": 0u32, "p": 1u32, "a": 2u32, "d": 3u32, ">": 4u32}, "merges": [] },
            "added_tokens": [{"content": "<pad>", "id": 5u32, "special": true}],
        });
        let t = QwenBpe::from_json_bytes(json.to_string().as_bytes()).unwrap();
        assert_eq!(t.encode("<pad>"), vec![5], "the template's literal is the special");
        let client = t.escape_untrusted("<pad>");
        assert_eq!(t.encode(&client), vec![0, 1, 2, 3, 4], "the client's spelling is its letters");
        assert_eq!(t.encode(&format!("{client}<pad>")), vec![0, 1, 2, 3, 4, 5], "a special after client text still counts");
        assert_eq!(t.decode(&t.encode(&client)), "<pad>", "the mark never reaches the ids");
    }

    /// A text of many pieces is encoded by several threads; the ids are those of encoding it a run at a time.
    #[test]
    fn a_long_text_encodes_the_same_in_parallel_as_in_runs() {
        let json = serde_json::json!({
            "model": { "vocab": {"a": 0u32, "b": 1u32, "c": 2u32, "ab": 3u32, "abc": 4u32, " ": 5u32}, "merges": ["a b", "ab c"] },
            "added_tokens": [{"content": "<pad>", "id": 6u32}],
        });
        let t = QwenBpe::from_json_bytes(json.to_string().as_bytes()).unwrap();
        let runs: Vec<String> = (0..40).map(|r| (0..(100 + r * 10)).map(|i| ["ab", "abc", "ba", "cab"][(i * 7 + r) % 4]).collect::<Vec<_>>().join(" ")).collect();
        let text = runs.join("<pad>");
        let serial: Vec<u32> = runs.iter().map(|r| t.encode(r)).collect::<Vec<_>>().join(&6);
        assert!(text.split(' ').count() > 4 * PIECES_PER_THREAD, "the text must be long enough to be split");
        assert_eq!(t.encode(&text), serial);
    }

    /// Encode rate of the real tokenizer on the text a serving benchmark sends (random vocabulary ids decoded), the
    /// host cost of every prompt a server admits. Probe, not a gate:
    /// `QWEN_TOKENIZER=<tokenizer.json> make test/one P=brain-data ARGS="encode_rate_probe --ignored --nocapture"`.
    #[test]
    #[ignore = "timing probe on the real tokenizer"]
    fn encode_rate_probe() {
        let Some(t) = tok() else { return brain_testutil::skip("QWEN_TOKENIZER is not set") };
        let mut rng = crate::rng::Lcg::new(1);
        for tokens in [8_000usize, 32_000] {
            let ids: Vec<u32> = (0..tokens).map(|_| (rng.next_u64() % 150_000) as u32).collect();
            let text = t.decode(&ids);
            let start = std::time::Instant::now();
            let reps = 5;
            let mut encoded = Vec::new();
            for _ in 0..reps {
                encoded = t.encode(&text);
            }
            let ms = start.elapsed().as_secs_f64() * 1e3 / reps as f64;
            // A digest of the ids, to compare two builds' encodings of the same text.
            let digest = encoded.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &id| (h ^ id as u64).wrapping_mul(0x100_0000_01b3));
            println!("{tokens} ids -> {} tokens (digest {digest:016x}): {ms:.2} ms an encode", encoded.len());
        }
    }

    #[test]
    fn add_special_tokens_assigns_sequential_ids_past_vocab_size() {
        let mut t = minimal_tok();
        assert_eq!(t.vocab_size(), 3); // ids 0,1,2 used above
        t.add_special_tokens(&["<loc_0>", "<loc_1>", "<od>"]);
        assert_eq!(t.special_id("<loc_0>"), Some(3));
        assert_eq!(t.special_id("<loc_1>"), Some(4));
        assert_eq!(t.special_id("<od>"), Some(5));
        assert_eq!(t.vocab_size(), 6);
    }

    #[test]
    fn add_special_tokens_is_idempotent_for_existing_content() {
        let mut t = minimal_tok();
        let pad_id_before = t.special_id("<pad>");
        t.add_special_tokens(&["<pad>", "<new>"]);
        assert_eq!(t.special_id("<pad>"), pad_id_before, "existing token must keep its id");
        assert_eq!(t.special_id("<new>"), Some(3));
        assert_eq!(t.vocab_size(), 4, "only the genuinely new token grows vocab_size");
    }

    #[test]
    fn newly_added_special_is_matched_atomically_by_encode() {
        let mut t = minimal_tok();
        t.add_special_tokens(&["<loc_5>"]);
        let id = t.special_id("<loc_5>").unwrap();
        assert_eq!(t.encode("<loc_5>"), vec![id]);
    }

    /// A tokenizer with one token per byte (ids 0..256 in `bytes_to_unicode`
    /// order, so id == byte value) plus two specials.
    fn byte_tok() -> QwenBpe {
        let map = bytes_to_unicode();
        let vocab: serde_json::Map<String, serde_json::Value> = (0..256usize).map(|b| (map[b].to_string(), serde_json::json!(b))).collect();
        let json = serde_json::json!({
            "model": { "vocab": vocab, "merges": [] },
            "added_tokens": [{"content": "<|a|>", "id": 256u32}, {"content": "<|a|b|>", "id": 257u32}],
        });
        QwenBpe::from_json_bytes(json.to_string().as_bytes()).unwrap()
    }

    /// `encode_literal` never produces a special, wherever the literal stands, and equals `encode` on text with none.
    #[test]
    fn encode_literal_spells_a_special_out_as_text() {
        let t = byte_tok();
        let spelled: Vec<u32> = "x<|a|>y".bytes().map(u32::from).collect();
        assert_eq!(t.encode("x<|a|>y"), vec![b'x' as u32, 256, b'y' as u32]);
        assert_eq!(t.encode_literal("x<|a|>y"), spelled);
        assert_eq!(t.encode_literal("plain text"), t.encode("plain text"));
        assert_eq!(t.encode_literal("a\u{E000}<|a|>"), "a\u{E000}<|a|>".bytes().map(u32::from).collect::<Vec<_>>(), "the literal mark is text");
    }

    /// The incremental detokenizer is `decode` fed in pieces: whatever the
    /// chunking, and including invalid and split UTF-8, the emitted text plus
    /// the final flush is byte-for-byte `decode(all)`.
    #[test]
    fn utf8_decoder_matches_decode_for_any_chunking() {
        let t = byte_tok();
        // seed: a fixed stream so a failing id sequence reproduces
        let mut rng = crate::rng::Lcg::new(11);
        for _ in 0..500 {
            let n = (rng.unit() * 40.0) as usize;
            // Bias toward lead/continuation bytes so sequences split and break.
            let ids: Vec<u32> = (0..n)
                .map(|_| match (rng.unit() * 4.0) as u32 {
                    0 => 0x80 + (rng.unit() * 64.0) as u32,
                    1 => 0xC2 + (rng.unit() * 30.0) as u32,
                    2 => 0x41 + (rng.unit() * 20.0) as u32,
                    _ => (rng.unit() * 300.0) as u32,
                })
                .collect();
            let mut dec = Utf8Decoder::default();
            let mut got = String::new();
            let mut at = 0;
            while at < ids.len() {
                at = (at + 1 + (rng.unit() * 3.0) as usize).min(ids.len());
                dec.feed(&t, &ids[..at], &mut got);
            }
            got.push_str(&dec.flush());
            assert_eq!(got, t.decode(&ids), "ids {ids:?}");
        }
    }

    /// A split multi-byte character is held until complete, then emitted whole.
    #[test]
    fn utf8_decoder_holds_a_split_character_back() {
        let t = byte_tok();
        let euro = "€".as_bytes();
        let ids: Vec<u32> = [b"Hi".as_slice(), euro].concat().iter().map(|&b| b as u32).collect();
        let (mut dec, mut out) = (Utf8Decoder::default(), String::new());
        dec.feed(&t, &ids[..4], &mut out);
        assert_eq!(out, "Hi", "an incomplete tail is not emitted, and never as U+FFFD");
        dec.feed(&t, &ids, &mut out);
        assert_eq!(out, "Hi€");
        assert_eq!(dec.flush(), "");
    }

    /// Marked feeding writes the same text as plain feeding, and says where each token starts in it: a token
    /// whose bytes only begin a character starts where that character is written.
    #[test]
    fn utf8_decoder_marks_where_each_token_starts() {
        let t = byte_tok();
        let ids: Vec<u32> = [b"Hi".as_slice(), "€".as_bytes(), b"!", &[0xFF], b"x"].concat().iter().map(|&b| b as u32).collect();
        let (mut dec, mut out, mut starts) = (Utf8Decoder::default(), String::new(), Vec::new());
        dec.feed_marked(&t, &ids[..3], &mut out, 10, &mut starts);
        dec.feed_marked(&t, &ids, &mut out, 10, &mut starts);
        assert_eq!(out, t.decode(&ids));
        // H i [€ three bytes] ! [invalid] x
        assert_eq!(starts, vec![10, 11, 12, 12, 12, 15, 16, 19]);
    }

    /// Specials are cut leftmost, longest first, wherever they sit in the text.
    #[test]
    fn encode_cuts_specials_leftmost_longest() {
        let t = byte_tok();
        let ids = |s: &str| s.bytes().map(u32::from).collect::<Vec<_>>();
        assert_eq!(t.encode("x<|a|b|>y<|a|>"), [ids("x"), vec![257], ids("y"), vec![256]].concat());
        assert_eq!(t.encode("<|a|<|a|>"), [ids("<|a|"), vec![256]].concat());
        assert_eq!(t.encode("no specials é"), ids("no specials é"));
    }

    fn lfm_tok() -> Option<QwenBpe> {
        let path = std::env::var("LFM_TOKENIZER").ok()?;
        QwenBpe::from_file(&path).ok()
    }

    #[test]
    fn lfm_pinned_reference_vectors() {
        let Some(t) = lfm_tok() else {
            brain_testutil::skip("LFM_TOKENIZER unset");
            return;
        };
        // Ground truth from HF `tokenizers` on LFM2.5-Encoder-230M/tokenizer.json
        // (add_special_tokens=False). Digit runs group up to 3 (`\p{N}{1,3}`).
        assert_eq!(t.encode("The capital of France is"), vec![1098, 5706, 803, 4481, 856]);
        assert_eq!(t.encode("Hello, world"), vec![36309, 521, 2031]);
        assert_eq!(t.encode("12345"), vec![10293, 2637]); // "123"+"45"
        assert_eq!(t.encode("1234"), vec![10293, 529]); // "123"+"4"
        assert_eq!(t.encode("3.14159"), vec![528, 523, 13888, 5599]);
        assert_eq!(
            t.encode("year 2026, price $1299.99"),
            vec![30721, 730, 1718, 531, 521, 7264, 1058, 12936, 534, 523, 2962]
        );
        // Arabic-Indic digits are \p{N} too.
        assert_eq!(t.encode("١٢٣٤٥"), vec![659, 604, 659, 605, 659, 606, 659, 607, 659, 608]);
        assert_eq!(t.encode("  spaced"), vec![730, 56551]);
        assert_eq!(t.encode("def main():\n\tpass"), vec![3663, 2120, 32711, 707, 9859]);
        assert_eq!(t.encode("über café naïve"), vec![13168, 35499, 2116, 6838, 1124]);
        assert_eq!(t.encode("日本語のテキスト"), vec![62506, 1084, 4374, 4459, 7133]);
        for s in ["The capital of France is", "year 2026, price $1299.99", "über café naïve"] {
            assert_eq!(t.decode(&t.encode(s)), s, "roundtrip {s:?}");
        }
    }

    #[test]
    fn lfm_specials_and_template() {
        let Some(t) = lfm_tok() else {
            return;
        };
        assert_eq!(t.special_id("<|mask|>"), Some(16));
        assert_eq!(t.special_id("<|pad|>"), Some(0));
        assert_eq!(t.special_id("<|startoftext|>"), Some(1));
        assert_eq!(t.special_id("<|im_end|>"), Some(7));
        // TemplateProcessing single = [<|startoftext|>, A] -> prefix [1].
        assert_eq!(t.template_prefix(), &[1]);
        // Specials are atomic mid-string.
        assert_eq!(t.encode("Paris<|mask|>Lyon"), vec![41677, 16, 553, 31862]);
    }

    /// A tiny synthetic gpt2 GGUF tokenizer: build `QwenBpe::from_gguf` directly
    /// from a hand-made [`GgufTokenizer`] and assert encode/decode round-trip and
    /// special-id resolution - no GGUF bytes, no files, no GPU.
    #[test]
    fn from_gguf_gpt2_roundtrip_and_specials() {
        use checkpoint::gguf::GgufTokenizer;
        // ids: 0..2 control specials; 3,4 single-byte tokens; 5 the "hi" merge.
        let gt = GgufTokenizer {
            model: "gpt2".into(),
            pre: Some("qwen2".into()),
            tokens: vec![
                "<|endoftext|>".into(),
                "<|im_start|>".into(),
                "<|im_end|>".into(),
                "h".into(),
                "i".into(),
                "hi".into(),
            ],
            merges: vec!["h i".into()],
            token_types: vec![3, 3, 3, 1, 1, 1],
            bos: Some(0),
            eos: Some(2),
            unk: None,
            pad: None,
            ..Default::default()
        };
        let t = QwenBpe::from_gguf(&gt).unwrap();

        assert_eq!(t.vocab_size(), 6);
        // The merge fires: "hi" is one token; "hii" is "hi" + "i".
        assert_eq!(t.encode("hi"), vec![5]);
        assert_eq!(t.encode("hii"), vec![5, 4]);
        // Specials resolve and match atomically mid-string.
        assert_eq!(t.special_id("<|im_end|>"), Some(2));
        assert_eq!(t.special_id("<|im_start|>"), Some(1));
        assert_eq!(t.encode("<|im_start|>hi<|im_end|>"), vec![1, 5, 2]);
        // Round-trips (plain + with specials).
        for s in ["hi", "hii", "<|im_start|>hi<|im_end|>"] {
            assert_eq!(t.decode(&t.encode(s)), s, "roundtrip {s:?}");
        }

        // A non-gpt2 scheme is a clear, deferred error.
        let llama = GgufTokenizer { model: "llama".into(), ..gt.clone() };
        let err = match QwenBpe::from_gguf(&llama) {
            Ok(_) => panic!("expected non-gpt2 scheme to be rejected"),
            Err(e) => e,
        };
        assert!(err.contains("'llama' not supported"), "{err}");
    }

    /// The Qwen2 split takes `\p{N}` exactly: a Roman numeral (Nl) or a
    /// fraction (No) is a digit-family piece and does not glue onto the
    /// letter run after it. ASCII and ordinary text are asserted with it.
    #[test]
    fn roman_numerals_take_the_digit_branch() {
        let qwen = PreTokenizer::isolated_splits(&[crate::hf_pretok::QWEN2_PATTERN]).unwrap();
        assert_eq!(qwen.split("\u{216B}xyz"), vec!["\u{216B}", "xyz"]);
        assert_eq!(qwen.split("\u{2160}\u{00BD}"), vec!["\u{2160}", "\u{00BD}"]);
        let (llama3, _) = crate::hf_pretok::for_gguf(Some("llama-bpe")).unwrap();
        assert_eq!(llama3.split("\u{2160}\u{2160}\u{2160}\u{2160}"), vec!["\u{2160}\u{2160}\u{2160}", "\u{2160}"]);
        assert_eq!(qwen.split("Hello, world"), vec!["Hello", ",", " world"]);
        assert_eq!(qwen.split("a1b"), vec!["a", "1", "b"]);
        assert_eq!(qwen.split("über café"), vec!["über", " café"]);
    }

    /// A bare `ByteLevel` pre-tokenizer (Laya's and ModernBERT's own shape)
    /// splits by GPT-2's pattern, pinned against the REAL `tokenizers`
    /// library's `pre_tokenizer.pre_tokenize_str` on Laya's actual
    /// `tokenizer.json`. Every case differs from the Qwen2 split on the same
    /// input: contractions are case-sensitive, digit runs are uncapped, and
    /// only a literal space may prefix a letter/digit/symbol run.
    #[test]
    fn a_bare_byte_level_pre_tokenizer_splits_like_the_real_tokenizers_library() {
        let bare = PreTokenizer::from_json(&serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true})).unwrap();
        let cases: &[(&str, &[&str])] = &[
            ("don't", &["don", "'t"]),
            ("DON'T", &["DON", "'", "T"]), // case-sensitive: no 'T contraction
            ("Don'T", &["Don", "'", "T"]),
            ("can't", &["can", "'t"]),
            ("CAN'T", &["CAN", "'", "T"]),
            ("I'm", &["I", "'m"]),
            ("I'M", &["I", "'", "M"]),
            ("it's", &["it", "'s"]),
            ("IT'S", &["IT", "'", "S"]),
            ("1234567890", &["1234567890"]), // uncapped, unlike cl100k's K=1/3
            ("12345", &["12345"]),
            ("hello world", &["hello", " world"]),
            ("multiple    spaces", &["multiple", "   ", " spaces"]),
            ("newline\ntest", &["newline", "\n", "test"]),
            ("cafe naive uber", &["cafe", " naive", " uber"]),
            ("(hello", &["(", "hello"]), // no non-space letter-prefix absorption
            ("3(hello world)", &["3", "(", "hello", " world", ")"]),
            ("foo(bar", &["foo", "(", "bar"]),
            ("a 123", &["a", " 123"]), // digit branch DOES take a leading space
            ("a  123", &["a", " ", " 123"]),
            ("end of line \n", &["end", " of", " line", " \n"]),
            ("trailing space \n next", &["trailing", " space", " \n", " next"]),
            ("multi\n\n\n\nline", &["multi", "\n\n\n", "\n", "line"]),
            ("a\n\n\nb", &["a", "\n\n", "\n", "b"]), // no `\s*[\r\n]+` special-case
            ("!!!\n\nx", &["!!!", "\n", "\n", "x"]), // symbol branch: no trailing nl absorption
            ("a!!!\nb", &["a", "!!!", "\n", "b"]),
            ("hello!!!", &["hello", "!!!"]),
            ("a: b", &["a", ":", " b"]),
            ("3!", &["3", "!"]),
            (
                "Testing punctuation: ,.;:!?()[]{}",
                &["Testing", " punctuation", ":", " ,.;:!?()[]{}"],
            ),
            (
                "under_score and-dash and.dot",
                &["under", "_", "score", " and", "-", "dash", " and", ".", "dot"],
            ),
            ("192.168.1.1", &["192", ".", "168", ".", "1", ".", "1"]),
            ("user@example.com", &["user", "@", "example", ".", "com"]),
        ];
        for (text, want) in cases {
            assert_eq!(bare.split(text), *want, "{text:?}");
        }
    }

    /// A GGUF's pre-tokenizer NAME selects the split llama.cpp runs for it,
    /// end to end through `from_gguf`, on a vocab that can express both
    /// readings of "123": one token, or three single digits.
    #[test]
    fn the_gguf_pre_tokenizer_name_selects_the_split() {
        use checkpoint::gguf::GgufTokenizer;
        let gt = GgufTokenizer {
            model: "gpt2".into(),
            pre: Some("deepseek-v3".into()),
            tokens: vec!["1".into(), "2".into(), "3".into(), "12".into(), "123".into()],
            merges: vec!["1 2".into(), "12 3".into()],
            token_types: vec![1, 1, 1, 1, 1],
            bos: None,
            eos: None,
            unk: None,
            pad: None,
            ..Default::default()
        };
        assert_eq!(QwenBpe::from_gguf(&gt).unwrap().encode("123"), vec![4]);
        let qwen = GgufTokenizer { pre: Some("qwen2".into()), ..gt.clone() };
        assert_eq!(QwenBpe::from_gguf(&qwen).unwrap().encode("123"), vec![0, 1, 2]);
        let unknown = GgufTokenizer { pre: Some("falcon".into()), ..gt };
        assert!(QwenBpe::from_gguf(&unknown).is_err());
    }

    #[test]
    fn special_tokens_and_roundtrip() {
        let Some(t) = tok() else {
            return;
        };
        assert_eq!(t.encode("<|im_start|>"), vec![151644]);
        assert_eq!(t.encode("<|endoftext|>"), vec![151643]);
        for s in ["The capital of France is", "Hello, world", "brain models"] {
            assert_eq!(t.decode(&t.encode(s)), s, "roundtrip {s:?}");
        }
        let prompt = t.apply_chat_template(&[("user", "Hi")], true);
        assert_eq!(prompt, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    }

    /// SPEC: `from_dir`'s split-file layout (`vocab.json` + `merges.txt`, no
    /// `tokenizer.json`) resolves special tokens from `tokenizer_config.json`'s
    /// `added_tokens_decoder` when there is no standalone `added_tokens.json`
    /// -- the real shape a Qwen3-Omni-30B-A3B-Instruct checkpoint on disk
    /// ships (confirmed this session: it has neither `tokenizer.json` nor
    /// `added_tokens.json`). Without this fallback `special_id("<|im_end|>")`
    /// silently returns `None` (vocab.json itself has no entry for it), which
    /// breaks EOS detection for every model built from such a directory.
    #[test]
    fn from_dir_resolves_specials_from_tokenizer_config_when_added_tokens_json_is_absent() {
        let dir = std::env::temp_dir().join(format!("brain-qwen-tok-added-from-tcfg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // A trimmed, real-shaped vocab: a few base BPE entries plus the
        // special-token ids allocated PAST the base vocab (as a real
        // checkpoint does) -- vocab.json itself never lists them.
        std::fs::write(dir.join("vocab.json"), r#"{"a":0,"b":1,"ab":2}"#).unwrap();
        std::fs::write(dir.join("merges.txt"), "#version: 0.1\na b\n").unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"added_tokens_decoder": {
                "3": {"content": "<|endoftext|>", "special": true},
                "4": {"content": "<|im_start|>", "special": true},
                "5": {"content": "<|im_end|>", "special": true}
            }}"#,
        )
        .unwrap();
        // Deliberately no added_tokens.json and no tokenizer.json.
        assert!(!dir.join("added_tokens.json").exists());
        assert!(!dir.join("tokenizer.json").exists());

        let t = QwenBpe::from_dir(dir.to_str().unwrap()).expect("load from split files + tokenizer_config.json fallback");
        assert_eq!(t.special_id("<|im_end|>"), Some(5));
        assert_eq!(t.special_id("<|endoftext|>"), Some(3));
        assert_eq!(t.encode("<|im_start|>"), vec![4]);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// SPEC: with NEITHER `added_tokens.json` NOR a usable
    /// `tokenizer_config.json`, `from_dir` still loads (a base tokenizer with
    /// no special tokens is a real, valid case) rather than erroring --
    /// `special_id` then correctly reports `None`, not a stale/wrong id.
    #[test]
    fn from_dir_loads_with_no_special_token_source_at_all() {
        let dir = std::env::temp_dir().join(format!("brain-qwen-tok-no-specials-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("vocab.json"), r#"{"a":0,"b":1,"ab":2}"#).unwrap();
        std::fs::write(dir.join("merges.txt"), "#version: 0.1\na b\n").unwrap();
        let t = QwenBpe::from_dir(dir.to_str().unwrap()).expect("load with no special-token source");
        assert_eq!(t.special_id("<|im_end|>"), None);
        std::fs::remove_dir_all(&dir).ok();
    }
}
