// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Tokenizers. `u32` token ids throughout (small char/GPT-2 vocabs fit in the
//! low 16 bits; large BPE vocabs such as Qwen's 151936 need the full `u32`).
//!
//! - [`CharTokenizer`] — character-level, vocabulary built from a corpus
//!   (sorted unique chars), as in nanogpt's `create_char_level_encoding`.
//! - The GPT-2 byte-pair tokenizer lives in [`crate::bpe`] and also implements
//!   [`Tokenizer`]; the Qwen byte-pair tokenizer lives in
//!   [`crate::qwen_tokenizer`].

/// A reversible text tokenizer.
pub trait Tokenizer {
    /// Encode text to token ids.
    fn encode(&self, text: &str) -> Vec<u32>;
    /// Decode token ids back to text.
    fn decode(&self, ids: &[u32]) -> String;
    /// Number of distinct tokens.
    fn vocab_size(&self) -> usize;
    /// The end-of-sequence token the checkpoint this tokenizer was read from declares (`tokenizer_config.json`'s
    /// `eos_token`), when it declares one: what a document ends with in a vocabulary that has no
    /// [`crate::text_record::DEFAULT_SEPARATOR`].
    fn declared_eos(&self) -> Option<&str> {
        None
    }
    /// `text` a client wrote, made safe to put into a prompt this tokenizer
    /// encodes: a special-token literal in it ([`crate::special_match::LITERAL_MARK`])
    /// encodes as the text it spells, never as the control token, so a client
    /// cannot open a turn, close one, or forge a tool call or a media
    /// placeholder by typing it. Every model renders client text through
    /// this; a tokenizer without specials returns it unchanged.
    fn escape_untrusted(&self, text: &str) -> String {
        text.to_string()
    }
    /// `text` as ordinary text: no special-token literal in it is recognized, so it encodes to the tokens that spell
    /// it. What a protocol that tokenizes its own delimiters apart from client text encodes the client text with.
    fn encode_literal(&self, text: &str) -> Vec<u32> {
        self.encode(&self.escape_untrusted(text))
    }
}

/// Character-level tokenizer: each distinct `char` is one token.
#[derive(Clone, Debug)]
pub struct CharTokenizer {
    itos: Vec<char>,
    stoi: std::collections::HashMap<char, u32>,
}

impl CharTokenizer {
    /// Build a tokenizer from a corpus: the vocabulary is the sorted set of
    /// distinct characters (deterministic, matching nanogpt).
    pub fn from_corpus(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        chars.sort_unstable();
        Self::from_itos(chars)
    }

    /// Build from an explicit id->char table (e.g. loaded from `meta.json`).
    pub fn from_itos(itos: Vec<char>) -> Self {
        let stoi = itos
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i as u32))
            .collect();
        CharTokenizer { itos, stoi }
    }

    /// id -> char table.
    pub fn itos(&self) -> &[char] {
        &self.itos
    }

    /// Token id for a single character, if in-vocabulary.
    pub fn token_of(&self, c: char) -> Option<u32> {
        self.stoi.get(&c).copied()
    }
}

impl Tokenizer for CharTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        text.chars().filter_map(|c| self.stoi.get(&c).copied()).collect()
    }

    fn decode(&self, ids: &[u32]) -> String {
        ids.iter()
            .filter_map(|&i| self.itos.get(i as usize).copied())
            .collect()
    }

    fn vocab_size(&self) -> usize {
        self.itos.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_roundtrip_and_sorted_vocab() {
        let tok = CharTokenizer::from_corpus("banana=cab\n");
        // sorted unique: '\n','=','a','b','c','n'
        assert_eq!(tok.vocab_size(), 6);
        assert_eq!(tok.itos()[0], '\n');
        let s = "cabana\n";
        assert_eq!(tok.decode(&tok.encode(s)), s);
    }
}
