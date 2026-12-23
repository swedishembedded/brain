// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements continued pretraining of language models on an
// organisation's own documents, for its clients. If your team needs expertise in
// raw-text training data and tokenization, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Raw-text records: `{"text": "...", "domain"?: "...", "metadata"?: {...}}`, one document a line. The domain is the
//! corpus domain a document belongs to (a mixture weighs domains, a score is reported per domain); a record without
//! one is in [`DEFAULT_DOMAIN`].
//!
//! A document trains as the base's tokenizer encodes it followed by a separator
//! token, every position supervised, no chat template and no turn. That is how the
//! `pretrain` job reads its corpus ([`encode_documents`]) and how the supervised
//! fine-tuning jobs read a dataset of such records
//! ([`crate::chat::ChatSample::document`]), so one document has one encoding
//! whichever job trains it.

use crate::tokenizer::Tokenizer;

/// The separator a document is followed by unless a job names another.
pub const DEFAULT_SEPARATOR: &str = crate::bytebpe::END_OF_TEXT;

/// The domain of a record that names none.
pub const DEFAULT_DOMAIN: &str = "text";

/// One raw-text record: its document and the domain it belongs to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextRecord {
    pub text: String,
    /// The record's `domain`, or [`DEFAULT_DOMAIN`].
    pub domain: String,
}

/// The wire shape of one record.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    text: String,
    #[serde(default)]
    domain: Option<String>,
    /// Carried and never read, as a `generic-messages-v2` record's is: where the document came from.
    #[allow(dead_code)]
    #[serde(default)]
    metadata: serde_json::Value,
}

/// Whether the dataset line is a raw-text record, by its `text` key; a line that
/// is not JSON is not one (the reader that takes it names the fault).
#[must_use]
pub fn is_text_line(line: &str) -> bool {
    #[derive(serde::Deserialize)]
    struct Peek {
        text: Option<serde::de::IgnoredAny>,
    }
    serde_json::from_str::<Peek>(line).is_ok_and(|p| p.text.is_some())
}

/// The document of the record `line`.
///
/// # Errors
/// The record is not one [`parse_record`] reads.
pub fn parse_line(line: &str) -> Result<String, String> {
    parse_record(line).map(|r| r.text)
}

/// The record `line`: its document and domain.
///
/// # Errors
/// The line is not `{"text": <string>}` (with an optional `domain` and `metadata`) alone, or its domain is not a name
/// a token corpus can declare ([`crate::token_shard::check_domain_name`]).
pub fn parse_record(line: &str) -> Result<TextRecord, String> {
    let wire: Wire = serde_json::from_str(line).map_err(|e| format!("not a {{\"text\": ...}} document: {e}"))?;
    let domain = match wire.domain {
        Some(named) => {
            crate::token_shard::check_domain_name(&named).map_err(|why| format!("domain {why}"))?;
            named
        }
        None => DEFAULT_DOMAIN.to_string(),
    };
    Ok(TextRecord { text: wire.text, domain })
}

/// The token stream of `docs`: each document encoded and followed by `separator`
/// (whose id in the vocabulary is `separator_id`).
///
/// The documents joined by the separator's literal are one text the tokenizer cuts
/// at that special token again (specials match whole, and a cut ends a pre-token),
/// so its encoding is each document's followed by the separator; one text of many
/// pieces is encoded by all the cores, a document at a time by one.
#[must_use]
pub fn encode_documents(tok: &dyn Tokenizer, docs: &[String], separator: &str, separator_id: u32) -> Vec<u32> {
    let mut ids = tok.encode(&docs.join(separator));
    ids.push(separator_id);
    ids
}

/// The id the vocabulary gives `separator`, when it is one token.
#[must_use]
pub fn separator_id(tok: &dyn Tokenizer, separator: &str) -> Option<u32> {
    match tok.encode(separator).as_slice() {
        [id] => Some(*id),
        _ => None,
    }
}

/// The separator a document ends with in the vocabulary of `tok` and its id: [`DEFAULT_SEPARATOR`] when the
/// vocabulary has it as one token, else the end of sequence the tokenizer declares.
///
/// # Errors
/// The vocabulary has neither as a single token.
pub fn document_separator(tok: &dyn Tokenizer) -> Result<(String, u32), String> {
    if let Some(id) = separator_id(tok, DEFAULT_SEPARATOR) {
        return Ok((DEFAULT_SEPARATOR.to_string(), id));
    }
    if let Some((eos, id)) = tok.declared_eos().and_then(|eos| Some((eos, separator_id(tok, eos)?))) {
        return Ok((eos.to_string(), id));
    }
    Err(format!("the vocabulary has no special token {DEFAULT_SEPARATOR:?} and declares no eos token to end a text record with"))
}

/// One document as a job trains it: [`encode_documents`] of it alone under [`document_separator`].
///
/// # Errors
/// [`document_separator`] finds none.
pub fn encode_document(tok: &dyn Tokenizer, text: &str) -> Result<Vec<u32>, String> {
    let (separator, id) = document_separator(tok)?;
    Ok(encode_documents(tok, &[text.to_string()], &separator, id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_names_its_domain_or_falls_in_the_default_and_a_bad_domain_is_refused() {
        assert_eq!(parse_record(r#"{"text": "a", "domain": "code"}"#).unwrap(), TextRecord { text: "a".into(), domain: "code".into() });
        assert_eq!(parse_record(r#"{"text": "a"}"#).unwrap().domain, DEFAULT_DOMAIN);
        assert!(parse_record(r#"{"text": "a", "domain": ""}"#).unwrap_err().contains("domain"));
        assert!(parse_record(r#"{"text": "a", "source": "x"}"#).unwrap_err().contains("unknown field"));
    }
}
