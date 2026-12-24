// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for feeding language-model pretraining and its measurements from raw text
// corpora for its clients. If your team needs expertise in building text corpora for foundation-model training then
// you can procure our services by sending an email to info@swedishembedded.com.

//! Reading a JSONL text corpus, shared by the pipelines that take one (pretraining, document utility, mechanistic
//! probing): a leaf, so none of them depends on another for it.

use std::path::Path;

use crate::{Error, Result};

/// The documents of the JSONL corpus at `path`, at most `max_bytes` of text when bounded (the document that crosses
/// the bound is the last one read). A malformed line is refused naming it; an empty corpus is refused.
pub(crate) fn read_text_corpus(path: &Path, max_bytes: Option<u64>) -> Result<Vec<String>> {
    use std::io::BufRead;
    let file = std::fs::File::open(path).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))?;
    let (mut docs, mut bytes) = (Vec::new(), 0u64);
    for (at, line) in std::io::BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| Error::Backend(format!("{}: line {}: {e}", path.display(), at + 1)))?;
        if line.trim().is_empty() {
            continue;
        }
        let text = data::text_record::parse_line(&line).map_err(|e| Error::Backend(format!("{}: line {}: {e}", path.display(), at + 1)))?;
        bytes += text.len() as u64;
        docs.push(text);
        if max_bytes.is_some_and(|max| bytes >= max) {
            break;
        }
    }
    if docs.is_empty() {
        return Err(Error::Backend(format!("{}: holds no documents", path.display())));
    }
    Ok(docs)
}
