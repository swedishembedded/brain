// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for training chat models on the exact protocol they were released with
// for its clients. If your team needs expertise in loss masking and chat-protocol porting then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The release's encoder as the SDK's record encoder: a training record's ids and loss mask are those of
//! [`super::encode`] and [`super::to_tokens_and_mask`], the segments the reference's own labels come from.
//!
//! The reference supervises every assistant turn (its reasoning, content, calls and closing `<|im_end|>`) and
//! nothing else. A record's `train` flags select among the assistant turns: an unsupervised assistant turn is
//! masked, and a flag on any other role is refused, because the protocol has no such supervision.

use std::path::Path;
use std::sync::Arc;

use data::chat_template::{ChatTemplate, ConversationEncoder};
use data::qwen_tokenizer::QwenBpe;
use data::tokenizer::Tokenizer;

use super::{encode, open_tokenizer, parse_messages, parse_tools, to_tokens, to_tokens_and_mask, EncodeOptions, Message, Role};

/// Encodes training records in the release's protocol ([`ConversationEncoder`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct RecordEncoder;

/// The part of a wire message the encoder reads beyond the protocol's own fields.
#[derive(serde::Deserialize)]
struct Supervision {
    #[serde(default)]
    train: bool,
}

impl ConversationEncoder for RecordEncoder {
    fn encode(&self, tok: &dyn Tokenizer, messages: &str, tools: &str) -> Result<(Vec<u32>, Vec<bool>), String> {
        let parsed = parse_messages(messages).map_err(|e| e.to_string())?;
        let tools = parse_tools(tools).map_err(|e| e.to_string())?;
        let train: Vec<Supervision> = serde_json::from_str(messages).map_err(|e| format!("messages: {e}"))?;
        let options = EncodeOptions::default();
        for (at, (message, flag)) in parsed.iter().zip(&train).enumerate() {
            if flag.train && message.role != Role::Assistant {
                return Err(format!("messages[{at}]: the Qwen4 chat encoding supervises assistant turns only; \"train\" is set on a non-assistant message"));
            }
        }
        let full = to_tokens_and_mask(tok, &encode(&parsed, &tools, &options).map_err(|e| e.to_string())?);
        let (ids, mut mask) = (full.ids, full.trainable);
        for (at, _) in parsed.iter().enumerate().filter(|(at, m)| m.role == Role::Assistant && !train[*at].train) {
            let through = |end: usize| -> Result<Vec<u32>, String> {
                let prefix: &[Message] = &parsed[..end];
                Ok(to_tokens(tok, &encode(prefix, &tools, &options).map_err(|e| e.to_string())?))
            };
            let (before, after) = (through(at)?, through(at + 1)?);
            if !ids.starts_with(&after) {
                return Err(format!("messages[{at}]: an unsupervised assistant turn does not end at a stable token boundary of the conversation, so it cannot be masked"));
            }
            mask[before.len()..after.len()].fill(false);
        }
        Ok((ids, mask))
    }
}

/// The vocabulary and the chat template of a Qwen4 model directory, the template carrying [`RecordEncoder`]. The
/// template is the release's Jinja file, beside the directory's `tokenizer_config.json` or, as the release ships it,
/// in `tokenizer-compat/`; it answers everything but the encoding of a training record. A directory with no
/// `config.json` holding a GGUF text model ([`crate::gguf::text_model_in`]) gives the vocabulary and template embedded
/// in that file.
///
/// # Errors
/// The directory holds no vocabulary or no chat template.
pub fn open_chat_protocol(dir: &Path) -> Result<(QwenBpe, ChatTemplate), String> {
    let name = dir.to_str().ok_or_else(|| format!("{}: not a UTF-8 path", dir.display()))?;
    if !dir.join("config.json").is_file() {
        if let Some(file) = crate::gguf::text_model_in(dir).map_err(|e| e.to_string())? {
            let mg = checkpoint::gguf::MmapGguf::open(&file.to_string_lossy()).map_err(|e| format!("{}: {e}", file.display()))?;
            let embedded = mg.tokenizer().ok_or_else(|| format!("{}: the file carries no embedded tokenizer (tokenizer.ggml.*)", file.display()))?;
            let template = ChatTemplate::from_gguf(&embedded).map_err(|e| format!("{}: {e}", file.display()))?;
            return Ok((QwenBpe::from_gguf(&embedded)?, template.with_encoder(Arc::new(RecordEncoder))));
        }
    }
    let tok = open_tokenizer(name)?;
    let template = ChatTemplate::from_model_dir(dir).or_else(|_| ChatTemplate::from_model_dir(&dir.join("tokenizer-compat"))).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok((tok, template.with_encoder(Arc::new(RecordEncoder))))
}
