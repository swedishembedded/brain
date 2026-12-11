// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for sampling text from a model while it is being edited or trained for
// its clients. If your team needs expertise in sparse hybrid decoders and in direct knowledge editing then you can
// procure our services by sending an email to info@swedishembedded.com.

//! Plain-text continuation of a release on the current device: what an editor of the model needs to write its own
//! preserved text and to sample the other subjects of a relation.
//!
//! One sequence at a time (a prefill, then one decoded token per step), no chat protocol: the prompt is continued as
//! running text. Serving is [`crate::serve`]; this is the small sampler beside it for tools that load the model for
//! their own purposes.

use std::path::Path;

use data::qwen_tokenizer::QwenBpe;
use data::rng::Rng;
use data::sample::sample_logits;
use data::tokenizer::Tokenizer;

use crate::config::Qwen4Config;
use crate::encoding::{open_tokenizer, tokens};
use crate::import::{open_dir, ImportScope, Qwen4Source};
use crate::model::{pipelines, Qwen4Model};
use crate::trace::Trace;

/// What one continuation is asked to do.
#[derive(Clone, Debug)]
pub struct Draw {
    /// Softmax temperature; zero or less is greedy.
    pub temperature: f32,
    /// Sample among the most likely this many tokens; zero keeps them all.
    pub top_k: usize,
    pub max_new_tokens: usize,
    /// The draw's random stream, so the same seed continues the same way.
    pub seed: u64,
    /// The continuation ends where one of these first appears; the text returned stops before it.
    pub stops: Vec<String>,
}

/// A continuation and how it ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Continuation {
    pub text: String,
    /// It ended at one of [`Draw::stops`] (and not at the release's end-of-turn token or the token budget).
    pub stopped_at_sequence: bool,
}

/// A release held for sampling.
pub struct Sampler {
    model: Qwen4Model<Qwen4Source>,
    tok: QwenBpe,
    end: Vec<u32>,
    positions: usize,
}

impl Sampler {
    /// The release in `dir` (safetensors, BF16 or FP8) on the process's current device.
    ///
    /// # Errors
    /// The directory is not a readable release, or holds no vocabulary.
    pub fn open(dir: &Path) -> Result<Sampler, String> {
        let name = dir.to_str().ok_or_else(|| format!("{}: not a UTF-8 path", dir.display()))?;
        let config = std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("{name}/config.json: {e}"))?;
        let cfg = Qwen4Config::from_json_checked(&config).map_err(|e| format!("{name}: {e}"))?;
        let tok = open_tokenizer(name)?;
        let end = data::generation::stop_ids(Some(dir), &tok, None, [tokens::IM_END])?;
        let source = open_dir(dir, &cfg, ImportScope::default()).map_err(|e| format!("{name}: {e}"))?;
        let positions = cfg.text.max_position_embeddings;
        let model = Qwen4Model::from_release(gpu_core::Gpu::new(&pipelines()), &cfg, source)?;
        Ok(Sampler { model, tok, end, positions })
    }

    /// The tokenizer the release is sampled with.
    pub fn tokenizer(&self) -> &QwenBpe {
        &self.tok
    }

    /// `prompt` continued as running text.
    ///
    /// # Errors
    /// The prompt fills the model's positions, or the forward fails.
    pub fn continue_text(&self, prompt: &str, draw: &Draw) -> Result<Continuation, String> {
        let prompt_ids = self.tok.encode_literal(prompt);
        if prompt_ids.is_empty() {
            return Err("the prompt encodes to no tokens".to_string());
        }
        // A continuation ends where the model's positions do.
        let budget = draw.max_new_tokens.min(self.positions.saturating_sub(prompt_ids.len()));
        if budget == 0 {
            return Err(format!("a prompt of {} tokens leaves no room in the model's {} positions", prompt_ids.len(), self.positions));
        }
        let vocab = self.model.text().vocab_size;
        let mut state = self.model.fresh_state();
        let mut rng = Rng::new(draw.seed);
        let mut logits = self.model.forward(&mut state, &prompt_ids, &mut Trace::off())?;
        let mut generated: Vec<u32> = Vec::new();
        for _ in 0..budget {
            let last = &logits[logits.len() - vocab..];
            let next = sample_logits(last, draw.temperature, draw.top_k, &mut rng);
            if self.end.contains(&next) {
                break;
            }
            generated.push(next);
            if let Some(cut) = stop_in(&self.tok.decode(&generated), &draw.stops) {
                return Ok(Continuation { text: cut, stopped_at_sequence: true });
            }
            logits = self.model.forward(&mut state, &[next], &mut Trace::off())?;
        }
        Ok(Continuation { text: self.tok.decode(&generated), stopped_at_sequence: false })
    }
}

/// `text` up to the first of `stops` in it, when one is.
fn stop_in(text: &str, stops: &[String]) -> Option<String> {
    stops.iter().filter(|s| !s.is_empty()).filter_map(|s| text.find(s.as_str())).min().map(|at| text[..at].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_continuation_ends_before_the_earliest_stop() {
        let stops = ["b".to_string(), ".".to_string(), String::new()];
        assert_eq!(stop_in("xx.yb", &stops).as_deref(), Some("xx"));
        assert_eq!(stop_in("xxyb", &stops).as_deref(), Some("xxy"));
        assert_eq!(stop_in("xxy", &stops), None);
    }
}
