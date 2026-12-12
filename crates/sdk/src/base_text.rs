// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language models for its clients. If your team
// needs expertise in changing what a sparse hybrid decoder knows without retraining it, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The base as a writer of plain text: what the model editor asks of it before an edit (its own running text to
//! preserve, and other subjects of a relation to keep in place). The text pipeline runs most families; a family it
//! does not run names its own sampler in its registry row ([`crate::study::ArchEntry::base_text`]).

use std::path::Path;

use crate::{Error, Result};

/// One continuation of running text the editor asks of the base.
pub(crate) struct Draw {
    pub max_new_tokens: u32,
    pub temperature: f32,
    /// Sample among this many of the most likely tokens; `None` is the sampler's default.
    pub top_k: Option<u32>,
    /// `None` is a random stream.
    pub seed: Option<u64>,
    /// The continuation ends before the first of these.
    pub stops: Vec<String>,
}

/// What a [`Draw`] wrote.
pub(crate) struct Continuation {
    pub text: String,
    /// It ended at one of the draw's stops.
    pub stopped_at_sequence: bool,
}

/// A base that continues plain text, loaded for the editor to ask what the base writes before an edit.
pub(crate) trait BaseText {
    fn continue_text(&self, prompt: &str, draw: &Draw) -> Result<Continuation>;
}

/// The base as the text pipeline runs it.
#[cfg(feature = "text-only")]
impl BaseText for crate::TextGenerationPipeline {
    fn continue_text(&self, prompt: &str, draw: &Draw) -> Result<Continuation> {
        let mut opts = crate::TextGenerationOptions::new().chat(false).thinking(false).temperature(draw.temperature).max_new_tokens(draw.max_new_tokens);
        if let Some(k) = draw.top_k {
            opts = opts.top_k(k);
        }
        if let Some(seed) = draw.seed {
            opts = opts.seed(seed);
        }
        let opts = draw.stops.iter().fold(opts, |o, s| o.stop(s.as_str()));
        let sample = self.generate_with(prompt, opts)?;
        Ok(Continuation { stopped_at_sequence: sample.finish_reason == "stop_sequence", text: sample.text })
    }
}

/// A Qwen4 release, continued by its own sampler.
impl BaseText for qwen4exp::generate::Sampler {
    fn continue_text(&self, prompt: &str, draw: &Draw) -> Result<Continuation> {
        let request = qwen4exp::generate::Draw {
            temperature: draw.temperature,
            top_k: draw.top_k.map_or(0, |k| k as usize),
            max_new_tokens: draw.max_new_tokens as usize,
            seed: draw.seed.unwrap_or_else(data::rng::random_seed),
            stops: draw.stops.clone(),
        };
        let done = self.continue_text(prompt, &request).map_err(Error::Backend)?;
        Ok(Continuation { text: done.text, stopped_at_sequence: done.stopped_at_sequence })
    }
}

/// Opens a Qwen4 release for [`BaseText`]: a safetensors release, which the sampler holds on one card. A GGUF release
/// (as the model store keeps one: a directory with no `config.json`) is refused with what to give instead; an edit of
/// it runs over the file as stored, and only the text it would sample is missing.
pub(crate) fn open_qwen4exp_text(model_dir: &Path) -> Result<Box<dyn BaseText>> {
    if !model_dir.join("config.json").is_file() && qwen4exp::gguf::text_model_in(model_dir).is_ok_and(|f| f.is_some()) {
        return Err(Error::MissingArgument(format!(
            "ModelEditor: {} is a GGUF release, which the base's sampler does not run; give the preserved text (.preserve(path), --preserve) and no relation subjects (.relation_subjects(0), --relation-subjects 0)",
            model_dir.display()
        )));
    }
    qwen4exp::generate::Sampler::open(model_dir).map(|s| Box::new(s) as Box<dyn BaseText>).map_err(|e| Error::Backend(format!("{}: {e}", model_dir.display())))
}
