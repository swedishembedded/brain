// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for running one text-generation
// interface over many model architectures for its clients. If your team needs
// expertise in embedding language-model inference into products then you can
// procure our services by sending an email to info@swedishembedded.com.

//! [`crate::TextGenerationPipeline`] over a checkpoint whose architecture serves generation as its own `generate`
//! action: Qwen3.5 and Qwen3.5-MoE. The action parses the request, applies the chat template and stop strings and
//! keeps the model resident between calls, so this backend only names the checkpoint and forwards the invocation.

use std::path::Path;

use crate::chat::{ModelIdentity, WeightsIdentity};
use crate::{Error, Result};

/// The capability model that generates for a checkpoint directory, by its `config.json` `model_type`; `None` for a
/// checkpoint this backend does not drive (Qwen3, Llama, Qwen2 and Ripple have their own backends).
pub(crate) fn served_model(weights: &str) -> Option<&'static str> {
    let config = Path::new(weights).join("config.json");
    let value: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(config).ok()?).ok()?;
    match value.get("model_type")?.as_str()? {
        "qwen3_5" => Some(qwen35::caps::MODEL),
        "qwen3_5_moe" => Some(qwen35moe::caps::MODEL),
        _ => None,
    }
}

/// A checkpoint and the architecture action that generates from it.
pub(crate) struct ServedText {
    registry: capability::Registry,
    model: &'static str,
    weights: String,
    tokenizer: String,
    pub(crate) identity: ModelIdentity,
}

impl ServedText {
    /// `weights` (a checkpoint directory [`served_model`] names) with `tokenizer`, or the `tokenizer.json` beside it.
    pub(crate) fn load(weights: &str, model: &'static str, tokenizer: Option<&str>, adapter: Option<&str>) -> Result<ServedText> {
        if adapter.is_some() {
            return Err(Error::Backend(format!("{model}: {weights}: a text pipeline over this architecture runs the base only; serve an adapter with `brain serve`")));
        }
        let tokenizer = match tokenizer {
            Some(t) => t.to_string(),
            None => {
                let beside = Path::new(weights).join("tokenizer.json");
                if !beside.is_file() {
                    return Err(Error::MissingArgument(format!("{weights}: no tokenizer.json beside the checkpoint and none given; call .tokenizer(path)")));
                }
                beside.to_string_lossy().into_owned()
            }
        };
        let mut registry = capability::Registry::new();
        if model == qwen35::caps::MODEL {
            registry.register(std::sync::Arc::new(qwen35::caps::Qwen35Provider::new()));
        } else {
            registry.register(std::sync::Arc::new(qwen35moe::caps::Qwen35Provider::new(weights, Some(tokenizer.clone()))));
        }
        let digest = brain_modelstore::fetch::file_digest(Path::new(&tokenizer)).map_err(|e| Error::Backend(format!("{tokenizer}: hashing the tokenizer: {e}")))?;
        let identity = ModelIdentity { base: WeightsIdentity::of_path(weights, None)?, adapter: None, tokenizer: Some(digest) };
        Ok(ServedText { registry, model, weights: weights.to_string(), tokenizer, identity })
    }

    /// One generation of `inv` on the resident the action keeps.
    pub(crate) fn run(&self, inv: capability::Invocation, progress: &mut dyn FnMut(capability::Progress)) -> Result<capability::Outcome> {
        let inv = inv.set("weights", serde_json::json!(self.weights)).set("tokenizer", serde_json::json!(self.tokenizer));
        self.registry.run(self.model, "generate", inv, progress).map_err(crate::error::backend_or_cancelled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The backend takes exactly the architectures that generate through their own action.
    #[test]
    fn served_model_follows_the_config_model_type() {
        let root = std::env::temp_dir().join(format!("brain-text-served-{}", std::process::id()));
        for (model_type, want) in [("qwen3_5", Some(qwen35::caps::MODEL)), ("qwen3_5_moe", Some(qwen35moe::caps::MODEL)), ("qwen3", None), ("ricursive", None)] {
            let dir = root.join(model_type);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), format!("{{\"model_type\":\"{model_type}\"}}")).unwrap();
            assert_eq!(served_model(dir.to_str().unwrap()), want, "{model_type}");
        }
        assert_eq!(served_model(root.join("missing").to_str().unwrap()), None);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
