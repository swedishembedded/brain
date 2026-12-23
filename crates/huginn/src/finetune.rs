// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining recurrent-depth
// language models from random weights and fine-tuning them on chat data for its
// clients. If your team needs expertise in training a prelude/core/coda decoder
// through one generic training stack then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Huginn as a [`model::finetune::ChatTrainer`]: the generic full-parameter fine-tuner, the raw-text pretraining
//! objective and the from-scratch initialization run on it, all through the one loop ([`model::fit_controlled`]),
//! so a run stopped at a step boundary resumes exactly from its saved state.
//!
//! The trained model is [`crate::model::Huginn`]'s training build: the analytic backward through the recurrent core
//! that `huginn`'s gradient check proves, every weight trained in f32 with f32 moments, the core run for the
//! configuration's `mean_recurrence` steps in every training forward. The base is a brain checkpoint (what the model
//! saves and [`ChatTrainer::init_checkpoint`] writes: the tensors under brain's names, the configuration in the header,
//! a card of family `huginn`) or a Hugging Face directory. There is no LoRA trainer for the recurrent stack, so an
//! adapter run is refused by name.

use std::path::{Path, PathBuf};

use checkpoint::TensorSource;
use model::finetune::{AdapterLineage, ChatTrainer, LoraRequest, ModelFit, OptimizerState};
use model::{FitOpts, FitReport};

use crate::model::Huginn;
use crate::HuginnConfig;

/// The card family a brain Huginn checkpoint carries.
pub const FAMILY: &str = "huginn";

/// The generic trainers' entry for Huginn.
pub struct HuginnTrainer;

fn invalid(path: &Path, why: impl std::fmt::Display) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{}: {why}", path.display()))
}

fn unsupported(why: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::Unsupported, format!("huginn: {why}"))
}

/// The configuration and tensors of the checkpoint at `path`: a Hugging Face directory or a brain checkpoint file.
pub fn open(path: &Path) -> Result<(HuginnConfig, Box<dyn TensorSource>), String> {
    if path.is_dir() {
        let (cfg, src) = crate::import::open_dir(path)?;
        return Ok((cfg, Box::new(src)));
    }
    let name = path.to_str().ok_or_else(|| format!("{}: not a UTF-8 path", path.display()))?;
    let reader = checkpoint::weightio::WeightReader::open(name).map_err(|e| format!("{}: {e}", path.display()))?;
    let cfg = HuginnConfig::from_json(&reader.config()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((cfg, Box::new(reader)))
}

impl ChatTrainer for HuginnTrainer {
    type Trained = Huginn;
    /// No LoRA trainer: [`Self::train_lora`] refuses, so no frozen-base format is offered.
    const LORA_BASES: model::policy::TrainBases = model::policy::TrainBases { model: "huginn", bases: &[] };
    /// f32 weights and f32 moments on the device; a resident or streamed state is not wired through this entry.
    const TRAIN_PRECISION: model::TrainPrecisionSupport = model::TrainPrecisionSupport { model: "huginn", state: model::StateSupport::Fp32, resident: false, layer_streamed: false, f32_streamed: false, projected_gradients: false, emulated_gemm: false };

    fn checkpoint_path(weights: &Path, model_dir: &Path) -> PathBuf {
        if weights.file_name().is_some_and(|n| n == "config.json") {
            model_dir.to_path_buf()
        } else {
            weights.to_path_buf()
        }
    }

    fn vocab(open: &Path) -> Result<usize, String> {
        self::open(open).map(|(cfg, _)| cfg.vocab as usize)
    }

    fn train_full(base: &Path, opts: &FitOpts, state: OptimizerState, fit: &mut impl ModelFit) -> std::io::Result<(FitReport, Huginn)> {
        Self::TRAIN_PRECISION.check(&opts.precision).map_err(|why| std::io::Error::new(std::io::ErrorKind::Unsupported, why))?;
        let (cfg, src) = open(base).map_err(|e| invalid(base, e))?;
        if opts.block_size > cfg.block_size {
            return Err(invalid(base, format!("training rows of {} tokens are longer than the model's {} positions", opts.block_size, cfg.block_size)));
        }
        let m = state.scope(|| Huginn::new_train(cfg, opts.batch_size, opts.block_size, &*src));
        fit.fit(m)
    }

    fn train_lora(_base: &Path, _lora: &LoraRequest<'_>, _opts: &FitOpts, _fit: &mut impl ModelFit) -> std::io::Result<(FitReport, Huginn)> {
        Err(unsupported("there is no LoRA trainer for the recurrent stack; train every weight (a full fine-tune)"))
    }

    fn save_adapter(_trained: &Huginn, _path: &Path, _lineage: &AdapterLineage<'_>) -> std::io::Result<()> {
        Err(unsupported("there is no LoRA adapter to save"))
    }

    fn export_checkpoint(trained: &Path, tokenizer_dir: &Path, out: &Path, adapter: Option<&Path>, keep_going: &mut dyn FnMut() -> bool) -> Result<(), String> {
        model::finetune::export_brain_checkpoint(FAMILY, trained, tokenizer_dir, out, adapter, keep_going)
    }

    const FROM_SCRATCH: bool = true;

    fn init_params(config: &serde_json::Value) -> Result<u64, String> {
        let cfg = HuginnConfig::from_json(config)?;
        Ok(cfg.param_list().iter().map(|(_, n)| *n as u64).sum())
    }

    /// The tensors of [`crate::init::init_weights_spec`] at `seed`, written as the brain checkpoint `model.safetensors`
    /// the model itself saves (same names, shapes, header and card), so training opens it like any trained one.
    fn init_checkpoint(config: &serde_json::Value, init: &model::init_spec::InitSpec, seed: u64, out_dir: &Path) -> Result<model::init_spec::InitManifest, String> {
        let cfg = HuginnConfig::from_json(config)?;
        let (mut weights, manifest) = crate::init::init_weights_spec(&cfg, init, seed)?;
        let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = cfg
            .param_list()
            .into_iter()
            .map(|(name, numel)| {
                let w = weights.remove(&name).ok_or_else(|| format!("huginn init: no tensor {name}"))?;
                Ok((name, vec![numel as u64], w))
            })
            .collect::<Result<_, String>>()?;
        let path = out_dir.join(model::finetune::BRAIN_WEIGHTS_FILE);
        let name = path.to_str().ok_or_else(|| format!("{}: not a UTF-8 path", path.display()))?;
        let card = checkpoint::st::ModelCard::new("brain/huginn", FAMILY);
        checkpoint::st::save_safetensors(name, &tensors, &cfg.to_json(), Some(&card)).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(manifest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A from-scratch checkpoint opens as the configuration it was asked for, the same seed writes the same bytes, and
    /// an adapter run is refused by name before any base is read.
    #[test]
    fn an_initialized_checkpoint_opens_as_its_config_and_an_adapter_run_is_refused() {
        let dir = std::env::temp_dir().join(format!("huginn-init-{}", std::process::id()));
        let (a, b) = (dir.join("a"), dir.join("b"));
        for d in [&a, &b] {
            std::fs::create_dir_all(d).unwrap();
        }
        let cfg = HuginnConfig::tiny().to_json();
        // seed: the two writes are compared byte for byte
        HuginnTrainer::init_checkpoint(&cfg, &Default::default(), 5, &a).unwrap();
        HuginnTrainer::init_checkpoint(&cfg, &Default::default(), 5, &b).unwrap();
        let read = |d: &Path| std::fs::read(d.join(model::finetune::BRAIN_WEIGHTS_FILE)).unwrap();
        assert_eq!(read(&a), read(&b), "the same seed writes the same checkpoint");
        let (opened, _) = open(&a.join(model::finetune::BRAIN_WEIGHTS_FILE)).unwrap();
        assert_eq!(opened, HuginnConfig::tiny());
        assert_eq!(HuginnTrainer::init_params(&cfg).unwrap(), HuginnConfig::tiny().param_list().iter().map(|(_, n)| *n as u64).sum::<u64>());
        std::fs::remove_dir_all(&dir).ok();

        let policy = model::ops::TierPolicy::uniform(gpu_core::select::Dtype::F32);
        let lora = LoraRequest { rank: 2, alpha: 4.0, continue_from: None, base: &policy, modules_to_save: &[] };
        struct Never;
        impl ModelFit for Never {
            fn fit<M: model::Model>(&mut self, _: M) -> std::io::Result<(FitReport, M)> {
                unreachable!("nothing is trained")
            }
        }
        let e = HuginnTrainer::train_lora(Path::new("/nonexistent"), &lora, &FitOpts::default(), &mut Never).err().expect("refused");
        assert_eq!(e.kind(), std::io::ErrorKind::Unsupported);
        assert!(e.to_string().contains("huginn") && e.to_string().contains("LoRA"), "{e}");
    }
}
