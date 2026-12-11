// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for fine-tuning new model architectures with gradients proven against
// finite differences for its clients. If your team needs expertise in LoRA and full fine-tuning of sparse hybrid
// decoders then you can procure our services by sending an email to info@swedishembedded.com.

//! Training the Qwen4 text decoder: LoRA and full fine-tuning on the host, one implementation generic over the float
//! type (porting rule 8: `f64` is the finite-difference oracle `crates/gradcheck` differentiates, `f32` the trainer),
//! and the same math as kernels on a device ([`device`]).
//!
//! - [`net`]: the decoder as a differentiable function of its named parameters ([`Net`]): forward, weighted
//!   next-token cross-entropy, backward, under the saved-activation policy (`model::saved`).
//! - [`params`]: the parameters by canonical name in the stored convention, what a full fine-tune trains, and a
//!   parameter set served back as [`crate::weights::Weights`] to the serving forward.
//! - [`lora`]: the adapter sites (`model::adapter`), the adapter's effective weights, step, export and fold.
//! - [`full`]: full fine-tuning with AdamW (`adamw::NamedMoments`).
//! - [`device`]: LoRA and full fine-tuning on a device, the host trainer's math as kernels (layer streaming too).
//! - [`finetune`]: the decoder as a `model::Model` and `model::finetune::ChatTrainer`, on the host or the device.
//! - [`synthetic`]: a decoder small enough to differentiate numerically in `f64`, with every part of the real one.
//!
//! The sublayers (`gdn`, `qsa`, `moe`, `ple`) hold the layer math and its backward; the gated residual is
//! `model::gated_residual`'s and the sparse attention `model::lsa::attend`'s. Discrete choices (the MoE top-k, the QSA
//! selection) are made by the forward or replayed from a record ([`Routes`]) and carry no gradient; the QSA indexer
//! and the PLE tables are never trained, and the tables are read row by row, never densified.

pub mod device;
pub mod export;
pub mod finetune;
pub mod folded;
pub mod full;
mod gdn;
pub mod lora;
mod math;
mod moe;
pub mod net;
pub mod params;
mod ple;
pub(crate) mod qsa;
pub mod synthetic;

use std::collections::BTreeSet;

use model::hostmath::scalar::Fp;

pub use folded::Folded;
pub use full::{FullConfig, FullTrainer};
pub use lora::{Adapter, LoraTargets, LoraTrainer};
pub use net::{Example, Net, Routes, StepResult};
pub use params::{full_trainable, load, FullTargets, Params, ServedWeights};

/// Gradients, named like the parameters they belong to.
pub type Grads<T> = Params<T>;

/// The tensors a forward reads: an overlay (an adapter's effective weights) over the base.
#[derive(Clone, Copy)]
pub(crate) struct View<'a, T> {
    base: &'a Params<T>,
    overlay: Option<&'a Params<T>>,
}

impl<'a, T: Fp> View<'a, T> {
    pub(crate) fn get(&self, name: &str) -> Result<&'a [T], String> {
        match self.overlay {
            Some(o) if o.contains(name) => o.get(name),
            _ => self.base.get(name),
        }
    }

    /// Zeroed gradient slots for `names`, each shaped like the tensor it belongs to.
    pub(crate) fn zeros_like(&self, names: &BTreeSet<String>) -> Result<Grads<T>, String> {
        let tensors = names.iter().map(|n| Ok((n.clone(), vec![T::ZERO; self.get(n)?.len()]))).collect::<Result<_, String>>()?;
        Ok(Params::new(tensors))
    }
}
