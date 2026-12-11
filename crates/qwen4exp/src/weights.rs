// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for running checkpoints far larger than host memory from the bytes they are
// stored in for its clients. If your team needs expertise in model porting and inference engineering then you can
// procure our services by sending an email to info@swedishembedded.com.

//! Where the forward reads its parameters: canonical names ([`crate::manifest`]), decoded to f32 per use, never held.
//!
//! A [`Weights`] serves any element range of a canonical tensor in f32, zero-centred norm gains as applied (`1 + w`,
//! the importer's convention), and the rows of a layer's N-gram table. The release ([`Qwen4Source`]) keeps every tensor
//! in the encoding it is stored in and decodes the asked range on each read, so a forward touches the routed experts it
//! selects and the embedding rows of its tokens, nothing else, and holds no f32 copy of the model between calls.

use checkpoint::TensorSource;
use gpu_core::select::Dtype;
use gpu_core::Gpu;

use crate::import::Qwen4Source;

/// The parameters of a model, by canonical name.
pub trait Weights {
    /// Elements of the canonical tensor `name`.
    fn numel(&self, name: &str) -> Result<u64, String>;

    /// Elements `start..start + len` of `name` (row-major), f32, a zero-centred gain as applied.
    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String>;

    /// Rows `rows` of decoder layer `layer`'s fused N-gram table, concatenated in the order asked.
    fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, String>;

    /// The whole tensor `name`.
    fn tensor(&self, name: &str) -> Result<Vec<f32>, String> {
        let n = self.numel(name)?;
        self.read(name, 0, n)
    }

    /// The tensors in the encoding they are stored in, under canonical names, for a device load that keeps that
    /// encoding ([`crate::device`]); `None` when the weights have no stored form (values held as f32), which a device
    /// then holds as f32. A source with a stored form also serves each layer's routed experts of a projection as one
    /// stacked tensor, [`expert_bank_name`], when it stores them so. A view borrows the weights: a load takes one and
    /// drops it, so the weights a forward keeps hold no view.
    fn stored(&self) -> Option<Box<dyn TensorSource + '_>> {
        None
    }

    /// The device tier that holds tensor `name` as it is stored ([`Self::stored`]); refused by name when no tier holds
    /// that encoding. A source without a stored form holds everything at f32.
    fn stored_tier(&self, name: &str) -> Result<Dtype, String> {
        let _ = name;
        Ok(Dtype::F32)
    }
}

/// A borrowed or shared source serves what it points at, so an owner of its weights (`Rc<dyn Weights>`) and a caller
/// that lends them (`&source`) build the same trainers.
macro_rules! forward_weights {
    ($($ty:ty),*) => {$(
        impl<W: Weights + ?Sized> Weights for $ty {
            fn numel(&self, name: &str) -> Result<u64, String> {
                (**self).numel(name)
            }
            fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
                (**self).read(name, start, len)
            }
            fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
                (**self).ple_rows(layer, rows)
            }
            fn tensor(&self, name: &str) -> Result<Vec<f32>, String> {
                (**self).tensor(name)
            }
            fn stored(&self) -> Option<Box<dyn TensorSource + '_>> {
                (**self).stored()
            }
            fn stored_tier(&self, name: &str) -> Result<Dtype, String> {
                (**self).stored_tier(name)
            }
        }
    )*};
}
forward_weights!(&W, std::rc::Rc<W>);

/// The name under which a [`Weights::stored`] view serves layer `layer`'s routed experts of projection `proj` (`gate`,
/// `up` or `down`) as one tensor: every expert's `[out, in]` matrix back to back in expert order.
#[must_use]
pub fn expert_bank_name(layer: usize, proj: &str) -> String {
    format!("blocks.{layer}.mlp.experts.{proj}.bank")
}

impl Weights for Qwen4Source {
    fn numel(&self, name: &str) -> Result<u64, String> {
        self.packed().descriptor(name).map(|d| d.numel()).ok_or_else(|| format!("{name} is not served"))
    }

    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
        self.packed().read_range(name, start, len).map_err(|e| format!("{name}: {e}"))?.ok_or_else(|| format!("{name}: not readable"))
    }

    fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
        Qwen4Source::ple_rows(self, layer, rows).map_err(|e| e.to_string())
    }

    fn stored(&self) -> Option<Box<dyn TensorSource + '_>> {
        Some(Box::new(checkpoint::Borrowed(self.packed())))
    }

    fn stored_tier(&self, name: &str) -> Result<Dtype, String> {
        model::ops::stored_tier(self.packed(), name).ok_or_else(|| format!("{name}: stored in an encoding no device tier holds as it is"))
    }
}

/// The device a forward runs on and the weights it reads.
#[derive(Clone, Copy)]
pub(crate) struct Run<'a> {
    pub(crate) g: &'a Gpu,
    pub(crate) w: &'a dyn Weights,
}

/// A zero-centred gain served as applied (`1 + w`) back to its stored `w`, for the shared layers whose norms add the
/// one themselves (`model::qsa`, `model::gated_residual`). Exact for every `1 + w` in `[0.5, 2]` (Sterbenz), and in
/// any case it adds back to the same f32 `1 + w` the reference applies.
pub(crate) fn stored_gain(applied: Vec<f32>) -> Vec<f32> {
    applied.into_iter().map(|g| g - 1.0).collect()
}
