// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Direct GGUF loading for the Wan DiT - a [`checkpoint::TensorSource`] over a
//! [`checkpoint::gguf::MmapGguf`] that never materializes a converted
//! safetensors file on disk.
//!
//! Wraps the mmap plus the reference-name -> source-name table
//! [`crate::import::source_map`] already extracted from [`crate::import::
//! import_gguf`], so this loader and the ahead-of-time converter share one
//! naming table and cannot silently drift apart. The actual `TensorSource`
//! forwarding is `checkpoint::gguf_src::GgufSource` - shared with `ltxv` and
//! `gemma4`'s equivalents rather than a fourth ad-hoc copy - which is
//! what makes an F32 tensor in the file (city96's release leaves every 1-D
//! tensor plain F32) zero-copy all the way to a device upload, and a
//! quantized one (Q3_K, …) dequantize on demand, one tensor at a time.

use checkpoint::gguf::MmapGguf;
use checkpoint::gguf_src::GgufSource;

use crate::config::WanConfig;
use crate::import::{dit_config_from_shapes, source_map};

/// A Wan DiT GGUF, opened for direct streaming access - no ahead-of-time
/// conversion, no whole-model host materialization.
pub struct WanGgufSource {
    src: GgufSource,
    cfg: WanConfig,
}

impl WanGgufSource {
    /// Open `path`, derive the DiT variant from tensor SHAPES alone (no
    /// dequant), and build the reference<->source name map. Errors if the
    /// file is not a Wan transformer checkpoint the config table recognizes,
    /// or if its two name spaces disagree (see [`source_map`]).
    pub fn open(path: &str) -> Result<WanGgufSource, String> {
        let mg = MmapGguf::open(path)?;
        Self::from_mmap(mg)
    }

    /// [`Self::open`] over an already-mapped [`MmapGguf`] - the seam a caller
    /// that already opened the file (e.g. to read its `ModelCard`) uses to
    /// avoid a second `mmap()`.
    pub fn from_mmap(mg: MmapGguf) -> Result<WanGgufSource, String> {
        let cfg = dit_config_from_shapes(&mg.all_shapes())?;
        Self::with_config(mg, cfg)
    }

    /// The name map over `mg`, for the variant `cfg` names: the part of [`Self::from_mmap`] that does not depend on
    /// which of the known variants the shapes select.
    fn with_config(mg: MmapGguf, cfg: WanConfig) -> Result<WanGgufSource, String> {
        let source_of = source_map(&mg)?;
        Ok(WanGgufSource { src: GgufSource::renaming(mg, source_of), cfg })
    }

    /// The DiT variant this checkpoint's tensor shapes name.
    pub fn config(&self) -> &WanConfig {
        &self.cfg
    }
}

checkpoint::forward_tensor_source!(WanGgufSource, src);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::dit_manifest;
    use checkpoint::gguf_write::{write, TensorOut};
    use checkpoint::TensorSource;

    /// A variant with the manifest's structure and small tensors: the loader's behaviour does not depend on the
    /// size of the model, and a file with the real variant's shapes is gigabytes.
    fn small_config() -> WanConfig {
        WanConfig { name: "small", dim: 16, ffn_dim: 32, num_heads: 2, num_layers: 2, text_dim: 8, freq_dim: 8, ..WanConfig::t2v_1_3b() }
    }

    /// A native-spelled GGUF for `cfg`'s full manifest, each tensor filled with distinct deterministic data.
    fn synthetic_gguf(path: &str, cfg: &WanConfig) {
        let mut ordinal = 0u64;
        let tensors: Vec<TensorOut> = dit_manifest(cfg)
            .into_iter()
            .map(|(name, shape)| {
                ordinal += 1;
                let n: usize = shape.iter().product();
                let data: Vec<u8> = (0..n).flat_map(|i| (((i as u64 + ordinal) % 997) as f32 * 0.01 - 5.0).to_le_bytes()).collect();
                TensorOut { name, shape, ty: 0u32 /* ggml type id: F32 */, data }
            })
            .collect();
        write(path, &[], &tensors, 32).unwrap();
    }

    fn open_synthetic(file: &brain_testutil::Scratch) -> WanGgufSource {
        let cfg = small_config();
        synthetic_gguf(file.as_str(), &cfg);
        WanGgufSource::with_config(MmapGguf::open(file.as_str()).unwrap(), cfg).unwrap()
    }

    #[test]
    fn open_resolves_every_manifest_tensor() {
        let file = brain_testutil::Scratch::file("wan-gguf-src", ".gguf");
        let src = open_synthetic(&file);
        assert_eq!(src.config().name, "small");

        for (name, shape) in dit_manifest(src.config()) {
            let n: usize = shape.iter().product();
            let mut got = None;
            assert!(src.with_tensor(&name, &mut |d| got = Some(d.to_vec())), "missing {name}");
            assert_eq!(got.unwrap().len(), n, "{name}");
            assert_eq!(src.numel(&name), Some(n), "{name}");
        }
        assert!(!src.with_tensor("does.not.exist", &mut |_| panic!("must not call")));
        assert_eq!(src.numel("does.not.exist"), None);
        assert!(src.raw_words("does.not.exist").is_none());
    }

    /// Every F32 tensor in the synthetic file must be zero-copyable (the
    /// point of `raw_words` translating through the name map).
    #[test]
    fn raw_words_zero_copies_through_the_name_map() {
        let file = brain_testutil::Scratch::file("wan-gguf-src-rawwords", ".gguf");
        let src = open_synthetic(&file);

        for (name, _) in dit_manifest(src.config()) {
            let words = src.raw_words(&name).unwrap_or_else(|| panic!("{name} should be zero-copyable (plain F32)"));
            let mut via_with_tensor = None;
            src.with_tensor(&name, &mut |d| via_with_tensor = Some(d.to_vec()));
            let via_words: Vec<f32> = words.iter().map(|&w| f32::from_bits(w)).collect();
            assert_eq!(via_words, via_with_tensor.unwrap(), "{name}");
        }
    }

    /// A file whose shapes don't name any known variant must fail at `open`,
    /// not silently succeed with a bogus config.
    #[test]
    fn open_rejects_a_checkpoint_that_is_not_a_wan_transformer() {
        let file = brain_testutil::Scratch::file("wan-gguf-src-bad", ".gguf");
        let tensors = vec![TensorOut { name: "not.a.wan.tensor".to_string(), shape: vec![4], ty: 0u32 /* ggml type id: F32 */, data: vec![0u8; 16] }];
        write(file.as_str(), &[], &tensors, 32).unwrap();
        let e = WanGgufSource::open(file.as_str()).err().expect("must be rejected");
        assert!(e.contains("patch_embedding.weight"), "{e}");
    }
}
