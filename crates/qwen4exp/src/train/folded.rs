// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for serving a fine-tuned 35B model from its quantized release without
// writing a converted copy of it, for its clients. If your team needs expertise in adapter folding over stored,
// quantized checkpoints then you can procure our services by sending an email to info@swedishembedded.com.

//! A release served with a LoRA adapter folded into it ([`Folded`]): its stored view read through
//! `model::adapter::file::FoldedSource`, so each adapted linear is `W + scale B A` as it is read and every other
//! tensor is the release's own, lent in the encoding it is stored in.
//!
//! On the device a folded linear is held at its stored tier, encoded again from the folded values (a Q8_0 site as
//! group-wise int8, a BF16 site rounded to BF16), so the folded model takes the memory the release takes. Nothing is
//! written: an adapter over the 35B release is served from the release's own file.

use std::collections::BTreeSet;
use std::path::Path;

use checkpoint::TensorSource;
use gpu_core::select::Dtype;
use model::adapter::file::{read_adapter, DeviceAdapter, FoldedSource};

use crate::weights::Weights;

/// Elements a folded linear is read in when the host reads a range of it.
const READ_CHUNK_ELEMS: usize = 1 << 22;

/// The release `base` with an adapter file folded into its linears (module doc).
pub struct Folded<W> {
    base: W,
    adapter: DeviceAdapter,
    origin: String,
    sites: BTreeSet<String>,
}

impl<W: Weights> Folded<W> {
    /// `base` (a release with a stored form) with the adapter at `adapter` folded in. A trained adapter names each site
    /// by its stem (`<stem>.lora_a`, `model::adapter`'s spelling), a direct edit's by the weight it corrects
    /// (`<stem>.weight.lora_a`); the release names it `<stem>.weight`. Refused when the release has no stored form, or
    /// the adapter names a linear the release does not hold or one of another size.
    pub fn open(base: W, adapter: &Path) -> Result<Folded<W>, String> {
        let origin = adapter.to_string_lossy().into_owned();
        let mut read = read_adapter(&origin).map_err(|e| e.to_string())?;
        for site in &mut read.sites {
            let canonical = if site.base.ends_with(".weight") { site.base.clone() } else { format!("{}.weight", site.base) };
            base.numel(&canonical).map_err(|e| format!("{origin}: the adapter's site {} is not a linear of the release ({e})", site.base))?;
            site.base = canonical;
        }
        // The folded view finds a site by binary search over its names.
        read.sites.sort_by(|a, b| a.base.cmp(&b.base));
        let view = base.stored().ok_or_else(|| format!("{origin}: the release has no stored form to fold the adapter into"))?;
        FoldedSource::new(view, read.clone(), &origin).map_err(|e| e.to_string())?;
        let sites = read.sites.iter().map(|s| s.base.clone()).collect();
        Ok(Folded { base, adapter: read, origin, sites })
    }

    /// The release under the folded adapter.
    pub fn base(&self) -> &W {
        &self.base
    }

    fn view(&self) -> Option<FoldedSource<'_>> {
        let view = self.base.stored()?;
        // The same release and adapter were checked against each other when the fold was opened.
        Some(FoldedSource::new(view, self.adapter.clone(), &self.origin).expect("the adapter was checked against the release when the fold was opened"))
    }
}

impl<W: Weights> Weights for Folded<W> {
    fn numel(&self, name: &str) -> Result<u64, String> {
        self.base.numel(name)
    }

    /// A folded linear's range read through the folded view a block of rows at a time; any other tensor the release's.
    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
        if !self.sites.contains(name) {
            return self.base.read(name, start, len);
        }
        let view = self.view().ok_or_else(|| format!("{name}: the release has no stored form"))?;
        let (lo, hi) = (start as usize, (start + len) as usize);
        let mut out = Vec::with_capacity(len as usize);
        view.with_tensor_chunks(name, READ_CHUNK_ELEMS, &mut |off, part| {
            let (p0, p1) = (off as usize, off as usize + part.len());
            if p1 > lo && p0 < hi {
                out.extend_from_slice(&part[lo.max(p0) - p0..hi.min(p1) - p0]);
            }
        });
        if out.len() != len as usize {
            return Err(format!("{name}: elements {start}..{} are not readable", start + len));
        }
        Ok(out)
    }

    fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
        self.base.ple_rows(layer, rows)
    }

    fn stored(&self) -> Option<Box<dyn TensorSource + '_>> {
        self.view().map(|v| Box::new(v) as Box<dyn TensorSource + '_>)
    }

    /// A folded linear at its stored tier, every other tensor as the release holds it.
    fn stored_tier(&self, name: &str) -> Result<Dtype, String> {
        self.base.stored_tier(name)
    }
}
