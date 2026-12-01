// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements transfer of fine-tuned capabilities between
// models of one lineage for its clients. If your team needs expertise in
// packaging what a fine-tune learned as a small, composable patch, you can
// procure our services by sending an email to info@swedishembedded.com.

//! [`DonorPatch`]: what a fine-tuned donor learned over its base, as a
//! low-rank LoRA adapter over that base.
//!
//! ```no_run
//! # fn main() -> brain::Result<()> {
//! let patch = brain::DonorPatch::from_pretrained("Qwen/Qwen3-0.6B")
//!     .donor("runs/full-1/checkpoint")
//!     .rank(16)
//!     .out_dir("runs/patch")
//!     .run()?;
//! println!("{:.1}% of the difference kept", patch.report.energy_kept * 100.0);
//! # Ok(()) }
//! ```
//!
//! Both checkpoints are read on their architecture's build (one at a time,
//! fp32), every linear site the architecture declares is compared, and each
//! difference `W_donor - W_base` is compressed to the rank asked
//! ([`modelopt::edit::donor`]). Sites the donor left unchanged are left out.
//! The adapter (`patch.safetensors`, scale 1) is served beside the base or
//! folded into it like any adapter, and composes with other adapters of the
//! same base by concatenating their factors; `patch.json` reports the share of
//! each site's difference the rank keeps, so a rank too small to carry what the
//! donor learned is visible.
//!
//! The donor must be the base fine-tuned: the same architecture and the same
//! linear shapes, or it is refused.

use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::{Device, Error, Result};

/// The adapter file a donor patch writes.
pub const PATCH_FILE: &str = "patch.safetensors";
/// The report file a donor patch writes.
pub const PATCH_REPORT_FILE: &str = "patch.json";
/// The rank of a patch unless one is asked for.
const DEFAULT_RANK: usize = 16;
/// Extra sketch columns of the range finder.
const OVERSAMPLE: usize = 8;
/// Power iterations of the range finder.
const POWER: u32 = 2;

/// One site's factors, padded to the patch's one rank.
struct PaddedPair {
    name: String,
    leaf: &'static str,
    dims: (usize, usize),
    a: Vec<f32>,
    b: Vec<f32>,
}

/// One site of the patch.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PatchSite {
    pub site: String,
    /// The share of `||W_donor - W_base||_F^2` the patch keeps.
    pub energy_kept: f64,
    /// `||W_donor - W_base||_F / ||W_base||_F`.
    pub relative_change: f64,
}

/// What a donor patch kept.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PatchReport {
    pub base: String,
    pub donor: String,
    pub rank: usize,
    pub sites: Vec<PatchSite>,
    /// Sites the donor left exactly as the base has them (not in the patch).
    pub unchanged_sites: usize,
    /// The share of the whole difference the patch keeps.
    pub energy_kept: f64,
}

/// What [`DonorPatch::run`] produced.
#[derive(Debug)]
pub struct DonorPatchOutcome {
    pub report: PatchReport,
    pub adapter: PathBuf,
    pub report_path: PathBuf,
}

/// A donor's difference from its base, as an adapter; see the [module docs](self).
pub struct DonorPatch {
    base: String,
    donor: Option<String>,
    models_dir: Option<String>,
    rank: usize,
    out_dir: Option<PathBuf>,
    device: Device,
}

impl DonorPatch {
    pub fn from_pretrained(base: impl Into<String>) -> DonorPatch {
        DonorPatch { base: base.into(), donor: None, models_dir: None, rank: DEFAULT_RANK, out_dir: None, device: Device::default() }
    }

    /// The fine-tuned checkpoint (a model id or a path) whose difference is taken.
    pub fn donor(mut self, donor: impl Into<String>) -> Self {
        self.donor = Some(donor.into());
        self
    }

    pub fn models_dir(mut self, dir: impl Into<String>) -> Self {
        self.models_dir = Some(dir.into());
        self
    }

    /// The patch's rank per site (default 16).
    pub fn rank(mut self, rank: usize) -> Self {
        self.rank = rank;
        self
    }

    pub fn out_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.out_dir = Some(dir.into());
        self
    }

    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    pub fn run(&self) -> Result<DonorPatchOutcome> {
        let donor = self.donor.as_deref().ok_or_else(|| Error::MissingArgument("DonorPatch: no donor; call .donor(id or path)".into()))?;
        let out_dir = self.out_dir.as_deref().ok_or_else(|| Error::MissingArgument("DonorPatch: no out directory; call .out_dir(path)".into()))?;
        if self.rank == 0 {
            return Err(Error::InvalidRequest("DonorPatch: a rank of 0".into()));
        }
        crate::device::resolve(&self.device)?;
        let store_root = loader::model_dir::resolve(self.models_dir.as_deref());
        let open = |reference: &str| -> Result<(PathBuf, String, &'static str, crate::chat_trainer::ChatEntry, &'static str)> {
            let (weights, model_dir, id) = loader::model_dir::resolve_base(reference, store_root.as_deref()).map_err(Error::ModelNotFound)?;
            let entry = crate::study::arch_of_checkpoint(&model_dir).ok_or_else(|| Error::UnsupportedArchitecture(format!("DonorPatch: cannot tell the architecture of {reference} from a config.json beside it")))?;
            let chat = crate::full_finetune::chat_entry(entry.id)?;
            Ok(((chat.checkpoint_path)(&weights, &model_dir), id, entry.id, chat, entry.family))
        };
        let (base_open, base_id, base_arch, chat, family) = open(&self.base)?;
        let (donor_open, donor_id, donor_arch, _, _) = open(donor)?;
        if base_arch != donor_arch {
            return Err(Error::InvalidRequest(format!("DonorPatch: the donor is a {donor_arch} and the base a {base_arch}; a donor is its base fine-tuned")));
        }
        let seed = crate::finetune::resolve_seed(None, None)?;
        let opts = model::FitOpts { batch_size: 1, ..crate::finetune::fit_opts(1, 16, 0.0, seed) };
        let read = |open: &Path| (chat.read_linears)(open, &opts).map_err(|e| Error::Backend(format!("reading {}: {e}", open.display())));
        let base = read(&base_open)?;
        let donor_linears = read(&donor_open)?;
        if base.len() != donor_linears.len() || base.iter().zip(&donor_linears).any(|((a, wa), (b, wb))| a.name != b.name || wa.len() != wb.len()) {
            return Err(Error::InvalidRequest("DonorPatch: the donor's linears are not the base's (names or shapes differ); a donor is its base fine-tuned".into()));
        }
        let mut sites = Vec::new();
        let mut patches = Vec::new();
        let (mut kept, mut total, mut unchanged) = (0.0f64, 0.0f64, 0usize);
        for ((site, w0), (_, w1)) in base.iter().zip(&donor_linears) {
            if w0 == w1 {
                unchanged += 1;
                continue;
            }
            let (out, inn) = (site.spec.out, site.spec.inn);
            let p = modelopt::edit::donor::compress(w0, w1, out, inn, self.rank, OVERSAMPLE, POWER, seed).map_err(|e| Error::Backend(format!("{}: {e}", site.name)))?;
            let energy: f64 = w0.iter().zip(w1).map(|(a, b)| (f64::from(*b) - f64::from(*a)).powi(2)).sum();
            kept += p.energy_kept * energy;
            total += energy;
            sites.push(PatchSite { site: site.name.clone(), energy_kept: p.energy_kept, relative_change: p.relative_change });
            patches.push((site, p));
        }
        if patches.is_empty() {
            return Err(Error::InvalidRequest(format!("DonorPatch: {donor} holds the same linear weights as {}: there is nothing to patch", self.base)));
        }
        // One file carries one rank: a site whose dimensions cap it lower is padded with zero factors.
        let rank = patches.iter().map(|(_, p)| p.rank).max().unwrap_or(0);
        let padded: Vec<PaddedPair> = patches
            .iter()
            .map(|(site, p)| {
                let (out, inn) = (site.spec.out, site.spec.inn);
                let mut a = p.a.clone();
                a.resize(rank * inn, 0.0);
                let mut b = vec![0.0f32; out * rank];
                for o in 0..out {
                    b[o * rank..o * rank + p.rank].copy_from_slice(&p.b[o * p.rank..(o + 1) * p.rank]);
                }
                PaddedPair { name: site.name.clone(), leaf: site.leaf, dims: (out, inn), a, b }
            })
            .collect();
        std::fs::create_dir_all(out_dir).map_err(|e| Error::Backend(format!("{}: {e}", out_dir.display())))?;
        let adapter = out_dir.join(PATCH_FILE);
        let pairs: Vec<model::lora::device_adapter::PairToSave> = padded.iter().map(|p| model::lora::device_adapter::PairToSave { base: &p.name, leaf: p.leaf, dims: p.dims, a: &p.a, b: &p.b }).collect();
        model::lora::device_adapter::save_pairs(crate::finetune::utf8(&adapter)?, rank as u32, &pairs, "donor-patch", &base_id, family, None).map_err(|e| Error::Backend(format!("writing {}: {e}", adapter.display())))?;
        let report = PatchReport { base: base_id, donor: donor_id, rank, sites, unchanged_sites: unchanged, energy_kept: if total > 0.0 { kept / total } else { 1.0 } };
        let report_path = out_dir.join(PATCH_REPORT_FILE);
        crate::optimize::write_json(&report_path, &report)?;
        Ok(DonorPatchOutcome { report, adapter, report_path })
    }
}
