// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving models a client trained
// themselves straight from a model store for its clients. If your team needs
// expertise in model registries and artifact resolution then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The recognizer's [`ArchSpec`]: a `.safetensors` whose header config parses
//! as a [`TextRecConfig`] (what `train` writes) satisfies the `weights` role.

use std::collections::BTreeMap;
use std::path::Path;

use brain_modelstore::inventory::{ArtifactKind, ArtifactRecord};
use brain_modelstore::resolve::{ArchSpec, AssembleOutcome, AssembledVariant, Confidence};
use capability::Assembly;

use crate::config::TextRecConfig;

pub struct TextRecSpec;

const ROLES: &[&str] = &["weights"];

fn config_of(rec: &ArtifactRecord) -> Option<TextRecConfig> {
    if !rec.usable() || rec.kind != ArtifactKind::Safetensors {
        return None;
    }
    let meta = checkpoint::st::read_metadata(rec.path.to_str()?).ok()?;
    let config: serde_json::Value = serde_json::from_str(meta.get(checkpoint::st::CONFIG_KEY)?).ok()?;
    TextRecConfig::from_json(&config).ok()
}

impl ArchSpec for TextRecSpec {
    fn arch(&self) -> &'static str {
        "textrec"
    }

    fn roles(&self) -> &'static [&'static str] {
        ROLES
    }

    fn classify(&self, records: &[ArtifactRecord], _inventory_root: &Path) -> Vec<(usize, String, Confidence)> {
        records.iter().enumerate().filter(|(_, r)| config_of(r).is_some()).map(|(i, _)| (i, "weights".to_string(), Confidence::Declared)).collect()
    }

    fn assemble(&self, chosen: &BTreeMap<String, usize>, records: &[ArtifactRecord], _overrides: &BTreeMap<String, String>) -> Result<AssembleOutcome, String> {
        let idx = *chosen.get("weights").ok_or("textrec assemble: no weights chosen")?;
        let cfg = config_of(&records[idx]).ok_or_else(|| format!("textrec assemble: {} is not a text recognizer checkpoint", records[idx].path.display()))?;
        let variant = format!("{}-{}x{}", cfg.arch.name(), cfg.width, cfg.height);
        Ok(AssembleOutcome::Assembled(AssembledVariant { id: format!("local/textrec-{variant}"), variant: Some(variant) }))
    }

    fn validate(&self, assembly: &Assembly) -> Result<(), String> {
        assembly.roles.get("weights").ok_or("textrec validate: assembly has no weights role")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_modelstore::inventory::Completeness;

    #[test]
    fn a_checkpoint_train_writes_classifies_as_weights_and_anything_else_does_not() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rec.safetensors");
        let cfg = TextRecConfig::new(crate::Arch::Lcnet, 16, 64, "0123456789").unwrap();
        let model = crate::TextRec::new(crate::model::device(), cfg, 1, None, 1, false).unwrap();
        model.save(path.to_str().unwrap()).unwrap();
        let other = dir.path().join("other.safetensors");
        checkpoint::st::save_safetensors(other.to_str().unwrap(), &[("x".into(), vec![1], vec![0.0])], &serde_json::json!({"arch": "nope"}), None).unwrap();
        let rec = |p: &Path| ArtifactRecord { path: p.to_path_buf(), size: 1, mtime_ns: 0, kind: ArtifactKind::Safetensors, completeness: Completeness::Complete };
        let out = TextRecSpec.classify(&[rec(&path), rec(&other)], dir.path());
        assert_eq!(out, vec![(0, "weights".to_string(), Confidence::Declared)]);
    }
}
