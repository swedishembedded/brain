// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving models a client trained
// themselves straight from a model store for its clients. If your team needs
// expertise in model registries then you can procure our services by sending
// an email to info@swedishembedded.com.

//! The pipeline's [`ArchSpec`]: a detector checkpoint (card family `yolo`)
//! fills `detector`, a text recognizer's (family `textrec`) `recognizer`.

use std::collections::BTreeMap;
use std::path::Path;

use brain_modelstore::inventory::{ArtifactKind, ArtifactRecord};
use brain_modelstore::resolve::{ArchSpec, AssembleOutcome, AssembledVariant, Confidence};
use capability::Assembly;

pub struct TextspotSpec;

const ROLES: &[&str] = &["detector", "recognizer"];

fn role_of(rec: &ArtifactRecord) -> Option<&'static str> {
    if !rec.usable() || rec.kind != ArtifactKind::Safetensors {
        return None;
    }
    match checkpoint::st::read_card(rec.path.to_str()?).ok()??.family.as_str() {
        "yolo" => Some("detector"),
        "textrec" => Some("recognizer"),
        _ => None,
    }
}

impl ArchSpec for TextspotSpec {
    fn arch(&self) -> &'static str {
        "textspot"
    }

    fn roles(&self) -> &'static [&'static str] {
        ROLES
    }

    fn classify(&self, records: &[ArtifactRecord], _inventory_root: &Path) -> Vec<(usize, String, Confidence)> {
        records.iter().enumerate().filter_map(|(i, r)| role_of(r).map(|role| (i, role.to_string(), Confidence::Declared))).collect()
    }

    fn assemble(&self, chosen: &BTreeMap<String, usize>, _records: &[ArtifactRecord], _overrides: &BTreeMap<String, String>) -> Result<AssembleOutcome, String> {
        for role in ROLES {
            chosen.get(*role).ok_or_else(|| format!("textspot assemble: no {role} chosen"))?;
        }
        Ok(AssembleOutcome::Assembled(AssembledVariant { id: "local/textspot".into(), variant: None }))
    }

    fn validate(&self, assembly: &Assembly) -> Result<(), String> {
        for role in ROLES {
            assembly.roles.get(*role).ok_or_else(|| format!("textspot validate: assembly has no {role} role"))?;
        }
        Ok(())
    }
}
