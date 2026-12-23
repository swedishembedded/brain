// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining language models with per-tensor optimizer policies for its
// clients. If your team needs expertise in parameter grouping and shape-aware optimizers then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The conformance check a family's own test runs on its parameter roles ([`crate::Model::param_roles`]): the roles
//! cover exactly the tensors it trains, each shape holds the tensor's values, and a matrix rule (Muon on the hidden and
//! expert matrices, AdamW on every other role) trains it through the host optimizer the fit loop uses.

use crate::optimizer::{HostOptimizer, HostParams, OptimizerSpec};
use crate::roles::ParamInfo;
use crate::Model;

struct Params<'a, M: Model>(&'a M);

impl<M: Model> HostParams for Params<'_, M> {
    fn read_weight(&self, name: &str) -> Vec<f32> {
        self.0.read_weight(name)
    }
    fn write_weight(&self, name: &str, data: &[f32]) {
        self.0.write_weight(name, data);
    }
    fn read_grad(&self, name: &str) -> Vec<f32> {
        self.0.read_grad(name)
    }
}

/// The optimizer the check trains `roles` with: Muon (`muon/1`) on hidden and expert matrices, AdamW at a quarter of
/// the rate on every other role the model has (the embedding, head, tied tensor, vectors, biases, routers).
pub fn matrix_rule_spec(roles: &[ParamInfo]) -> OptimizerSpec {
    let mut present: Vec<crate::roles::ParamRole> = roles.iter().map(|p| p.role).filter(|r| !r.is_hidden_matrix()).collect();
    present.sort();
    present.dedup();
    let groups: Vec<serde_json::Value> = present.iter().map(|r| serde_json::json!({"role": r.name(), "rule": "adamw", "lr_scale": 0.25, "weight_decay": 0.0})).collect();
    OptimizerSpec::from_json(&serde_json::json!({"rule": "muon", "weight_decay": 0.0, "groups": groups})).expect("a valid optimizer spec")
}

/// Check `family`'s roles on `model` (a full-parameter training build) and train it `steps` updates at rate `lr` with
/// [`matrix_rule_spec`], `step` running one forward and backward of a fixed batch from zeroed gradients and returning
/// its loss: the roles are returned for the family's own assertions, and the loss after the updates must be below the
/// loss before them.
pub fn check_param_roles<M: Model>(family: &str, model: &M, step: impl Fn(&M) -> f32, steps: u32, lr: f32) -> Result<Vec<ParamInfo>, String> {
    let roles = model.param_roles().map_err(|e| format!("{family}: declares no roles: {e}"))?;
    let declared: std::collections::BTreeSet<&str> = roles.iter().map(|p| p.name.as_str()).collect();
    let names = model.param_names();
    let trained: std::collections::BTreeSet<&str> = names.iter().map(String::as_str).collect();
    if declared != trained || roles.len() != names.len() {
        return Err(format!("{family}: roles name {:?} beside the trained tensors, and miss {:?}", declared.difference(&trained).collect::<Vec<_>>(), trained.difference(&declared).collect::<Vec<_>>()));
    }
    for p in &roles {
        let held = model.read_weight(&p.name).len();
        if p.numel() != held {
            return Err(format!("{family}: {} is declared {:?} ({} values) and holds {held}", p.name, p.shape, p.numel()));
        }
    }
    let spec = matrix_rule_spec(&roles);
    let resolved = spec.resolve(&roles).map_err(|e| format!("{family}: {e}"))?;
    // seed: the host optimizer's element-wise state is f32, so the seed keys nothing here
    let mut host = HostOptimizer::new(spec, resolved, 1).map_err(|e| format!("{family}: {e}"))?;
    let first = step(model);
    for t in 1..=steps {
        if t > 1 {
            step(model);
        }
        host.step(&Params(model), t, lr, 1.0, None, 1.0).map_err(|e| format!("{family}: update {t}: {e}"))?;
    }
    let last = step(model);
    if last.partial_cmp(&first) != Some(std::cmp::Ordering::Less) {
        return Err(format!("{family}: {steps} updates with muon/1 took the loss from {first} to {last}"));
    }
    Ok(roles)
}
