// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining language models with
// research optimizers, reproducibly and resumably, for its clients. If your team
// needs expertise in optimizer selection and parameter-group policy then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The run's optimizer: which update rule trains which tensor
//! ([`OptimizerSpec`], `FitOpts::optimizer`), and the host optimizer that runs it
//! ([`HostOptimizer`]).
//!
//! A rule is element-wise (`optim::rule::Rule`: AdamW, Lion, SGD with
//! momentum, Adafactor) or shape-aware (`crate::matopt::MatrixRule`: Muon and
//! its relatives, Shampoo, SOAP). A spec names a default rule and optional
//! parameter groups keyed by [`ParamRole`] (embedding, head, hidden matrix,
//! vector, bias, router, expert, tied), each with its own rule, learning-rate
//! scale and weight decay. A matrix rule applies only to matrices: every other
//! role must be given a rule by a group, and a spec that leaves one without is
//! refused by name, never filled in.
//!
//! The host optimizer reads every trainable tensor's value and gradient through
//! the model, takes the global-norm clip over all of them, updates each tensor
//! with its rule (an element-wise rule through `optim::streamed`, the one
//! element-wise driver; a matrix rule whole) and writes the values back. It runs
//! on the host whatever the device: no device kernels exist for these rules
//! yet, and a run that needs the update elsewhere (a sharded optimizer, a
//! layer-streamed resident fine-tune) is refused by name.
//!
//! # Diagnostics
//!
//! Every [`OptimizerSpec::diagnostics_every`] applied updates the host optimizer
//! measures, per parameter group: the norms of the weights before the update,
//! of the gradient the rule saw (after the accumulation scale and the clip), of
//! the update and of the momentum (a rule's first state slot), the update to
//! weight ratio, the count of non-finite gradient elements, and for matrices
//! the spectrum of the update with its decoupled weight decay taken out: its
//! effective rank (`crate::hostmath::matrix::effective_rank`) and, under a
//! matrix rule, its orthogonality residual `sqrt(mean((s_i / mean(s) - 1)^2))`
//! over its singular values `s_i` (0 for an exactly orthogonal update). The
//! seconds the measurement took are reported with it.
//!
//! # Whole-tensor ownership (optimizer-state sharding)
//!
//! Under [`crate::zero::Sharding::Optimizer`] a host optimizer is built over a [`TensorOwnership`]: every trained
//! tensor is owned by exactly one rank of the data-parallel group (the largest tensors first, each to the rank holding
//! the fewest elements so far, ties to the lower rank: a pure function of the tensors' sizes and the world size, so
//! every rank computes the same layout). Only the owner keeps the tensor's rule state and updates it; a matrix rule
//! such as Muon needs the whole matrix in one place for its Newton-Schulz orthogonalization, which a flat ZeRO slice
//! would cut. Every rank still holds every reduced gradient (the step all-reduces them, as ZeRO-1 does), so the global
//! clip is computed alike everywhere; after the owners' updates each rank broadcasts the values it updated, one
//! payload per owning rank, and every rank writes them back. The values the owner computed are the ones a replicated
//! run computes on every rank, so the sharded run ends where the replicated one ends. Diagnostics are not taken
//! under ownership (each rank sees only its own tensors' updates).

use std::io;

use optim::rule::{Rule, StepScalars};
use optim::storage::{BlockStateStorage, MemBacking, OptimizerStateStorage};
use optim::codec::Rounding;
use optim::streamed::{state_layout, ParamTiles, StreamedOptimizer, TensorSpec};
use paramstore::precision::ParamPrecision;

use crate::matopt::{MatrixRule, MatrixShape, MatrixState};
use crate::roles::{ParamInfo, ParamRole};

/// The element-wise rules by their served names.
const ELEMENT_RULES: [&str; 4] = ["adamw", "lion", "sgd", "adafactor"];

/// One update rule with its constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RuleChoice {
    Element(Rule),
    Matrix(MatrixRule),
}

#[derive(serde::Deserialize)]
#[serde(tag = "rule", rename_all = "snake_case", deny_unknown_fields)]
enum ElementJson {
    Adamw {
        #[serde(default = "beta1_adam")]
        beta1: f32,
        #[serde(default = "beta2_adam")]
        beta2: f32,
        #[serde(default = "eps_adam")]
        eps: f32,
        #[serde(default)]
        weight_decay: f32,
    },
    Lion {
        #[serde(default = "beta1_adam")]
        beta1: f32,
        #[serde(default = "beta2_lion")]
        beta2: f32,
        #[serde(default)]
        weight_decay: f32,
    },
    Sgd {
        momentum: f32,
        #[serde(default)]
        nesterov: bool,
        #[serde(default)]
        weight_decay: f32,
    },
    Adafactor {
        #[serde(default = "adafactor_decay")]
        decay: f32,
        #[serde(default = "adafactor_eps")]
        eps: f32,
        #[serde(default = "one")]
        clip_threshold: f32,
        #[serde(default)]
        weight_decay: f32,
    },
}

fn beta1_adam() -> f32 {
    0.9
}
fn beta2_adam() -> f32 {
    0.999
}
fn eps_adam() -> f32 {
    1e-8
}
fn beta2_lion() -> f32 {
    0.99
}
fn adafactor_decay() -> f32 {
    0.8
}
fn adafactor_eps() -> f32 {
    1e-30
}
fn one() -> f32 {
    1.0
}

impl RuleChoice {
    /// A rule from its served JSON: `{"rule": <name>, <constants>}`, or a bare name with every default.
    pub fn from_json(value: &serde_json::Value) -> Result<RuleChoice, String> {
        let value = match value {
            serde_json::Value::String(name) => serde_json::json!({ "rule": name }),
            other => other.clone(),
        };
        let name = value.get("rule").and_then(|r| r.as_str()).ok_or("a rule needs a \"rule\" name")?.to_string();
        if ELEMENT_RULES.contains(&name.as_str()) {
            let rule = match serde_json::from_value::<ElementJson>(value).map_err(|e| format!("{name}: {e}"))? {
                ElementJson::Adamw { beta1, beta2, eps, weight_decay } => Rule::AdamW { adam: crate::Adam { beta1, beta2, eps }, wd: weight_decay },
                ElementJson::Lion { beta1, beta2, weight_decay } => Rule::Lion { beta1, beta2, wd: weight_decay },
                ElementJson::Sgd { momentum, nesterov, weight_decay } => Rule::SgdMomentum { momentum, wd: weight_decay, nesterov },
                ElementJson::Adafactor { decay, eps, clip_threshold, weight_decay } => Rule::Adafactor { decay, eps, clip_threshold, wd: weight_decay },
            };
            let choice = RuleChoice::Element(rule);
            choice.validate_constants()?;
            return Ok(choice);
        }
        let rule = serde_json::from_value::<MatrixRule>(value).map_err(|e| format!("{name}: {e} (the rules are {}, muon, hyperball, muon_gs, samuon, variance_adaptive_muon, monarch_muon, shampoo, soap)", ELEMENT_RULES.join(", ")))?;
        rule.validate_constants()?;
        Ok(RuleChoice::Matrix(rule))
    }

    /// The JSON [`Self::from_json`] reads, every constant written out.
    pub fn to_json(&self) -> serde_json::Value {
        match *self {
            RuleChoice::Element(Rule::AdamW { adam, wd }) => serde_json::json!({"rule": "adamw", "beta1": adam.beta1, "beta2": adam.beta2, "eps": adam.eps, "weight_decay": wd}),
            RuleChoice::Element(Rule::Lion { beta1, beta2, wd }) => serde_json::json!({"rule": "lion", "beta1": beta1, "beta2": beta2, "weight_decay": wd}),
            RuleChoice::Element(Rule::SgdMomentum { momentum, wd, nesterov }) => serde_json::json!({"rule": "sgd", "momentum": momentum, "nesterov": nesterov, "weight_decay": wd}),
            RuleChoice::Element(Rule::Adafactor { decay, eps, clip_threshold, wd }) => {
                serde_json::json!({"rule": "adafactor", "decay": decay, "eps": eps, "clip_threshold": clip_threshold, "weight_decay": wd})
            }
            RuleChoice::Matrix(m) => serde_json::to_value(m).expect("a matrix rule serializes"),
        }
    }

    /// The rule's versioned specification.
    pub fn version(&self) -> String {
        match self {
            RuleChoice::Element(r) => format!("{}/1", r.name()),
            RuleChoice::Matrix(m) => m.version().to_string(),
        }
    }

    /// The rule's decoupled (or, for SGD, coupled) weight decay.
    pub fn weight_decay(&self) -> f32 {
        match self {
            RuleChoice::Element(Rule::AdamW { wd, .. } | Rule::Lion { wd, .. } | Rule::SgdMomentum { wd, .. } | Rule::Adafactor { wd, .. }) => *wd,
            RuleChoice::Matrix(m) => match m {
                MatrixRule::Muon(r) => r.weight_decay,
                MatrixRule::MuonGs(r) => r.weight_decay,
                MatrixRule::Hyperball(_) => 0.0,
                MatrixRule::SaMuon(r) => r.weight_decay,
                MatrixRule::VarianceAdaptiveMuon(r) => r.weight_decay,
                MatrixRule::MonarchMuon(r) => r.weight_decay,
                MatrixRule::Shampoo(r) => r.weight_decay,
                MatrixRule::Soap(r) => r.weight_decay,
            },
        }
    }

    /// The same rule with weight decay `wd`. Refused for a rule that fixes the weight norm (hyperball) and any
    /// non-zero decay.
    pub fn with_weight_decay(self, wd: f32) -> Result<RuleChoice, String> {
        let mut out = self;
        match &mut out {
            RuleChoice::Element(Rule::AdamW { wd: w, .. } | Rule::Lion { wd: w, .. } | Rule::SgdMomentum { wd: w, .. } | Rule::Adafactor { wd: w, .. }) => *w = wd,
            RuleChoice::Matrix(m) => match m {
                MatrixRule::Muon(r) => r.weight_decay = wd,
                MatrixRule::MuonGs(r) => r.weight_decay = wd,
                MatrixRule::Hyperball(_) if wd == 0.0 => {}
                MatrixRule::Hyperball(_) => return Err(format!("hyperball holds every weight at a fixed norm; a weight decay of {wd} has no meaning for it")),
                MatrixRule::SaMuon(r) => r.weight_decay = wd,
                MatrixRule::VarianceAdaptiveMuon(r) => r.weight_decay = wd,
                MatrixRule::MonarchMuon(r) => r.weight_decay = wd,
                MatrixRule::Shampoo(r) => r.weight_decay = wd,
                MatrixRule::Soap(r) => r.weight_decay = wd,
            },
        }
        Ok(out)
    }

    fn validate_constants(&self) -> Result<(), String> {
        let rate = |name: &str, field: &str, v: f32| if (0.0..1.0).contains(&v) { Ok(()) } else { Err(format!("{name}: {field} {v} is not in [0, 1)")) };
        let wd = self.weight_decay();
        if !(wd.is_finite() && wd >= 0.0) {
            return Err(format!("weight_decay {wd} is not a finite non-negative number"));
        }
        match *self {
            RuleChoice::Element(Rule::AdamW { adam, .. }) => {
                rate("adamw", "beta1", adam.beta1)?;
                rate("adamw", "beta2", adam.beta2)?;
                if !(adam.eps.is_finite() && adam.eps > 0.0) {
                    return Err(format!("adamw: eps {} is not a finite positive number", adam.eps));
                }
                Ok(())
            }
            RuleChoice::Element(Rule::Lion { beta1, beta2, .. }) => rate("lion", "beta1", beta1).and(rate("lion", "beta2", beta2)),
            RuleChoice::Element(Rule::SgdMomentum { momentum, .. }) => rate("sgd", "momentum", momentum),
            RuleChoice::Element(Rule::Adafactor { decay, eps, clip_threshold, .. }) => {
                if !(decay > 0.0 && decay <= 1.0 && eps.is_finite() && eps > 0.0 && clip_threshold.is_finite() && clip_threshold > 0.0) {
                    return Err(format!("adafactor: decay {decay} must be in (0, 1], eps {eps} and clip_threshold {clip_threshold} finite and positive"));
                }
                Ok(())
            }
            RuleChoice::Matrix(_) => Ok(()),
        }
    }
}

/// The rule, learning-rate scale and weight decay of every tensor of one role.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupSpec {
    pub role: ParamRole,
    /// `None`: the spec's default rule.
    pub rule: Option<RuleChoice>,
    pub lr_scale: f32,
    /// `None`: the rule's own weight decay.
    pub weight_decay: Option<f32>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct GroupJson {
    role: ParamRole,
    #[serde(default)]
    rule: Option<serde_json::Value>,
    #[serde(default = "one")]
    lr_scale: f32,
    #[serde(default)]
    weight_decay: Option<f32>,
}

/// What updates a run's parameters (`FitOpts::optimizer`).
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizerSpec {
    /// The rule of every tensor no group gives one.
    pub rule: RuleChoice,
    /// At most one per role.
    pub groups: Vec<GroupSpec>,
    /// Measure [`OptimizerDiagnostics`] every this many applied updates (0: never).
    pub diagnostics_every: u32,
}

impl OptimizerSpec {
    /// A spec of one rule for every tensor.
    pub fn uniform(rule: RuleChoice) -> OptimizerSpec {
        OptimizerSpec { rule, groups: Vec::new(), diagnostics_every: 0 }
    }

    /// The served JSON: `{"rule": <name>, <constants>, "groups": [{"role", "rule", "lr_scale", "weight_decay"}],
    /// "diagnostics_every": N}`. A group's rule is a name (every default) or an object like the top level's.
    pub fn from_json(value: &serde_json::Value) -> Result<OptimizerSpec, String> {
        let mut object = value.as_object().cloned().ok_or("optimizer: not a JSON object")?;
        let groups = match object.remove("groups") {
            None => Vec::new(),
            Some(g) => serde_json::from_value::<Vec<GroupJson>>(g).map_err(|e| format!("optimizer.groups: {e}"))?,
        };
        let diagnostics_every = match object.remove("diagnostics_every") {
            None => 0,
            Some(n) => n.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or("optimizer.diagnostics_every: not a step count")?,
        };
        let rule = RuleChoice::from_json(&serde_json::Value::Object(object)).map_err(|e| format!("optimizer: {e}"))?;
        let mut seen = std::collections::BTreeSet::new();
        let groups = groups
            .into_iter()
            .map(|g| {
                if !seen.insert(g.role) {
                    return Err(format!("optimizer.groups: role {} is named twice", g.role.name()));
                }
                if !(g.lr_scale.is_finite() && g.lr_scale >= 0.0) {
                    return Err(format!("optimizer.groups[{}]: lr_scale {} is not a finite non-negative number", g.role.name(), g.lr_scale));
                }
                if let Some(wd) = g.weight_decay.filter(|wd| !(wd.is_finite() && *wd >= 0.0)) {
                    return Err(format!("optimizer.groups[{}]: weight_decay {wd} is not a finite non-negative number", g.role.name()));
                }
                let rule = g.rule.as_ref().map(RuleChoice::from_json).transpose().map_err(|e| format!("optimizer.groups[{}]: {e}", g.role.name()))?;
                Ok(GroupSpec { role: g.role, rule, lr_scale: g.lr_scale, weight_decay: g.weight_decay })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(OptimizerSpec { rule, groups, diagnostics_every })
    }

    /// The JSON [`Self::from_json`] reads, every constant written out: what a saved state's identity records.
    pub fn to_json(&self) -> serde_json::Value {
        let mut out = self.rule.to_json();
        if !self.groups.is_empty() {
            out["groups"] = self
                .groups
                .iter()
                .map(|g| serde_json::json!({"role": g.role, "rule": g.rule.map(|r| r.to_json()), "lr_scale": g.lr_scale, "weight_decay": g.weight_decay}))
                .collect();
        }
        if self.diagnostics_every > 0 {
            out["diagnostics_every"] = self.diagnostics_every.into();
        }
        out
    }

    /// Whether resolving the spec needs the model's roles: a group, or a matrix rule anywhere.
    pub fn needs_roles(&self) -> bool {
        !self.groups.is_empty() || matches!(self.rule, RuleChoice::Matrix(_))
    }

    /// Every tensor of `params` (the model's declared order) with its rule and learning-rate scale. Refused, naming
    /// the tensor or role: a tensor listed twice (a tied tensor is one tensor, updated once), a group naming a role
    /// the model has none of, a non-matrix role left to a matrix rule, a matrix rule on a tensor with no matrix shape.
    pub fn resolve(&self, params: &[ParamInfo]) -> Result<Vec<ResolvedParam>, String> {
        let mut names = std::collections::BTreeSet::new();
        if let Some(dup) = params.iter().find(|p| !names.insert(p.name.as_str())) {
            return Err(format!("{} is listed twice; a tensor shared between roles is one tensor of role tied", dup.name));
        }
        if let Some(g) = self.groups.iter().find(|g| !params.iter().any(|p| p.role == g.role)) {
            return Err(format!("optimizer.groups names role {}, and this model has no tensor of that role", g.role.name()));
        }
        let mut uncovered = std::collections::BTreeSet::new();
        let resolved = params
            .iter()
            .filter_map(|p| {
                let group = self.groups.iter().find(|g| g.role == p.role);
                let rule = group.and_then(|g| g.rule).unwrap_or(self.rule);
                if matches!(rule, RuleChoice::Matrix(_)) && group.and_then(|g| g.rule).is_none() && !p.role.is_hidden_matrix() {
                    uncovered.insert(p.role.name());
                    return None;
                }
                Some(resolve_one(p, rule, group))
            })
            .collect::<Result<Vec<_>, String>>()?;
        if !uncovered.is_empty() {
            let roles: Vec<&str> = uncovered.into_iter().collect();
            return Err(format!("{} updates matrices only; give the role(s) {} a rule in optimizer.groups", self.rule.version(), roles.join(", ")));
        }
        Ok(resolved)
    }

    /// The spec over tensors whose roles the model does not declare (an element-wise rule without groups): each
    /// tensor, by name and size, gets the default rule.
    pub fn resolve_unroled(&self, params: &[(String, usize)]) -> Result<Vec<ResolvedParam>, String> {
        if self.needs_roles() {
            return Err(format!("{}: this model declares no parameter roles, so it can be trained only by one element-wise rule without groups", self.rule.version()));
        }
        Ok(params.iter().map(|(name, numel)| ResolvedParam { name: name.clone(), shape: vec![*numel], role: None, rule: self.rule, lr_scale: 1.0 }).collect())
    }
}

fn resolve_one(p: &ParamInfo, rule: RuleChoice, group: Option<&GroupSpec>) -> Result<ResolvedParam, String> {
    let rule = match group.and_then(|g| g.weight_decay) {
        Some(wd) => rule.with_weight_decay(wd),
        None => Ok(rule),
    }
    .map_err(|e| format!("{}: {e}", p.name))?;
    if let RuleChoice::Matrix(m) = rule {
        let shape = p.matrix().ok_or_else(|| format!("{}: {} updates matrices, and this tensor's shape is {:?}", p.name, m.version(), p.shape))?;
        m.validate(shape).map_err(|e| format!("{}: {e}", p.name))?;
    }
    Ok(ResolvedParam { name: p.name.clone(), shape: p.shape.clone(), role: Some(p.role), rule, lr_scale: group.map_or(1.0, |g| g.lr_scale) })
}

/// One tensor's resolved settings.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedParam {
    pub name: String,
    pub shape: Vec<usize>,
    /// `None` for a model that declares no roles.
    pub role: Option<ParamRole>,
    pub rule: RuleChoice,
    pub lr_scale: f32,
}

impl ResolvedParam {
    fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    fn matrix(&self) -> Option<MatrixShape> {
        ParamInfo { name: self.name.clone(), shape: self.shape.clone(), role: self.role.unwrap_or(ParamRole::Vector) }.matrix()
    }

    fn group(&self) -> &'static str {
        self.role.map_or("all", |r| r.name())
    }
}

/// The resolved parameter groups as a report states them: per group its rule, scale, decay and tensors.
pub fn resolved_json(params: &[ResolvedParam]) -> serde_json::Value {
    let mut groups: std::collections::BTreeMap<&str, (serde_json::Value, f32, Vec<&str>, usize)> = std::collections::BTreeMap::new();
    for p in params {
        let entry = groups.entry(p.group()).or_insert_with(|| (p.rule.to_json(), p.lr_scale, Vec::new(), 0));
        entry.2.push(&p.name);
        entry.3 += p.numel();
    }
    groups
        .into_iter()
        .map(|(group, (rule, lr_scale, tensors, numel))| serde_json::json!({"group": group, "rule": rule, "lr_scale": lr_scale, "tensors": tensors.len(), "parameters": numel}))
        .collect()
}

/// One parameter group's optimizer measurements on a diagnostic step (see the module docs).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct GroupDiagnostics {
    pub group: String,
    pub weight_norm: f64,
    pub grad_norm: f64,
    pub update_norm: f64,
    pub momentum_norm: f64,
    pub update_weight_ratio: f64,
    pub nonfinite_grads: u64,
    pub elements: u64,
    /// Mean over the group's matrices under a matrix rule; `None` without one.
    pub orthogonality_residual: Option<f64>,
    /// Mean over the group's matrices; `None` for a group without matrices.
    pub effective_rank: Option<f64>,
}

/// What a diagnostic step measured, and what measuring it cost.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct OptimizerDiagnostics {
    /// The applied update (1-based) the measurement was taken at.
    pub update: u32,
    pub groups: Vec<GroupDiagnostics>,
    /// Wall seconds the measurement added to the step.
    pub seconds: f64,
}

/// What one host step did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HostStep {
    /// The global gradient norm after the accumulation scale, when the step clipped.
    pub grad_norm: Option<f32>,
    pub diagnostics: Option<OptimizerDiagnostics>,
}

/// One host tensor's `(value, gradient)`, read and written by the streamed optimizer in tiles: the element-wise
/// update of every host-side optimizer ([`HostOptimizer`], `crate::hostopt::HostAdam`).
pub(crate) struct HostTensor<'a> {
    pub(crate) value: &'a mut [f32],
    pub(crate) grad: &'a [f32],
}

impl ParamTiles for HostTensor<'_> {
    fn read_value(&mut self, _ti: usize, start: usize, out: &mut [f32]) -> io::Result<()> {
        out.copy_from_slice(&self.value[start..start + out.len()]);
        Ok(())
    }

    fn write_value(&mut self, _ti: usize, start: usize, vals: &[f32], _rnd: Rounding) -> io::Result<()> {
        self.value[start..start + vals.len()].copy_from_slice(vals);
        Ok(())
    }

    fn read_grad(&mut self, _ti: usize, start: usize, out: &mut [f32]) -> io::Result<()> {
        out.copy_from_slice(&self.grad[start..start + out.len()]);
        Ok(())
    }
}

/// Elements one tile of an element-wise tensor's host update covers.
const TILE: usize = 1 << 20;

enum TensorState {
    Element(Box<StreamedOptimizer<BlockStateStorage<MemBacking>>>),
    /// Created at the tensor's first update (a rule may read the weight then).
    Matrix(Option<MatrixState>),
    /// Owned by another rank ([`TensorOwnership`]): no state here, updated there.
    Elsewhere,
}

/// Which rank of a data-parallel group owns each trained tensor of a host optimizer (see the module docs).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TensorOwnership {
    pub world: usize,
    pub rank: usize,
    /// The owning rank of each tensor, in the optimizer's tensor order.
    pub owners: Vec<usize>,
}

impl TensorOwnership {
    /// The whole-tensor layout of `sizes` (elements per tensor, in order) over `world` ranks, as seen by `rank`:
    /// largest tensors first, each to the least-loaded rank, ties to the earlier tensor and the lower rank.
    pub fn whole_tensors(sizes: &[usize], world: usize, rank: usize) -> Result<TensorOwnership, String> {
        if world == 0 || rank >= world {
            return Err(format!("rank {rank} is not one of a world of {world}"));
        }
        let mut order: Vec<usize> = (0..sizes.len()).collect();
        order.sort_by(|&a, &b| sizes[b].cmp(&sizes[a]).then(a.cmp(&b)));
        let mut load = vec![0usize; world];
        let mut owners = vec![0usize; sizes.len()];
        for i in order {
            let owner = (0..world).min_by_key(|&r| (load[r], r)).expect("a world of at least one rank");
            owners[i] = owner;
            load[owner] += sizes[i];
        }
        Ok(TensorOwnership { world, rank, owners })
    }

    fn owns(&self, i: usize) -> bool {
        self.owners[i] == self.rank
    }
}

/// The host optimizer of a [`OptimizerSpec`] (see the module docs).
pub struct HostOptimizer {
    spec: OptimizerSpec,
    params: Vec<ResolvedParam>,
    states: Vec<TensorState>,
    seed: u64,
    /// `Some` under optimizer-state sharding: this rank updates only the tensors it owns.
    ownership: Option<TensorOwnership>,
}

impl HostOptimizer {
    /// The parameter groups this optimizer resolved, as [`resolved_json`] states them.
    pub fn resolved(&self) -> serde_json::Value {
        resolved_json(&self.params)
    }
}

/// The parameter access a host step needs (a model's `read_weight`, `write_weight` and `read_grad`).
pub trait HostParams {
    fn read_weight(&self, name: &str) -> Vec<f32>;
    fn write_weight(&self, name: &str, data: &[f32]);
    fn read_grad(&self, name: &str) -> Vec<f32>;
}

const STATE_FORMAT: &str = "brain-host-optimizer/1";

impl HostOptimizer {
    /// The host optimizer of `spec` over `params` (resolved by [`OptimizerSpec::resolve`] or `resolve_unroled`);
    /// `seed` keys any stochastic rounding of element-wise state (none for its f32 state).
    pub fn new(spec: OptimizerSpec, params: Vec<ResolvedParam>, seed: u64) -> Result<HostOptimizer, String> {
        HostOptimizer::build(spec, params, seed, None)
    }

    /// The host optimizer of `spec` over `params` as rank `rank` of a data-parallel group of `world` that shards its
    /// optimizer state by whole tensors ([`TensorOwnership::whole_tensors`]): this rank keeps state for, and updates,
    /// only the tensors it owns, and [`Self::step_owned`] hands every rank the owners' values. Diagnostics are refused
    /// (each rank would measure only its own tensors).
    pub fn new_owned(spec: OptimizerSpec, params: Vec<ResolvedParam>, seed: u64, world: usize, rank: usize) -> Result<HostOptimizer, String> {
        if spec.diagnostics_every > 0 {
            return Err("optimizer diagnostics measure every tensor's update on one rank; under optimizer-state sharding each rank updates only the tensors it owns, so diagnostics are not taken there".into());
        }
        let ownership = TensorOwnership::whole_tensors(&params.iter().map(ResolvedParam::numel).collect::<Vec<_>>(), world, rank)?;
        HostOptimizer::build(spec, params, seed, Some(ownership))
    }

    /// The tensor ownership this optimizer updates under, `None` when it updates every tensor.
    pub fn ownership(&self) -> Option<&TensorOwnership> {
        self.ownership.as_ref()
    }

    fn build(spec: OptimizerSpec, params: Vec<ResolvedParam>, seed: u64, ownership: Option<TensorOwnership>) -> Result<HostOptimizer, String> {
        let states = params
            .iter()
            .enumerate()
            .map(|(i, p)| match p.rule {
                _ if ownership.as_ref().is_some_and(|o| !o.owns(i)) => Ok(TensorState::Elsewhere),
                RuleChoice::Matrix(_) => Ok(TensorState::Matrix(None)),
                RuleChoice::Element(rule) => {
                    let row_len = matches!(rule, Rule::Adafactor { .. }).then(|| p.matrix().map(|m| m.cols)).flatten();
                    let specs = vec![TensorSpec { name: p.name.clone(), numel: p.numel(), precision: ParamPrecision::FP32, row_len, projection: None }];
                    let tile = optim::streamed::effective_tile(&specs, TILE);
                    let layout = state_layout(&rule, &specs);
                    let storage = BlockStateStorage::new(layout.clone(), MemBacking::zeroed(layout.total_bytes()), tile).map_err(|e| format!("{}: {e}", p.name))?;
                    let opt = StreamedOptimizer::new(rule, specs, storage, seed, tile).map_err(|e| format!("{}: {e}", p.name))?;
                    Ok(TensorState::Element(Box::new(opt)))
                }
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(HostOptimizer { spec, params, states, seed, ownership })
    }

    pub fn spec(&self) -> &OptimizerSpec {
        &self.spec
    }

    pub fn params(&self) -> &[ResolvedParam] {
        &self.params
    }

    /// One update `t` (1-based) of every tensor at base rate `lr`, every tensor's weight decay multiplied by
    /// `wd_factor` (a schedule's), the gradients multiplied by the accumulation `extra_scale` and the global clip over
    /// all of them.
    pub fn step(&mut self, model: &dyn HostParams, t: u32, lr: f32, wd_factor: f32, clip: Option<f32>, extra_scale: f32) -> io::Result<HostStep> {
        let grads: Vec<Vec<f32>> = self.params.iter().map(|p| model.read_grad(&p.name)).collect();
        for (p, g) in self.params.iter().zip(&grads) {
            if g.len() != p.numel() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: {} gradient values for {} parameters", p.name, g.len(), p.numel())));
            }
        }
        let sum_sq: f64 = grads.iter().flatten().map(|&g| f64::from(g) * f64::from(g)).sum();
        let multiplier = optim::grad_multiplier(sum_sq, clip, extra_scale);
        let grad_norm = clip.map(|_| sum_sq.sqrt() as f32 * extra_scale);
        let diagnose = self.spec.diagnostics_every > 0 && t.is_multiple_of(self.spec.diagnostics_every);
        let mut measured = std::time::Duration::ZERO;
        let mut groups: Vec<(String, GroupAccumulator)> = Vec::new();
        for (i, g) in grads.iter().enumerate() {
            if matches!(self.states[i], TensorState::Elsewhere) {
                continue;
            }
            let p = self.params[i].clone();
            let rule = p.rule.with_weight_decay(p.rule.weight_decay() * wd_factor).map_err(io::Error::other)?;
            let lr_eff = lr * p.lr_scale;
            let mut w = model.read_weight(&p.name);
            let before = diagnose.then(|| w.clone());
            match (&mut self.states[i], rule) {
                (TensorState::Element(opt), RuleChoice::Element(rule)) => {
                    opt.set_rule(rule);
                    opt.set_position(t - 1, self.seed);
                    opt.begin_step();
                    opt.update_tensor(&mut HostTensor { value: &mut w, grad: g }, 0, lr_eff, multiplier)?;
                }
                (TensorState::Matrix(state), RuleChoice::Matrix(m)) => {
                    let shape = p.matrix().expect("resolve checked the matrix shape");
                    let state = state.get_or_insert_with(|| m.new_state(shape, &w));
                    let scalars = StepScalars { t, lr: lr_eff, grad_scale: multiplier, bias_corrections: (1.0, 1.0) };
                    m.update(shape, &mut w, g, state, scalars).map_err(io::Error::other)?;
                }
                _ => unreachable!("a tensor's state matches its rule's kind"),
            }
            model.write_weight(&p.name, &w);
            if let Some(before) = before {
                let lap = std::time::Instant::now();
                let momentum = self.momentum(i)?;
                let facts = TensorFacts::measure(&p, &rule, &before, &w, g, multiplier, lr_eff, momentum.as_deref());
                match groups.iter_mut().find(|(name, _)| name == p.group()) {
                    Some((_, acc)) => acc.add(&facts),
                    None => {
                        let mut acc = GroupAccumulator::default();
                        acc.add(&facts);
                        groups.push((p.group().to_string(), acc));
                    }
                }
                measured += lap.elapsed();
            }
        }
        let diagnostics = diagnose.then(|| OptimizerDiagnostics { update: t, groups: groups.into_iter().map(|(name, acc)| acc.finish(name)).collect(), seconds: measured.as_secs_f64() });
        Ok(HostStep { grad_norm, diagnostics })
    }

    /// [`Self::step`] under whole-tensor ownership: this rank updates the tensors it owns from the reduced gradients
    /// every rank holds, then every owning rank in turn broadcasts its updated values over `group` (one payload per
    /// owner, its tensors in order) and every other rank writes them into `model`. Every rank of the group makes the
    /// same call. A transport failure part way leaves some tensors updated on some ranks: the run then ends as the
    /// job's failure, and the job restarts from its last committed generation.
    #[allow(clippy::too_many_arguments)] // `step`'s scalars plus the group and this rank
    pub fn step_owned(&mut self, model: &dyn HostParams, group: &dyn crate::Collective, rank: usize, t: u32, lr: f32, wd_factor: f32, clip: Option<f32>, extra_scale: f32) -> Result<HostStep, crate::collective::CollectiveError> {
        use crate::collective::{CollectiveError, Payload};
        let ownership = self.ownership.clone().ok_or_else(|| CollectiveError::Transport("step_owned: this host optimizer updates every tensor; it was not built with an ownership".into()))?;
        if (ownership.world, ownership.rank) != (group.world_size(), rank) {
            return Err(CollectiveError::Transport(format!("the optimizer owns tensors as rank {} of {}, the group is rank {rank} of {}", ownership.rank, ownership.world, group.world_size())));
        }
        let host = self.step(model, t, lr, wd_factor, clip, extra_scale).map_err(|e| CollectiveError::Transport(format!("host update: {e}")))?;
        for owner in 0..ownership.world {
            let owned: Vec<usize> = (0..self.params.len()).filter(|&i| ownership.owners[i] == owner).collect();
            if owned.is_empty() {
                continue;
            }
            let local = if owner == rank { owned.iter().flat_map(|&i| model.read_weight(&self.params[i].name)).collect() } else { Vec::new() };
            let values = pollster::block_on(group.broadcast(rank, Payload::f32(local), owner))?.data;
            if owner == rank {
                continue;
            }
            let expected: usize = owned.iter().map(|&i| self.params[i].numel()).sum();
            if values.len() != expected {
                return Err(CollectiveError::Transport(format!("rank {owner} broadcast {} updated values, its tensors hold {expected}", values.len())));
            }
            let mut at = 0;
            for &i in &owned {
                let n = self.params[i].numel();
                model.write_weight(&self.params[i].name, &values[at..at + n]);
                at += n;
            }
        }
        Ok(host)
    }

    /// Tensor `i`'s first state slot (its momentum), when its rule keeps one.
    fn momentum(&mut self, i: usize) -> io::Result<Option<Vec<f32>>> {
        let numel = self.params[i].numel();
        match &mut self.states[i] {
            TensorState::Element(opt) => {
                if opt.rule().slots().is_empty() {
                    return Ok(None);
                }
                let tile = opt.tile_elems();
                let mut out = vec![0f32; numel];
                for start in (0..numel).step_by(tile) {
                    let n = tile.min(numel - start);
                    opt.state_mut().read_tile(0, 0, start, &mut out[start..start + n])?;
                }
                Ok(Some(out))
            }
            TensorState::Matrix(state) => Ok(state.as_ref().map(|s| s.slots[0].clone())),
            TensorState::Elsewhere => Ok(None),
        }
    }

    /// Write the state atomically to `path`: every tensor's slots, after `applied` updates.
    pub fn save(&mut self, path: &std::path::Path, applied: u32) -> io::Result<()> {
        let mut blobs: Vec<(String, Vec<u8>)> = Vec::with_capacity(self.params.len());
        for i in 0..self.params.len() {
            let numel = self.params[i].numel();
            let blob = match &mut self.states[i] {
                TensorState::Element(opt) => {
                    let mut bytes = Vec::new();
                    let tile = opt.tile_elems();
                    let mut buf = vec![0f32; tile];
                    for slot in 0..opt.rule().slots().len() {
                        for start in (0..numel).step_by(tile) {
                            let n = tile.min(numel - start);
                            opt.state_mut().read_tile(0, slot, start, &mut buf[..n])?;
                            buf[..n].iter().for_each(|v| bytes.extend_from_slice(&v.to_le_bytes()));
                        }
                    }
                    opt.export_factored(&mut bytes)?;
                    bytes
                }
                TensorState::Matrix(None) | TensorState::Elsewhere => Vec::new(),
                TensorState::Matrix(Some(state)) => state.to_bytes(),
            };
            blobs.push((self.params[i].name.clone(), blob));
        }
        let mut header = serde_json::json!({
            "format": STATE_FORMAT,
            "applied": applied,
            "optimizer": self.spec.to_json(),
            "tensors": blobs.iter().map(|(name, blob)| serde_json::json!({"name": name, "bytes": blob.len()})).collect::<Vec<_>>(),
        });
        // Absent for an optimizer that updates every tensor, so its states keep their bytes.
        if let Some(ownership) = &self.ownership {
            header["ownership"] = serde_json::json!(ownership);
        }
        let header = serde_json::to_vec(&header).map_err(io::Error::other)?;
        let mut out = Vec::with_capacity(8 + header.len() + blobs.iter().map(|(_, b)| b.len()).sum::<usize>());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(&header);
        blobs.iter().for_each(|(_, b)| out.extend_from_slice(b));
        checkpoint::st::write_durable(path, &out)
    }

    /// Read back what [`Self::save`] wrote after `applied` updates, refusing a state of another optimizer, another
    /// tensor set or another position.
    pub fn restore(&mut self, path: &std::path::Path, applied: u32) -> io::Result<()> {
        let bad = |why: String| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {why}", path.display()));
        let bytes = std::fs::read(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        let len = bytes.get(..8).map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")) as usize).ok_or_else(|| bad("truncated".into()))?;
        let header: serde_json::Value = bytes.get(8..8 + len).and_then(|h| serde_json::from_slice(h).ok()).ok_or_else(|| bad("no readable header".into()))?;
        if header["format"] != STATE_FORMAT {
            return Err(bad(format!("not a {STATE_FORMAT} state")));
        }
        if header["applied"] != applied {
            return Err(bad(format!("saved after {} updates, the run resumes after {applied}", header["applied"])));
        }
        if header["optimizer"] != checkpoint::st::as_stored(&self.spec.to_json()) {
            return Err(bad("saved by a different optimizer".into()));
        }
        let saved_ownership: Option<TensorOwnership> = header.get("ownership").map(|o| serde_json::from_value(o.clone())).transpose().map_err(|e| bad(format!("an unreadable tensor ownership: {e}")))?;
        if saved_ownership != self.ownership {
            let describe = |o: &Option<TensorOwnership>| o.as_ref().map_or("every tensor on every rank".to_string(), |o| format!("whole tensors owned over {} ranks, as rank {}", o.world, o.rank));
            return Err(bad(format!("saved with {}, this run holds {}: an optimizer-sharded host state resumes only on the layout it was saved by", describe(&saved_ownership), describe(&self.ownership))));
        }
        let tensors = header["tensors"].as_array().ok_or_else(|| bad("no tensor list".into()))?;
        if tensors.len() != self.params.len() || tensors.iter().zip(&self.params).any(|(t, p)| t["name"] != p.name.as_str()) {
            return Err(bad("saved over a different set of tensors".into()));
        }
        let mut at = 8 + len;
        for (i, t) in tensors.iter().enumerate() {
            let n = t["bytes"].as_u64().ok_or_else(|| bad("a tensor without a size".into()))? as usize;
            let blob = bytes.get(at..at + n).ok_or_else(|| bad("truncated".into()))?;
            at += n;
            let numel = self.params[i].numel();
            match &mut self.states[i] {
                TensorState::Elsewhere if blob.is_empty() => {}
                TensorState::Elsewhere => return Err(bad(format!("{}: state saved for a tensor another rank owns", self.params[i].name))),
                TensorState::Element(opt) => {
                    let slots = opt.rule().slots().len();
                    if blob.len() < 4 * slots * numel {
                        return Err(bad(format!("{}: {} bytes of state, {} slots of {numel} need more", self.params[i].name, blob.len(), slots)));
                    }
                    let values: Vec<f32> = blob[..4 * slots * numel].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                    let tile = opt.tile_elems();
                    for slot in 0..slots {
                        for start in (0..numel).step_by(tile) {
                            let n = tile.min(numel - start);
                            let from = slot * numel + start;
                            opt.state_mut().write_tile(0, slot, start, &values[from..from + n], Rounding::NEAREST)?;
                        }
                    }
                    let mut rest = &blob[4 * slots * numel..];
                    opt.import_factored(&mut rest)?;
                    if !rest.is_empty() {
                        return Err(bad(format!("{}: trailing state bytes", self.params[i].name)));
                    }
                }
                TensorState::Matrix(state) => {
                    *state = if blob.is_empty() {
                        None
                    } else {
                        let RuleChoice::Matrix(m) = self.params[i].rule else { unreachable!("a matrix state belongs to a matrix rule") };
                        let shape = self.params[i].matrix().expect("resolve checked the matrix shape");
                        Some(MatrixState::from_bytes(blob, &m.state_lengths(shape)).map_err(|e| bad(format!("{}: {e}", self.params[i].name)))?)
                    };
                }
            }
        }
        if at != bytes.len() {
            return Err(bad("trailing bytes".into()));
        }
        Ok(())
    }
}

/// One tensor's measurements on a diagnostic step.
struct TensorFacts {
    weight_sq: f64,
    grad_sq: f64,
    update_sq: f64,
    momentum_sq: f64,
    nonfinite: u64,
    elements: u64,
    residual: Option<f64>,
    effective_rank: Option<f64>,
}

impl TensorFacts {
    #[allow(clippy::too_many_arguments)] // one tensor's before/after and the scalars of its step
    fn measure(p: &ResolvedParam, rule: &RuleChoice, before: &[f32], after: &[f32], g: &[f32], multiplier: f32, lr: f32, momentum: Option<&[f32]>) -> TensorFacts {
        let sq = |x: &[f32]| x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
        let grad_sq = g.iter().map(|&v| f64::from(v * multiplier).powi(2)).filter(|v| v.is_finite()).sum();
        let update: Vec<f32> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        let (residual, effective_rank) = match p.matrix() {
            Some(shape) => {
                // The update with its decoupled decay taken out: what the rule's direction contributed.
                let wd = rule.weight_decay();
                let direction: Vec<f64> = update.iter().zip(before).map(|(&u, &b)| f64::from(u) + f64::from(lr) * f64::from(wd) * f64::from(b)).collect();
                let singular = singular_values(&direction, shape);
                let mean = singular.iter().sum::<f64>() / singular.len().max(1) as f64;
                let residual = (matches!(rule, RuleChoice::Matrix(_)) && mean > 0.0).then(|| (singular.iter().map(|s| (s / mean - 1.0).powi(2)).sum::<f64>() / singular.len() as f64).sqrt());
                (residual, Some(crate::hostmath::matrix::effective_rank(&singular)))
            }
            None => (None, None),
        };
        TensorFacts {
            weight_sq: sq(before),
            grad_sq,
            update_sq: sq(&update),
            momentum_sq: momentum.map_or(0.0, sq),
            nonfinite: g.iter().filter(|v| !v.is_finite()).count() as u64,
            elements: g.len() as u64,
            residual,
            effective_rank,
        }
    }
}

/// The singular values of `a` (`shape`) from the eigenvalues of its short-side Gram matrix.
fn singular_values(a: &[f64], shape: MatrixShape) -> Vec<f64> {
    use crate::hostmath::matrix::{matmul_nt, matmul_tn};
    let (r, c) = (shape.rows, shape.cols);
    let (gram, n) = if r <= c { (matmul_nt(a, a, r, c, r), r) } else { (matmul_tn(a, a, r, c, c), c) };
    let (values, _) = crate::eigen::symmetric_eigen(&gram, n);
    values.iter().map(|l| l.max(0.0).sqrt()).collect()
}

#[derive(Default)]
struct GroupAccumulator {
    weight_sq: f64,
    grad_sq: f64,
    update_sq: f64,
    momentum_sq: f64,
    nonfinite: u64,
    elements: u64,
    residuals: Vec<f64>,
    ranks: Vec<f64>,
}

impl GroupAccumulator {
    fn add(&mut self, f: &TensorFacts) {
        self.weight_sq += f.weight_sq;
        self.grad_sq += f.grad_sq;
        self.update_sq += f.update_sq;
        self.momentum_sq += f.momentum_sq;
        self.nonfinite += f.nonfinite;
        self.elements += f.elements;
        self.residuals.extend(f.residual);
        self.ranks.extend(f.effective_rank);
    }

    fn finish(self, group: String) -> GroupDiagnostics {
        let mean = |v: &[f64]| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
        let weight_norm = self.weight_sq.sqrt();
        let update_norm = self.update_sq.sqrt();
        GroupDiagnostics {
            group,
            weight_norm,
            grad_norm: self.grad_sq.sqrt(),
            update_norm,
            momentum_norm: self.momentum_sq.sqrt(),
            update_weight_ratio: if weight_norm > 0.0 { update_norm / weight_norm } else { 0.0 },
            nonfinite_grads: self.nonfinite,
            elements: self.elements,
            orthogonality_residual: mean(&self.residuals),
            effective_rank: mean(&self.ranks),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matopt::muon::Muon;
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    fn info(name: &str, shape: &[usize], role: ParamRole) -> ParamInfo {
        ParamInfo { name: name.into(), shape: shape.to_vec(), role }
    }

    fn decoder() -> Vec<ParamInfo> {
        vec![info("tok", &[8, 4], ParamRole::Tied), info("wq", &[4, 4], ParamRole::HiddenMatrix), info("up", &[6, 4], ParamRole::HiddenMatrix), info("norm", &[4], ParamRole::Vector), info("bq", &[4], ParamRole::Bias)]
    }

    fn spec(json: serde_json::Value) -> OptimizerSpec {
        OptimizerSpec::from_json(&json).unwrap()
    }

    /// Spec: groups give each role its rule, learning-rate scale and weight decay; a matrix rule takes the hidden
    /// matrices; every other role must be named, and a spec that leaves one to a matrix rule, names a role the model
    /// lacks, names a role twice, or lists a tensor twice is refused by name.
    #[test]
    fn groups_resolve_per_role_and_refuse_what_they_cannot_cover() {
        assert!(OptimizerSpec::from_json(&serde_json::json!({"rule": "muon", "groups": [{"role": "bias", "rule": "sgd_is_not_a_name"}]})).is_err(), "an unknown group rule is refused");
        let s = spec(serde_json::json!({"rule": "muon", "weight_decay": 0.1, "groups": [
            {"role": "tied", "rule": "adamw", "lr_scale": 0.5, "weight_decay": 0.0},
            {"role": "vector", "rule": {"rule": "lion", "beta2": 0.98}},
            {"role": "bias", "rule": {"rule": "sgd", "momentum": 0.9}}]}));
        let r = s.resolve(&decoder()).unwrap();
        let by: BTreeMap<&str, &ResolvedParam> = r.iter().map(|p| (p.name.as_str(), p)).collect();
        assert_eq!(by["tok"].rule.version(), "adamw/1");
        assert_eq!((by["tok"].lr_scale, by["tok"].rule.weight_decay()), (0.5, 0.0));
        assert_eq!(by["wq"].rule, RuleChoice::Matrix(MatrixRule::Muon(Muon::reference(0.1))));
        assert_eq!(by["norm"].rule, RuleChoice::Element(Rule::Lion { beta1: 0.9, beta2: 0.98, wd: 0.0 }));
        assert_eq!(by["bq"].rule.version(), "sgd_momentum/1");
        assert_eq!(r.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["tok", "wq", "up", "norm", "bq"], "the model's order");
        let json = resolved_json(&r);
        assert_eq!(json.as_array().map(Vec::len), Some(4), "{json}");

        let uncovered = spec(serde_json::json!({"rule": "muon", "groups": [{"role": "tied", "rule": "adamw"}]})).resolve(&decoder()).unwrap_err();
        assert!(uncovered.contains("bias") && uncovered.contains("vector") && !uncovered.contains("tied"), "{uncovered}");
        let missing = spec(serde_json::json!({"rule": "adamw", "groups": [{"role": "router", "lr_scale": 2.0}]})).resolve(&decoder()).unwrap_err();
        assert!(missing.contains("router"), "{missing}");
        assert!(OptimizerSpec::from_json(&serde_json::json!({"rule": "adamw", "groups": [{"role": "bias"}, {"role": "bias"}]})).unwrap_err().contains("twice"));
        let mut twice = decoder();
        twice.push(info("tok", &[8, 4], ParamRole::Head));
        assert!(spec(serde_json::json!({"rule": "adamw"})).resolve(&twice).unwrap_err().contains("listed twice"));
        assert!(OptimizerSpec::from_json(&serde_json::json!({"rule": "adamw", "betaa": 0.9})).is_err(), "a misspelt constant is refused");
        assert!(OptimizerSpec::from_json(&serde_json::json!({"rule": "rmsprop"})).is_err(), "an unknown rule is refused");
        assert!(OptimizerSpec::from_json(&serde_json::json!({"rule": "hyperball", "eps": 1e-15, "groups": [{"role": "vector", "rule": "adamw"}]})).is_ok());
        let hb = spec(serde_json::json!({"rule": "hyperball", "eps": 1e-15, "groups": [{"role": "hidden_matrix", "weight_decay": 0.1}, {"role": "tied", "rule": "adamw"}, {"role": "vector", "rule": "adamw"}, {"role": "bias", "rule": "adamw"}]}));
        assert!(hb.resolve(&decoder()).unwrap_err().contains("fixed norm"), "hyperball refuses a weight decay");
        assert_eq!(OptimizerSpec::from_json(&s.to_json()).unwrap(), s, "the spec round-trips through its JSON");
    }

    /// A model of named host tensors with fixed gradients.
    struct Params {
        values: RefCell<BTreeMap<String, Vec<f32>>>,
        grads: BTreeMap<String, Vec<f32>>,
    }

    impl HostParams for Params {
        fn read_weight(&self, name: &str) -> Vec<f32> {
            self.values.borrow()[name].clone()
        }
        fn write_weight(&self, name: &str, data: &[f32]) {
            self.values.borrow_mut().insert(name.into(), data.to_vec());
        }
        fn read_grad(&self, name: &str) -> Vec<f32> {
            self.grads[name].clone()
        }
    }

    fn filler(n: usize, seed: u64) -> Vec<f32> {
        data::rng::Lcg::new(seed).vec(n)
    }

    /// Spec (parameter-group selection golden): over a tied embedding at half the rate under AdamW and two hidden
    /// matrices under Muon, with a binding clip, each tensor ends where its own rule, applied alone with that
    /// tensor's rate and the global clip multiplier, takes it; the tied tensor is updated exactly once per step.
    #[test]
    fn each_group_is_updated_by_its_own_rule_once_per_step() {
        let s = spec(serde_json::json!({"rule": "muon", "weight_decay": 0.01, "groups": [
            {"role": "tied", "rule": "adamw", "lr_scale": 0.5},
            {"role": "vector", "rule": "adamw"},
            {"role": "bias", "rule": "adamw"}]}));
        let params = decoder();
        let resolved = s.resolve(&params).unwrap();
        let values: BTreeMap<String, Vec<f32>> = params.iter().enumerate().map(|(i, p)| (p.name.clone(), filler(p.numel(), 10 + i as u64))).collect();
        let grads: BTreeMap<String, Vec<f32>> = params.iter().enumerate().map(|(i, p)| (p.name.clone(), filler(p.numel(), 50 + i as u64))).collect();
        let model = Params { values: RefCell::new(values.clone()), grads: grads.clone() };
        let mut host = HostOptimizer::new(s, resolved.clone(), 1).unwrap();
        let (lr, clip) = (0.01f32, Some(0.5f32));
        for t in 1..=3 {
            host.step(&model, t, lr, 1.0, clip, 1.0).unwrap();
        }
        let sum_sq: f64 = grads.values().flatten().map(|&g| f64::from(g).powi(2)).sum();
        let mult = optim::grad_multiplier(sum_sq, clip, 1.0);
        assert!(mult < 1.0, "the clip binds");
        for p in &resolved {
            let mut w = values[&p.name].clone();
            let g = &grads[&p.name];
            match p.rule {
                RuleChoice::Element(Rule::AdamW { adam, wd }) => {
                    let (mut m, mut v) = (vec![0f32; w.len()], vec![0f32; w.len()]);
                    for t in 1..=3 {
                        adam.update_slice(t, lr * p.lr_scale, wd, mult, &mut w, &mut m, &mut v, g);
                    }
                }
                RuleChoice::Matrix(rule) => {
                    let shape = p.matrix().unwrap();
                    let mut state = rule.new_state(shape, &w);
                    for t in 1..=3 {
                        rule.update(shape, &mut w, g, &mut state, StepScalars { t, lr: lr * p.lr_scale, grad_scale: mult, bias_corrections: (1.0, 1.0) }).unwrap();
                    }
                }
                other => panic!("unexpected rule {other:?}"),
            }
            assert_eq!(model.read_weight(&p.name), w, "{}", p.name);
        }
    }

    /// Spec (B-028): under optimizer-state sharding each tensor is owned whole by one rank (a balanced layout every
    /// rank computes alike); two in-process ranks, each updating only what it owns with Muon on the hidden matrices
    /// and broadcasting it, end with the values one optimizer updating everything reaches; each rank keeps state for
    /// its own tensors only, and its state resumes only on the layout it was saved by.
    #[test]
    fn owned_tensors_updated_on_their_rank_and_broadcast_equal_the_unsharded_step() {
        let owners = TensorOwnership::whole_tensors(&[32, 16, 24, 4, 4], 2, 0).unwrap();
        assert_eq!(owners.owners, [0, 1, 1, 0, 0], "largest first, each to the least-loaded rank");
        let s = spec(serde_json::json!({"rule": "muon", "weight_decay": 0.01, "groups": [
            {"role": "tied", "rule": "adamw", "lr_scale": 0.5}, {"role": "vector", "rule": "adamw"}, {"role": "bias", "rule": "adamw"}]}));
        let params = decoder();
        let resolved = s.resolve(&params).unwrap();
        let values: BTreeMap<String, Vec<f32>> = params.iter().enumerate().map(|(i, p)| (p.name.clone(), filler(p.numel(), 10 + i as u64))).collect();
        let grads: BTreeMap<String, Vec<f32>> = params.iter().enumerate().map(|(i, p)| (p.name.clone(), filler(p.numel(), 50 + i as u64))).collect();
        let reference = Params { values: RefCell::new(values.clone()), grads: grads.clone() };
        let mut whole = HostOptimizer::new(s.clone(), resolved.clone(), 1).unwrap();
        for t in 1..=3 {
            whole.step(&reference, t, 0.01, 1.0, Some(0.5), 1.0).unwrap();
        }
        let group = crate::collective::HostCollective::new(2);
        let dir = brain_testutil::Scratch::dir("owned-host-optimizer");
        let ranks: Vec<BTreeMap<String, Vec<f32>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|rank| {
                    let (s, resolved, values, grads, group, dir) = (s.clone(), resolved.clone(), values.clone(), grads.clone(), group.clone(), dir.path().to_path_buf());
                    scope.spawn(move || {
                        let model = Params { values: RefCell::new(values), grads };
                        let mut host = HostOptimizer::new_owned(s.clone(), resolved.clone(), 1, 2, rank).unwrap();
                        for t in 1..=3 {
                            host.step_owned(&model, &*group, rank, t, 0.01, 1.0, Some(0.5), 1.0).unwrap();
                        }
                        let path = dir.join(format!("rank{rank}.hostopt"));
                        host.save(&path, 3).unwrap();
                        let mut again = HostOptimizer::new_owned(s.clone(), resolved.clone(), 1, 2, rank).unwrap();
                        again.restore(&path, 3).unwrap();
                        let other = HostOptimizer::new_owned(s.clone(), resolved.clone(), 1, 2, 1 - rank).unwrap().restore(&path, 3).unwrap_err().to_string();
                        assert!(other.contains("resumes only on the layout it was saved by"), "{other}");
                        let unowned = HostOptimizer::new(s, resolved, 1).unwrap().restore(&path, 3).unwrap_err().to_string();
                        assert!(unowned.contains("whole tensors owned over 2 ranks"), "{unowned}");
                        model.values.into_inner()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let expected = reference.values.into_inner();
        assert_eq!(ranks[0], expected, "rank 0 holds the unsharded run's values");
        assert_eq!(ranks[1], expected, "rank 1 holds the unsharded run's values");
        let diagnosed = OptimizerSpec { diagnostics_every: 1, ..s.clone() };
        assert!(HostOptimizer::new_owned(diagnosed, resolved, 1, 2, 0).is_err(), "diagnostics are refused under ownership");
    }

    /// Spec: the host optimizer's state saves and restores exactly, element-wise (Adafactor's factored statistics
    /// included) and matrix alike, and a state of another optimizer or position is refused.
    #[test]
    fn host_state_round_trips_and_refuses_a_foreign_one() {
        let s = spec(serde_json::json!({"rule": "muon", "groups": [{"role": "tied", "rule": "adafactor"}, {"role": "vector", "rule": "lion"}, {"role": "bias", "rule": "adamw"}]}));
        let params = decoder();
        let resolved = s.resolve(&params).unwrap();
        let values: BTreeMap<String, Vec<f32>> = params.iter().enumerate().map(|(i, p)| (p.name.clone(), filler(p.numel(), 10 + i as u64))).collect();
        let grads: BTreeMap<String, Vec<f32>> = params.iter().enumerate().map(|(i, p)| (p.name.clone(), filler(p.numel(), 50 + i as u64))).collect();
        let run = |split: bool| {
            let model = Params { values: RefCell::new(values.clone()), grads: grads.clone() };
            let mut host = HostOptimizer::new(s.clone(), resolved.clone(), 1).unwrap();
            let dir = brain_testutil::Scratch::dir("host-optimizer-state");
            for t in 1..=4 {
                if split && t == 3 {
                    let path = dir.path().join("state.hostopt");
                    host.save(&path, 2).unwrap();
                    host = HostOptimizer::new(s.clone(), resolved.clone(), 1).unwrap();
                    assert!(host.restore(&path, 3).is_err(), "a state of another position is refused");
                    host.restore(&path, 2).unwrap();
                    let other = OptimizerSpec { diagnostics_every: 5, ..s.clone() };
                    assert!(HostOptimizer::new(other, resolved.clone(), 1).unwrap().restore(&path, 2).is_err(), "a state of another optimizer is refused");
                }
                host.step(&model, t, 0.01, 1.0, None, 1.0).unwrap();
            }
            model.values.into_inner()
        };
        assert_eq!(run(true), run(false));
    }
}
