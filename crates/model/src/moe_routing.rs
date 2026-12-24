// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for seeing inside mixture-of-experts
// training (router collapse, idle experts, dropped tokens) for its clients. If
// your team needs expertise in diagnosing and stabilising sparse model
// training then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The observation side of mixture-of-experts diagnostics: what a model's [`MoeProbe`] records ([`RoutedBatch`]) and
//! the per-layer figures folded from it ([`layer_diagnostics`]: router entropy, expert load, idle experts, dropped
//! tokens). Pure host math with no objective in it, so the training objective wrapper
//! ([`crate::moe_diagnostics::MoeDiagnostics`], which re-exports these) and the mechanistic probe pass
//! ([`crate::probes`]) both read it without depending on each other.


/// What one training forward routed in one MoE layer.
#[derive(Clone, Debug, PartialEq)]
pub struct RoutedBatch {
    pub layer: usize,
    pub experts: usize,
    /// `[tokens, experts]` router logits, row major.
    pub logits: Vec<f32>,
    /// `[tokens, experts]` combine weights the routing wrote: nonzero exactly where a token was routed.
    pub gate: Vec<f32>,
}

/// A model whose MoE routing can be observed during training.
pub trait MoeProbe {
    /// Start (or stop) recording every training forward's routing; stopping discards what was recorded.
    fn record_routing(&self, on: bool);
    /// Everything recorded since the last call, in forward order.
    fn take_routing(&self) -> Vec<RoutedBatch>;
    /// The tensors of expert `expert` of MoE layer `layer`, whose gradients make its gradient norm.
    fn expert_tensors(&self, layer: usize, expert: usize) -> Vec<String>;
    /// The MoE layers and their expert counts, in layer order.
    fn moe_layers(&self) -> Vec<(usize, usize)>;
    /// The most tokens one expert takes per forward, `None` when routing drops nothing (no capacity limit).
    fn expert_capacity(&self) -> Option<usize>;
}

/// One MoE layer over one optimizer step's micro-steps.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerDiagnostics {
    pub layer: usize,
    /// Tokens routed (summed over the step's forwards).
    pub tokens: u64,
    /// Mean over tokens of the entropy of the router's softmax, in nats; `ln(experts)` is uniform routing.
    pub router_entropy: f64,
    /// Token-expert assignments per expert.
    pub load: Vec<u64>,
    /// The experts no token reached.
    pub inactive: Vec<usize>,
    /// Each expert's gradient L2 norm over its tensors, after the step's micro-steps.
    pub grad_norm: Vec<f64>,
    /// Assignments past an expert's capacity in some forward (0 when the routing has no capacity limit).
    pub dropped_tokens: u64,
}

/// Every MoE layer of one optimizer step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepDiagnostics {
    pub layers: Vec<LayerDiagnostics>,
}

/// The entropy (nats) of the softmax of `logits`, computed in f64 with the maximum subtracted.
pub fn softmax_entropy(logits: &[f32]) -> f64 {
    let max = logits.iter().fold(f64::NEG_INFINITY, |m, &x| m.max(x as f64));
    let z: f64 = logits.iter().map(|&x| (x as f64 - max).exp()).sum();
    // H = log Z - sum p (x - max), with p = exp(x - max) / Z.
    z.ln() - logits.iter().map(|&x| (x as f64 - max) * (x as f64 - max).exp() / z).sum::<f64>()
}

/// Fold the forwards `batches` of one layer (all with `experts` experts) and its experts' gradient norms into its
/// diagnostics; `capacity` is the most tokens one expert takes per forward.
pub fn layer_diagnostics(layer: usize, experts: usize, batches: &[&RoutedBatch], grad_norm: Vec<f64>, capacity: Option<usize>) -> Result<LayerDiagnostics, String> {
    let (mut tokens, mut entropy, mut load, mut dropped) = (0u64, 0f64, vec![0u64; experts], 0u64);
    for b in batches {
        if b.experts != experts || b.logits.len() != b.gate.len() || b.logits.len() % experts != 0 {
            return Err(format!("moe diagnostics: layer {layer}: a routed batch of {} logits and {} gates is not [tokens, {experts}]", b.logits.len(), b.gate.len()));
        }
        let mut forward_load = vec![0u64; experts];
        for (row, gate) in b.logits.chunks(experts).zip(b.gate.chunks(experts)) {
            entropy += softmax_entropy(row);
            tokens += 1;
            for (e, _) in gate.iter().enumerate().filter(|(_, g)| **g != 0.0) {
                forward_load[e] += 1;
            }
        }
        for (e, n) in forward_load.into_iter().enumerate() {
            load[e] += n;
            if let Some(c) = capacity {
                dropped += n.saturating_sub(c as u64);
            }
        }
    }
    if grad_norm.len() != experts {
        return Err(format!("moe diagnostics: layer {layer}: {} gradient norms for {experts} experts", grad_norm.len()));
    }
    let inactive = (0..experts).filter(|&e| load[e] == 0).collect();
    Ok(LayerDiagnostics { layer, tokens, router_entropy: if tokens == 0 { 0.0 } else { entropy / tokens as f64 }, load, inactive, grad_norm, dropped_tokens: dropped })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_entropy_of_known_routers() {
        assert!((softmax_entropy(&[0.0; 8]) - 8f64.ln()).abs() < 1e-12, "uniform: ln E");
        assert!(softmax_entropy(&[0.0, 0.0, 200.0, 0.0]).abs() < 1e-12, "one-hot: 0");
        // Two equal logits far above the rest: ln 2.
        assert!((softmax_entropy(&[50.0, 50.0, -50.0]) - 2f64.ln()).abs() < 1e-12);
    }

    /// Load counts nonzero gates, inactive experts are the unloaded ones, and with a capacity of one token per expert
    /// per forward every further assignment is dropped.
    #[test]
    fn load_inactive_and_dropped_tokens() {
        let b = RoutedBatch { layer: 2, experts: 3, logits: vec![0.0; 9], gate: vec![0.5, 0.5, 0.0, 0.7, 0.3, 0.0, 1.0, 0.0, 0.0] };
        let d = layer_diagnostics(2, 3, &[&b, &b], vec![1.0, 2.0, 0.0], Some(1)).unwrap();
        assert_eq!((d.tokens, d.load.clone(), d.inactive.clone()), (6, vec![6, 4, 0], vec![2]));
        assert_eq!(d.dropped_tokens, 2 * ((3 - 1) + (2 - 1)));
        assert!((d.router_entropy - 3f64.ln()).abs() < 1e-12);
        assert_eq!(layer_diagnostics(2, 3, &[&b], vec![0.0; 3], None).unwrap().dropped_tokens, 0);
        assert!(layer_diagnostics(2, 4, &[&b], vec![0.0; 4], None).is_err(), "a batch of another width is refused");
    }
}
