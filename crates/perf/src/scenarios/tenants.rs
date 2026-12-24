// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for keeping one customer's traffic from degrading another's on shared
// accelerators, for its clients. If your team needs expertise in multi-tenant inference serving then you can procure
// our services by sending an email to info@swedishembedded.com.

//! `tenants` — does one aggressive caller starve the ordinary ones?
//!
//! A shared server's promise is per caller: a tenant that opens many streams at once must not turn another tenant's
//! short question into a long wait. Aggregate throughput cannot show this, so the scenario runs the same ordinary
//! tenants twice through one target: first alone, then beside one **aggressive** tenant that keeps far more requests
//! in flight than the server has decode slots. Each tenant is its own caller (a request's class is its tenant), and
//! each is reported on its own: first-token and inter-token latency and end-to-end time alone and under the
//! aggressor, and the ratio between the two.
//!
//! The ordinary tenants differ in shape on purpose: a short request is what a queue delays most visibly, a long one is
//! what a scheduler that balances requests instead of work shortchanges.

use serde_json::{json, Value};

use crate::driver::TenantLoad;
use crate::metrics::{ReqRecord, Summary};
use crate::stats::{jain_fairness, r3};
use crate::workload::{Class, Lengths, Slo};

/// How the scenario is shaped.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    /// Requests each ordinary tenant sends in a phase.
    pub requests: usize,
    /// Streams the aggressive tenant keeps open.
    pub aggressor_concurrency: usize,
    /// Output tokens of every request, which keeps the run short without changing who waits.
    pub output: usize,
}

/// A tenant's role in the run.
#[derive(Clone, Debug)]
pub struct Tenant {
    pub name: &'static str,
    pub aggressive: bool,
    load: TenantLoad,
}

fn class(name: &str, input: usize, output: usize) -> Class {
    Class { name: name.into(), input: Lengths::Fixed(input), output: Lengths::Fixed(output), weight: 1.0, slo: Slo::NONE, shared_prefix: 0 }
}

/// The ordinary tenants: a short-prompt caller and a long-prompt caller, two streams each.
pub fn ordinary(shape: &Shape) -> Vec<Tenant> {
    [("short", 16usize, 2usize), ("long", 128, 2)]
        .into_iter()
        .map(|(name, input, concurrency)| Tenant { name, aggressive: false, load: TenantLoad { class: class(name, input, shape.output), concurrency, requests: shape.requests, background: false } })
        .collect()
}

/// The aggressive tenant, as the last tenant of the run. Its request budget is a bound, not a target: it stops when
/// the ordinary tenants are done.
pub fn aggressor(shape: &Shape) -> Tenant {
    let budget = shape.aggressor_concurrency.max(1) * 64;
    Tenant { name: "aggressive", aggressive: true, load: TenantLoad { class: class("aggressive", 48, shape.output), concurrency: shape.aggressor_concurrency, requests: budget, background: true } }
}

/// The loads of `tenants`, in order, for [`crate::driver::drive_tenants`].
pub fn loads(tenants: &[Tenant]) -> Vec<TenantLoad> {
    tenants.iter().map(|t| t.load.clone()).collect()
}

/// One tenant's figures over a phase.
pub struct Figures {
    pub name: &'static str,
    pub aggressive: bool,
    pub summary: Summary,
}

/// Split a phase's records by tenant.
pub fn split(records: &[ReqRecord], wall_s: f64, tenants: &[Tenant]) -> Vec<Figures> {
    tenants
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let mine: Vec<ReqRecord> = records.iter().filter(|r| r.class == i).cloned().collect();
            Figures { name: t.name, aggressive: t.aggressive, summary: Summary::build(&mine, wall_s, Slo::NONE) }
        })
        .collect()
}

fn ratio(loaded: Option<f64>, alone: Option<f64>) -> Value {
    match (loaded, alone) {
        (Some(l), Some(a)) if a > 0.0 => Value::from(r3(l / a)),
        _ => Value::Null,
    }
}

/// The `per_class` blocks (one per tenant) and the scheduling summary. `alone` holds the ordinary tenants' figures
/// without the aggressor, in the order of `loaded`'s ordinary tenants.
pub fn to_json(loaded: &mut [Figures], alone: &mut [Figures]) -> (Vec<Value>, Value) {
    let mut blocks = Vec::new();
    let mut ordinary_rates = Vec::new();
    let mut worst_ttfa = None::<f64>;
    let mut starved = 0usize;
    let mut next_alone = 0usize;
    for f in loaded.iter_mut() {
        let mut block = json!({ "tenant": f.name, "aggressive": f.aggressive, "under_load": f.summary.to_json() });
        if !f.aggressive {
            let a = &mut alone[next_alone];
            next_alone += 1;
            let slow_ttfa = ratio(f.summary.ttfa.percentile(0.99), a.summary.ttfa.percentile(0.99));
            block["alone"] = a.summary.to_json();
            block["ttfa_p99_slowdown"] = slow_ttfa.clone();
            block["ttfa_p50_slowdown"] = ratio(f.summary.ttfa.percentile(0.50), a.summary.ttfa.percentile(0.50));
            block["ial_p99_slowdown"] = ratio(f.summary.ial.percentile(0.99), a.summary.ial.percentile(0.99));
            block["e2e_p50_slowdown"] = ratio(f.summary.e2e.percentile(0.50), a.summary.e2e.percentile(0.50));
            if let Some(v) = slow_ttfa.as_f64() {
                worst_ttfa = Some(worst_ttfa.map_or(v, |w| w.max(v)));
            }
            ordinary_rates.push(f.summary.requests_per_s);
            starved += f.summary.requests - f.summary.completed;
        }
        blocks.push(block);
    }
    let aggressor = loaded.iter().find(|f| f.aggressive);
    let scheduling = json!({
        "jain_fairness_ordinary_requests_per_s": jain_fairness(&ordinary_rates).map(Value::from).unwrap_or(Value::Null),
        "worst_ordinary_ttfa_p99_slowdown": worst_ttfa.map(|v| Value::from(r3(v))).unwrap_or(Value::Null),
        "ordinary_requests_not_completed": starved,
        "aggressor_requests": aggressor.map_or(0, |f| f.summary.requests),
        "aggressor_refused": aggressor.map_or(0, |f| f.summary.rejected),
        "aggressor_output_artifacts_per_s": aggressor.map(|f| Value::from(r3(f.summary.output_per_s))).unwrap_or(Value::Null),
    });
    (blocks, scheduling)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver;
    use crate::target::testing::FakeTarget;

    const SHAPE: Shape = Shape { requests: 4, aggressor_concurrency: 6, output: 3 };

    #[test]
    fn the_aggressor_is_a_background_tenant_after_the_ordinary_ones() {
        let mut tenants = ordinary(&SHAPE);
        tenants.push(aggressor(&SHAPE));
        let l = loads(&tenants);
        assert_eq!(l.len(), 3);
        assert!(!l[0].background && !l[1].background && l[2].background);
        assert!(l[2].concurrency > l[0].concurrency + l[1].concurrency);
    }

    #[test]
    fn every_ordinary_request_finishes_and_each_tenant_is_reported_apart() {
        let mut tenants = ordinary(&SHAPE);
        tenants.push(aggressor(&SHAPE));
        let mut target = FakeTarget::new(2, 1);
        let run = driver::drive_tenants(&mut target, &loads(&tenants), 7);
        let figures = split(&run.records, run.wall_s, &tenants);
        assert_eq!(figures.len(), 3);
        for f in figures.iter().filter(|f| !f.aggressive) {
            assert_eq!(f.summary.completed, SHAPE.requests, "{}", f.name);
        }
        assert!(figures[2].summary.requests > 0, "the aggressor sent traffic");
    }

    #[test]
    fn slowdown_is_loaded_over_alone_per_ordinary_tenant() {
        let mut tenants = ordinary(&SHAPE);
        let mut target = FakeTarget::new(8, 1);
        let alone_run = driver::drive_tenants(&mut target, &loads(&tenants), 1);
        let mut alone = split(&alone_run.records, alone_run.wall_s, &tenants);
        tenants.push(aggressor(&SHAPE));
        let mut target = FakeTarget::new(2, 1);
        let run = driver::drive_tenants(&mut target, &loads(&tenants), 1);
        let mut loaded = split(&run.records, run.wall_s, &tenants);
        let (blocks, scheduling) = to_json(&mut loaded, &mut alone);
        assert_eq!(blocks.len(), 3);
        assert!(blocks[0]["e2e_p50_slowdown"].is_number());
        assert!(blocks[2].get("alone").is_none(), "the aggressor has no alone phase");
        assert!(scheduling["worst_ordinary_ttfa_p99_slowdown"].is_number());
    }
}
