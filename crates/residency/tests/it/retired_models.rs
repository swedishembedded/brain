// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving successive versions of a model from one accelerator
// without leaking the memory of the versions it has retired for its clients. If your team needs expertise in
// multi-version model serving then you can procure our services by sending an email to info@swedishembedded.com.

//! A model withdrawn from the executor takes its own built instance with it: the device bytes its version held are
//! returned once its last accepted job is done, not left charged until another model needs the room. An instance
//! that other model ids share (a base and its adapter views) is a different thing and stays.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::channel;
use std::sync::Arc;
use std::time::{Duration, Instant};

use capability::{ActionResult, ActionSpec, Invocation, Manifest, Outcome, Progress};
use residency::budget::Budgets;
use residency::{Device, Executor, Instance, InstanceKey, Job, MemCost, Policy, ResidentModel};

const WAIT: Duration = Duration::from_secs(20);

/// A model with an instance of its own, named by the model's name; `alive` counts the instances built and not dropped.
struct Own {
    name: String,
    alive: Arc<AtomicU32>,
}

struct Built {
    alive: Arc<AtomicU32>,
}

impl ResidentModel for Own {
    fn manifest(&self) -> Manifest {
        Manifest::new(&self.name, "an instance of its own", vec![ActionSpec::new("run", "run")])
    }
    fn instance_key(&self, _action: &str, _inv: &Invocation) -> InstanceKey {
        InstanceKey::new(self.name.as_str(), "default")
    }
    fn estimate(&self, _key: &InstanceKey) -> MemCost {
        MemCost::new(0, 1 << 20)
    }
    fn activate(&self, _key: &InstanceKey, _device: Device) -> Result<Box<dyn Instance>, String> {
        self.alive.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(Built { alive: self.alive.clone() }))
    }
}

impl Drop for Built {
    fn drop(&mut self) {
        self.alive.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Instance for Built {
    fn run(&mut self, _action: &str, _inv: &Invocation, _progress: &mut dyn FnMut(Progress)) -> ActionResult {
        Ok(Outcome::new())
    }
}

fn run(exec: &Executor, model: &str) {
    let (tx, rx) = channel();
    exec.submit(Job::new(model, "run", Invocation::new()).reply(move |r| {
        let _ = tx.send(r);
    }));
    rx.recv_timeout(WAIT).expect("a reply").expect("the job runs");
}

fn wait_until(what: &str, done: impl Fn() -> bool) {
    let deadline = Instant::now() + WAIT;
    while !done() {
        assert!(Instant::now() < deadline, "{what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn a_withdrawn_model_releases_the_instance_it_built() {
    let (v1, v2) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
    let mut budgets = Budgets::new();
    budgets.set(Device::Cpu, 1 << 30, 0);
    let exec = Executor::start(vec![Arc::new(Own { name: "m:v1".into(), alive: v1.clone() }), Arc::new(Own { name: "m:v2".into(), alive: v2.clone() })], budgets, Policy::default());
    run(&exec, "m:v1");
    run(&exec, "m:v2");
    assert_eq!((v1.load(Ordering::SeqCst), v2.load(Ordering::SeqCst)), (1, 1), "each version built its own instance");

    exec.unregister("m:v1");
    wait_until("the withdrawn model's instance was never released", || v1.load(Ordering::SeqCst) == 0);
    assert_eq!(v2.load(Ordering::SeqCst), 1, "the other version keeps its instance");
    run(&exec, "m:v2");
    assert_eq!(v2.load(Ordering::SeqCst), 1, "and answers from it");
    exec.shutdown();
}
