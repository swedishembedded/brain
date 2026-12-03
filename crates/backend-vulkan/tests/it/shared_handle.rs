// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements GPU compute backends that stay correct when many threads share one device for its
// clients. If your team needs expertise in Vulkan command submission and synchronisation, you can procure our
// services by sending an email to info@swedishembedded.com.

//! One handle used by several threads at once (a pooled test device, a shared serving device): each thread's read
//! sees exactly the dispatches it recorded, whichever thread's flush happened to submit them. A flush takes every
//! thread's pending steps, so a read must wait for a batch another thread took and has not yet submitted, and a
//! thread's later batch must not reach the queue before an earlier one another thread is still submitting. Sibling
//! handles open and drop meanwhile, as a model's per-request handles do: a dropping handle must not touch the queue
//! the others are submitting to.

use backend_vulkan::VulkanBackend;

#[test]
fn threads_sharing_one_handle_each_read_what_they_computed() {
    let be = match VulkanBackend::try_new(&[("add2", kernels::ADD2)]) {
        Ok(b) => b,
        Err(e) => return brain_testutil::skip_unavailable(&format!("no Vulkan device: {e}")),
    };
    const THREADS: usize = 6;
    const ROUNDS: usize = 150;
    const CHAIN: usize = 6;
    let n = 4096usize;
    std::thread::scope(|s| {
        for t in 0..THREADS {
            let be = &be;
            s.spawn(move || {
                for round in 0..ROUNDS {
                    let base = (t * 1000 + round) as f32;
                    let a = be.storage_init("a", &vec![base; n]);
                    let one = be.storage_init("one", &vec![1.0; n]);
                    let bufs: Vec<_> = (0..CHAIN).map(|_| be.storage(n as u64)).collect();
                    // A chain: each step reads the one before, so a batch run out of order or read early shows.
                    let mut prev = &a;
                    for out in &bufs {
                        let step = be.step(0, &[prev, &one, out], &[n as u32], n as u32);
                        be.submit(&[], &[step]);
                        prev = out;
                    }
                    // A sibling on the same device comes and goes while the chain is in flight.
                    drop(backend_api::Backend::share(be).expect("a vulkan handle shares its device"));
                    let got = be.read(prev, n);
                    let want = base + CHAIN as f32;
                    let wrong = got.iter().filter(|&&v| v != want).count();
                    assert_eq!(wrong, 0, "thread {t} round {round}: {wrong} of {n} values are not {want} (first {:?})", &got[..4]);
                }
            });
        }
    });
}
