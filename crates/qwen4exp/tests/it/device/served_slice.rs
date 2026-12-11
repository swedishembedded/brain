// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for proving a served model against its official implementation on real
// released weights for its clients. If your team needs expertise in parity gates for served large models then you
// can procure our services by sending an email to info@swedishembedded.com.

//! The serving engine on REAL released weights: the four-layer slice of `Qwen/Qwen4-35B-A3B` (`real_slice.rs`'s
//! fixture), held on the device as the release stores it (BF16), prefilled in chunks through `Engine` and compared,
//! at the last prompt row, with the official implementation's logits (`tools/goldens/qwen4exp_dump_real.py`); then a
//! greedy continuation through the scheduler against the host forward's. The slice is four layers of forty, so its
//! text means nothing: what is checked is the numbers and the serving path.

use model::paged::BlockTable;
use model::serve::{PagedDecoder, Request, Scheduler};
use qwen4exp::device::Qwen4Device;
use qwen4exp::import::{open_dir, ImportScope};
use qwen4exp::serve::{Engine, EngineOptions};
use qwen4exp::trace::Trace;
use qwen4exp::{Qwen4Config, Qwen4Model};

const DUMPER: &str = "tools/goldens/qwen4exp_dump_real.py";
const SLICER: &str = "tools/goldens/qwen4exp_dump_real_slice.py";
const GOLDEN: &str = "golden/qwen4exp/real4";
const SLICE: &str = "qwen4exp/slice4";

/// The host forward against the reference reaches 3.1e-6 (`real_slice.rs`); the device adds its reduction order.
const REL_L2: f64 = 1e-5;

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    let (d2, w2) = got.iter().zip(want).fold((0f64, 0f64), |(d, w), (&g, &r)| (d + (f64::from(g) - f64::from(r)).powi(2), w + f64::from(r).powi(2)));
    (d2 / w2.max(1e-60)).sqrt()
}

#[brain_testutil::test]
fn the_engine_serves_the_real_weight_slice_as_the_official_implementation_computes_it() {
    let dir = brain_testutil::testdata_path(GOLDEN);
    let Some(_source) = brain_testutil::golden::Source::open(&dir, DUMPER) else { return };
    let slice = brain_testutil::testdata_path(SLICE);
    if !slice.join("model.safetensors.index.json").exists() {
        brain_testutil::skip(&format!("the real-weight slice {} is absent (run {SLICER})", slice.display()));
        return;
    }
    let cfg = Qwen4Config::from_json_checked(&std::fs::read_to_string(slice.join("config.json")).expect("config.json")).unwrap_or_else(|e| panic!("{e}"));
    let open = || open_dir(&slice, &cfg, ImportScope::default()).unwrap_or_else(|e| panic!("{e}"));
    let taps: std::collections::HashMap<String, Vec<f32>> =
        checkpoint::safetensors::read(&dir.join("qwen4exp_real4.safetensors").to_string_lossy()).unwrap_or_else(|e| panic!("{e}")).into_iter().map(|t| (t.name, t.data)).collect();
    let vocab = cfg.text.vocab_size;
    let g = super::stored::gpu();
    let model = Qwen4Device::new(g.share(), cfg.text.clone(), open()).unwrap_or_else(|e| panic!("{e}"));
    let held = model.held_bytes();
    assert!(held.iter().all(|(dtype, _)| *dtype == gpu_core::select::Dtype::BF16), "the release is held as stored: {held:?}");
    let mut opts = EngineOptions::new(128, 2);
    opts.prefill_chunk = 16;
    let mut engine = Engine::new(model, opts).unwrap_or_else(|e| panic!("{e}"));

    let mut prompts = Vec::new();
    for prompt in ["p24", "p70"] {
        let tokens: Vec<u32> = taps[&format!("{prompt}/tokens")].iter().map(|&v| v as u32).collect();
        let want = &taps[&format!("{prompt}/logits")];
        let mut table = BlockTable::new();
        let got = engine.prefill(&mut table, &tokens);
        let rel = rel_l2(&got, &want[want.len() - vocab..]);
        println!("qwen4exp served real4 {} {prompt} last-row logits rel_l2 {rel:.2e}", g.kind());
        assert!(rel <= REL_L2, "{prompt}: served logits rel L2 {rel:.3e}");
        engine.release_table(&mut table);
        prompts.push(tokens);
    }

    // A greedy continuation through the scheduler, two prompts at once, against the host forward's.
    let new = 3;
    let mut sched = Scheduler::new(engine, 2);
    let ids: Vec<u64> = prompts.iter().map(|p| sched.submit(Request { prompt: p.clone(), max_new: new, stop: Vec::new() })).collect();
    let mut served = std::collections::HashMap::new();
    while sched.pending() {
        served.extend(sched.step());
    }
    let host = Qwen4Model::new(g.share(), cfg.text.clone(), open()).unwrap_or_else(|e| panic!("{e}"));
    let argmax = |l: &[f32]| l[l.len() - vocab..].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
    for (prompt, id) in prompts.iter().zip(&ids) {
        let mut state = host.fresh_state();
        let mut next = argmax(&host.forward(&mut state, prompt, &mut Trace::off()).unwrap());
        let mut want = vec![next];
        while want.len() < new {
            next = argmax(&host.forward(&mut state, &[next], &mut Trace::off()).unwrap());
            want.push(next);
        }
        assert_eq!(served[id], want, "the served greedy continuation of a {}-token prompt", prompt.len());
    }
}
