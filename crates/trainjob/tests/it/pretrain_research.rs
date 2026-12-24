// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training services that run architecture
// research options as ordinary served pretraining jobs for its clients. If
// your team needs expertise in serving reproducible pretraining experiments
// then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The research options of a served model from nothing: `init_model` builds Ouro's cross-loop KV memory, qwen3's HiRes
//! residual streams and a muP initialization from its `config` and `init` documents, and `pretrain` takes `loop_passes`, `head_skipping`,
//! `mup`, `pipetempo` and `initial_moments`, states each in `resolved` with what the base builds, and refuses an architecture that cannot
//! run one by name at the door; a resumable run reshards onto another count of cards.

use serde_json::{json, Value};

use crate::create::{corpus, init_params};
use crate::pretrain::pretrain_params;
use crate::support::{assert_reservation_returned, data_digest, rig_qwen3, rig_qwen3_on, run_action, work_is_clean, Frames, Rig};

fn qwen3_config() -> Value {
    json!({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "intermediate_size": 64, "max_position_embeddings": 512, "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": false})
}

/// `init_model` of `arch` with `config` (and `init`, when given), installed as `local/<name>`.
fn create(rig: &Rig, name: &str, arch: &str, config: Value, init: Option<Value>) {
    let digest = data_digest(rig, &corpus(400)).hex();
    let mut p = init_params(&digest, name);
    p["arch"] = json!(arch);
    p["config"] = json!(config.to_string());
    if let Some(init) = init {
        p["init"] = json!(init.to_string());
    }
    run_action(rig, trainjob::create::ACTION, &trainjob::create::spec(), p, &[], &Frames::default()).unwrap_or_else(|e| panic!("{name}: {e}"));
}

#[test]
fn served_pretraining_takes_the_research_options_its_base_can_run() {
    use trainjob::pretrain::{spec, ACTION};
    let rig = rig_qwen3("pretrain-research", 16 << 30);
    let mut ouro = crate::create::ouro_config();
    ouro["total_ut_steps"] = json!(3);
    ouro["loop_memory"] = json!("same_layer");
    create(&rig, "looped", "ouro", ouro, None);
    create(&rig, "mup", "qwen3", qwen3_config(), Some(json!({"mup": {"base_width": 16, "width": 32}})));
    let mut wide = qwen3_config();
    wide["hires_outer_width"] = json!(48);
    create(&rig, "wide", "qwen3", wide, None);
    let params = |base: &str, patch: Value| {
        let mut p = pretrain_params(&rig, base, "pre-research");
        p["steps"] = json!(2);
        p.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        p
    };

    let forced = run_action(&rig, ACTION, &spec(), params("local/looped", json!({"loop_passes": 2})), &[], &Frames::default()).expect("the forced run").outputs;
    assert_eq!((forced["status"].as_str(), &forced["resolved"]["loop_passes"]), (Some("completed"), &json!(2)), "{forced}");
    assert_eq!(forced["resolved"]["build"], json!({"total_ut_steps": 3, "loop_arrangement": "repeat", "loop_memory": "same_layer"}), "{forced}");
    assert_reservation_returned(&rig);

    let valid = run_action(&rig, ACTION, &spec(), params("local/mup", json!({"mup": true, "head_skipping": true, "validate_only": true})), &[], &Frames::default()).expect("the check").outputs;
    let r = &valid["resolved"];
    assert_eq!((&r["mup"], &r["head_skipping"], &r["build"]["attention_scale"]), (&json!({"base_width": 16, "width": 32, "lr_scale": 0.5}), &json!(true), &json!("inv_head_dim")), "{valid}");

    let hires = run_action(&rig, ACTION, &spec(), params("local/wide", json!({"install_as": "pre-wide"})), &[], &Frames::default()).expect("the HiRes run").outputs;
    assert_eq!((hires["status"].as_str(), &hires["resolved"]["build"]["hires_outer_width"]), (Some("completed"), &json!(48)), "{hires}");
    assert_eq!(hires["installed_as"], "local/pre-wide");
    assert_reservation_returned(&rig);

    // Initial moments arrive as the action's own blob and reach the trainer, which holds them to the run's parameters
    // (this file names none of them); validate_only states the document that named them.
    let scratch = brain_testutil::Scratch::file("served-moments", ".safetensors");
    model::train::write_moments_file(scratch.path(), &[("not.a.parameter".to_string(), (vec![0.5], vec![0.25]))].into_iter().collect()).unwrap();
    let moments = std::fs::read(scratch.path()).unwrap();
    let by_blob = json!({"blob": "initial_moments"}).to_string();
    let valid = run_action(&rig, ACTION, &spec(), params("local/wide", json!({"initial_moments": by_blob, "validate_only": true})), &[("initial_moments", moments.clone())], &Frames::default()).expect("the check").outputs;
    assert_eq!(valid["resolved"]["initial_moments"], json!({"blob": "initial_moments"}), "{valid}");
    let e = run_action(&rig, ACTION, &spec(), params("local/wide", json!({"initial_moments": by_blob})), &[("initial_moments", moments.clone())], &Frames::default()).unwrap_err();
    assert!(e.contains("not.a.parameter"), "the staged moments reach the trainer: {e}");
    assert_reservation_returned(&rig);
    let e = run_action(&rig, ACTION, &spec(), params("local/wide", json!({"initial_moments": by_blob, "optimizer": json!({"rule": "lion", "beta1": 0.9, "beta2": 0.99}).to_string()})), &[("initial_moments", moments)], &Frames::default()).unwrap_err();
    assert!(e.contains("initial_moments") && e.contains("optimizer"), "{e}");
    let e = run_action(&rig, ACTION, &spec(), params("local/wide", json!({"initial_moments": json!({"blob": "dataset"}).to_string()})), &[], &Frames::default()).unwrap_err();
    assert!(e.contains("initial_moments"), "{e}");

    for (base, patch, needle) in [
        ("local/mup", json!({"loop_passes": 2}), "loop forcing"),
        ("local/looped", json!({"head_skipping": true}), "head skipping"),
        ("local/looped", json!({"mup": true}), "muP"),
        ("local/looped", json!({"loop_passes": 0}), "loop_passes"),
        ("local/mup", json!({"stages": 2, "pipetempo": json!({"stage_lr": "sqrt"}).to_string()}), "cuts its model into none"),
        ("local/mup", json!({"pipetempo": json!({"stage_lr": "fastest"}).to_string()}), "pipetempo"),
        ("local/mup", json!({"pipetempo": json!({"stage_lr": "sqrt", "clip": -1.0}).to_string()}), "clip"),
    ] {
        let e = run_action(&rig, ACTION, &spec(), params(base, patch.clone()), &[], &Frames::default()).unwrap_err();
        assert!(e.contains(needle), "{patch}: {e}");
    }
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}

/// Runs `pretrain` with `params`, cancelling it at its first progress event: after its run record is opened and before
/// any step is trained, whatever the machine's speed (the event is reported on the job's own thread).
fn cancelled_at_its_first_event(rig: &Rig, params: Value) -> Result<capability::Outcome, String> {
    let mut inv = capability::Invocation::new();
    inv.params = params;
    let mut inv = trainjob::pretrain::spec().validate_served(inv).expect("valid");
    let token = capability::CancelToken::armed();
    inv.cancel = token.clone();
    rig.exec.run_blocking(trainjob::MODEL, trainjob::pretrain::ACTION, inv, move |_| token.cancel())
}

/// A resumable pretraining run opened on two cards and resubmitted on three of this server's cards is not refused at
/// the door: it continues as a deliberate reshard, the trainer's ranks reading the two cards' committed generation, and
/// with none committed the run is refused by name rather than started over; another sharding is refused with both
/// layouts. (The continuation itself is the SDK's `pretrain_reshard`; here it is the served layer's hand-over.)
#[test]
fn a_resumable_pretraining_run_reshards_onto_another_count_of_cards() {
    use trainjob::pretrain::{spec, ACTION};
    let rig = rig_qwen3_on("pretrain-reshard", 16 << 30, &[0, 1, 2], false);
    create(&rig, "scratch-qwen3", "qwen3", qwen3_config(), None);
    let params = |patch: Value| {
        let mut p = pretrain_params(&rig, "local/scratch-qwen3", "pre-reshard");
        p.as_object_mut().unwrap().extend(json!({"resume_key": "pre-reshard", "checkpoint_every": 1, "sharding": "replicated"}).as_object().unwrap().clone());
        p.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        p
    };
    let stopped = cancelled_at_its_first_event(&rig, params(json!({"cards": 2}))).map(|o| o.outputs).unwrap_err();
    assert!(stopped.contains("cancel"), "{stopped}");
    let frames = Frames::default();
    let e = run_action(&rig, ACTION, &spec(), params(json!({"cards": 3})), &[], &frames).unwrap_err();
    assert!(e.contains("from 2 ranks") && e.contains("refusing to start over"), "the three ranks reshard from the two cards' generations, of which none was committed: {e}");
    assert!(frames.steps().is_empty(), "nothing is trained over a state that is not there");
    let e = run_action(&rig, ACTION, &spec(), params(json!({"cards": 2, "sharding": "optimizer"})), &[], &Frames::default()).unwrap_err();
    assert!(e.contains("began on 3 rank(s)") && e.contains("sharding optimizer"), "{e}");
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}

/// `expert_parallel` at the door (B-030): the degree must divide the run's ranks (one card cannot split the experts two
/// ways, two cannot split them three ways), an architecture without routed experts is refused by name before anything is trained, and `validate_only`
/// states the degree the run would train with. (The split run itself is the SDK's `pretrain_ranks`.)
#[test]
fn served_pretraining_holds_expert_parallel_to_the_runs_ranks_and_its_architecture() {
    use trainjob::pretrain::{spec, ACTION};
    let rig = rig_qwen3_on("pretrain-expert-parallel", 16 << 30, &[0, 1], false);
    create(&rig, "dense-qwen3", "qwen3", qwen3_config(), None);
    let params = |patch: Value| {
        let mut p = pretrain_params(&rig, "local/dense-qwen3", "pre-ep");
        p.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        p
    };
    let e = run_action(&rig, ACTION, &spec(), params(json!({"expert_parallel": 2})), &[], &Frames::default()).unwrap_err();
    assert!(e.contains("expert_parallel 2") && e.contains("does not divide its 1"), "{e}");
    let e = run_action(&rig, ACTION, &spec(), params(json!({"expert_parallel": 3, "cards": 2, "validate_only": true})), &[], &Frames::default()).unwrap_err();
    assert!(e.contains("expert_parallel 3") && e.contains("does not divide its 2"), "{e}");
    let e = run_action(&rig, ACTION, &spec(), params(json!({"expert_parallel": 2, "cards": 2, "validate_only": true})), &[], &Frames::default()).unwrap_err();
    assert!(e.contains("no routed experts"), "{e}");
    let valid = run_action(&rig, ACTION, &spec(), params(json!({"expert_parallel": 1, "cards": 2, "validate_only": true})), &[], &Frames::default()).expect("the check").outputs;
    assert_eq!(valid["resolved"]["expert_parallel"], json!(1), "{valid}");
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}
