// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training language models from
// random weights through one architecture-generic pipeline for its clients. If
// your team needs expertise in comparing small architectures trained the same
// way then you can procure our services by sending an email to
// info@swedishembedded.com.

#![cfg(feature = "study")]

//! The from-scratch sequence over every architecture that declares it, on the CPU backend: a vocabulary and chat
//! template with a random initialization ([`brain::ModelInit`]), raw-text pretraining with held-out evaluation and an
//! exact resume ([`brain::Pretrain`]), and a chat full fine-tune on tool-call records ([`brain::ChatFullFineTune`]).
//! The same calls run on each family; only the tiny configuration differs.

use std::path::{Path, PathBuf};

use brain::{ChatFullFineTune, FineTuneStatus, InitDistribution, InitSpec, ModelInit, Mup, Pretrain};

use crate::chat_fixture::TempDir;

/// The chat template a from-scratch model in these tests is made with: ChatML-like turns, the tool schemas in the
/// system turn and each call as `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`.
pub const TEMPLATE: &str = r#"{%- if tools %}<|im_start|>system
{% if messages[0].role == 'system' %}{{ messages[0].content }}
{% endif %}# Tools
{% for t in tools %}{{ t | tojson }}
{% endfor %}<|im_end|>
{% elif messages[0].role == 'system' %}<|im_start|>system
{{ messages[0].content }}<|im_end|>
{% endif %}
{%- for m in messages %}
{%- if m.role == 'system' %}
{%- elif m.role == 'assistant' %}<|im_start|>assistant
{{ m.content }}{% for c in m.tool_calls %}<tool_call>{"name": "{{ c.function.name }}", "arguments": {{ c.function.arguments | tojson }}}</tool_call>{% endfor %}<|im_end|>
{% else %}<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{% endif %}
{%- endfor %}
{%- if add_generation_prompt %}<|im_start|>assistant
{% endif %}"#;

pub const SPECIALS: [&str; 5] = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"];

/// A tiny configuration of `arch` in its `config.json` spelling, for every architecture that declares the
/// capability. A new one fails [`every_from_scratch_architecture_runs_the_whole_sequence`] until it is added here.
pub fn tiny_config(arch: &str) -> Option<serde_json::Value> {
    match arch {
        "ouro" => Some(serde_json::json!({
            "architectures": ["OuroForCausalLM"], "model_type": "ouro", "hidden_size": 32, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 64,
            "max_position_embeddings": 512, "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "total_ut_steps": 2,
            "tie_word_embeddings": false
        })),
        "qwen35" => Some(serde_json::json!({
            "architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text", "hidden_size": 32, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "intermediate_size": 64,
            "max_position_embeddings": 512, "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1], "full_attention_interval": 2, "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4, "tie_word_embeddings": false
        })),
        "qwen35moe" => Some(serde_json::json!({
            "architectures": ["Qwen3_5MoeForCausalLM"], "model_type": "qwen3_5_moe_text", "hidden_size": 32, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "max_position_embeddings": 512,
            "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1],
            "full_attention_interval": 2, "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 16,
            "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4, "num_experts": 4, "num_experts_per_tok": 2,
            "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32, "tie_word_embeddings": false
        })),
        "huginn" => Some(serde_json::json!({
            "architectures": ["RavenForCausalLM"], "model_type": "huginn_raven", "n_embd": 32, "n_heads": 2, "head_dim": 16,
            "intermediate_size": 64, "n_layers_in_prelude": 1, "n_layers_in_recurrent_block": 1, "n_layers_in_coda": 1,
            "block_size": 512, "rope_base": 10000.0, "norm_eps": 1e-6, "mean_recurrence": 2, "tie_embeddings": true, "qk_bias": true
        })),
        "qwen3" => Some(serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 32, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "intermediate_size": 64,
            "max_position_embeddings": 512, "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": false
        })),
        _ => None,
    }
}

/// A corpus of short sentences, one `{"text": ...}` document per line; `offset` makes a disjoint held-out set.
pub fn write_corpus(path: &Path, docs: usize, offset: usize) {
    let words = [
        "the", "cat", "sat", "on", "a", "mat", "and", "then", "read", "file", "tool", "number", "is", "seven", "box", "green", "river", "stone",
        "window", "garden", "quickly", "slowly", "under", "over", "between", "yellow", "purple", "orange", "machine", "letter", "answer", "question",
        "morning", "evening", "summer", "winter", "bright", "quiet", "little", "large",
    ];
    let lines: Vec<String> = (0..docs)
        .map(|d| {
            let n = 6 + (d + offset) % 7;
            let text: Vec<String> = (0..n).map(|i| if i == 2 { format!("{}", (d * 37 + offset) % 1000) } else { words[(d * 7 + i * 11 + offset) % words.len()].to_string() }).collect();
            serde_json::json!({"text": format!("{}.", text.join(" "))}).to_string()
        })
        .collect();
    std::fs::write(path, lines.join("\n")).unwrap();
}

/// Tool-call chat records: the assistant reads a file through a tool and answers with what it held.
pub fn write_tool_records(path: &Path) {
    let tools = serde_json::json!([{"type": "function", "function": {"name": "read_file", "description": "read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]);
    let lines: Vec<String> = ["a", "b", "c"]
        .iter()
        .enumerate()
        .map(|(i, f)| {
            serde_json::json!({"tools": tools, "messages": [
                {"role": "system", "content": "use tools", "train": false},
                {"role": "user", "content": format!("what is in {f}.txt"), "train": false},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "read_file", "arguments": format!("{{\"path\": \"{f}.txt\"}}")}}], "train": true},
                {"role": "tool", "content": format!("{i}"), "tool_call_id": "call_0", "train": false},
                {"role": "assistant", "content": format!("the number is {i}"), "train": true}
            ]})
            .to_string()
        })
        .collect();
    std::fs::write(path, lines.join("\n")).unwrap();
}

/// The from-scratch model of `arch` the sequence starts from.
pub fn init(arch: &str, corpus: &Path, out: &Path, seed: u64) -> brain::Result<brain::ModelInitOutcome> {
    ModelInit::new(arch)
        .config(tiny_config(arch).expect("a tiny config"))
        .corpus(corpus)
        .vocab_size(256 + SPECIALS.len() + 120)
        .special_tokens(SPECIALS)
        .eos_token("<|im_end|>")
        .chat_template(TEMPLATE)
        .seed(seed)
        .out_dir(out)
        .run()
}

fn pretrain(base: &Path, dir: &TempDir, out: &str, steps: u32) -> Pretrain {
    Pretrain::from_pretrained(base.to_str().unwrap())
        .corpus(dir.join("corpus.jsonl"))
        .held_out(dir.join("held.jsonl"))
        .steps(steps)
        .batch(2)
        .block(32)
        .lr(5e-3)
        .eval_every(3)
        .eval_batches(2)
        // seed: a fixed draw order, so a resumed run and a straight one are comparable.
        .seed(3)
        .device(crate::chat_fixture::cpu())
        .out_dir(dir.join(out))
}

fn files(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), std::fs::read(&p).unwrap())).collect();
    out.sort();
    out
}

#[brain_testutil::test]
fn every_from_scratch_architecture_runs_the_whole_sequence() {
    let archs = brain::from_scratch_architectures();
    assert!(["huginn", "ouro", "qwen3", "qwen35", "qwen35moe"].iter().all(|a| archs.contains(a)), "{archs:?}");
    for arch in archs {
        assert!(tiny_config(arch).is_some(), "{arch} declares a from-scratch initialization: give it a tiny config here");
        let dir = TempDir::new(&format!("from-scratch-{arch}"));
        write_corpus(&dir.join("corpus.jsonl"), 300, 0);
        write_corpus(&dir.join("held.jsonl"), 40, 5);
        write_tool_records(&dir.join("tools.jsonl"));

        // A vocabulary, a chat format and random weights, the same bytes for the same seed.
        let made = init(arch, &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap_or_else(|e| panic!("{arch}: {e}"));
        let again = init(arch, &dir.join("corpus.jsonl"), &dir.join("again"), 7).unwrap();
        assert_eq!(files(&made.checkpoint), files(&again.checkpoint), "{arch}: the same seed and corpus write the same checkpoint");
        assert!(made.tool_calls, "{arch}: the template serves tool calls");
        assert_eq!((made.vocab_size, made.seed), (256 + SPECIALS.len() + 120, 7));
        assert!(files(&made.checkpoint).iter().any(|(n, _)| n == "tokenizer.json") && made.params > 0);
        let recorded: brain::InitManifest = serde_json::from_slice(&std::fs::read(made.checkpoint.join("init.json")).unwrap()).unwrap();
        assert_eq!(recorded, made.init, "{arch}: the checkpoint records its initialization");
        assert_eq!(recorded.parameters.iter().map(|p| p.numel as u64).sum::<u64>(), made.params, "{arch}: every parameter is recorded");

        // Pretraining with evaluations, stopped after a periodic save and continued, ends where a straight run ends.
        let straight = pretrain(&made.checkpoint, &dir, "straight", 6).run().unwrap_or_else(|e| panic!("{arch}: {e}"));
        assert_eq!((straight.status, straight.steps_completed, straight.resumed_at), (FineTuneStatus::Completed, 6, None));
        assert_eq!(straight.evaluations.iter().map(|e| e.0).collect::<Vec<_>>(), [3, 6], "{arch}: evaluated every 3 steps");
        assert!(straight.evaluations.iter().all(|e| e.2.is_finite()) && straight.final_loss.is_some_and(f32::is_finite));
        let state = dir.join("pretrain.state");
        let cancel = brain::CancelToken::armed();
        let first = pretrain(&made.checkpoint, &dir, "resumed", 6).resume_state(&state).checkpoint_every(2).run_with(&cancel, |p| {
            if p.step == 3 {
                cancel.cancel();
            }
        });
        assert_eq!(first.unwrap().status, FineTuneStatus::Cancelled);
        assert!(state.exists(), "{arch}: a stopped run leaves its state");
        let resumed = pretrain(&made.checkpoint, &dir, "resumed", 6).resume_state(&state).checkpoint_every(2).run().unwrap();
        assert_eq!((resumed.status, resumed.resumed_at), (FineTuneStatus::Completed, Some(3)));
        assert_eq!(resumed.weights_digest, straight.weights_digest, "{arch}: the resumed run trains the same weights as the straight one");
        assert_eq!(resumed.evaluations, straight.evaluations);
        assert!(!state.exists(), "{arch}: an exported run removes its state");
        // A state of another run is refused, never continued.
        let other = pretrain(&made.checkpoint, &dir, "other", 6).resume_state(&state).checkpoint_every(1).run_with(&cancel, |_| {});
        assert_eq!(other.unwrap().status, FineTuneStatus::Cancelled);
        let refused = pretrain(&made.checkpoint, &dir, "other", 6).lr(1e-3).resume_state(&state).run().unwrap_err().to_string();
        assert!(refused.contains("cannot be continued"), "{arch}: {refused}");

        // The pretrained checkpoint takes a chat full fine-tune on tool-call records.
        let pretrained: PathBuf = straight.checkpoint.clone().unwrap();
        let tuned = ChatFullFineTune::from_pretrained(pretrained.to_str().unwrap())
            .dataset(dir.join("tools.jsonl"))
            .steps(3)
            .lr(5e-3)
            .seed(3)
            .thinking(false)
            .device(crate::chat_fixture::cpu())
            .out_dir(dir.join("chat"))
            .run()
            .unwrap_or_else(|e| panic!("{arch}: {e}"));
        assert_eq!((tuned.status, tuned.steps_completed), (FineTuneStatus::Completed, 3), "{arch}");
        assert!(tuned.checkpoint.as_deref().is_some_and(|c| c.join("tokenizer_config.json").exists()));
    }
}

#[brain_testutil::test]
fn a_from_scratch_model_is_refused_by_what_it_cannot_be_before_anything_is_written() {
    let dir = TempDir::new("from-scratch-refusals");
    write_corpus(&dir.join("corpus.jsonl"), 300, 0);
    let corpus = dir.join("corpus.jsonl");
    let base = || ModelInit::new("ouro").config(tiny_config("ouro").unwrap()).corpus(&corpus).vocab_size(256 + 5 + 120).special_tokens(SPECIALS).eos_token("<|im_end|>").chat_template(TEMPLATE).seed(1);
    let refused = |init: ModelInit, out: &str, needle: &str| {
        let e = init.out_dir(dir.join(out)).run().unwrap_err().to_string();
        assert!(e.contains(needle), "{needle}: {e}");
        assert!(!dir.join(out).exists(), "{out}: nothing is left behind");
    };
    refused(ModelInit::new("ricursive").config(serde_json::json!({})).corpus(&corpus).vocab_size(400).special_tokens(["<e>"]).eos_token("<e>"), "a", "does not declare a from-scratch initialization");
    refused(base().eos_token("<|nope|>"), "b", "not one of the special tokens");
    refused(base().special_tokens(["<a>", "<a>"]).eos_token("<a>"), "c", "declared twice");
    refused(base().vocab_size(100), "d", "vocab_size");
    refused(base().vocab_size(256 + 5 + 100_000), "e", "merges");
    refused(base().config(serde_json::json!({"hidden_size": 8})), "f", "missing keys");
    refused(base().config(serde_json::json!(5)), "g", "JSON object");
    let mut wrong_vocab = tiny_config("ouro").unwrap();
    wrong_vocab["vocab_size"] = serde_json::json!(999);
    refused(base().config(wrong_vocab), "h", "is not the vocabulary's");
    // A template that never closes an assistant turn with the eos token would train a model that never stops.
    refused(base().chat_template("{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"), "i", "eos token");
    // A template whose tool-call turn the serving parser cannot read back is refused.
    let unreadable = TEMPLATE.replace(r#"<tool_call>{"name": "{{ c.function.name }}", "arguments": {{ c.function.arguments | tojson }}}</tool_call>"#, "CALL {{ c.function.name }}");
    refused(base().chat_template(unreadable), "j", "serving parser");
    refused(base().chat_template("{% for"), "k", "chat template");
}

/// The sample standard deviation of `v`.
fn std_of(v: &[f32]) -> f64 {
    let n = v.len() as f64;
    let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
    (v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n).sqrt()
}

/// A declared initialization reaches the weights and the checkpoint's record: a truncated normal draws every tensor
/// at the standard deviation the manifest states (within five standard errors of a sample std, `std / sqrt(2 n)` for a
/// near-normal draw) and inside its bound, the seed fixes every byte, and an existing tokenizer is imported instead of
/// learned (no corpus read, the same ids for the same special tokens). muP's width multipliers are recorded on qwen3,
/// whose forward applies muP's 1/head_dim attention scale and whose configuration names it; ouro, whose forward does
/// not, refuses muP by name.
#[brain_testutil::test]
fn an_initialization_spec_and_an_imported_tokenizer_reach_the_checkpoint() {
    let dir = TempDir::new("from-scratch-init-spec");
    write_corpus(&dir.join("corpus.jsonl"), 300, 0);
    // ouro: a brain-format checkpoint, whose tensors are read back under the names the manifest records.
    let learned = init("ouro", &dir.join("corpus.jsonl"), &dir.join("learned"), 7).unwrap();
    // Ouro's forward has no muP attention scale, so ouro takes the spec without muP (and refuses muP by name, below);
    // muP's multipliers are checked on qwen3, whose forward applies the 1/head_dim scale.
    let spec = InitSpec { distribution: InitDistribution::TruncatedNormal { cutoff: 2.0 }, ..InitSpec::default() };
    let mup = Mup { base_width: 16, width: 32 };
    let imported = |out: &str, seed: u64| {
        ModelInit::new("ouro")
            .config(tiny_config("ouro").unwrap())
            .tokenizer(learned.checkpoint.join("tokenizer.json"))
            .special_tokens(SPECIALS)
            .eos_token("<|im_end|>")
            .chat_template(TEMPLATE)
            .init(spec.clone())
            .seed(seed)
            .out_dir(dir.join(out))
    };
    let made = imported("imported", 7).run().unwrap();
    assert_eq!((made.vocab_size, made.tokenizer_digest.as_str(), made.tokenizer_documents), (learned.vocab_size, learned.tokenizer_digest.as_str(), 0));
    let config = |o: &brain::ModelInitOutcome| std::fs::read(o.checkpoint.join("tokenizer_config.json")).unwrap();
    assert_eq!(config(&made), config(&learned), "the special tokens keep their ids");
    assert_eq!(files(&made.checkpoint), files(&imported("again", 7).run().unwrap().checkpoint), "the seed fixes every byte");
    assert_ne!(files(&made.checkpoint), files(&imported("other", 8).run().unwrap().checkpoint));

    // The std each parameter is drawn at under width multiplier `m` (1 without muP).
    let std_for = |name: &str, m: f32| match name {
        "tok.weight" => 0.02,
        "lm_head.weight" => 0.02 / m,
        n if n.ends_with("attn.wo.weight") || n.ends_with("mlp.down.weight") => 0.02 / m.sqrt() / 2.0,
        _ => 0.02 / m.sqrt(),
    };
    let reader = checkpoint::weightio::WeightReader::open(made.checkpoint.join("model.brain.safetensors").to_str().unwrap()).unwrap();
    for p in &made.init.parameters {
        let v = reader.tensor(&p.name).unwrap_or_else(|| panic!("{}: not in the checkpoint", p.name));
        let constant = match p.role {
            brain::InitRole::Ones => Some(1.0),
            brain::InitRole::Zeros => Some(0.0),
            _ => None,
        };
        if let Some(c) = constant {
            assert!(v.iter().all(|&x| x == c), "{}: starts at {c}", p.name);
            continue;
        }
        let want = std_for(&p.name, 1.0);
        assert!((p.std - want).abs() < 1e-7, "{}: recorded std {} for {want}", p.name, p.std);
        assert_eq!(p.vocab_dependent, p.name == "tok.weight" || p.name == "lm_head.weight", "{}", p.name);
        if v.len() < 64 {
            continue; // too few values for a std test (the exit gate's weight)
        }
        let err = (std_of(&v) - want as f64).abs() / want as f64;
        assert!(err < 5.0 / (2.0 * v.len() as f64).sqrt(), "{}: drawn std {} for {want} over {} values", p.name, std_of(&v), v.len());
        let bound = p.bound.unwrap();
        assert!(v.iter().all(|x| x.abs() <= bound), "{}: a value past the truncation bound {bound}", p.name);
    }

    let refused = |init: ModelInit, out: &str, needle: &str| {
        let e = init.out_dir(dir.join(out)).run().unwrap_err().to_string();
        assert!(e.contains(needle), "{needle}: {e}");
    };
    refused(imported("r1", 1).special_tokens(["<|nope|>"]).eos_token("<|nope|>"), "r1", "not a special token of the imported tokenizer");
    refused(imported("r2", 1).vocab_size(learned.vocab_size + 1), "r2", "is not the imported tokenizer's");
    refused(imported("r3", 1).init(InitSpec { std: -1.0, ..InitSpec::default() }), "r3", "std");
    refused(imported("r4", 1).init(InitSpec { mup: Some(mup), ..spec.clone() }), "r4", "muP needs the 1/head_dim attention scale");

    // muP on qwen3: each parameter is recorded at its muP std (width multiplier 2), and the configuration names the
    // 1/head_dim attention scale the forward trains with.
    let qwen = ModelInit::new("qwen3")
        .config(tiny_config("qwen3").unwrap())
        .tokenizer(learned.checkpoint.join("tokenizer.json"))
        .special_tokens(SPECIALS)
        .eos_token("<|im_end|>")
        .chat_template(TEMPLATE)
        .init(InitSpec { mup: Some(mup), ..spec.clone() })
        .seed(7)
        .out_dir(dir.join("qwen3-mup"))
        .run()
        .unwrap();
    let mut drawn = 0;
    for p in qwen.init.parameters.iter().filter(|p| !matches!(p.role, brain::InitRole::Ones | brain::InitRole::Zeros)) {
        let want = std_for(&p.name, 2.0);
        assert!((p.std - want).abs() < 1e-7, "qwen3 {}: recorded std {} for {want}", p.name, p.std);
        drawn += 1;
    }
    assert!(drawn > 4, "every drawn parameter of qwen3 was checked ({drawn})");
    let config: serde_json::Value = serde_json::from_slice(&std::fs::read(qwen.checkpoint.join("config.json")).unwrap()).unwrap();
    assert_eq!(config["attention_multiplier"].as_f64(), Some(1.0 / 16.0), "the 1/head_dim scale of a 16-wide head");
}

/// What a rank's exact-resume generation after `step` steps holds of the model (a data-parallel rank keeps it under
/// `<state>.job/rank<r>/`): every tensor of the state file (weights and moments the device holds) and every file the
/// host optimizer committed beside it (master copies and moments it holds), by name. The stream position, which
/// differs between ranks by design, is in the file's header and not compared.
pub fn rank_state(state: &Path, rank: usize, step: u32) -> Vec<(String, Vec<u8>)> {
    let dir = state.with_file_name(format!("{}.job", state.file_name().unwrap().to_string_lossy())).join(format!("rank{rank}"));
    let path = dir.join(format!("gen{step:08}.state"));
    let saved = checkpoint::st::load_safetensors(path.to_str().unwrap()).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut held: Vec<(String, Vec<u8>)> = saved.tensors.into_iter().map(|(name, data)| (name, data.iter().flat_map(|v| v.to_le_bytes()).collect())).collect();
    fn walk(root: &Path, at: &Path, out: &mut Vec<(String, Vec<u8>)>) {
        for entry in std::fs::read_dir(at).into_iter().flatten().flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(root, &p, out);
            } else {
                out.push((p.strip_prefix(root).unwrap().to_string_lossy().into_owned(), std::fs::read(&p).unwrap()));
            }
        }
    }
    walk(&dir, &path.with_extension("offdevice"), &mut held);
    held.sort();
    assert!(!held.is_empty(), "{}: holds nothing", path.display());
    held
}

/// Pretraining runs through the full-parameter engine's placement: as two in-process data-parallel ranks, each on
/// its own shard of the window stream with every step's gradients reduced, the ranks end with the same weights bit
/// for bit, and those differ from one process training the whole stream; the report records the group. A training
/// precision the architecture does not run is refused before the corpus is read or anything is written.
#[brain_testutil::test]
fn pretraining_trains_as_data_parallel_ranks_and_refuses_a_precision_it_cannot_run_before_loading() {
    let dir = TempDir::new("pretrain-ranks");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    let made = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let run = |out: &str| Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(3).batch(2).block(32).lr(5e-3).seed(3).device(crate::chat_fixture::cpu()).out_dir(dir.join(out));
    let state = dir.join("ranks.state");
    let outcomes: Vec<brain::PretrainOutcome> = std::thread::scope(|scope| {
        let handles: Vec<_> = brain::DataParallel::in_process(2)
            .unwrap()
            .into_iter()
            .map(|rank| {
                let (run, state) = (&run, &state);
                scope.spawn(move || run(&format!("rank{}", rank.rank())).resume_state(state).checkpoint_every(3).data_parallel(rank).run().expect("the rank pretrains"))
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("a rank's thread")).collect()
    });
    for o in &outcomes {
        assert_eq!((o.status, o.steps_completed), (FineTuneStatus::Completed, 3));
        assert_eq!((o.parallel.world_size, o.parallel.sharding.as_deref()), (2, Some("replicated")));
    }
    assert!(outcomes[0].checkpoint.is_some() && outcomes[1].checkpoint.is_none(), "rank 0 alone exports");
    assert_eq!(rank_state(&state, 0, 3), rank_state(&state, 1, 3), "the ranks' weights and optimizer state are bit-identical");
    // A budget holds the group: the ranks count every rank's tokens (two ranks of 2 rows of 32 a step pass 200 at the
    // second step) and stop after the same step.
    let budgeted: Vec<brain::PretrainOutcome> = std::thread::scope(|scope| {
        let handles: Vec<_> = brain::DataParallel::in_process(2)
            .unwrap()
            .into_iter()
            .map(|rank| {
                let run = &run;
                scope.spawn(move || run(&format!("budget{}", rank.rank())).steps(10).max_tokens(200).data_parallel(rank).run().expect("the rank pretrains"))
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("a rank's thread")).collect()
    });
    for o in &budgeted {
        let report = o.report();
        assert_eq!((o.steps_completed, &report["tokens"]["forwarded"], &report["tokens"]["scope"]), (2, &serde_json::json!(256), &serde_json::json!("run")), "{report:#}");
    }
    let single = run("single").run().unwrap();
    assert_eq!(single.parallel.world_size, 1);
    assert_ne!(single.weights_digest, outcomes[0].weights_digest, "the ranks trained on shards of the stream");

    // ouro's full-parameter trainer runs f32 optimizer state only.
    let ouro = init("ouro", &dir.join("corpus.jsonl"), &dir.join("ouro"), 7).unwrap();
    let refused = Pretrain::from_pretrained(ouro.checkpoint.to_str().unwrap())
        .corpus(dir.join("absent.jsonl"))
        .train_precision(brain::TrainPrecision::parse("state=int8").unwrap())
        .device(crate::chat_fixture::cpu())
        .out_dir(dir.join("refused"))
        .run()
        .unwrap_err()
        .to_string();
    assert!(refused.contains("ouro: train precision 'state=int8:64' is not supported"), "{refused}");
    assert!(!dir.join("refused").exists(), "nothing is written before the refusal");
    let stages = Pretrain::from_pretrained(ouro.checkpoint.to_str().unwrap()).corpus(dir.join("absent.jsonl")).stages(2).device(crate::chat_fixture::cpu()).out_dir(dir.join("refused")).run().unwrap_err().to_string();
    assert!(stages.contains("2 stages asked for"), "{stages}");
}

/// ouro's looped trainer exposes its gradients to the data-parallel reduction: two in-process ranks, each on its own
/// shard of the window stream, end with bit-identical weights and optimizer state, and those differ from one process
/// training the whole stream.
#[brain_testutil::test]
fn ouro_pretrains_as_data_parallel_ranks_with_bit_identical_replicas() {
    let dir = TempDir::new("pretrain-ouro-ranks");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    let made = init("ouro", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let run = |out: &str| Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(2).batch(2).block(32).lr(5e-3).seed(3).device(crate::chat_fixture::cpu()).out_dir(dir.join(out));
    let state = dir.join("ranks.state");
    let outcomes: Vec<brain::PretrainOutcome> = std::thread::scope(|scope| {
        let handles: Vec<_> = brain::DataParallel::in_process(2)
            .unwrap()
            .into_iter()
            .map(|rank| {
                let (run, state) = (&run, &state);
                scope.spawn(move || run(&format!("rank{}", rank.rank())).resume_state(state).checkpoint_every(2).data_parallel(rank).run().expect("the ouro rank pretrains"))
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("a rank's thread")).collect()
    });
    for o in &outcomes {
        assert_eq!((o.status, o.steps_completed, o.parallel.world_size), (FineTuneStatus::Completed, 2, 2));
    }
    assert_eq!(rank_state(&state, 0, 2), rank_state(&state, 1, 2), "the ouro ranks' weights and optimizer state are bit-identical");
    let single = run("single").run().unwrap();
    assert_ne!(single.weights_digest, outcomes[0].weights_digest, "the ranks trained on shards of the stream");
}

/// A run given nothing but its corpus reports every setting it trained with, defaults included, the same document
/// `check` answers before it; the report counts the updates attempted and applied and the tokens forwarded and
/// supervised, and carries the work of every step.
#[brain_testutil::test]
fn a_pretraining_run_with_every_default_reports_each_effective_setting_and_its_counts() {
    let dir = TempDir::new("pretrain-resolved");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    let made = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let run = Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(2).device(crate::chat_fixture::cpu()).out_dir(dir.join("run"));
    let planned = run.check().unwrap();
    let outcome = run.run().unwrap();
    let report = outcome.report();
    let resolved = &report["resolved"];
    let expected = serde_json::json!({
        "arch": "qwen3", "steps": 2, "batch": 8, "block": 256, "grad_accum": 1,
        "optimizer": {"rule": "adamw", "lr": 1e-3f32, "weight_decay": 0.1f32, "beta1": 0.9f32, "beta2": 0.999f32, "eps": 1e-8f32, "grad_clip": 1.0},
        "schedule": {"kind": "warmup_cosine", "unit": "steps", "warmup": 1, "decay_steps": 2, "peak_lr": 1e-3f32, "min_lr": 1e-3f32 / 10.0},
        "lr": 1e-3f32, "min_lr": 1e-3f32 / 10.0, "warmup": 1, "weight_decay": 0.1f32, "grad_clip": 1.0, "objectives": [],
        "eval_every": 0, "eval_batches": 8, "separator": "<|endoftext|>", "seed": outcome.seed, "exit_entropy": 0.0,
        "train_precision": "fp32", "sharding": "replicated", "world_size": 1, "expert_parallel": 1, "stages": 0, "pipeline_schedule": "gpipe", "strict_updates": false, "checkpoint_every": 0,
        "budget": {"max_tokens": null, "max_seconds": null}, "mixture": null,
        "checkpoint_at": {"steps": [], "tokens": [], "score": false},
        "head_skipping": false, "loop_passes": null, "initial_moments": null, "mup": null, "build": {"hires_outer_width": null, "attention_scale": "inv_sqrt_head_dim"},
        "pipetempo": null,
    });
    assert_eq!(resolved, &expected, "{resolved:#}");
    let mut before = planned.resolved.clone();
    before["seed"] = serde_json::json!(outcome.seed);
    assert_eq!(&before, resolved, "check answers what the run trains with");
    assert_eq!(report["updates"], serde_json::json!({"attempted": 2, "applied": 2, "skipped_nonfinite": 0, "declined": 0, "counted_from_step": 0}));
    // The run's totals are its steps' work: what the forward passes computed (windows within a document, padded) and
    // the positions that carried a loss.
    let tokens = &report["tokens"];
    assert_eq!((&tokens["forwarded"], &tokens["loss"], &tokens["scope"]), (&report["work"]["computed_tokens"], &report["work"]["supervised_positions"], &serde_json::json!("run")), "{report:#}");
    assert!(tokens["loss"].as_u64().unwrap() > 0 && tokens["loss"].as_u64() <= tokens["forwarded"].as_u64(), "{report:#}");
    assert_eq!(tokens["corpus"], serde_json::json!(outcome.tokens));
    assert_eq!(report["work"]["steps"].as_u64(), Some(2));
    assert_eq!(outcome.step_work.len(), 2);
}

/// A clock the test owns: every reading is ten seconds after the one before, so the run's seconds are known exactly
/// whatever the machine's speed.
#[derive(Debug, Default)]
struct TenSecondsAReading(std::sync::atomic::AtomicU64);

impl brain::RunClock for TenSecondsAReading {
    fn now_secs(&self) -> f64 {
        10.0 * self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst) as f64
    }
}

/// A budget of forwarded tokens or of seconds stops the run at the first step boundary past it, completed and
/// exported, and the report states the limit, what was used and the overshoot.
#[brain_testutil::test]
fn a_pretraining_budget_stops_at_the_step_boundary_past_it_and_records_the_overshoot() {
    let dir = TempDir::new("pretrain-budget");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    let made = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let run = |out: &str| Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(10).batch(2).block(32).seed(3).device(crate::chat_fixture::cpu()).out_dir(dir.join(out));
    // Each step forwards 2 rows of 32 tokens: 192 after the third step, the first boundary past 150.
    let tokens = run("tokens").max_tokens(150).run().unwrap();
    assert_eq!((tokens.status, tokens.steps_completed), (FineTuneStatus::Completed, 3));
    assert!(tokens.checkpoint.is_some(), "a run its budget stopped is exported");
    assert_eq!(tokens.report()["budget"]["stopped"], serde_json::json!({"limit": "max_tokens", "step": 3, "max": 150, "used": 192, "overshoot": 42}));
    // The loop starts at the clock's first reading (0 s); the steps end at 10, 20 and 30 s.
    let seconds = run("seconds").max_seconds(25.0).clock(std::sync::Arc::new(TenSecondsAReading::default())).run().unwrap();
    assert_eq!((seconds.status, seconds.steps_completed), (FineTuneStatus::Completed, 3));
    assert_eq!(seconds.report()["budget"]["stopped"], serde_json::json!({"limit": "max_seconds", "step": 3, "max": 25.0, "used": 30.0, "overshoot": 5.0}));
    assert_eq!(seconds.report()["resolved"]["budget"], serde_json::json!({"max_tokens": null, "max_seconds": 25.0}));
    let refused = run("refused").max_tokens(0).run().unwrap_err().to_string();
    assert!(refused.contains("max_tokens must be at least 1"), "{refused}");
}

/// The report prices every operation of the run (forward and backward by the architecture's training pricer, evaluation
/// from the same forward, the optimizer and recomputation by stated rules), classifies each figure, and compares the
/// trained work with 6ND; each step's progress carries that step's priced work, and the steps' figures sum to the
/// run's. Every from-scratch family is priced (a mixture at its active experts); an architecture without a pricer
/// reports its figures unknown, never 0. The hardware the run ran on is recorded.
#[brain_testutil::test]
fn a_pretraining_report_prices_every_operation_and_names_the_hardware() {
    let dir = TempDir::new("pretrain-flops");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    write_corpus(&dir.join("held.jsonl"), 40, 5);
    let run = |run: Pretrain, arch: &str| {
        let mut steps = Vec::new();
        let outcome = run.corpus(dir.join("corpus.jsonl")).held_out(dir.join("held.jsonl")).eval_every(2).eval_batches(2).steps(2).batch(2).block(32).seed(3).device(crate::chat_fixture::cpu()).out_dir(dir.join(format!("run-{arch}"))).run_with(&brain::CancelToken::default(), |p| steps.push(p.flops)).unwrap();
        (outcome.report(), steps)
    };
    for arch in ["qwen3", "ouro", "qwen35", "qwen35moe", "huginn"] {
        let made = init(arch, &dir.join("corpus.jsonl"), &dir.join(format!("base-{arch}")), 7).unwrap();
        let (report, steps) = run(Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()), arch);
        let flops = &report["work"]["flops"];
        let figure = |op: &str| (flops[op]["flops"].as_u64(), flops[op]["classification"].as_str().unwrap_or_default().to_string());
        let (forward, class) = figure("forward");
        let (backward, _) = figure("backward");
        let forward = forward.unwrap_or_else(|| panic!("{arch}'s forward is priced: {flops:#}"));
        let backward = backward.unwrap_or_else(|| panic!("{arch}'s backward is priced: {flops:#}"));
        assert!(class == "calculated" || class == "estimated", "{arch}: {flops:#}");
        assert!(backward > forward && forward > 0, "{arch}: {flops:#}");
        // Two evaluations would score 2 batches of 2 rows each; one is due (step 2), the same 4 rows the steps trained.
        assert_eq!(figure("evaluation"), (Some(forward), class.clone()), "{arch}: {flops:#}");
        assert_eq!(figure("recompute"), (Some(0), "calculated".to_string()));
        assert_eq!(figure("diagnostics"), (Some(0), "calculated".to_string()));
        assert_eq!(figure("optimizer").1, "estimated");
        let optimizer = figure("optimizer").0.unwrap();
        let per_step: Vec<u64> = steps.iter().map(|s| s.unwrap_or_else(|| panic!("{arch}: every step is priced: {steps:?}"))).collect();
        assert_eq!((per_step.len(), per_step.iter().sum::<u64>()), (2, forward + backward + optimizer), "{arch}: the steps' work sums to the run's: {flops:#}");
        if arch == "qwen3" {
            // 6ND counts the embedding table, which a lookup does not multiply, and leaves attention out: on this tiny
            // model the priced work is within half of it either way.
            let ratio = flops["six_nd"]["ratio"].as_f64().unwrap();
            assert!((0.5..=1.5).contains(&ratio), "priced forward+backward against 6ND: {ratio} {flops:#}");
            assert_eq!(report["hardware"]["backend"], "cpu", "{:#}", report["hardware"]);
            assert!(report["hardware"]["cpu"]["cores"].as_u64().is_some_and(|c| c > 0));
        }
    }

    let ripple = crate::chat_finetune_ricursive::ripple_model_dir("pretrain-flops-ripple");
    let (unpriced, steps) = run(Pretrain::from_pretrained(ripple.join("model.safetensors").to_str().unwrap()).arch("ricursive"), "ricursive");
    let flops = &unpriced["work"]["flops"];
    for op in ["forward", "backward", "evaluation"] {
        assert_eq!((&flops[op]["flops"], &flops[op]["classification"]), (&serde_json::Value::Null, &serde_json::json!("unknown")), "{op}: {flops:#}");
    }
    assert_eq!(flops["six_nd"]["ratio"], serde_json::Value::Null);
    assert_eq!(steps, vec![None, None], "an unpriced step's work is unknown, not 0");
}

/// A pipelined model's stages run each step's micro-batches in the schedule the run selects: 1F1B trains what GPipe
/// does (the same gradients, so the same losses), and every step's progress carries what its stages measured under
/// that schedule. An architecture whose trainer cuts no stages refuses a schedule by name before anything is read.
#[brain_testutil::test]
fn a_pretraining_run_selects_its_pipeline_schedule_and_reports_every_step_of_it() {
    let dir = TempDir::new("pretrain-pipeline");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    let ripple = crate::chat_finetune_ricursive::ripple_model_dir("pretrain-pipeline-ripple");
    let run = |schedule: brain::PipelineSchedule, out: &str| {
        let mut reports = Vec::new();
        let outcome = Pretrain::from_pretrained(ripple.join("model.safetensors").to_str().unwrap())
            .arch("ricursive")
            .corpus(dir.join("corpus.jsonl"))
            .steps(2)
            .batch(1)
            .grad_accum(4)
            .block(32)
            .stages(2)
            .pipeline_schedule(schedule)
            .seed(3)
            .device(crate::chat_fixture::cpu())
            .out_dir(dir.join(out))
            .run_with(&brain::CancelToken::default(), |p| reports.push(p.pipeline.clone()))
            .unwrap();
        (outcome, reports)
    };
    let (gpipe, _) = run(brain::PipelineSchedule::GPipe, "gpipe");
    let (one_f_one_b, reports) = run(brain::PipelineSchedule::OneFOneB, "1f1b");
    assert_eq!(one_f_one_b.report()["resolved"]["pipeline_schedule"], "1f1b");
    let (a, b) = (gpipe.final_loss.unwrap(), one_f_one_b.final_loss.unwrap());
    assert!((a - b).abs() <= 1e-4 * a.abs().max(1e-3), "GPipe {a} and 1F1B {b} train the same gradients");
    assert_eq!(reports.len(), 2);
    for report in &reports {
        let report = report.as_ref().expect("every step ran its micro-batches through the stages");
        assert_eq!((report.schedule, report.microbatches, report.stages.len()), (brain::PipelineSchedule::OneFOneB, 4, 2), "{report:?}");
        assert!(report.stages.iter().all(|s| s.forwards == 4 && s.backwards == 4 && s.busy_seconds > 0.0), "{report:?}");
    }

    let made = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("qwen3"), 7).unwrap();
    let refused = Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(dir.join("absent.jsonl")).pipeline_schedule(brain::PipelineSchedule::OneFOneB).device(crate::chat_fixture::cpu()).out_dir(dir.join("refused")).run().unwrap_err().to_string();
    assert!(refused.contains("pipeline schedule 1f1b") && refused.contains("no pipeline stages"), "{refused}");
}

/// A pretraining run under a control handle takes a learning-rate scale and a stop sent while it trains at the next
/// step boundary and reports each update with the step it took effect after; refused domain weights change nothing.
#[brain_testutil::test]
fn a_pretraining_run_is_steered_through_its_control_handle() {
    let dir = TempDir::new("pretrain-control");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    let made = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let handle = brain::RunControl::new();
    let mut lrs = Vec::new();
    let outcome = Pretrain::from_pretrained(made.checkpoint.to_str().unwrap())
        .corpus(dir.join("corpus.jsonl"))
        .steps(8)
        .batch(2)
        .block(32)
        .seed(3)
        .run_control(handle.clone())
        .device(crate::chat_fixture::cpu())
        .out_dir(dir.join("run"))
        .run_with(&brain::CancelToken::default(), |p| {
            lrs.push(p.lr);
            if p.step == 2 {
                handle.send(brain::ControlUpdate { lr_scale: Some(0.25), stop_after: Some(4), ..Default::default() }).unwrap();
            }
            if p.step == 3 {
                handle.send(brain::ControlUpdate { domain_weights: Some(vec![1.0]), ..Default::default() }).unwrap();
            }
        })
        .unwrap();
    assert_eq!((outcome.status, outcome.steps_completed), (FineTuneStatus::Completed, 4), "the stop completes the run");
    assert!(outcome.checkpoint.is_some());
    let control = &outcome.report()["control"];
    assert_eq!((&control["lr_scale"], &control["stop_after"], &control["version"]), (&serde_json::json!(0.25), &serde_json::json!(4), &serde_json::json!(2)), "{control:#}");
    assert_eq!((&control["history"][0]["after_step"], &control["history"][1]["after_step"]), (&serde_json::json!(2), &serde_json::json!(3)));
    assert!(control["history"][1]["refused"].as_str().is_some_and(|why| why.contains("weighted domains")), "{control:#}");
    assert!(lrs[2] < lrs[1] * 0.5, "step 3 trains at a quarter of the planned rate: {lrs:?}");
}

/// Pretraining and a chat fine-tune weigh the exit-distribution entropy into the objective of a family with exit
/// gates at the reference recipe's weights unless the run names one; a family without gates trains the plain
/// objective and refuses a weight by name.
#[brain_testutil::test]
fn the_exit_entropy_weight_defaults_to_the_recipe_where_there_are_exit_gates() {
    for arch in brain::from_scratch_architectures() {
        let dir = TempDir::new(&format!("exit-entropy-{arch}"));
        write_corpus(&dir.join("corpus.jsonl"), 200, 0);
        write_tool_records(&dir.join("tools.jsonl"));
        let made = init(arch, &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
        let gated = arch == "ouro";
        let pretrain = |beta: Option<f32>, out: &str| {
            let run = Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(1).batch(2).block(32).seed(3).device(crate::chat_fixture::cpu()).out_dir(dir.join(out));
            match beta {
                Some(b) => run.exit_entropy(b).run(),
                None => run.run(),
            }
        };
        assert_eq!(pretrain(None, "default").unwrap().exit_entropy, if gated { brain::from_scratch::PRETRAIN_EXIT_ENTROPY } else { 0.0 }, "{arch}");
        assert_eq!(pretrain(Some(0.0), "off").unwrap().exit_entropy, 0.0);
        match pretrain(Some(0.3), "named") {
            Ok(o) => assert!(gated && o.exit_entropy == 0.3, "{arch}"),
            Err(e) => assert!(!gated && e.to_string().contains("no exit gates"), "{arch}: {e}"),
        }
        let tuned = ChatFullFineTune::from_pretrained(made.checkpoint.to_str().unwrap()).dataset(dir.join("tools.jsonl")).steps(1).seed(3).thinking(false).device(crate::chat_fixture::cpu()).out_dir(dir.join("chat")).run().unwrap();
        assert_eq!(tuned.exit_entropy, if gated { brain::FINE_TUNE_EXIT_ENTROPY } else { 0.0 }, "{arch}");
    }
}

/// Pretraining takes auxiliary objective terms (PT-B14): on qwen3 every term reports its weight, unweighted loss,
/// contribution, valid tokens and interval on every step and in the outcome, a term past its interval reports
/// inactive, distillation reads a teacher of the same architecture; ouro trains the head and residual terms over its
/// exit distribution and refuses a teacher term by name, and a teacher term without a teacher is refused before
/// anything loads.
#[brain_testutil::test]
fn pretraining_trains_auxiliary_objective_terms_and_reports_each() {
    let dir = TempDir::new("objectives");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    let student = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("student"), 7).unwrap();
    let teacher = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("teacher"), 8).unwrap();
    let spec = brain::ObjectiveSpec::parse(
        r#"[{"term": "z_loss", "weight": 1e-3}, {"term": {"multi_token": {"offset": 2}}, "weight": 0.3, "until": 3},
            {"term": {"intermediate_head": {"layer": 1}}, "weight": 0.2}, {"term": {"distill": {"temperature": 2.0, "top_k": 8}}, "weight": 0.5}]"#,
    )
    .unwrap();
    let run = |base: &Path, out: &str| Pretrain::from_pretrained(base.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(3).batch(2).block(32).seed(3).device(crate::chat_fixture::cpu()).out_dir(dir.join(out));
    let mut frames = Vec::new();
    let done = run(&student.checkpoint, "with-terms").objectives(spec.clone()).teacher(teacher.checkpoint.to_str().unwrap()).run_with(&Default::default(), |p| frames.push(p.terms.clone())).unwrap();
    assert_eq!(done.status, FineTuneStatus::Completed);
    assert_eq!(frames.len(), 3);
    let names: Vec<&str> = done.terms.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["z_loss", "multi_token@2", "intermediate_head@1", "distill"]);
    for (step, terms) in frames.iter().enumerate() {
        for t in terms {
            let active = !(t.name == "multi_token@2" && step + 1 >= 3);
            assert_eq!(t.active, active, "step {}: {t:?}", step + 1);
            if active {
                assert!(t.tokens > 0 && t.loss.is_finite() && t.loss > 0.0 && (t.contribution - t.weight * t.loss).abs() < 1e-9, "step {}: {t:?}", step + 1);
            } else {
                assert_eq!((t.tokens, t.contribution), (0, 0.0), "step {}: {t:?}", step + 1);
            }
        }
    }
    assert_eq!(done.objectives, spec);

    let distill = brain::ObjectiveSpec::parse(r#"[{"term": {"distill": {}}, "weight": 1}]"#).unwrap();
    let e = run(&student.checkpoint, "no-teacher").objectives(distill).run().unwrap_err().to_string();
    assert!(e.contains("needs a teacher"), "{e}");
    // Ouro takes the head and residual terms over its exit distribution, and no teacher term.
    let ouro = init("ouro", &dir.join("corpus.jsonl"), &dir.join("ouro"), 7).unwrap();
    let own = brain::ObjectiveSpec::parse(r#"[{"term": "z_loss", "weight": 1e-3}, {"term": {"multi_token": {"offset": 2}}, "weight": 0.3}, {"term": {"intermediate_head": {"layer": 1}}, "weight": 0.2}]"#).unwrap();
    let looped = run(&ouro.checkpoint, "ouro").objectives(own).run().unwrap();
    assert!(looped.terms.len() == 3 && looped.terms.iter().all(|t| t.active && t.tokens > 0 && t.loss > 0.0), "{:?}", looped.terms);
    let distill = brain::ObjectiveSpec::parse(r#"[{"term": {"distill": {}}, "weight": 1}]"#).unwrap();
    let e = run(&ouro.checkpoint, "ouro-distill").objectives(distill).teacher(ouro.checkpoint.to_str().unwrap()).run().unwrap_err().to_string();
    assert!(e.contains("ouro") && e.contains("teacher"), "{e}");
}

/// Per-document loss and gradient utility (PT-B15) through the SDK: every document of the corpus is measured once
/// (a document spanning rows reports the sum of its parts), its loss is its tokens' summed negative log-probability,
/// the target corpus's loss and the measurement's cost and error bound are reported, and an out-of-range sketch is
/// refused before anything loads.
#[brain_testutil::test]
fn every_document_gets_a_loss_and_a_gradient_utility_against_the_target() {
    let dir = TempDir::new("document-utility");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    write_corpus(&dir.join("docs.jsonl"), 5, 0);
    write_corpus(&dir.join("target.jsonl"), 3, 500);
    let made = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let measure = |sketch: usize| brain::DocumentUtility::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(dir.join("docs.jsonl")).target(dir.join("target.jsonl")).rows(2).block(16).sketch_dim(sketch).seed(5).device(crate::chat_fixture::cpu()).run();
    let report = measure(256).unwrap();
    assert_eq!(report.documents.iter().map(|d| d.document).collect::<Vec<_>>(), (0..5).collect::<Vec<_>>());
    for d in &report.documents {
        assert!(d.tokens > 0 && d.nll.is_finite() && d.nll > 0.0 && d.utility.is_finite(), "{d:?}");
    }
    assert!(report.target_loss > 0.0 && report.target_grad_norm > 0.0 && report.cost.backwards as usize >= report.documents.len(), "{report:?}");
    assert!((report.relative_error_bound - (2.0f64 / 256.0).sqrt()).abs() < 1e-12);
    assert!(measure(0).unwrap_err().to_string().contains("sketch_dim"));
}

/// Pretraining trains with the optimizer and schedule it names: Muon on each from-scratch architecture's hidden
/// matrices beside AdamW on its embedding, head, gains, biases and routers, under a warmup-stable-decay schedule, lowers the
/// loss and reports both with every default written out.
#[brain_testutil::test]
fn pretraining_trains_with_the_optimizer_and_schedule_it_names() {
    let schedule = brain::Schedule::from_json(&serde_json::json!({"kind": "wsd", "warmup": 2, "stable": 4, "decay": 4})).unwrap();
    for arch in brain::from_scratch_architectures() {
        let mut groups = vec![serde_json::json!({"role": "vector", "rule": "adamw", "lr_scale": 0.25, "weight_decay": 0.0})];
        match arch {
            // Its embedding is its head.
            "huginn" => groups.push(serde_json::json!({"role": "tied", "rule": "adamw", "lr_scale": 0.25})),
            _ => groups.extend([serde_json::json!({"role": "embedding", "rule": "adamw", "lr_scale": 0.25}), serde_json::json!({"role": "head", "rule": "adamw", "lr_scale": 0.25})]),
        }
        match arch {
            // Its exit gate's bias.
            "ouro" => groups.push(serde_json::json!({"role": "bias", "rule": "adamw", "lr_scale": 0.25, "weight_decay": 0.0})),
            // Its routers (the routed experts' matrices take Muon with the hidden ones).
            "qwen35moe" => groups.push(serde_json::json!({"role": "router", "rule": "adamw", "lr_scale": 0.25})),
            _ => {}
        }
        let spec = brain::OptimizerSpec::from_json(&serde_json::json!({"rule": "muon", "weight_decay": 0.01, "diagnostics_every": 4, "groups": groups})).unwrap();
        let dir = TempDir::new(&format!("pretrain-optimizer-{arch}"));
        write_corpus(&dir.join("corpus.jsonl"), 300, 0);
        let made = init(arch, &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
        let run = Pretrain::from_pretrained(made.checkpoint.to_str().unwrap())
            .corpus(dir.join("corpus.jsonl"))
            .steps(10)
            .batch(2)
            .block(32)
            .lr(0.02)
            .seed(3)
            .optimizer(spec.clone())
            .schedule(schedule.clone())
            .device(crate::chat_fixture::cpu())
            .out_dir(dir.join("run"))
            .run();
        let outcome = run.unwrap_or_else(|e| panic!("{arch}: {e}"));
        assert_eq!((outcome.status, outcome.steps_completed), (FineTuneStatus::Completed, 10));
        assert!(outcome.final_loss.is_some_and(|l| l < outcome.initial_loss), "{arch}: {} -> {:?}", outcome.initial_loss, outcome.final_loss);
        assert_eq!(outcome.optimizer.as_ref(), Some(&spec.to_json()));
        assert_eq!(outcome.schedule.as_ref().and_then(|s| s["unit"].as_str()), Some("steps"));
        assert_eq!((&outcome.resolved["optimizer"]["spec"], &outcome.resolved["schedule"]["spec"]), (&spec.to_json(), outcome.schedule.as_ref().unwrap()), "resolved states the selected optimizer and schedule");
    }
}

/// A chat full fine-tune under emulated low-precision GEMMs (`train_precision` `gemm=`, PT-B21b) says so in its
/// outcome and its report, line by line and "emulated" on every low-precision linear; the default run reports none;
/// a family that runs only f32 GEMMs refuses `gemm` by name before anything trains.
#[brain_testutil::test]
fn an_emulated_gemm_run_reports_its_numerics_in_the_outcome() {
    let dir = TempDir::new("emulated-gemm");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    write_tool_records(&dir.join("tools.jsonl"));
    let qwen3 = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("base-qwen3"), 7).unwrap();
    let ouro = init("ouro", &dir.join("corpus.jsonl"), &dir.join("base-ouro"), 7).unwrap();
    let tune = |arch: &str, precision: Option<&str>, out: &str| {
        let made = if arch == "ouro" { &ouro } else { &qwen3 };
        let run = ChatFullFineTune::from_pretrained(made.checkpoint.to_str().unwrap()).dataset(dir.join("tools.jsonl")).steps(1).seed(3).thinking(false).device(crate::chat_fixture::cpu()).out_dir(dir.join(out));
        match precision {
            Some(p) => run.train_precision(brain::TrainPrecision::parse(p).unwrap()).run(),
            None => run.run(),
        }
    };
    let emulated = tune("qwen3", Some("gemm=fwd:e4m3"), "fp8").unwrap();
    let lines = emulated.emulated_gemm.clone().expect("the numerics are reported");
    assert!(lines.contains("blocks.0.attn.wq.weight: fwd e4m3") && lines.contains("emulated") && lines.contains("lm_head and tok embedding: f32 GEMMs"), "{lines}");
    let report = emulated.report();
    assert!(report["emulated_gemm"].as_array().is_some_and(|l| l.iter().any(|x| x.as_str().is_some_and(|s| s.contains("emulated")))), "{report}");
    assert!(tune("qwen3", None, "f32").unwrap().emulated_gemm.is_none());
    let e = tune("ouro", Some("gemm=fwd:e4m3"), "ouro").unwrap_err().to_string();
    assert!(e.contains("ouro") && e.contains("'gemm'"), "{e}");
}

/// A pretraining run with auxiliary heads (PT-B14) stopped and continued from its saved state ends exactly where the
/// uninterrupted run ends: the heads' weights and moments are part of the state, a head whose interval ends inside
/// the run is dropped on both, and the term reports of the last step agree.
#[brain_testutil::test]
fn a_resumed_run_with_auxiliary_heads_ends_where_the_straight_run_ends() {
    let dir = TempDir::new("objective-resume");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    write_corpus(&dir.join("held.jsonl"), 20, 300);
    let made = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let spec = brain::ObjectiveSpec::parse(r#"[{"term": {"multi_token": {"offset": 2}}, "weight": 0.3}, {"term": {"intermediate_head": {"layer": 1}}, "weight": 0.2, "until": 3}]"#).unwrap();
    let run = |out: &str| pretrain(&made.checkpoint, &dir, out, 6).objectives(spec.clone());
    let straight = run("straight").run().unwrap();
    let state = dir.join("pretrain.state");
    let cancel = brain::CancelToken::armed();
    let first = run("resumed").resume_state(&state).checkpoint_every(2).run_with(&cancel, |p| {
        if p.step == 4 {
            cancel.cancel();
        }
    });
    assert_eq!(first.unwrap().status, FineTuneStatus::Cancelled);
    let resumed = run("resumed").resume_state(&state).checkpoint_every(2).run().unwrap();
    assert_eq!((resumed.status, resumed.resumed_at), (FineTuneStatus::Completed, Some(4)));
    assert_eq!(resumed.weights_digest, straight.weights_digest, "the resumed run trains the same weights");
    assert_eq!(resumed.terms, straight.terms, "and its heads, so the last step's terms agree");
    assert!(resumed.terms.iter().any(|t| t.name == "intermediate_head@1" && !t.active));
}

/// A pretraining run measures its candidate documents' loss and gradient utility as it trains (PT-B15): before the
/// first step, every `every` steps and on the final weights, each measurement reporting every candidate and its cost,
/// and the measurements change nothing the run trains (the weights equal a run without them).
#[brain_testutil::test]
fn a_pretraining_run_measures_document_utility_periodically_without_changing_what_it_trains() {
    let dir = TempDir::new("pretrain-utility");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    write_corpus(&dir.join("candidates.jsonl"), 3, 0);
    write_corpus(&dir.join("target.jsonl"), 2, 400);
    let made = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let run = |out: &str| Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(4).batch(2).block(16).seed(3).device(crate::chat_fixture::cpu()).out_dir(dir.join(out));
    let plain = run("plain").run().unwrap();
    let probed = run("probed").utility_probe(dir.join("candidates.jsonl"), dir.join("target.jsonl"), 2, 64).run().unwrap();
    assert_eq!(probed.weights_digest, plain.weights_digest, "measuring changes nothing the run trains");
    assert_eq!(probed.utility.iter().map(|(step, _)| *step).collect::<Vec<_>>(), [0, 2, 4]);
    for (step, m) in &probed.utility {
        assert_eq!(m.documents.iter().map(|d| d.document).collect::<Vec<_>>(), [0, 1, 2], "step {step}");
        assert!(m.documents.iter().all(|d| d.nll > 0.0 && d.utility.is_finite()) && m.cost.backwards >= 3 && m.cost.seconds > 0.0, "step {step}: {m:?}");
    }
    let (first, last) = (&probed.utility[0].1, &probed.utility[2].1);
    assert!(first.documents.iter().zip(&last.documents).any(|(a, b)| a.nll != b.nll), "the later measurement reads the trained weights");
    assert!(run("bad").utility_probe(dir.join("candidates.jsonl"), dir.join("target.jsonl"), 0, 64).run().is_err());
}

/// A pretraining run whose model tensors a host optimizer updates (an element-wise rule, and a matrix rule with
/// parameter groups) stopped at a periodic save and continued ends bit-identical to the uninterrupted run, with the
/// heads of auxiliary objective terms too: the save commits the host optimizer's own state, which a resume restores.
#[brain_testutil::test]
fn a_resumed_run_with_a_host_optimizer_ends_where_the_straight_run_ends() {
    let dir = TempDir::new("host-optimizer-resume");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    write_corpus(&dir.join("held.jsonl"), 20, 300);
    let made = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let groups = serde_json::json!([
        {"role": "embedding", "rule": "adamw", "lr_scale": 0.25},
        {"role": "head", "rule": "adamw", "lr_scale": 0.25},
        {"role": "vector", "rule": "adamw", "lr_scale": 0.25, "weight_decay": 0.0}
    ]);
    let heads = brain::ObjectiveSpec::parse(r#"[{"term": {"multi_token": {"offset": 2}}, "weight": 0.3}]"#).unwrap();
    let rules = [("lion", serde_json::json!({"rule": "lion"})), ("muon", serde_json::json!({"rule": "muon", "weight_decay": 0.01, "groups": groups}))];
    for (name, rule) in rules {
        for terms in [None, Some(&heads)] {
            let tag = format!("{name}-{}", if terms.is_some() { "heads" } else { "plain" });
            let run = |out: &str| {
                let run = pretrain(&made.checkpoint, &dir, out, 6).optimizer(brain::OptimizerSpec::from_json(&rule).unwrap());
                match terms {
                    Some(spec) => run.objectives(spec.clone()),
                    None => run,
                }
            };
            let straight = run(&format!("straight-{tag}")).run().unwrap_or_else(|e| panic!("{tag}: {e}"));
            let state = dir.join(format!("{tag}.state"));
            let cancel = brain::CancelToken::armed();
            let first = run(&format!("resumed-{tag}")).resume_state(&state).checkpoint_every(2).run_with(&cancel, |p| {
                if p.step == 4 {
                    cancel.cancel();
                }
            });
            assert_eq!(first.unwrap_or_else(|e| panic!("{tag}: {e}")).status, FineTuneStatus::Cancelled, "{tag}");
            let resumed = run(&format!("resumed-{tag}")).resume_state(&state).checkpoint_every(2).run().unwrap_or_else(|e| panic!("{tag}: {e}"));
            assert_eq!((resumed.status, resumed.resumed_at), (FineTuneStatus::Completed, Some(4)), "{tag}");
            assert_eq!(resumed.weights_digest, straight.weights_digest, "{tag}: the resumed run trains the same weights");
            assert_eq!(resumed.terms, straight.terms, "{tag}: and the same heads");
        }
    }
}

/// A fresh run starts its AdamW moments from a file it names (a grown model continuing its parent's optimizer state),
/// wherever its optimizer holds them (the default full-parameter build keeps them in host memory): its first step's
/// loss is the cold run's (moments do not change a forward), its weights are not, and the run states the file. A file
/// missing one of the run's parameters fails naming it, as does the training state of a run whose moments lived in
/// host memory (it holds none); a selected optimizer, whose state is not the model's AdamW, is refused by name before
/// anything is read.
#[brain_testutil::test]
fn a_pretraining_run_starts_from_the_initial_moments_it_names() {
    let dir = TempDir::new("pretrain-moments");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    let made = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let run = |out: &str| Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(4).batch(2).block(32).lr(5e-3).seed(3).device(crate::chat_fixture::cpu()).out_dir(dir.join(out));
    // Moments for every trained tensor of the base: a first moment that pushes each weight one way, a small second.
    let (cfg, _) = qwen3::open_checkpoint(made.checkpoint.to_str().unwrap()).unwrap();
    let moments: model::train::Moments = cfg.param_list().into_iter().map(|(name, n)| (name, (vec![0.05; n], vec![1e-4; n]))).collect();
    let file = dir.join("parent.moments");
    model::train::write_moments_file(&file, &moments).unwrap();

    let cold = run("cold").run().unwrap();
    let warm = run("warm").initial_moments(&file).run().unwrap();
    assert_eq!(warm.resolved["initial_moments"], serde_json::json!(file.display().to_string()), "{}", warm.resolved);
    assert_eq!(cold.resolved["initial_moments"], serde_json::Value::Null);
    assert_eq!(warm.initial_loss.to_bits(), cold.initial_loss.to_bits(), "the first forward does not read the moments");
    assert_ne!(warm.weights_digest, cold.weights_digest, "the updates start from the file's moments");

    let mut partial = moments.clone();
    let dropped = partial.keys().next().cloned().unwrap();
    partial.remove(&dropped);
    let partial_file = dir.join("partial.moments");
    model::train::write_moments_file(&partial_file, &partial).unwrap();
    let e = run("partial").initial_moments(&partial_file).run().unwrap_err().to_string();
    assert!(e.contains(&dropped), "the missing parameter is named: {e}");

    // A run whose moments live in host memory saves none in its training state.
    let state = dir.join("parent.state");
    let cancel = brain::CancelToken::armed();
    let parent = run("parent").resume_state(&state).checkpoint_every(2).run_with(&cancel, |p| {
        if p.step == 2 {
            cancel.cancel();
        }
    });
    assert_eq!(parent.unwrap().status, FineTuneStatus::Cancelled);
    let e = run("from-state").initial_moments(&state).run().unwrap_err().to_string();
    assert!(e.contains("holds no moments for"), "{e}");

    let selected = brain::OptimizerSpec::from_json(&serde_json::json!({"rule": "adamw"})).unwrap();
    let e = run("refused").initial_moments(&file).optimizer(selected).check().unwrap_err().to_string();
    assert!(e.contains("initial moments") && e.contains("optimizer"), "{e}");
    assert!(!dir.join("refused").exists(), "a refused run writes nothing");
}

/// A pretraining run under an emulated FP8 GEMM recipe (`train_precision` `gemm=`, PT-B21b) trains, lowers its loss,
/// reports every linear's numerics as emulated in its outcome and report and trains other weights than the f32 run; a
/// rule that asks the LM head for low precision is refused by name with the reason (the chunked head and the embedding
/// gather run no emulated GEMM).
#[brain_testutil::test]
fn a_pretraining_run_trains_under_emulated_fp8_gemms_and_reports_them() {
    let dir = TempDir::new("pretrain-emulated-gemm");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    // Every per-layer contraction axis is whole 32-value blocks: two key-value heads of 16 (the tiny config has one).
    let mut config = tiny_config("qwen3").unwrap();
    config["num_key_value_heads"] = serde_json::json!(2);
    let made = ModelInit::new("qwen3").config(config).corpus(dir.join("corpus.jsonl")).vocab_size(256 + SPECIALS.len() + 120).special_tokens(SPECIALS).eos_token("<|im_end|>").chat_template(TEMPLATE).seed(7).out_dir(dir.join("base")).run().unwrap();
    let run = |out: &str| Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(8).batch(2).block(32).lr(5e-3).seed(3).device(crate::chat_fixture::cpu()).out_dir(dir.join(out));
    let fp8 = brain::TrainPrecision::parse("gemm=fwd:e4m3/dgrad:e5m2+sr/wgrad:e5m2+sr").unwrap();
    let emulated = run("fp8").train_precision(fp8).run().unwrap();
    assert_eq!(emulated.status, FineTuneStatus::Completed);
    assert!(emulated.final_loss.is_some_and(|l| l < emulated.initial_loss), "{} -> {:?}", emulated.initial_loss, emulated.final_loss);
    let lines = emulated.emulated_gemm.clone().expect("the numerics are reported");
    assert!(lines.contains("blocks.1.mlp.down.weight: fwd e4m3") && lines.contains("emulated") && lines.contains("lm_head and tok embedding: f32 GEMMs"), "{lines}");
    assert!(emulated.report()["emulated_gemm"].as_array().is_some_and(|l| !l.is_empty()), "{}", emulated.report());
    assert_ne!(emulated.resolved["train_precision"], "fp32");
    let plain = run("f32").run().unwrap();
    assert!(plain.emulated_gemm.is_none());
    assert_ne!(plain.weights_digest, emulated.weights_digest, "the emulated numerics change what is trained");

    let head = brain::TrainPrecision::parse("gemm=fwd:e4m3,gemm@lm_head=fwd:e4m3").unwrap();
    let e = run("head").train_precision(head).run().unwrap_err().to_string();
    assert!(e.contains("lm_head.weight") && e.contains("gather") && e.contains("chunked cross-entropy"), "{e}");
}
