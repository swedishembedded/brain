// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for speculative decoding with a model's own multi-token-prediction head
// for its clients. If your team needs expertise in proving a draft head and its rollback exact then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The MTP head (`qwen4exp::mtp`) against the composed oracle (`tools/goldens/qwen4exp_dump_mtp.py`: llama.cpp's
//! `graph_mtp` built from the Transformers reference's own norm, decoder-layer and gated-residual modules on the tiny
//! goldens, random MTP weights), its GGUF mapping against the release's MTP file header and a written tiny file, and
//! speculative decoding against plain greedy decoding token for token.
//!
//! Oracle limits: the reference has no MTP, so the composition (the fusion, the pairing of position p with the
//! target's streams at p - 1, the zero streams at position 0, the zero-centred input norms) is llama.cpp's reading of
//! the release, checked here against itself and not against weights trained for it.

use std::sync::OnceLock;

use checkpoint::gguf::{GgmlType, GgufValue, MmapGguf};
use checkpoint::gguf_write::{write, TensorOut};
use checkpoint::safetensors;
use data::rng::Rng;
use gpu_core::Gpu;
use model::serve::SampleParams;
use qwen4exp::gguf::TensorInfo;
use qwen4exp::manifest::{Layout, Manifest, Site};
use qwen4exp::mtp::gguf::{plan, MtpSource};
use qwen4exp::mtp::{GgufMtpSource, MtpHead, MtpSequence, Speculative};
use qwen4exp::trace::Trace;
use qwen4exp::weights::Weights;
use qwen4exp::{LayerType, Qwen4Config, Qwen4Model, Qwen4State};

use crate::manifest::real_config;
use crate::model::{errors, GoldenWeights, Tensors};
use crate::support::TempDir;

mod device;
mod real_gguf;
mod slice;

const DUMPER: &str = "tools/goldens/qwen4exp_dump_mtp.py";
const GOLDEN: &str = "golden/qwen4exp/tiny-mtp";
const MTP_TENSORS: &str = include_str!("../fixtures/gguf-mtp-tensors.tsv");
/// Relative L2 bound for f32 CPU parity (porting rules), as for the decoder's own goldens.
const REL_L2: f64 = 1e-5;
const PREFILL: usize = 66;
/// Oracle taps the port does not materialise; each is pinned by a later stage it compares (the decoder test's list).
const UNOBSERVED: [&str; 7] = ["self_attn.q_norm.out", "self_attn.k_norm.out", "self_attn.probs", "indexer.q_layernorm.out", "indexer.k_layernorm.out", "indexer.scores", "indexer.indices"];

fn pipes() -> &'static [(&'static str, &'static str)] {
    static P: OnceLock<Vec<(&'static str, &'static str)>> = OnceLock::new();
    P.get_or_init(qwen4exp::model::pipelines)
}

fn gpu() -> Gpu {
    gpu_core::testgpu::dev(pipes())
}

fn load(rel: &str) -> Tensors {
    let path = brain_testutil::testdata(&format!("{GOLDEN}/{rel}"));
    safetensors::read(&path).unwrap_or_else(|e| panic!("{e}")).into_iter().map(|t| (t.name, t.data)).collect()
}

/// One QSA setting: the tiny model with its MTP head and the oracle's taps.
struct Case {
    name: &'static str,
    cfg: Qwen4Config,
    model: Qwen4Model<GoldenWeights>,
    head: MtpHead,
    taps: Tensors,
}

fn case(name: &'static str, checkpoint: &str) -> Option<Case> {
    let dir = brain_testutil::testdata_path(GOLDEN);
    brain_testutil::golden::Source::open(&dir, DUMPER)?;
    let cfg = Qwen4Config::from_json_checked(&std::fs::read_to_string(dir.join(format!("{checkpoint}/config.json"))).expect("config.json")).unwrap_or_else(|e| panic!("{e}"));
    let manifest = Manifest::from_config(&cfg, Layout::Bf16).unwrap();
    let weights = GoldenWeights { stored: load(&format!("{checkpoint}/model.safetensors")), manifest };
    let model = Qwen4Model::new(gpu(), cfg.text.clone(), weights).unwrap_or_else(|e| panic!("{e}"));
    let head = MtpHead::new(gpu(), &cfg.text).unwrap_or_else(|e| panic!("{e}"));
    Some(Case { name, cfg, model, head, taps: load(&format!("qwen4exp_mtp_{name}.safetensors")) })
}

fn cases() -> Vec<Case> {
    [("r2", "checkpoint"), ("r4", "checkpoint-r4")].into_iter().filter_map(|(n, c)| case(n, c)).collect()
}

impl Case {
    fn tap(&self, name: &str) -> &[f32] {
        self.taps.get(name).unwrap_or_else(|| panic!("oracle has no tap {name}; re-run {DUMPER}"))
    }

    fn tokens(&self, phase: &str) -> Vec<u32> {
        self.tap(&format!("{phase}/mtp.tokens")).iter().map(|&t| t as u32).collect()
    }

    /// The port's name for an oracle tap: the block traces as decoder layer `num_hidden_layers`.
    fn port_name(&self, oracle: &str) -> String {
        match oracle.strip_prefix("mtp.layers.0.") {
            Some(leaf) => format!("layers.{}.{leaf}", self.cfg.text.num_hidden_layers),
            None => oracle.to_string(),
        }
    }

    /// One phase through the head with the oracle's own `h`, every tap of the phase compared; the worst relative L2.
    fn phase(&self, state: &mut qwen4exp::mtp::MtpState, phase: &str) -> f64 {
        let mut trace = Trace::on();
        let hidden = self.tap(&format!("{phase}/mtp.hidden")).to_vec();
        self.head.forward(self.model.weights(), state, &self.tokens(phase), &hidden, &mut trace).unwrap_or_else(|e| panic!("{e}"));
        let mut worst = 0f64;
        let prefix = format!("{phase}/");
        let mut compared = 0;
        for (key, want) in self.taps.iter().filter(|(k, _)| k.starts_with(&prefix)) {
            let oracle = &key[prefix.len()..];
            if UNOBSERVED.iter().any(|u| oracle.ends_with(u)) {
                continue;
            }
            let got = trace.get(&self.port_name(oracle)).unwrap_or_else(|| panic!("{} {key}: the port records no {}", self.name, self.port_name(oracle)));
            if oracle.ends_with("gate.indices") || oracle == "mtp.tokens" {
                assert_eq!(got, &want[..], "{} {key}", self.name);
                continue;
            }
            let (max_rel, rel_l2) = errors(got, want);
            assert!(rel_l2 <= REL_L2, "{} {key}: rel_l2 {rel_l2:.2e} max_rel {max_rel:.2e}", self.name);
            worst = worst.max(rel_l2);
            compared += 1;
        }
        assert!(compared >= 30, "{} {phase}: only {compared} taps compared", self.name);
        worst
    }
}

#[brain_testutil::test]
fn the_mtp_head_matches_the_composed_oracle() {
    for c in cases() {
        // The target's streams before its final mixer are the h the oracle paired with the next tokens.
        let mut target = c.model.fresh_state();
        let out = c.model.forward_hidden(&mut target, &c.tokens("prefill"), &mut Trace::off()).unwrap();
        let width = c.cfg.text.hc.count * c.cfg.text.hidden_size;
        let (_, rel_l2) = errors(&out.hidden[..(PREFILL - 1) * width], &c.tap("prefill/mtp.hidden")[width..]);
        assert!(rel_l2 <= REL_L2, "{}: target streams rel_l2 {rel_l2:.2e}", c.name);
        assert!(c.tap("prefill/mtp.hidden")[..width].iter().all(|&v| v == 0.0), "position 0 pairs with zero streams");

        let mut state = c.head.fresh_state();
        let mut worst = 0f64;
        for phase in ["prefill", "decode.0", "decode.1", "draft"] {
            worst = worst.max(c.phase(&mut state, phase));
        }
        assert_eq!(state.len(), PREFILL + 3);

        // The same 69 rows in one uncached call.
        let mut fresh = c.head.fresh_state();
        let hidden = c.tap("full/mtp.hidden").to_vec();
        let full = c.head.forward(c.model.weights(), &mut fresh, &c.tokens("full"), &hidden, &mut Trace::off()).unwrap();
        let (_, logits_l2) = errors(&full.logits, c.tap("full/mtp.logits"));
        let (_, streams_l2) = errors(&full.hidden, c.tap("full/mtp.out"));
        assert!(logits_l2 <= REL_L2 && streams_l2 <= REL_L2, "{}: uncached logits {logits_l2:.2e} streams {streams_l2:.2e}", c.name);
        println!("qwen4exp mtp {}: worst tap rel_l2 {worst:.2e}, uncached logits {logits_l2:.2e}, streams {streams_l2:.2e}", c.name);
    }
}

/// `n` tokens of plain greedy decode after `prompt`, and the state it leaves.
fn plain_greedy(model: &Qwen4Model<GoldenWeights>, prompt: &[u32], n: usize) -> (Vec<u32>, Qwen4State) {
    let vocab = model.text().vocab_size;
    let mut state = model.fresh_state();
    let logits = model.forward(&mut state, prompt, &mut Trace::off()).unwrap();
    let mut out = vec![model::hostmath::argmax_row(&logits[(prompt.len() - 1) * vocab..])];
    while out.len() < n {
        let logits = model.forward(&mut state, &out[out.len() - 1..], &mut Trace::off()).unwrap();
        out.push(model::hostmath::argmax_row(&logits));
    }
    (out, state)
}

/// The target's state equals the plain decode's: every GDN state and window, every QSA cache length.
fn assert_same_state(c: &Case, got: &Qwen4State, want: &Qwen4State, what: &str) {
    assert_eq!(got.len(), want.len(), "{} {what}: lengths", c.name);
    for (layer, ty) in c.cfg.text.layer_types.iter().enumerate() {
        match ty {
            LayerType::LinearAttention => {
                let ((gs, gh), (ws, wh)) = (c.model.gdn_state(got, layer).unwrap(), c.model.gdn_state(want, layer).unwrap());
                for (g, w, part) in [(&gs, &ws, "recurrent state"), (&gh, &wh, "convolution window")] {
                    let (_, rel_l2) = errors(g, w);
                    assert!(rel_l2 <= REL_L2, "{} {what}: layer {layer} {part} rel_l2 {rel_l2:.2e}", c.name);
                }
            }
            LayerType::FullAttention => {
                let (g, w) = (got.layer(layer).qsa().unwrap(), want.layer(layer).qsa().unwrap());
                assert_eq!(g.len(), w.len(), "{} {what}: layer {layer} QSA cache length", c.name);
                for (g, w, part) in [(g.keys(), w.keys(), "keys"), (g.values(), w.values(), "values"), (g.pooled_keys(), w.pooled_keys(), "pooled keys")] {
                    assert!(errors(g, w).1 <= REL_L2, "{} {what}: layer {layer} QSA {part}", c.name);
                }
            }
        }
        if let (Some(g), Some(w)) = (got.layer(layer).ple(), want.layer(layer).ple()) {
            assert!(errors(g.window(), w.window()).1 <= REL_L2, "{} {what}: layer {layer} PLE window", c.name);
        }
    }
}

/// Decode `n` tokens after `prompt` speculatively, the proposals of each step from `propose`.
fn speculative(spec: &Speculative<GoldenWeights>, prompt: &[u32], n: usize, mut propose: impl FnMut(&MtpSequence, usize) -> Vec<u32>) -> (Vec<u32>, MtpSequence, usize, usize) {
    let mut rng = Rng::new(7); // seed: greedy draws never consume the rng
    let mut seq = spec.prefill(prompt, SampleParams::greedy(), &mut rng).unwrap();
    let mut out = vec![seq.next()];
    let (mut proposed, mut accepted) = (0, 0);
    while out.len() < n {
        let proposals = propose(&seq, (n - out.len()).min(4));
        let step = spec.verify(&mut seq, &proposals, SampleParams::greedy(), &mut rng).unwrap();
        assert_eq!(seq.head().len(), seq.target().len(), "the head holds one row per target position");
        (proposed, accepted) = (proposed + step.proposed, accepted + step.accepted);
        out.extend(step.tokens);
    }
    out.truncate(n);
    (out, seq, proposed, accepted)
}

#[brain_testutil::test]
fn speculative_greedy_decode_equals_plain_greedy_token_for_token() {
    const N: usize = 20;
    for c in cases() {
        let prompt = &c.tokens("prefill")[..24];
        let spec = Speculative::new(&c.model, &c.head).unwrap();
        let (want, _) = plain_greedy(&c.model, prompt, N + 4);

        // The head's own drafts (random weights: mostly rejected, so rollback runs at nearly every step).
        let (got, seq, proposed, accepted) = speculative(&spec, prompt, N, |seq, k| spec.draft(seq, k).unwrap());
        assert_eq!(got, want[..N], "{}: MTP-drafted decode", c.name);
        println!("qwen4exp mtp {}: head drafts accepted {accepted} of {proposed}", c.name);

        // Proposals that are the greedy continuation (all accepted), and ones wrong from their third token.
        // Tokens emitted so far: every one the target has run past the prompt, and the next one.
        let at = |seq: &MtpSequence| seq.target().len() - prompt.len() + 1;
        let (got, oracle_seq, proposed, accepted) = speculative(&spec, prompt, N, |seq, k| want[at(seq)..][..k].to_vec());
        assert_eq!(got, want[..N], "{}: exact proposals", c.name);
        assert_eq!(accepted, proposed, "{}: exact proposals are all accepted", c.name);
        let (got, wrong_seq, _, accepted) = speculative(&spec, prompt, N, |seq, k| {
            let mut p = want[at(seq)..][..k].to_vec();
            if let Some(t) = p.get_mut(2) {
                *t = (*t + 1) % c.cfg.text.vocab_size as u32;
            }
            p
        });
        assert_eq!(got, want[..N], "{}: proposals wrong from their third token", c.name);
        assert!(accepted > 0, "{}: the right prefix of a partly wrong window is accepted", c.name);

        // The state a speculative decode leaves is the plain decode's at the same length.
        for (seq, what) in [(&seq, "head drafts"), (&oracle_seq, "exact proposals"), (&wrong_seq, "partly wrong proposals")] {
            let len = seq.target().len();
            let (_, plain) = plain_greedy(&c.model, prompt, len - prompt.len() + 1);
            assert_same_state(&c, seq.target(), &plain, what);
        }
    }
}

fn fixture_infos() -> Vec<TensorInfo> {
    crate::gguf::infos(MTP_TENSORS)
}

#[brain_testutil::test]
fn the_release_mtp_file_covers_the_head_in_both_directions() {
    let cfg = real_config();
    let infos = fixture_infos();
    let sources = plan(&cfg, &infos).unwrap_or_else(|e| panic!("{e}"));
    let manifest = Manifest::from_config(&cfg, Layout::Bf16).unwrap();
    let head: Vec<&str> = manifest.entries().iter().filter(|e| matches!(e.site, Site::Mtp | Site::MtpLayer(_))).map(|e| e.canonical.as_str()).collect();
    assert_eq!(sources.len(), head.len() + 2, "every MTP parameter plus the embedding and the head");
    let d = cfg.text.hidden_size as u64;
    let eh = |cols| MtpSource::Columns { tensor: "blk.40.nextn.eh_proj.weight".into(), rows: d, row_len: 2 * d, cols };
    assert_eq!(sources["mtp.fc_embedding.weight"], eh(0..d));
    assert_eq!(sources["mtp.fc_hidden.weight"], eh(d..2 * d));
    assert!(matches!(&sources["mtp.pre_fc_norm_hidden.weight"], MtpSource::Elems { tensor, .. } if tensor == "blk.40.nextn.hnorm.weight"));
    assert!(matches!(&sources["mtp.blocks.0.mlp.experts.255.down.weight"], MtpSource::Elems { tensor, elems } if tensor == "blk.40.ffn_down_exps.weight" && elems.end == 256 * d * 512));

    // A missing tensor, a stray one and a wrong size are each refused by name.
    let mut broken: Vec<TensorInfo> = infos.iter().filter(|t| t.name != "blk.40.nextn.enorm.weight").cloned().collect();
    broken.push(TensorInfo { name: "blk.40.ple_key.weight".into(), shape: vec![2048, 8192], ty: GgmlType::F32 });
    broken.iter_mut().find(|t| t.name == "blk.40.nextn.eh_proj.weight").unwrap().shape = vec![2048, 2048];
    match plan(&cfg, &broken) {
        Err(qwen4exp::gguf::GgufError::Coverage { missing, unexpected, mismatched }) => {
            assert_eq!(missing, ["mtp.pre_fc_norm_embedding.weight"]);
            assert_eq!(unexpected, ["blk.40.ple_key.weight"]);
            assert!(mismatched.len() == 1 && mismatched[0].starts_with("blk.40.nextn.eh_proj.weight"), "{mismatched:?}");
        }
        other => panic!("expected a coverage refusal, got {:?}", other.map(|s| s.len())),
    }
}

fn f32_tensor(name: &str, shape: Vec<usize>, values: &[f32]) -> TensorOut {
    assert_eq!(shape.iter().product::<usize>(), values.len(), "{name}");
    TensorOut { name: name.into(), shape, ty: GgmlType::F32.id(), data: values.iter().flat_map(|v| v.to_le_bytes()).collect() }
}

/// The tiny checkpoint's head written as llama.cpp's converter writes the release's MTP file: the block at index
/// `num_hidden_layers`, merged `[down; inject]`, the indexer split, the zero-centred gains applied, `eh_proj` the
/// column join, as Q8_0.
fn write_mtp_gguf(c: &Case, path: &str) {
    let t = &c.cfg.text;
    let (d, hc, e, ff) = (t.hidden_size, t.hc.count, t.moe.num_experts, t.moe.moe_intermediate_size);
    let w = c.model.weights();
    let raw = |n: &str| w.stored.get(n).unwrap_or_else(|| panic!("{n}")).clone();
    let plus_one = |v: Vec<f32>| v.into_iter().map(|x| x + 1.0).collect::<Vec<_>>();
    let blk = |leaf: &str| format!("blk.{}.{leaf}", t.num_hidden_layers);
    let m = |leaf: &str| format!("mtp.layers.0.{leaf}");
    let mut out = vec![
        f32_tensor("token_embd.weight", vec![t.vocab_size, d], &raw("model.language_model.embed_tokens.weight")),
        f32_tensor("output.weight", vec![t.vocab_size, d], &raw("lm_head.weight")),
        f32_tensor(&blk("nextn.enorm.weight"), vec![d], &plus_one(raw("mtp.pre_fc_norm_embedding.weight"))),
        f32_tensor(&blk("nextn.hnorm.weight"), vec![hc * d], &plus_one(raw("mtp.pre_fc_norm_hidden.weight"))),
        f32_tensor(&blk("nextn.hc_head_norm.weight"), vec![hc * d], &plus_one(raw("mtp.hyper_connection_mixer.hc_norm.weight"))),
        f32_tensor(&blk("nextn.hc_head_down.weight"), vec![t.hc.lowrank, hc * d], &raw("mtp.hyper_connection_mixer.input_mix_weight_down.weight")),
        f32_tensor(&blk("nextn.hc_head_up.weight"), vec![hc * d, t.hc.lowrank], &raw("mtp.hyper_connection_mixer.input_mix_weight_up.weight")),
    ];
    let (fe, fh) = (raw("mtp.fc_embedding.weight"), raw("mtp.fc_hidden.weight"));
    let joined: Vec<f32> = (0..d).flat_map(|r| fe[r * d..(r + 1) * d].iter().chain(&fh[r * d..(r + 1) * d]).copied().collect::<Vec<_>>()).collect();
    out.push(TensorOut { name: blk("nextn.eh_proj.weight"), shape: vec![d, 2 * d], ty: GgmlType::Q8_0.id(), data: checkpoint::quant::quantize(GgmlType::Q8_0.id(), &joined).unwrap() });
    for (which, gguf) in [("attn", "attn"), ("mlp", "ffn")] {
        let p = |leaf: &str| m(&format!("{which}_hyper_connection.{leaf}.weight"));
        out.push(f32_tensor(&blk(&format!("hc_{gguf}_norm.weight")), vec![hc * d], &plus_one(raw(&p("hc_norm")))));
        out.push(f32_tensor(&blk(&format!("hc_{gguf}_up.weight")), vec![hc * d, t.hc.lowrank], &raw(&p("input_mix_weight_up"))));
        let mut merged = raw(&p("input_mix_weight_down"));
        merged.extend(raw(&p("block_inject_weight")));
        out.push(f32_tensor(&blk(&format!("hc_{gguf}_down_inject.weight")), vec![t.hc.lowrank + hc, hc * d], &merged));
    }
    let (heads, kv, hd) = (t.num_attention_heads, t.num_key_value_heads, t.head_dim);
    let ix = &t.indexer;
    let index_qk = raw(&m("self_attn.indexer.index_qk_proj.weight"));
    let q_rows = ix.n_heads * ix.head_dim;
    for (leaf, shape, values) in [
        ("attn_q.weight", vec![2 * heads * hd, d], raw(&m("self_attn.q_proj.weight"))),
        ("attn_k.weight", vec![kv * hd, d], raw(&m("self_attn.k_proj.weight"))),
        ("attn_v.weight", vec![kv * hd, d], raw(&m("self_attn.v_proj.weight"))),
        ("attn_output.weight", vec![d, heads * hd], raw(&m("self_attn.o_proj.weight"))),
        ("attn_q_norm.weight", vec![hd], plus_one(raw(&m("self_attn.q_norm.weight")))),
        ("attn_k_norm.weight", vec![hd], plus_one(raw(&m("self_attn.k_norm.weight")))),
        ("indexer.q_proj.weight", vec![q_rows, d], index_qk[..q_rows * d].to_vec()),
        ("indexer.k_proj.weight", vec![ix.head_dim, d], index_qk[q_rows * d..].to_vec()),
        ("indexer.q_norm.weight", vec![ix.head_dim], plus_one(raw(&m("self_attn.indexer.q_layernorm.weight")))),
        ("indexer.k_norm.weight", vec![ix.head_dim], plus_one(raw(&m("self_attn.indexer.k_layernorm.weight")))),
        ("ffn_gate_inp.weight", vec![e, d], raw(&m("mlp.gate.weight"))),
        ("ffn_gate_inp_shexp.weight", vec![d], raw(&m("mlp.shared_expert_gate.weight"))),
        ("ffn_gate_shexp.weight", vec![t.moe.shared_expert_intermediate_size, d], raw(&m("mlp.shared_expert.gate_proj.weight"))),
        ("ffn_up_shexp.weight", vec![t.moe.shared_expert_intermediate_size, d], raw(&m("mlp.shared_expert.up_proj.weight"))),
        ("ffn_down_shexp.weight", vec![d, t.moe.shared_expert_intermediate_size], raw(&m("mlp.shared_expert.down_proj.weight"))),
        ("ffn_down_exps.weight", vec![e, d, ff], raw(&m("mlp.experts.down_proj"))),
    ] {
        out.push(f32_tensor(&blk(leaf), shape, &values));
    }
    let gate_up = raw(&m("mlp.experts.gate_up_proj"));
    for (leaf, half) in [("ffn_gate_exps.weight", 0), ("ffn_up_exps.weight", 1)] {
        let values: Vec<f32> = (0..e).flat_map(|x| gate_up[(x * 2 + half) * ff * d..(x * 2 + half + 1) * ff * d].to_vec()).collect();
        out.push(f32_tensor(&blk(leaf), vec![e, ff, d], &values));
    }
    let arch = qwen4exp::GGUF_ARCHITECTURE;
    let kv = [("general.architecture".to_string(), GgufValue::String(arch.into())), (format!("{arch}.nextn_predict_layers"), GgufValue::U32(1))];
    write(path, &kv, &out, 32).unwrap();
}

#[brain_testutil::test]
fn a_written_mtp_file_serves_the_head_and_runs_it_like_the_checkpoint() {
    let Some(c) = cases().into_iter().next() else { return };
    let dir = TempDir::new("mtp-gguf");
    let path = dir.path().join("mtp.gguf");
    let path = path.to_str().unwrap();
    write_mtp_gguf(&c, path);
    let src = GgufMtpSource::open(path, &c.cfg).unwrap_or_else(|e| panic!("{e}"));

    // Every parameter the head reads, bit for bit the checkpoint's (gains as applied); eh_proj's halves are its columns.
    let manifest = &c.model.weights().manifest;
    let eh = MmapGguf::open(path).unwrap().tensor(&format!("blk.{}.nextn.eh_proj.weight", c.cfg.text.num_hidden_layers)).unwrap().unwrap();
    let d = c.cfg.text.hidden_size;
    for entry in manifest.entries().iter().filter(|e| matches!(e.site, Site::Mtp | Site::MtpLayer(_)) || e.canonical == "tok.weight" || e.canonical == "lm_head.weight") {
        let got = src.tensor(&entry.canonical).unwrap_or_else(|e| panic!("{e}"));
        let want = match entry.canonical.as_str() {
            "mtp.fc_embedding.weight" => (0..d).flat_map(|r| eh[r * 2 * d..][..d].to_vec()).collect(),
            "mtp.fc_hidden.weight" => (0..d).flat_map(|r| eh[r * 2 * d + d..][..d].to_vec()).collect(),
            name => c.model.weights().tensor(name).unwrap(),
        };
        assert_eq!(got, want, "{}", entry.canonical);
    }
    // A range that starts and ends inside rows of a column view.
    let part = src.read("mtp.fc_hidden.weight", (d + 5) as u64, (2 * d) as u64).unwrap();
    assert_eq!(part, src.tensor("mtp.fc_hidden.weight").unwrap()[d + 5..3 * d + 5]);

    // The head over the file: the catch-up and one decode step, against the oracle (eh_proj quantized to Q8_0).
    let mut state = c.head.fresh_state();
    let mut last = Vec::new();
    for phase in ["prefill", "decode.0"] {
        let hidden = c.tap(&format!("{phase}/mtp.hidden")).to_vec();
        last = c.head.forward(&src, &mut state, &c.tokens(phase), &hidden, &mut Trace::off()).unwrap().logits;
    }
    let (_, rel_l2) = errors(&last, c.tap("decode.0/mtp.logits"));
    assert!(rel_l2 <= 1e-2, "decode.0 logits over the Q8_0 file: rel_l2 {rel_l2:.2e}");
    println!("qwen4exp mtp gguf: decode.0 logits rel_l2 {rel_l2:.2e} with eh_proj in Q8_0");

    // The MTP file is not the text model, and a text file is not the head.
    assert!(qwen4exp::gguf::GgufSource::open(path).is_err());
    let mut other = c.cfg.clone();
    other.text.mtp.num_hidden_layers = 2;
    other.text.mtp.layer_types = vec![LayerType::FullAttention; 2];
    assert!(GgufMtpSource::open(path, &other).is_err(), "a configuration with two MTP blocks");
}

#[brain_testutil::test]
fn a_head_llama_cpp_does_not_describe_is_refused() {
    let Some(c) = cases().into_iter().next() else { return };
    let mut text = c.cfg.text.clone();
    text.mtp.rope_theta *= 2.0;
    assert!(MtpHead::new(gpu(), &text).is_err(), "another rotary base");
    let mut text = c.cfg.text.clone();
    text.mtp.layer_types = vec![LayerType::LinearAttention];
    assert!(MtpHead::new(gpu(), &text).is_err(), "a linear-attention block");
    let mut text = c.cfg.text.clone();
    text.mtp.use_dedicated_embeddings = true;
    assert!(MtpHead::new(gpu(), &text).is_err(), "dedicated embeddings");
}
