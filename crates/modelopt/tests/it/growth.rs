// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for growing a trained model into a
// larger one without starting pretraining over for its clients. If your team
// needs expertise in model growth and progressive training then you can
// procure our services by sending an email to info@swedishembedded.com.

//! Model growth (`modelopt::surgery::growth`) on a tiny random Qwen3 on the CPU backend, judged by the logits the
//! grown model predicts for the parent's input. The function-preserving edits are held to equal logits: identity
//! layer insertion exactly (a zero output leaf adds an exact zero to the residual stream), channel splitting for
//! width and heads within `1e-5` of the largest parent logit (the split readers sum the same products in a different
//! order, f32 rounding of a few dozen terms). A layer copy and a vocabulary
//! re-initialization change the function, and the lineage says so with the measured deviation.

use std::collections::HashMap;

use model::surgery::{Axis, ChannelDim, ConfigWidth, LayerStack, Lines, Vocabulary};
use model::Model;
use gpu_core::provider::library::GemmPrecision;
use modelopt::surgery::{deviation, grow_channels, grow_depth, grow_experts, reinit_vocabulary, upcycle_to_moe, Checkpoint, ExpertBank, LayerSource, Lineage, Tensor, Upcycle, UpcycleLayer};
use qwen3::model::FullFtBuild;
use qwen3::{Qwen, QwenConfig};

const TOKENS: [u32; 10] = [1, 5, 9, 2, 17, 4, 4, 11, 20, 3];

fn cfg() -> QwenConfig {
    QwenConfig { tie_embeddings: false, ..QwenConfig::tiny() }
}

/// The `[rows, cols]` shape of a tensor of `c`.
fn shape(name: &str, c: &QwenConfig) -> Vec<usize> {
    let (d, ff, v, hd) = (c.d_model as usize, c.d_ff as usize, c.vocab as usize, c.head_dim as usize);
    let (hq, hkv) = (c.n_heads as usize * hd, c.n_kv_heads as usize * hd);
    match name.rsplit_once("blocks.").map_or(name, |(_, rest)| rest.split_once('.').map_or(rest, |(_, leaf)| leaf)) {
        "tok.weight" | "lm_head.weight" => vec![v, d],
        "attn.wq.weight" => vec![hq, d],
        "attn.wk.weight" | "attn.wv.weight" => vec![hkv, d],
        "attn.wo.weight" => vec![d, hq],
        "mlp.gate.weight" | "mlp.up.weight" => vec![ff, d],
        "mlp.down.weight" => vec![d, ff],
        "attn.q_norm.weight" | "attn.k_norm.weight" => vec![hd],
        _ => vec![d],
    }
}

fn parent() -> Checkpoint {
    let c = cfg();
    let mut init = qwen3::init_weights(&c, 5);
    // A random head at initialization scale predicts about the same for every token; scaled up, the residual stream
    // decides the logits, so a change anywhere in the network shows in them.
    init.get_mut("lm_head.weight").unwrap().iter_mut().for_each(|w| *w *= 50.0);
    let tensors = init.into_iter().map(|(n, data)| (n.clone(), Tensor::new(shape(&n, &c), data).unwrap())).collect();
    Checkpoint { config: c.to_json(), tensors }
}

/// The logits of `ck` for [`TOKENS`].
fn logits(ck: &Checkpoint) -> Vec<f32> {
    let c = QwenConfig::from_json(&ck.config);
    let init: HashMap<String, Vec<f32>> = ck.tensors.iter().map(|(n, t)| (n.clone(), t.data.clone())).collect();
    Qwen::new_inference(c, 1, TOKENS.len() as u32, &init).logits_all(&TOKENS)
}

fn stack(ck: &Checkpoint) -> LayerStack {
    LayerStack { name: "layers".into(), prefix: "blocks.".into(), count: ck.config_u64("n_layers").unwrap() as usize, key: "n_layers".into(), outputs: vec!["attn.wo.weight".into(), "mlp.down.weight".into()], lists: vec![] }
}

#[brain_testutil::test]
fn identity_layers_and_split_channels_preserve_the_function_and_copies_do_not() {
    let base = parent();
    let want = logits(&base);
    let vocab = cfg().vocab as usize;
    let largest = want.iter().fold(0f32, |m, x| m.max(x.abs())) as f64;

    // Depth: an identity layer after each layer.
    let mut deep = base.clone();
    let g = grow_depth(&mut deep, &stack(&base), &[LayerSource::Keep(0), LayerSource::Identity(0), LayerSource::Keep(1), LayerSource::Identity(1)]).unwrap();
    assert!(g.function_preserving);
    assert_eq!(deep.config_u64("n_layers").unwrap(), 4);
    assert_eq!(g.mapping["blocks.2.mlp.up.weight"], "blocks.1.mlp.up.weight");
    assert_eq!(g.optimizer.carried["blocks.2.mlp.up.weight"], "blocks.1.mlp.up.weight", "a kept layer carries its moments");
    assert!(g.optimizer.reset.contains(&"blocks.3.mlp.down.weight".to_string()), "an inserted layer starts from zero moments");
    let d = deviation(&want, &logits(&deep), vocab).unwrap();
    assert_eq!(d.max_abs_logit, 0.0, "identity insertion: exactly the parent's logits");

    // Depth by copying a layer changes the function, and says so.
    let mut copied = base.clone();
    let g = grow_depth(&mut copied, &stack(&base), &[LayerSource::Keep(0), LayerSource::Copy(0), LayerSource::Keep(1)]).unwrap();
    assert!(!g.function_preserving);
    let d_copy = deviation(&want, &logits(&copied), vocab).unwrap();
    assert!(d_copy.max_abs_logit > 1e-3 && d_copy.mean_kl > 0.0, "{d_copy:?}");

    // Width: every layer's MLP grows from 32 to 40 hidden channels, the first source copied twice.
    let c = cfg();
    let mlp = |l: usize| ChannelDim {
        name: format!("blocks.{l}.mlp"),
        width: c.d_ff as usize,
        keys: vec![ConfigWidth::new("d_ff", 1)],
        lines: vec![Lines::new(format!("blocks.{l}.mlp.gate.weight"), Axis::Rows, 1), Lines::new(format!("blocks.{l}.mlp.up.weight"), Axis::Rows, 1), Lines::new(format!("blocks.{l}.mlp.down.weight"), Axis::Cols, 1)],
        masks: vec![format!("blocks.{l}.mlp.down.weight")],
    };
    // Heads: one more KV group per layer, with its two query heads.
    let (hd, per_group) = (c.head_dim as usize, (c.n_heads / c.n_kv_heads) as usize);
    let attn = |l: usize| ChannelDim {
        name: format!("blocks.{l}.attn"),
        width: c.n_kv_heads as usize,
        keys: vec![ConfigWidth::new("n_kv_heads", 1), ConfigWidth::new("n_heads", per_group)],
        lines: vec![
            Lines::new(format!("blocks.{l}.attn.wq.weight"), Axis::Rows, per_group * hd),
            Lines::new(format!("blocks.{l}.attn.wk.weight"), Axis::Rows, hd),
            Lines::new(format!("blocks.{l}.attn.wv.weight"), Axis::Rows, hd),
            Lines::new(format!("blocks.{l}.attn.wo.weight"), Axis::Cols, per_group * hd),
        ],
        masks: vec![format!("blocks.{l}.attn.wo.weight")],
    };
    let (m0, m1, a0, a1) = (mlp(0), mlp(1), attn(0), attn(1));
    let mut wide = base.clone();
    let width = vec![0, 0, 3, 7, 8, 15, 22, 31];
    let g = grow_channels(&mut wide, &[&m0, &m1], &[width.clone(), width]).unwrap();
    assert!(g.function_preserving && wide.config_u64("d_ff").unwrap() == 40);
    let g2 = grow_channels(&mut wide, &[&a0, &a1], &[vec![1], vec![0]]).unwrap();
    assert_eq!((wide.config_u64("n_kv_heads").unwrap(), wide.config_u64("n_heads").unwrap()), (3, 6));
    let d_wide = deviation(&want, &logits(&wide), vocab).unwrap();
    assert!(d_wide.max_abs_logit <= 1e-5 * largest, "{d_wide:?} for logits up to {largest}");

    let lineage = Lineage::new("sha256:parent", &wide, vec![g, g2], Some(d_wide));
    assert!(lineage.function_preserving());
    let json = serde_json::to_string(&lineage).unwrap();
    assert_eq!(serde_json::from_str::<Lineage>(&json).unwrap(), lineage, "the lineage round-trips");

    // A tokenizer transition: 23 tokens to 30, the first 20 carried over (renumbered by 2), the rest drawn afresh.
    let mut moved = base.clone();
    let voc = Vocabulary { name: "text".into(), size: vocab, key: "vocab_size".into(), tables: vec!["tok.weight".into(), "lm_head.weight".into()], ids: vec![] };
    let map: Vec<[usize; 2]> = (0..20).map(|i| [i, i + 2]).collect();
    let g = reinit_vocabulary(&mut moved, &voc, 30, &map, 0.02, 9).unwrap();
    assert!(!g.function_preserving && g.optimizer.reset == ["tok.weight", "lm_head.weight"] && g.token_map == map);
    let (old, new) = (base.get("tok.weight").unwrap(), moved.get("tok.weight").unwrap());
    let d_model = c.d_model as usize;
    assert_eq!(new.shape, [30, d_model]);
    assert_eq!(&new.data[7 * d_model..8 * d_model], &old.data[5 * d_model..6 * d_model], "token 5 is row 7 now");
    assert!(new.data[25 * d_model..26 * d_model].iter().all(|x| x.abs() < 0.2) && new.data[25 * d_model..26 * d_model].iter().any(|&x| x != 0.0));
    assert!(g.optimizer.carried.contains_key("blocks.0.mlp.up.weight"), "the network outside the tables is transferred");
    assert!(reinit_vocabulary(&mut base.clone(), &voc, 30, &[[0, 1], [1, 1]], 0.02, 9).unwrap_err().contains("twice"));

    // Refusals touch nothing.
    let mut same = base.clone();
    assert!(grow_depth(&mut same, &stack(&base), &[LayerSource::Keep(1), LayerSource::Keep(0), LayerSource::Identity(0)]).unwrap_err().contains("in order"));
    assert!(grow_channels(&mut same, &[&m0], &[vec![32]]).unwrap_err().contains("past"));
    assert!(grow_channels(&mut same, &[&m0, &m1], &[vec![0], vec![0, 1]]).unwrap_err().contains("differently"));
    assert_eq!(same, base);
}

/// The logits of a Qwen3.5 checkpoint (dense or MoE, by its config's `model`) for [`TOKENS`].
fn hybrid_logits(ck: &Checkpoint) -> Vec<f32> {
    let init: HashMap<String, Vec<f32>> = ck.tensors.iter().map(|(n, t)| (n.clone(), t.data.clone())).collect();
    let t = TOKENS.len() as u32;
    if ck.config["model"] == "qwen35moe" {
        qwen35moe::model::Qwen35::new_inference(qwen35moe::config::Qwen35Config::from_json(&ck.config), 1, t, &init).logits_all(&TOKENS)
    } else {
        qwen35::model::Qwen35::new_inference(qwen35::config::Qwen35Config::from_json(&ck.config), 1, t, &init).logits_all(&TOKENS)
    }
}

/// Dense-to-MoE upcycling of a tiny Qwen3.5 into a Qwen3.5-MoE: every expert a copy of its layer's MLP under a random
/// router, the shared expert's down projection zero. The MoE family renormalizes its top-k weights, so the upcycled
/// model predicts what the dense one does, within `1e-4` of the largest logit (the MoE path sums `top_k` weighted
/// copies of the same MLP output in f32). Growing the experts of a MoE whose experts
/// differ (copies with their router rows) changes the function, and is reported so.
#[brain_testutil::test]
fn upcycling_a_dense_model_preserves_its_function_and_growing_experts_does_not() {
    let dense_cfg = qwen35::config::Qwen35Config { block_size: TOKENS.len() as u32, max_position_embeddings: TOKENS.len() as u32, ..qwen35::config::Qwen35Config::tiny() };
    let (d, ff) = (dense_cfg.d_model as usize, dense_cfg.intermediate_size as usize);
    let mut init = qwen35::init::init_weights(&dense_cfg, 4);
    init.get_mut("lm_head.weight").unwrap().iter_mut().for_each(|w| *w *= 50.0);
    let shape = |n: &str| if n.ends_with("mlp.down.weight") { vec![d, ff] } else if n.ends_with("mlp.gate.weight") || n.ends_with("mlp.up.weight") { vec![ff, d] } else { vec![init[n].len()] };
    let tensors = init.iter().map(|(n, v)| (n.clone(), Tensor::new(shape(n), v.clone()).unwrap())).collect();
    let dense = Checkpoint { config: dense_cfg.to_json(), tensors };
    let want = hybrid_logits(&dense);
    let vocab = dense_cfg.vocab as usize;
    let largest = want.iter().fold(0f32, |m, x| m.max(x.abs())) as f64;

    let (experts, shared) = (4usize, 8usize);
    let mut config = dense.config.clone();
    for (k, v) in [("model", serde_json::json!("qwen35moe")), ("num_experts", experts.into()), ("num_experts_per_tok", 2.into()), ("moe_intermediate_size", ff.into()), ("shared_expert_intermediate_size", shared.into())] {
        config[k] = v;
    }
    config.as_object_mut().unwrap().remove("intermediate_size");
    let layers = (0..dense_cfg.n_layers as usize)
        .map(|l| {
            let p = |s: &str| format!("blocks.{l}.mlp.{s}");
            UpcycleLayer {
                dense: ["gate", "up", "down"].iter().map(|s| p(&format!("{s}.weight"))).collect(),
                experts: ["gate", "up", "down"].iter().map(|s| p(&format!("experts.{{e}}.{s}.weight"))).collect(),
                router: p("router.weight"),
                extra: vec![(p("shared_expert.gate.weight"), vec![shared, d]), (p("shared_expert.up.weight"), vec![shared, d]), (p("shared_expert.down.weight"), vec![d, shared]), (p("shared_expert_gate.weight"), vec![d])],
                zeroed: vec![p("shared_expert.down.weight")],
            }
        })
        .collect();
    let mut moe = dense.clone();
    let g = upcycle_to_moe(&mut moe, &Upcycle { layers, experts, std: 0.5, seed: 3, config, renormalized_top_k: true }).unwrap();
    assert!(g.function_preserving);
    assert_eq!(g.mapping["blocks.1.mlp.experts.3.down.weight"], "blocks.1.mlp.down.weight");
    let moe_cfg = qwen35moe::config::Qwen35Config::from_json(&moe.config);
    let mut names: Vec<String> = moe_cfg.param_list().into_iter().map(|(n, _)| n).collect();
    names.sort();
    assert_eq!(moe.tensors.keys().cloned().collect::<Vec<_>>(), names, "exactly the MoE family's tensors");
    let d_up = deviation(&want, &hybrid_logits(&moe), vocab).unwrap();
    assert!(d_up.max_abs_logit <= 1e-4 * largest, "{d_up:?} for logits up to {largest}");

    // Expert growth on a MoE whose experts differ: a copy shares its source's router logit, so routing changes.
    let moe_cfg = qwen35moe::config::Qwen35Config { block_size: TOKENS.len() as u32, max_position_embeddings: TOKENS.len() as u32, ..qwen35moe::config::Qwen35Config::tiny() };
    let (e0, dm) = (moe_cfg.n_experts as usize, moe_cfg.d_model as usize);
    let mut init = qwen35moe::init::init_weights(&moe_cfg, 6);
    init.get_mut("lm_head.weight").unwrap().iter_mut().for_each(|w| *w *= 50.0);
    let tensors = init.iter().map(|(n, v)| (n.clone(), Tensor::new(if n.ends_with("router.weight") { vec![e0, dm] } else { vec![v.len()] }, v.clone()).unwrap())).collect();
    let routed = Checkpoint { config: moe_cfg.to_json(), tensors };
    let banks: Vec<ExpertBank> = (0..moe_cfg.n_layers as usize)
        .map(|l| ExpertBank { name: format!("blocks.{l}.mlp"), experts: e0, key: "num_experts".into(), router: format!("blocks.{l}.mlp.router.weight"), tensors: ["gate", "up", "down"].iter().map(|s| format!("blocks.{l}.mlp.experts.{{e}}.{s}.weight")).collect() })
        .collect();
    let refs: Vec<&ExpertBank> = banks.iter().collect();
    let mut more = routed.clone();
    let g = grow_experts(&mut more, &refs, &vec![vec![0, 2]; banks.len()]).unwrap();
    assert!(!g.function_preserving && more.config_u64("num_experts").unwrap() == e0 as u64 + 2);
    assert_eq!(g.mapping["blocks.0.mlp.experts.7.up.weight"], "blocks.0.mlp.experts.2.up.weight");
    let d_more = deviation(&hybrid_logits(&routed), &hybrid_logits(&more), moe_cfg.vocab as usize).unwrap();
    assert!(d_more.max_abs_logit > 0.0 && d_more.mean_kl > 0.0, "{d_more:?}");
    assert!(grow_experts(&mut routed.clone(), &refs[..1], &[vec![e0]]).unwrap_err().contains("past"));
}

/// A full fine-tune build of `ck` with one AdamW step taken on [`TOKENS`].
fn trained(ck: &Checkpoint) -> Qwen {
    let c = QwenConfig::from_json(&ck.config);
    let init: HashMap<String, Vec<f32>> = ck.tensors.iter().map(|(n, t)| (n.clone(), t.data.clone())).collect();
    let m = Qwen::new_training_on(None, c, 1, TOKENS.len() as u32, &init, GemmPrecision::Fp32Reference, &FullFtBuild::ambient()).expect("a full fine-tune build");
    m.zero_grads();
    m.set_batch(&TOKENS, &TOKENS.map(|t| (t + 1) % 23));
    m.forward();
    m.backward();
    m.adamw_step(1, 1e-3, 0.0, model::Adam::default(), None, 1.0);
    m.poll_wait();
    m
}

/// The optimizer state follows a depth growth: a trained parent's AdamW moments land on the grown model's kept
/// tensors under their new names, and the inserted layers start from zero moments.
#[brain_testutil::test]
fn a_growth_migrates_the_parents_optimizer_state() {
    let base = parent();
    let parent_model = trained(&base);
    let mut deep = base.clone();
    let g = grow_depth(&mut deep, &stack(&base), &[LayerSource::Keep(0), LayerSource::Identity(0), LayerSource::Keep(1)]).unwrap();
    let child = trained(&deep);
    let grown: Vec<(String, usize)> = QwenConfig::from_json(&deep.config).param_list();
    g.optimizer.apply(&grown, &|n| parent_model.read_moments(n), &mut |n, m, v| child.write_moments(n, m, v)).unwrap();
    let (pm, pv) = parent_model.read_moments("blocks.1.mlp.up.weight").unwrap();
    assert!(pv.iter().any(|&x| x != 0.0), "the parent has trained moments");
    assert_eq!(child.read_moments("blocks.2.mlp.up.weight").unwrap(), (pm, pv), "kept layer 1 is layer 2 now");
    assert!(child.read_moments("blocks.1.mlp.up.weight").unwrap().1.iter().all(|&x| x == 0.0), "the inserted layer starts at zero");
    let mut partial = g.optimizer.clone();
    partial.reset.clear();
    assert!(partial.apply(&grown, &|n| parent_model.read_moments(n), &mut |_, _, _| Ok(())).unwrap_err().contains("neither carried nor reset"));
}
