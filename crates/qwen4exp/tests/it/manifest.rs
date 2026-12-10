// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The manifest derived from the release's configuration is exactly the set of tensors the real release stores, name
//! for name, dtype for dtype and shape for shape, in both the BF16 and the FP8 repository; every fused tensor is
//! consumed completely by the slices that name it.

use std::collections::{BTreeMap, BTreeSet};

use qwen4exp::manifest::{Layout, Manifest, Origin, Role, Site, StoredDtype, Trainability};
use qwen4exp::Qwen4Config;

const CONFIG: &str = include_str!("../fixtures/config.json");
pub const BF16_TENSORS: &str = include_str!("../fixtures/bf16-tensors.tsv");
pub const FP8_TENSORS: &str = include_str!("../fixtures/fp8-tensors.tsv");

/// The scale block of the FP8 release's `quantization_config`.
pub const FP8_BLOCK: u32 = 128;

pub fn real_config() -> Qwen4Config {
    Qwen4Config::from_json_checked(CONFIG).unwrap_or_else(|e| panic!("{e}"))
}

/// One `{a..b}` range or `{a,b,c}` list in a fixture name, expanded.
fn expand(pattern: &str) -> Vec<String> {
    let Some(open) = pattern.find('{') else { return vec![pattern.to_string()] };
    let close = open + pattern[open..].find('}').expect("an unclosed brace in a fixture name");
    let (head, set, tail) = (&pattern[..open], &pattern[open + 1..close], &pattern[close + 1..]);
    let values: Vec<u64> = match set.split_once("..") {
        Some((lo, hi)) => (lo.parse().unwrap()..=hi.parse().unwrap()).collect(),
        None => set.split(',').map(|v| v.parse().unwrap()).collect(),
    };
    values.into_iter().flat_map(|v| expand(&format!("{head}{v}{tail}"))).collect()
}

/// The fixture's tensors: name to (dtype, shape).
pub fn parse(fixture: &str) -> BTreeMap<String, (String, Vec<u64>)> {
    let mut out = BTreeMap::new();
    for line in fixture.lines() {
        let [pattern, dtype, shape] = line.split('\t').collect::<Vec<_>>()[..] else { panic!("fixture line {line:?}") };
        let shape: Vec<u64> = shape.split(',').map(|d| d.parse().unwrap()).collect();
        for name in expand(pattern) {
            assert!(out.insert(name.clone(), (dtype.to_string(), shape.clone())).is_none(), "{name} listed twice");
        }
    }
    out
}

fn derived(layout: Layout) -> BTreeMap<String, (String, Vec<u64>)> {
    let m = Manifest::from_config(&real_config(), layout).unwrap_or_else(|e| panic!("{e}"));
    m.stored().iter().map(|s| (s.name.clone(), (s.dtype.safetensors().to_string(), s.shape.clone()))).collect()
}

fn assert_same_tensors(layout: Layout, fixture: &str) {
    let (derived, real) = (derived(layout), parse(fixture));
    let names = |m: &BTreeMap<String, _>| m.keys().cloned().collect::<BTreeSet<String>>();
    let missing: Vec<_> = names(&real).difference(&names(&derived)).take(8).cloned().collect();
    let invented: Vec<_> = names(&derived).difference(&names(&real)).take(8).cloned().collect();
    assert!(missing.is_empty(), "the release stores tensors the manifest does not derive: {missing:?}");
    assert!(invented.is_empty(), "the manifest derives tensors the release does not store: {invented:?}");
    for (name, want) in &real {
        assert_eq!(&derived[name], want, "{name}");
    }
}

#[brain_testutil::test]
fn the_derived_bf16_manifest_is_the_bf16_release() {
    assert_same_tensors(Layout::Bf16, BF16_TENSORS);
    assert_eq!(parse(BF16_TENSORS).len(), 1466);
}

#[brain_testutil::test]
fn the_derived_fp8_manifest_is_the_fp8_release() {
    assert_same_tensors(Layout::Fp8 { block: FP8_BLOCK }, FP8_TENSORS);
    assert_eq!(parse(FP8_TENSORS).len(), 64_361);
}

#[brain_testutil::test]
fn the_mtp_head_and_the_vision_tower_have_the_published_tensor_counts() {
    let m = Manifest::from_config(&real_config(), Layout::Bf16).unwrap();
    let stored = |prefix: &str| m.stored().iter().filter(|s| s.name.starts_with(prefix)).count();
    assert_eq!(stored("mtp."), 31);
    assert_eq!(stored("model.visual."), 333);
    assert_eq!(m.entries().iter().filter(|e| e.site == Site::Vision).count(), 333);
}

#[brain_testutil::test]
fn every_stored_tensor_is_consumed_completely_by_the_parameters_that_name_it() {
    for layout in [Layout::Bf16, Layout::Fp8 { block: FP8_BLOCK }] {
        let m = Manifest::from_config(&real_config(), layout).unwrap();
        let mut covered: BTreeMap<&str, u64> = BTreeMap::new();
        for e in m.entries() {
            match &e.origin {
                Origin::Stored(name) | Origin::Buffer { stored: name, .. } => *covered.entry(name).or_default() += e.numel(),
                Origin::Slice { stored, elems } => {
                    assert_eq!(elems.end - elems.start, e.numel(), "{}", e.canonical);
                    *covered.entry(stored).or_default() += e.numel();
                }
            }
        }
        for s in m.stored() {
            let numel: u64 = s.shape.iter().product();
            let sidecar = s.name.ends_with("_scale_inv") || s.name.ends_with("ngram_embedding.weight_scale");
            match covered.get(s.name.as_str()) {
                Some(&n) => assert_eq!(n, numel, "{} is {numel} elements, its parameters cover {n}", s.name),
                None => assert!(sidecar, "{} is stored but no parameter reads it", s.name),
            }
        }
    }
}

#[brain_testutil::test]
fn roles_and_trainability_follow_what_a_tensor_is() {
    let m = Manifest::from_config(&real_config(), Layout::Bf16).unwrap();
    let get = |name: &str| m.entry(name).unwrap_or_else(|| panic!("no parameter {name}"));
    let e = get("blocks.5.mlp.experts.17.up.weight");
    assert_eq!((e.role, e.trainability, e.site), (Role::Expert, Trainability::Expert, Site::Layer(5)));
    assert_eq!(e.shape, [512, 2048]);
    assert_eq!(get("blocks.3.self_attn.q_proj.weight").shape, [8192, 2048], "queries and their gates stay interleaved");
    assert_eq!(get("blocks.3.self_attn.indexer.q_proj.weight").shape, [512, 2048]);
    assert_eq!(get("blocks.3.self_attn.indexer.k_proj.weight").shape, [128, 2048]);
    assert_eq!(get("blocks.0.linear_attn.A_log").trainability, Trainability::Vector);
    assert_eq!(get("blocks.1.ple.ngram_embedding.shard_127.weight").trainability, Trainability::Table);
    assert_eq!(get("blocks.1.ple.layer_multipliers").trainability, Trainability::Buffer);
    assert_eq!(get("hyper_connection_mixer.input_mix_weight_up.weight").role, Role::HyperConnection);
    assert_eq!(get("mtp.blocks.0.self_attn.indexer.q_layernorm.weight").site, Site::MtpLayer(0));
    assert_eq!(get("mtp.fc_hidden.weight").role, Role::Mtp);
    assert_eq!(get("visual.blocks.26.attn.qkv.weight").role, Role::Vision);
    assert_eq!((get("tok.weight").role, get("lm_head.weight").role), (Role::Embed, Role::Head));
    assert!(m.stored().iter().any(|s| s.dtype == StoredDtype::I64 && !s.required));
}
