// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The committed fixtures: the release's `config.json` and its tensor index folded into name families.

use std::collections::BTreeMap;

use sha2::{Digest, Sha256};

pub const CONFIG: &str = include_str!("../fixtures/config.json");
const FAMILIES: &str = include_str!("../fixtures/index-families.tsv");

/// The release's encoding goldens (`encoding/tests/test_input_N.json`, `test_output_N.txt`, N = 1..=5), byte for byte.
const GOLDEN_INPUTS: [&str; 5] = [
    include_str!("../fixtures/encoding/test_input_1.json"),
    include_str!("../fixtures/encoding/test_input_2.json"),
    include_str!("../fixtures/encoding/test_input_3.json"),
    include_str!("../fixtures/encoding/test_input_4.json"),
    include_str!("../fixtures/encoding/test_input_5.json"),
];
const GOLDEN_OUTPUTS: [&str; 5] = [
    include_str!("../fixtures/encoding/test_output_1.txt"),
    include_str!("../fixtures/encoding/test_output_2.txt"),
    include_str!("../fixtures/encoding/test_output_3.txt"),
    include_str!("../fixtures/encoding/test_output_4.txt"),
    include_str!("../fixtures/encoding/test_output_5.txt"),
];

pub fn golden_input(n: usize) -> &'static str {
    GOLDEN_INPUTS[n - 1]
}

pub fn golden_output(n: usize) -> &'static str {
    GOLDEN_OUTPUTS[n - 1]
}

/// What the reference encoder, parser and tokenizer returned (`tools/goldens/deepseek41_encoding_reference.py`).
pub fn reference() -> &'static str {
    include_str!("../fixtures/encoding/reference.json")
}

/// The release in the model store (`brain pull deepseek-ai/DeepSeek-V4.1-Flash-1017`).
pub const RELEASE: &str = "deepseek-ai/DeepSeek-V4.1-Flash-1017";

/// The fixture's `# key: value` header.
pub fn header() -> BTreeMap<String, String> {
    FAMILIES
        .lines()
        .filter_map(|l| l.strip_prefix("# "))
        .filter_map(|l| l.split_once(": "))
        .filter(|(k, _)| !k.contains(' '))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

pub fn header_u64(key: &str) -> u64 {
    header().get(key).unwrap_or_else(|| panic!("fixture header has no {key}")).parse().unwrap_or_else(|e| panic!("fixture header {key}: {e}"))
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// `{0-2,5}` -> [0, 1, 2, 5].
fn set(group: &str) -> Vec<u64> {
    group
        .split(',')
        .flat_map(|r| match r.split_once('-') {
            Some((a, b)) => (a.parse::<u64>().unwrap()..=b.parse().unwrap()).collect::<Vec<_>>(),
            None => vec![r.parse().unwrap()],
        })
        .collect()
}

/// One family line expanded into its names: the product of its brace groups, in order.
fn expand(pattern: &str) -> Vec<String> {
    let mut out = vec![String::new()];
    for (i, segment) in pattern.split('.').enumerate() {
        let values: Vec<String> = match segment.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
            Some(group) => set(group).into_iter().map(|v| v.to_string()).collect(),
            None => vec![segment.to_string()],
        };
        out = out.iter().flat_map(|prefix| values.iter().map(move |v| if i == 0 { v.clone() } else { format!("{prefix}.{v}") })).collect();
    }
    out
}

/// Every tensor name of the index, sorted, each family checked against its recorded count.
pub fn index_names() -> Vec<String> {
    let mut names = Vec::new();
    for line in FAMILIES.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let (pattern, count) = line.split_once('\t').unwrap_or_else(|| panic!("fixture line without a count: {line}"));
        let family = expand(pattern);
        assert_eq!(family.len(), count.parse::<usize>().unwrap(), "{pattern}");
        names.extend(family);
    }
    names.sort();
    names
}

#[brain_testutil::test]
fn the_fixture_expands_to_the_recorded_number_of_distinct_names() {
    let names = index_names();
    assert_eq!(names.len() as u64, header_u64("tensors"));
    assert!(names.windows(2).all(|w| w[0] < w[1]), "a name appears twice");
    assert_eq!(expand("a.{0-1,3}.b.{7}"), ["a.0.b.7", "a.1.b.7", "a.3.b.7"]);
}

#[brain_testutil::test]
fn the_config_fixture_is_the_file_the_index_fixture_records() {
    assert_eq!(sha256_hex(CONFIG.as_bytes()), header()["config_sha256"]);
}
