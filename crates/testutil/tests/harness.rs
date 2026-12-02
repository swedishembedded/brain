// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The harness as a test binary sees it: registered tests, libtest's command line, and the parameters. This binary
//! is a harness binary; its driver tests run it again with arguments and read what it printed.

use std::process::{Command, Output};

brain_testutil::main!();

fn run(args: &[&str]) -> (Output, String) {
    let out = Command::new(std::env::current_exe().unwrap()).args(args).output().unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out, text)
}

#[brain_testutil::test]
fn probe_passes() {}

#[brain_testutil::test]
fn probe_returns_ok() -> Result<(), String> {
    Ok(())
}

mod nested {
    #[brain_testutil::test]
    fn probe_in_a_module() {}
}

#[brain_testutil::test]
#[ignore = "a probe the drivers run on purpose"]
fn probe_fails() {
    panic!("probe failure");
}

#[brain_testutil::test]
#[ignore = "a probe the drivers run on purpose"]
fn probe_reads_its_input() {
    let path = brain_testutil::input("probe").expect("--input probe=PATH");
    assert!(path.is_dir());
    assert_eq!(brain_testutil::param("count", 1usize), 7);
}

#[brain_testutil::test]
#[should_panic(expected = "expected panic")]
fn probe_panics_as_declared() {
    panic!("an expected panic");
}

#[brain_testutil::test]
fn the_list_names_every_registered_test_in_libtest_form() {
    let (out, text) = run(&["--list"]);
    assert!(out.status.success());
    for name in ["probe_passes: test", "nested::probe_in_a_module: test", "probe_fails: test"] {
        assert!(text.lines().any(|l| l == name), "{name} missing from:\n{text}");
    }
    let (_, ignored_only) = run(&["--list", "--ignored"]);
    assert!(ignored_only.contains("probe_fails: test") && !ignored_only.contains("probe_passes"));
}

#[brain_testutil::test]
fn a_filter_selects_by_substring_and_exact_by_whole_name() {
    let (out, text) = run(&["probe_in_a", "--test-threads=2", "--nocapture", "--format", "terse"]);
    assert!(out.status.success(), "{text}");
    assert!(text.contains("test nested::probe_in_a_module ... ok") && !text.contains("probe_passes"), "{text}");
    // libtest's header, word for word: a parent that re-runs one test of its binary checks for it.
    assert!(text.lines().any(|l| l == "running 1 test"), "{text}");
    let (_, text) = run(&["--exact", "probe_pass"]);
    assert!(text.contains("running 0 tests"), "{text}");
    let (_, text) = run(&["--exact", "probe_passes", "--skip", "probe_passes"]);
    assert!(text.contains("running 0 tests"), "--skip removes what the filter selected: {text}");
}

#[brain_testutil::test]
fn an_ignored_test_runs_only_when_asked_and_its_failure_fails_the_binary() {
    let (out, text) = run(&["probe_fails"]);
    assert!(out.status.success() && text.contains("probe_fails ... ignored"), "{text}");
    let (out, text) = run(&["--ignored", "probe_fails"]);
    assert_eq!(out.status.code(), Some(1), "{text}");
    assert!(text.contains("probe_fails ... FAILED") && text.contains("probe failure"), "{text}");
    let (out, _) = run(&["--include-ignored", "probe_passes"]);
    assert!(out.status.success());
}

#[brain_testutil::test]
fn a_named_input_and_a_parameter_reach_the_test() {
    let here = brain_testutil::crate_path("src");
    let (out, text) = run(&["--ignored", "probe_reads_its_input", "--input", &format!("probe={here}"), "--param=count=7"]);
    assert!(out.status.success(), "{text}");
    let (out, _) = run(&["--ignored", "probe_reads_its_input"]);
    assert_eq!(out.status.code(), Some(1), "without --input the test has none");
    let (out, text) = run(&["--ignored", "probe_reads_its_input", "--input", "probe=/nonexistent/brain"]);
    assert_eq!(out.status.code(), Some(1), "{text}");
    assert!(text.contains("no such file or directory"), "{text}");
}

#[brain_testutil::test]
fn an_unknown_option_and_an_impossible_device_are_refused_before_any_test_runs() {
    let (out, text) = run(&["--devcie", "gpu0"]);
    assert_eq!(out.status.code(), Some(2), "{text}");
    assert!(text.contains("unknown option --devcie") && !text.contains("running"), "{text}");
    let (out, text) = run(&["--device", "gpu99", "probe_passes"]);
    assert_eq!(out.status.code(), Some(2), "a device the host cannot give is not replaced by the CPU: {text}");
    assert!(!text.contains("probe_passes ... ok"), "{text}");
}

#[brain_testutil::test]
fn the_cpu_device_is_selected_explicitly() {
    let (out, text) = run(&["--device", "cpu", "probe_passes"]);
    assert!(out.status.success() && text.lines().any(|l| l == "device: cpu"), "{text}");
}
