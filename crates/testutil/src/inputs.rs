// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The named inputs and parameters a test reads: what a harness binary was given with `--input NAME=PATH` and
//! `--param NAME=VALUE`.
//!
//! Swedish Embedded AB implements test suites whose real-weight checks name their inputs on the command line for
//! its clients. If your team needs expertise in reproducible model-parity test setups then you can procure our
//! services by sending an email to info@swedishembedded.com.
//!
//! A test that needs a checkpoint, a golden directory or a tuning number used to read it from a variable only its
//! author knew. It now asks for it by name, and a run that lacks it says which flag supplies it. A process that is
//! not a harness binary (a crate's unit tests) was given none, so every input is absent there.

use std::path::PathBuf;
use std::str::FromStr;

use crate::harness::PARAMETERS;

fn given<T>(read: impl FnOnce(&crate::harness::Parameters) -> Option<T>) -> Option<T> {
    PARAMETERS.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(read)
}

/// The path `--input NAME=PATH` named, or `None` when the run named none.
///
/// # Panics
/// The run named `NAME` and its path does not exist: an input that was asked for and is not there is a mistake in
/// the command line, not an absent fixture.
pub fn input(name: &str) -> Option<PathBuf> {
    let path = given(|p| p.inputs.get(name).cloned())?;
    assert!(path.exists(), "--input {name}={}: no such file or directory", path.display());
    Some(path)
}

/// The fixture tree `--testdata DIR` named.
pub(crate) fn testdata_root() -> Option<PathBuf> {
    given(|p| p.testdata.clone())
}

/// What a skipped test says when its input was not given.
pub(crate) fn missing_input_message(name: &str) -> String {
    format!("input {name:?} not given: pass `-- --input {name}=PATH`")
}

/// [`input`] for a test that cannot run without it: absent, the test skips through [`crate::skip`] (a failure
/// under `BRAIN_REQUIRE_FIXTURES`) naming the flag to pass, and the caller returns.
///
/// ```no_run
/// let Some(weights) = brain_testutil::require_input("chronos2-weights") else { return };
/// ```
pub fn require_input(name: &str) -> Option<PathBuf> {
    let path = input(name);
    if path.is_none() {
        crate::skip(&missing_input_message(name));
    }
    path
}

/// [`require_input`] for an API that takes its path as text.
pub fn require_input_str(name: &str) -> Option<String> {
    require_input(name).map(|path| path.to_string_lossy().into_owned())
}

/// The value `--param NAME=VALUE` gave, parsed as `T`, or `default` when the run gave none.
///
/// # Panics
/// The run gave a value that does not parse as `T`.
pub fn param<T: FromStr>(name: &str, default: T) -> T {
    match given(|p| p.params.get(name).cloned()) {
        None => default,
        Some(text) => text.parse().unwrap_or_else(|_| panic!("--param {name}={text}: not a {}", std::any::type_name::<T>())),
    }
}

/// The card indices `--param NAME=A,B` listed, or `None` when the run gave none (or an empty list): the cards a
/// multi-card test pins its stages or replicas to instead of the first ones the device selection names.
pub fn card_list(name: &str) -> Option<Vec<usize>> {
    let cards: Vec<usize> = param(name, String::new()).split(',').filter_map(|c| c.trim().parse().ok()).collect();
    (!cards.is_empty()).then_some(cards)
}

/// The directory of model `reference` (`<vendor>/<repo>`) in the models directory the run named with
/// `--models-dir` (else the store's default), or `None` after a skip naming the flag when it is not there.
///
/// ```no_run
/// let Some(dir) = brain_testutil::stored_model("Qwen/Qwen3-0.6B") else { return };
/// ```
pub fn stored_model(reference: &str) -> Option<PathBuf> {
    let dir = PathBuf::from(crate::model_dir(reference)?);
    if dir.is_dir() {
        return Some(dir);
    }
    crate::skip(&format!("model {reference} is not in the models directory {}: pass `-- --models-dir DIR` of a store that has it", dir.display()));
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::Parameters;

    /// The accessors read process-wide state, so the tests that set it share one lock.
    fn with_parameters<R>(p: Parameters, body: impl FnOnce() -> R) -> R {
        let _lock = crate::env_lock();
        *PARAMETERS.write().unwrap() = Some(p);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
        *PARAMETERS.write().unwrap() = None;
        r.unwrap_or_else(|e| std::panic::resume_unwind(e))
    }

    fn params(inputs: &[(&str, &str)], values: &[(&str, &str)]) -> Parameters {
        Parameters {
            inputs: inputs.iter().map(|(n, p)| (n.to_string(), PathBuf::from(p))).collect(),
            params: values.iter().map(|(n, v)| (n.to_string(), v.to_string())).collect(),
            testdata: None,
        }
    }

    #[test]
    fn an_input_is_its_named_path_and_absent_when_not_given() {
        let here = crate::crate_path("src");
        with_parameters(params(&[("crate", &here)], &[]), || {
            assert_eq!(input("crate"), Some(PathBuf::from(&here)));
            assert_eq!(input("other"), None);
        });
        assert_eq!(input("crate"), None, "a process the harness did not start was given no inputs");
    }

    #[test]
    #[should_panic(expected = "no such file or directory")]
    fn an_input_that_was_named_and_is_missing_is_a_command_line_error() {
        with_parameters(params(&[("gone", "/nonexistent/brain-input")], &[]), || input("gone"));
    }

    #[test]
    fn a_missing_input_skips_naming_the_flag_that_supplies_it() {
        assert_eq!(missing_input_message("qwen35-gguf"), "input \"qwen35-gguf\" not given: pass `-- --input qwen35-gguf=PATH`");
        assert_eq!(require_input("never-given"), None);
    }

    #[test]
    fn the_testdata_argument_outranks_the_default_root() {
        let mut p = params(&[], &[]);
        p.testdata = Some("/fixtures".into());
        with_parameters(p, || assert_eq!(crate::testdata("a/b.bin"), "/fixtures/a/b.bin"));
    }

    #[test]
    fn a_card_list_is_the_indices_named_or_absent() {
        with_parameters(params(&[], &[("pair", "1, 1"), ("none", "")]), || {
            assert_eq!(card_list("pair"), Some(vec![1, 1]));
            assert_eq!(card_list("none"), None);
            assert_eq!(card_list("unset"), None);
        });
    }

    #[test]
    fn a_parameter_is_parsed_or_defaulted() {
        with_parameters(params(&[], &[("context", "256"), ("label", "x")]), || {
            assert_eq!(param("context", 512usize), 256);
            assert_eq!(param("horizon", 24usize), 24);
            assert_eq!(param("label", String::new()), "x");
        });
    }

    #[test]
    #[should_panic(expected = "not a usize")]
    fn a_parameter_that_does_not_parse_is_a_command_line_error() {
        with_parameters(params(&[], &[("context", "many")]), || param("context", 512usize));
    }
}
