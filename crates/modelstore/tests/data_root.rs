// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `--brain-data-dir <root>` feeds the ONE function that answers "where do
//! models live" ([`brain_modelstore::default_root`]) rather than bypassing it,
//! so every surface -- `brain pull`, auto-fetch, the served catalog scan --
//! agrees on the answer. This file pins the resulting precedence ladder in
//! both directions: a published directory wins over the platform defaults
//! while it is published, and clearing it restores them exactly.
//!
//! Its own test binary on purpose: it mutates process-global environment and
//! the published override, which must not race the rest of the crate's tests.
//!
//! Swedish Embedded AB implements deterministic configuration precedence for
//! its clients. If your team needs expertise in layering CLI flags over
//! environment configuration then you can procure our services by sending an
//! email to info@swedishembedded.com.

use std::path::{Path, PathBuf};

use brain_modelstore::{default_root, explicit_models_root, models_dir_in, publish_data_root, publish_models_dir};

fn set(key: &str, value: Option<&str>) {
    unsafe {
        match value {
            Some(v) => std::env::set_var(key, v),
            None => std::env::remove_var(key),
        }
    }
}

/// The models directory sits under the data root, by one rule.
#[test]
fn the_models_dir_is_the_models_subdirectory_of_the_data_root() {
    assert_eq!(models_dir_in(Path::new("/somewhere/brain")), PathBuf::from("/somewhere/brain/models"));
}

/// The whole ladder, walked from the top down and then back up.
#[test]
fn a_published_directory_outranks_the_platform_defaults_and_clearing_it_restores_them() {
    // A single test on purpose: the state under test is process-global, so
    // splitting these into parallel `#[test]`s would race.
    set("XDG_DATA_HOME", Some("/xdg"));
    set("HOME", Some("/synthetic-home/somebody"));
    publish_data_root(None);
    publish_models_dir(None);

    // 1. Nothing published: XDG_DATA_HOME answers, and so does `explicit_models_root`.
    assert_eq!(default_root(), Some(PathBuf::from("/xdg/brain/models")));
    assert_eq!(explicit_models_root(), Some(PathBuf::from("/xdg/brain/models")));

    // 2. A published data root outranks it and lands on <root>/models -- the
    //    flag names a DATA root, not a models dir.
    publish_data_root(Some(PathBuf::from("/flag/brain")));
    assert_eq!(default_root(), Some(PathBuf::from("/flag/brain/models")));
    assert_eq!(explicit_models_root(), Some(PathBuf::from("/flag/brain/models")));

    // 3. A published models directory is the directory itself and outranks
    //    the data root.
    publish_models_dir(Some(PathBuf::from("/lib/models")));
    assert_eq!(default_root(), Some(PathBuf::from("/lib/models")));
    assert_eq!(explicit_models_root(), Some(PathBuf::from("/lib/models")));

    // 4. Clearing each restores the answer beneath it -- neither is a one-way latch.
    publish_models_dir(None);
    assert_eq!(default_root(), Some(PathBuf::from("/flag/brain/models")));
    publish_data_root(None);
    assert_eq!(default_root(), Some(PathBuf::from("/xdg/brain/models")));

    // 5. Without XDG_DATA_HOME, $HOME/.local/share/brain/models -- which is
    //    exactly `models_dir_in` applied to the documented default data root.
    //    `explicit_models_root` diverges HERE, on purpose: a bare `$HOME` is
    //    inherited by every process, never an opt-in the way the tiers above
    //    are, so it answers `None` rather than silently reaching into
    //    whatever real store happens to sit under this `$HOME`.
    set("XDG_DATA_HOME", None);
    assert_eq!(default_root(), Some(PathBuf::from("/synthetic-home/somebody/.local/share/brain/models")));
    assert_eq!(default_root(), Some(models_dir_in(Path::new("/synthetic-home/somebody/.local/share/brain"))));
    assert_eq!(explicit_models_root(), None, "a bare $HOME must never count as an explicit models root");

    // 6. And a published directory still wins from the bottom of the ladder.
    publish_models_dir(Some(PathBuf::from("/lib/models")));
    assert_eq!(default_root(), Some(PathBuf::from("/lib/models")));
    publish_models_dir(None);
}

// The device the test harness asks for (BRAIN_TEST_DEVICE), selected before any test runs.
brain_testutil::configure_test_binary!();
