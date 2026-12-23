// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for running pretraining as batch jobs that survive preemption, resume where
// they last saved and account for the work an attempt lost, for its clients. If your team needs expertise in training
// foundation models on shared clusters then you can procure our services by sending an email to
// info@swedishembedded.com.

//! `brain train pretrain`: the served `pretrain` action run by a job's worker on its own machine, under an attempt
//! directory contract a job launcher reads.
//!
//! The action's params are the served action's (`--base`, `--steps`, `--data`, `--resume_key`, `--checkpoint_every`,
//! ...), its corpora the input blobs `--in dataset=PATH` / `--in held_out=PATH`; it runs through the same training
//! workload a server runs (`trainjob`), on this machine's devices. The contract:
//!
//! * The attempt directory (`--attempt-dir`, default the working directory, where a launcher starts its worker) gets
//!   `progress.json`, rewritten atomically at every step: `{"step": the steps completed, "seconds": this attempt's
//!   seconds so far, "saved_step": the last step whose resume state is saved (null before one), "completed": false}`,
//!   and at the end `completed: true` with the run's last step; and `report.json`, the action's report.
//! * The run's record and resume state live in the job's run store (`--artifact-store`, default `brain-store` in the
//!   attempt directory's parent, which a job's attempts share), so an attempt retried under the same `resume_key`
//!   continues from the last state an earlier attempt saved. The resume state is saved every `checkpoint_every` steps
//!   (and when the attempt is stopped), which is what `saved_step` counts.
//!
//! Exit codes: 0 the run completed, 2 a malformed command line, 1 a refused or failed run (the reason on stderr).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::{json, Value};

/// The progress file a worker writes in its attempt directory.
pub const PROGRESS_FILE: &str = "progress.json";
/// The report file a completed run leaves in its attempt directory.
pub const REPORT_FILE: &str = "report.json";
/// The run store's directory name beside the attempts, unless `--artifact-store` names one.
pub const RUN_STORE_DIR: &str = "brain-store";

/// What a worker records of its attempt ([`PROGRESS_FILE`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AttemptProgress {
    pub step: u32,
    pub seconds: f64,
    pub saved_step: Option<u32>,
    pub completed: bool,
}

impl AttemptProgress {
    fn to_json(self) -> Value {
        json!({"step": self.step, "seconds": self.seconds, "saved_step": self.saved_step, "completed": self.completed})
    }

    /// The progress after the step frame `frame` of a run that saves its state every `every` steps: the step it
    /// reports, and the last multiple of `every` at or below it saved (a resumed run's first frame also says its state
    /// was saved at the step before it).
    pub fn after(self, frame: &Value, every: u32, seconds: f64) -> AttemptProgress {
        let Some(step) = frame["step"].as_u64().and_then(|s| u32::try_from(s).ok()).filter(|_| frame["type"] == "step") else { return self };
        let resumed_from = (self.step == 0 && step > 1).then(|| step - 1);
        let periodic = (every > 0).then(|| step / every * every).filter(|s| *s > 0);
        let saved_step = [self.saved_step, resumed_from, periodic].into_iter().flatten().max();
        AttemptProgress { step, seconds, saved_step, completed: false }
    }
}

/// Write `progress` to `dir`'s [`PROGRESS_FILE`] atomically (a temporary file renamed over it), so a launcher that
/// reads it mid-run reads the previous record or this one.
pub fn write_progress(dir: &Path, progress: AttemptProgress) -> std::io::Result<()> {
    let tmp = dir.join(format!(".{PROGRESS_FILE}.tmp"));
    std::fs::write(&tmp, progress.to_json().to_string())?;
    std::fs::rename(&tmp, dir.join(PROGRESS_FILE))
}

/// The run-level flags, taken out of `argv`: the attempt directory and the run store.
fn split_flags(argv: &[String]) -> Result<(PathBuf, Option<PathBuf>, Vec<String>), String> {
    let (mut attempt, mut store, mut rest) = (None, None, Vec::new());
    let mut args = argv.iter();
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().cloned().ok_or_else(|| format!("{name} takes a directory"));
        match arg.as_str() {
            "--attempt-dir" => attempt = Some(PathBuf::from(value("--attempt-dir")?)),
            "--artifact-store" => store = Some(PathBuf::from(value("--artifact-store")?)),
            _ => rest.push(arg.clone()),
        }
    }
    Ok((attempt.unwrap_or_else(|| PathBuf::from(".")), store, rest))
}

/// `brain train pretrain [--attempt-dir DIR] [--artifact-store DIR] [--param value]... [--in name=PATH]...`.
pub fn run(argv: &[String]) -> i32 {
    match run_job(argv) {
        Ok(()) => 0,
        Err((code, why)) => {
            if !why.is_empty() {
                eprintln!("brain train pretrain: {why}");
            }
            code
        }
    }
}

fn run_job(argv: &[String]) -> Result<(), (i32, String)> {
    let (attempt, store_dir, flags) = split_flags(argv).map_err(|e| (2, e))?;
    std::fs::create_dir_all(&attempt).map_err(|e| (1, format!("{}: {e}", attempt.display())))?;
    let attempt = attempt.canonicalize().map_err(|e| (1, format!("{}: {e}", attempt.display())))?;
    let store_dir = store_dir.unwrap_or_else(|| attempt.parent().unwrap_or(&attempt).join(RUN_STORE_DIR));
    std::fs::create_dir_all(&store_dir).map_err(|e| (1, format!("{}: {e}", store_dir.display())))?;
    let spec = trainjob::pretrain::spec();
    let parsed = invoke::args::check("brain train pretrain", &spec, &flags).map_err(|code| (code, String::new()))?;
    let mut inv = parsed.invocation;
    for (name, path) in &parsed.inputs {
        let blob = invoke::media::load_blob(&spec, name, path).map_err(|e| (1, e))?;
        inv = inv.blob(name, blob);
    }
    let inv = spec.validate_served(inv).map_err(|e| (2, e))?;
    let resumable = inv.params.get("resume_key").is_some_and(|k| !k.is_null());
    let every = inv.params.get("checkpoint_every").and_then(Value::as_u64).map_or(if resumable { trainjob::runs::DEFAULT_CHECKPOINT_EVERY } else { 0 }, |e| e as u32);

    let store = trainjob::ArtifactStore::open(&store_dir).map_err(|e| (1, format!("{}: {e}", store_dir.display())))?;
    let machine = serving::Machine::probe(crate::compute_set());
    let budgets = serving::budgets_for(&machine, serving::Reserve::default());
    let config = trainjob::TrainConfig {
        models_dir: loader::model_dir::resolve(None),
        store: Some(store),
        work_root: trainjob::job::default_work_root(),
        largest_card_bytes: machine.gpus.iter().map(|(_, bytes)| *bytes).max(),
        devices: machine.gpus.len().max(1),
        quotas: trainjob::Quotas::default(),
        free_space: Arc::new(trainjob::DiskFree),
        job_access: None,
        bank: trainjob::bank::BankSlot::default(),
        installed: Default::default(),
    };
    let exec = residency::Executor::start(vec![trainjob::resident(config)], budgets, residency::Policy::default());

    let began = Instant::now();
    let progress = Arc::new(Mutex::new(AttemptProgress::default()));
    write_progress(&attempt, AttemptProgress::default()).map_err(|e| (1, format!("{}: {e}", attempt.display())))?;
    let (dir, shared) = (attempt.clone(), Arc::clone(&progress));
    let on_progress = move |p: capability::Progress| {
        let Some(frame) = p.event else { return };
        let mut now = shared.lock().unwrap_or_else(|e| e.into_inner());
        let next = now.after(&frame, every, began.elapsed().as_secs_f64());
        if next != *now {
            *now = next;
            if let Err(e) = write_progress(&dir, next) {
                eprintln!("brain train pretrain: {}: {e}", dir.display());
            }
        }
    };
    let outcome = exec.run_blocking(trainjob::MODEL, trainjob::pretrain::ACTION, inv, on_progress).map_err(|e| (1, e))?;
    let report = &outcome.outputs;
    let last = report["steps_completed"].as_u64().and_then(|s| u32::try_from(s).ok()).unwrap_or_default();
    let done = AttemptProgress { step: last, seconds: began.elapsed().as_secs_f64(), saved_step: Some(last), completed: true };
    write_progress(&attempt, done).map_err(|e| (1, format!("{}: {e}", attempt.display())))?;
    std::fs::write(attempt.join(REPORT_FILE), serde_json::to_vec_pretty(report).unwrap_or_default()).map_err(|e| (1, format!("{}: {e}", attempt.display())))?;
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The step frames make the progress record: the steps completed, the last multiple of checkpoint_every saved, a
    /// resumed run's state at the step before its first; a frame of another kind changes nothing.
    #[test]
    fn progress_follows_the_step_frames_and_the_saved_states() {
        let step = |s: u32| json!({"type": "step", "step": s});
        let fresh = AttemptProgress::default();
        let p = fresh.after(&step(1), 3, 0.5);
        assert_eq!((p.step, p.saved_step), (1, None));
        let p = p.after(&step(3), 3, 1.5).after(&step(4), 3, 2.0);
        assert_eq!((p.step, p.saved_step, p.seconds), (4, Some(3), 2.0));
        assert_eq!(p.after(&json!({"type": "stage", "stage": "x"}), 3, 9.0), p, "a stage frame is no step");
        let resumed = fresh.after(&step(7), 3, 0.1);
        assert_eq!((resumed.step, resumed.saved_step), (7, Some(6)), "a run resumed at 6 saved there");
        assert_eq!(fresh.after(&step(5), 0, 1.0).saved_step, Some(4), "even without periodic saves the resumed state counts");
    }

    /// The record is written whole: the launcher reads `{step, seconds, saved_step, completed}`.
    #[test]
    fn the_progress_file_is_replaced_whole() {
        let dir = brain_testutil::Scratch::dir("pretrain-job-progress");
        write_progress(dir.path(), AttemptProgress { step: 4, seconds: 2.5, saved_step: Some(3), completed: false }).unwrap();
        let read: Value = serde_json::from_slice(&std::fs::read(dir.path().join(PROGRESS_FILE)).unwrap()).unwrap();
        assert_eq!(read, json!({"step": 4, "seconds": 2.5, "saved_step": 3, "completed": false}));
        assert!(!dir.path().join(format!(".{PROGRESS_FILE}.tmp")).exists());
    }

    /// The run-level flags are taken out; everything else is the action's.
    #[test]
    fn the_run_level_flags_are_the_workers_and_the_rest_the_actions() {
        let argv: Vec<String> = ["--steps", "4", "--attempt-dir", "/a/1", "--artifact-store", "/a/store", "--in", "dataset=x"].map(String::from).to_vec();
        let (attempt, store, rest) = split_flags(&argv).unwrap();
        assert_eq!((attempt, store), (PathBuf::from("/a/1"), Some(PathBuf::from("/a/store"))));
        assert_eq!(rest, ["--steps", "4", "--in", "dataset=x"]);
        assert!(split_flags(&["--attempt-dir".to_string()]).is_err());
    }
}
