// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The test harness of a binary that takes its device, its inputs and its parameters as ARGUMENTS:
//! `cargo test -p <crate> --test <binary> -- --device gpu1 --backend cuda --input qwen35-gguf=/models/q.gguf`.
//!
//! Swedish Embedded AB implements test infrastructure that lets one test binary run on the card, with the weights,
//! it was told to, for its clients. If your team needs expertise in hardware-matrix test harnesses then you can
//! procure our services by sending an email to info@swedishembedded.com.
//!
//! A libtest binary rejects every option it does not know, so the device and the location of a checkpoint used to
//! reach a test through the environment, where nothing named them and a stale export decided what a run proved.
//! A `[[test]]` target with `harness = false` and [`main!`] (or [`card_tests!`]) as its whole root parses the
//! command line itself. It accepts every option libtest accepts, so `cargo test`, `cargo nextest` and the repo's
//! scripts work unchanged, and adds:
//!
//! - `--device D` / `--backend B`: the compute the tests run on, in the `brain` CLI's grammar (`cpu`, `vulkan`,
//!   `gpu0`, `gpu:cuda`, `software`). A device the host cannot give stops the binary with exit status 2; the tests
//!   never fall back to another device. Without `--device` the binary runs on the CPU, and a test declared as
//!   needing a card (see [`card_tests!`]) is reported ignored with the command line that would run it.
//! - `--no-native-kernels`, `--profile-replays N`: the CLI's global kernel flags.
//! - `--input NAME=PATH` (repeatable): a named file or directory a test reads with [`crate::input`]. A test whose
//!   input is absent skips through [`crate::skip`] and names the flag to pass.
//! - `--param NAME=VALUE` (repeatable): a named number or text a test reads with [`crate::param`].
//! - `--models-dir DIR`: the models directory the model store resolves checkpoints in (published through
//!   `brain_modelstore::publish_models_dir`), so a test that loads a stored model needs no per-model path.
//! - `--testdata DIR`: the fixture tree [`crate::testdata`] resolves in.
//!
//! Tests run on `--test-threads` threads (the machine's parallelism by default), except the ones declared as
//! needing a card, which run one after another on the card named. Output is not captured: a test's prints reach
//! the terminal as it runs.
//!
//! Unit tests inside a crate (`cargo test --lib`) stay on libtest, which takes no such options: they run on the
//! CPU. A test that needs a GPU, or a checkpoint, is an integration test of a harness binary.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};

/// What a test expects of its own panic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShouldPanic {
    No,
    Yes,
    /// Panics, and the message contains this text.
    WithMessage(&'static str),
}

/// One test of a harness binary.
#[derive(Clone, Copy)]
pub struct Test {
    /// The name libtest would give: the module path below the binary's root, then the function.
    pub name: &'static str,
    pub run: fn(),
    /// Whether the test needs the card the command line names. A test that does not runs with or without
    /// `--device`.
    pub needs_card: bool,
    /// Run only when asked for with `--ignored` or `--include-ignored`, as libtest runs `#[ignore]`.
    pub ignored: bool,
    pub should_panic: ShouldPanic,
}

/// What a test function may return: nothing, or a `Result` whose error fails the test.
pub trait Outcome {
    fn finish(self);
}

impl Outcome for () {
    fn finish(self) {}
}

impl<T, E: std::fmt::Debug> Outcome for Result<T, E> {
    fn finish(self) {
        if let Err(e) = self {
            panic!("test returned an error: {e:?}");
        }
    }
}

static REGISTRY: Mutex<Vec<Test>> = Mutex::new(Vec::new());

/// Adds a test to the binary's registry. Called when the binary loads, by what [`register_test!`] expands to.
pub fn register(test: Test) {
    REGISTRY.lock().unwrap_or_else(|e| e.into_inner()).push(test);
}

/// Registers one test when the binary loads (an initialiser section, as a C constructor is). The expansion of
/// `#[brain_testutil::test]`.
#[macro_export]
macro_rules! register_test {
    ($module:expr, $name:expr, $run:expr, $ignored:expr, $should_panic:expr) => {
        #[cfg_attr(any(target_os = "linux", target_os = "android", target_os = "freebsd"), link_section = ".init_array")]
        #[cfg_attr(target_vendor = "apple", link_section = "__DATA,__mod_init_func")]
        #[cfg_attr(windows, link_section = ".CRT$XCU")]
        #[used]
        static REGISTER: extern "C" fn() = {
            extern "C" fn register() {
                $crate::harness::register($crate::harness::Test {
                    name: $crate::harness::test_name($module, $name),
                    run: $run,
                    needs_card: false,
                    ignored: $ignored,
                    should_panic: $should_panic,
                });
            }
            register
        };
    };
}

/// The libtest name of function `name` in module path `module` (`<binary>::a::b`): the path without the binary's
/// own root, then the function. Leaks the joined string: a registration runs once per test per process.
pub fn test_name(module: &'static str, name: &'static str) -> &'static str {
    let below_root = module.split_once("::").map(|(_, rest)| rest);
    match below_root {
        Some(path) => Box::leak(format!("{path}::{name}").into_boxed_str()),
        None => name,
    }
}

/// Whether `--ignored` runs only the ignored tests, or `--include-ignored` runs all of them.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum IgnoredMode {
    /// Ignored tests are listed as ignored and not run.
    #[default]
    Skip,
    /// Only the ignored tests run (`--ignored`).
    Only,
    /// Every test runs (`--include-ignored`).
    Include,
}

/// What the command line asked for.
#[derive(Debug, Default, PartialEq)]
pub struct Args {
    pub device: Option<String>,
    pub backend: Option<String>,
    pub native_kernels: bool,
    pub profile_replays: Option<u32>,
    pub models_dir: Option<PathBuf>,
    pub testdata: Option<PathBuf>,
    pub inputs: BTreeMap<String, PathBuf>,
    pub params: BTreeMap<String, String>,
    pub filters: Vec<String>,
    pub skips: Vec<String>,
    pub exact: bool,
    pub list: bool,
    pub ignored: IgnoredMode,
    pub test_threads: Option<usize>,
    pub help: bool,
}

/// libtest options that take a value and mean nothing here.
const IGNORED_WITH_VALUE: &[&str] = &["--color", "--format", "--logfile", "--shuffle-seed", "-Z"];

/// libtest flags that mean nothing here. Anything else starting with `-` is an error, so a misspelt `--device`
/// cannot quietly run a gate on the wrong device.
const IGNORED_FLAGS: &[&str] = &[
    "--nocapture",
    "--show-output",
    "-q",
    "--quiet",
    "--test",
    "--bench",
    "--report-time",
    "--ensure-time",
    "--shuffle",
    "--force-run-in-process",
    "--exclude-should-panic",
];

/// `NAME=VALUE` with a non-empty name.
fn name_value(flag: &str, text: &str) -> Result<(String, String), String> {
    match text.split_once('=') {
        Some((name, value)) if !name.is_empty() => Ok((name.to_string(), value.to_string())),
        _ => Err(format!("{flag} {text:?}: expected NAME=VALUE")),
    }
}

impl Args {
    /// Parse a test binary's arguments (without the program name).
    ///
    /// # Errors
    /// An unknown option, an option without its value, or a value that does not parse.
    pub fn parse<I: IntoIterator<Item = String>>(args: I) -> Result<Args, String> {
        let mut out = Args { native_kernels: true, ..Args::default() };
        let mut it = args.into_iter();
        while let Some(arg) = it.next() {
            if arg == "--" {
                // Everything after it is positional, as under libtest.
                out.filters.extend(it.by_ref());
                break;
            }
            // `--opt=value` is `--opt value`; a bare `--input=a=b` splits at the first `=` only.
            let (flag, joined) = match arg.split_once('=') {
                Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
                _ => (arg.clone(), None),
            };
            let mut value = |flag: &str| joined.clone().or_else(|| it.next()).ok_or_else(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "--device" => out.device = Some(value("--device")?),
                "--backend" => out.backend = Some(value("--backend")?),
                "--no-native-kernels" => out.native_kernels = false,
                "--profile-replays" => {
                    let v = value("--profile-replays")?;
                    out.profile_replays = Some(v.parse().map_err(|_| format!("--profile-replays {v:?}: not a replay count"))?);
                }
                "--models-dir" => out.models_dir = Some(value("--models-dir")?.into()),
                "--testdata" => out.testdata = Some(value("--testdata")?.into()),
                "--input" => {
                    let (name, path) = name_value("--input", &value("--input")?)?;
                    out.inputs.insert(name, path.into());
                }
                "--param" => {
                    let (name, v) = name_value("--param", &value("--param")?)?;
                    out.params.insert(name, v);
                }
                "--test-threads" => {
                    let v = value("--test-threads")?;
                    out.test_threads = Some(v.parse().ok().filter(|n| *n > 0).ok_or_else(|| format!("--test-threads {v:?}: not a thread count"))?);
                }
                "--skip" => out.skips.push(value("--skip")?),
                "--exact" => out.exact = true,
                "--list" => out.list = true,
                "--ignored" => out.ignored = IgnoredMode::Only,
                "--include-ignored" => out.ignored = IgnoredMode::Include,
                "--help" | "-h" => out.help = true,
                f if IGNORED_WITH_VALUE.contains(&f) => {
                    value(f)?;
                }
                f if IGNORED_FLAGS.contains(&f) => {}
                f if f.starts_with('-') => return Err(format!("unknown option {f}")),
                _ => out.filters.push(arg),
            }
        }
        Ok(out)
    }

    fn matches(&self, pattern: &str, name: &str) -> bool {
        if self.exact {
            name == pattern
        } else {
            name.contains(pattern)
        }
    }

    /// Whether the filters and skips select the test `name`.
    pub fn selects(&self, name: &str) -> bool {
        (self.filters.is_empty() || self.filters.iter().any(|f| self.matches(f, name))) && !self.skips.iter().any(|s| self.matches(s, name))
    }
}

/// The named inputs and parameters of this run, for [`crate::input`] and [`crate::param`].
#[derive(Default)]
pub(crate) struct Parameters {
    pub inputs: BTreeMap<String, PathBuf>,
    pub params: BTreeMap<String, String>,
    pub testdata: Option<PathBuf>,
}

pub(crate) static PARAMETERS: RwLock<Option<Parameters>> = RwLock::new(None);

/// Make `args`'s inputs, parameters and directories visible to the tests, and the models directory to the store.
fn publish(args: &Args) {
    brain_modelstore::publish_models_dir(args.models_dir.clone());
    *PARAMETERS.write().unwrap_or_else(|e| e.into_inner()) =
        Some(Parameters { inputs: args.inputs.clone(), params: args.params.clone(), testdata: args.testdata.clone() });
    gpu_core::set_native_kernels(args.native_kernels);
    if let Some(n) = args.profile_replays {
        gpu_core::profile::set_program_replays(n);
    }
}

const USAGE: &str = "\
test options (every libtest option is accepted):
  --device D [--backend B]   run on this compute (cpu, vulkan, gpu0, gpu:cuda, software); default: the CPU
  --no-native-kernels        run the portable kernels
  --profile-replays N        replay every program N times under the profiler
  --input NAME=PATH          a named input file or directory (repeatable)
  --param NAME=VALUE         a named test parameter (repeatable)
  --models-dir DIR           the models directory checkpoints resolve in
  --testdata DIR             the fixture tree
  --test-threads N           tests run side by side (card tests always run one at a time)
";

/// The command line that runs a card test, for the report of one that was not given a card.
const CARD_HINT: &str = "SKIP: device tests need their card named: cargo test ... -- --device gpu<i> [--backend cuda]";

/// Run the tests registered by `#[brain_testutil::test]` and `extra` on the command line's compute. The `main` of
/// a harness binary.
pub fn run(extra: &[Test]) -> ExitCode {
    let args = match Args::parse(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if args.help {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let mut tests: Vec<Test> = REGISTRY.lock().unwrap_or_else(|e| e.into_inner()).clone();
    tests.extend_from_slice(extra);
    tests.sort_by_key(|t| t.name);
    if args.list {
        for t in tests.iter().filter(|t| args.selects(t.name) && (args.ignored != IgnoredMode::Only || t.ignored)) {
            println!("{}: test", t.name);
        }
        return ExitCode::SUCCESS;
    }
    publish(&args);
    let header = match args.device.as_deref() {
        Some(device) => match crate::device::publish(device, args.backend.as_deref()) {
            Ok(card) => format!(" {device}{card}"),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        },
        None => String::new(),
    };
    let selected: Vec<Test> = tests
        .iter()
        .copied()
        .filter(|t| args.selects(t.name) && (args.ignored != IgnoredMode::Only || t.ignored))
        .collect();
    let filtered = tests.len() - selected.len();
    // libtest's header word for word (a parent that re-runs one test of this binary reads it), then the device.
    println!("\nrunning {} {}", selected.len(), if selected.len() == 1 { "test" } else { "tests" });
    if !header.is_empty() {
        println!("device:{header}");
    }
    let report = execute(&selected, &args);
    if report.no_card > 0 {
        eprintln!("{CARD_HINT}");
    }
    report.print(filtered)
}

#[derive(Default)]
struct Report {
    passed: usize,
    ignored: usize,
    no_card: usize,
    failed: Vec<&'static str>,
}

impl Report {
    fn print(&self, filtered: usize) -> ExitCode {
        let Report { passed, ignored, failed, .. } = self;
        if failed.is_empty() {
            println!("\ntest result: ok. {passed} passed; 0 failed; {ignored} ignored; 0 measured; {filtered} filtered out\n");
            ExitCode::SUCCESS
        } else {
            println!("\nfailures:\n    {}", failed.join("\n    "));
            println!("\ntest result: FAILED. {passed} passed; {} failed; {ignored} ignored; 0 measured; {filtered} filtered out\n", failed.len());
            ExitCode::FAILURE
        }
    }
}

/// Whether `test`'s outcome is the one it declared.
fn outcome_ok(test: &Test, result: &std::thread::Result<()>) -> bool {
    match (test.should_panic, result) {
        (ShouldPanic::No, r) => r.is_ok(),
        (ShouldPanic::Yes, r) => r.is_err(),
        (ShouldPanic::WithMessage(want), Err(payload)) => {
            let text = payload.downcast_ref::<&str>().map(|s| (*s).to_string()).or_else(|| payload.downcast_ref::<String>().cloned());
            text.is_some_and(|t| t.contains(want))
        }
        (ShouldPanic::WithMessage(_), Ok(())) => false,
    }
}

/// Run one test on a thread of its own, named for it as libtest names them.
fn run_test(test: &Test) -> bool {
    let run = test.run;
    let joined = std::thread::Builder::new().name(test.name.to_string()).spawn(move || std::panic::catch_unwind(run)).map(|h| h.join());
    let result = match joined {
        Ok(Ok(r)) => r,
        _ => Err(Box::new("the test thread could not run") as Box<dyn std::any::Any + Send>),
    };
    let ok = outcome_ok(test, &result);
    println!("test {} ... {}", test.name, if ok { "ok" } else { "FAILED" });
    ok
}

fn execute(selected: &[Test], args: &Args) -> Report {
    let mut report = Report::default();
    let mut runnable = Vec::new();
    for t in selected {
        if t.ignored && args.ignored == IgnoredMode::Skip {
            println!("test {} ... ignored", t.name);
            report.ignored += 1;
        } else if t.needs_card && args.device.is_none() {
            println!("test {} ... ignored, no --device given", t.name);
            report.ignored += 1;
            report.no_card += 1;
        } else {
            runnable.push(*t);
        }
    }
    let (card, side_by_side): (Vec<Test>, Vec<Test>) = runnable.into_iter().partition(|t| t.needs_card);
    let threads = args.test_threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from)).min(side_by_side.len().max(1));
    let next = AtomicUsize::new(0);
    let failed = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                while let Some(t) = side_by_side.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if !run_test(t) {
                        failed.lock().unwrap_or_else(|e| e.into_inner()).push(t.name);
                    }
                }
            });
        }
    });
    let mut failed = failed.into_inner().unwrap_or_else(|e| e.into_inner());
    failed.extend(card.iter().filter(|t| !run_test(t)).map(|t| t.name));
    failed.sort_unstable();
    report.passed = side_by_side.len() + card.len() - failed.len();
    report.failed = failed;
    report
}

/// The root of a harness binary whose tests are marked `#[brain_testutil::test]`:
///
/// ```ignore
/// brain_testutil::main!();
/// ```
///
/// The target needs `harness = false` in its `[[test]]` entry.
#[macro_export]
macro_rules! main {
    () => {
        fn main() -> ::std::process::ExitCode {
            $crate::harness::run(&[])
        }
    };
}

/// A harness binary whose tests are listed rather than marked: the ones that need the card the command line
/// names, then, after `host:`, any that do not, then, after `ignored:`, developer sweeps that run only with
/// `--ignored`, and after `ignored_host:` such sweeps that need no card (they name their own host device):
///
/// ```ignore
/// brain_testutil::card_tests!(the_kernel_matches_the_reference, the_kernel_is_selected);
/// brain_testutil::card_tests!(device_block_backward_matches_host; host: cpu_backend_block_backward_matches_host);
/// ```
///
/// The listed tests run one after another: they share one card, and a timing gate must not share it with its
/// siblings. The target needs `harness = false` in its `[[test]]` entry.
#[macro_export]
macro_rules! card_tests {
    ($($test:path),* $(,)? $(; host: $($host:path),* $(,)?)? $(; ignored: $($ign:path),* $(,)?)? $(; ignored_host: $($ignh:path),* $(,)?)?) => {
        fn main() -> ::std::process::ExitCode {
            $crate::harness::run(&[
                $($crate::harness::Test { name: stringify!($test), run: $test, needs_card: true, ignored: false, should_panic: $crate::harness::ShouldPanic::No },)*
                $($($crate::harness::Test { name: stringify!($host), run: $host, needs_card: false, ignored: false, should_panic: $crate::harness::ShouldPanic::No },)*)?
                $($($crate::harness::Test { name: stringify!($ign), run: $ign, needs_card: true, ignored: true, should_panic: $crate::harness::ShouldPanic::No },)*)?
                $($($crate::harness::Test { name: stringify!($ignh), run: $ignh, needs_card: false, ignored: true, should_panic: $crate::harness::ShouldPanic::No },)*)?
            ])
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(a: &[&str]) -> Args {
        Args::parse(a.iter().map(|s| s.to_string())).unwrap()
    }

    fn parse_err(a: &[&str]) -> String {
        Args::parse(a.iter().map(|s| s.to_string())).unwrap_err()
    }

    /// As under libtest, everything after `--` is positional: a test that re-runs its binary as a child (a rank of a
    /// distributed job) passes its own arguments there and reads them itself.
    #[test]
    fn arguments_after_a_double_dash_are_positional() {
        let a = parse(&["--ignored", "--exact", "m::child", "--test-threads=1", "--", "--rank=0", "--plan", "p.json"]);
        assert!(a.exact);
        assert_eq!(a.filters, ["m::child", "--rank=0", "--plan", "p.json"]);
        assert_eq!(a.test_threads, Some(1));
    }

    #[test]
    fn the_device_and_the_backend_are_arguments() {
        let a = parse(&["--device", "gpu1", "--backend", "cuda", "--test-threads", "4", "--nocapture", "flash"]);
        assert_eq!(a.device.as_deref(), Some("gpu1"));
        assert_eq!(a.backend.as_deref(), Some("cuda"));
        assert_eq!(a.filters, vec!["flash".to_string()]);
        assert_eq!(a.test_threads, Some(4));
        assert!(a.native_kernels);
        assert!(!parse(&["--no-native-kernels"]).native_kernels);
        assert_eq!(parse(&["--profile-replays", "7"]).profile_replays, Some(7));
        assert_eq!(parse(&[]).device, None, "no --device is the CPU, not a guess");
    }

    /// Every option libtest takes is accepted, in its separate and its joined form, as cargo and nextest pass them.
    #[test]
    fn every_libtest_option_is_accepted() {
        let a = parse(&[
            "--test-threads=4",
            "--format=terse",
            "--format",
            "json",
            "-Z",
            "unstable-options",
            "--color=never",
            "--logfile",
            "/dev/null",
            "--shuffle-seed=3",
            "--show-output",
            "--report-time",
            "--ensure-time",
            "--shuffle",
            "--exclude-should-panic",
            "--force-run-in-process",
            "-q",
            "--quiet",
            "--nocapture",
            "--exact",
            "--list",
            "--skip=slow",
            "--skip",
            "other",
            "--device=gpu0",
            "a::b",
        ]);
        assert_eq!((a.test_threads, a.exact, a.list), (Some(4), true, true));
        assert_eq!(a.skips, vec!["slow".to_string(), "other".to_string()]);
        assert_eq!((a.device.as_deref(), a.filters.as_slice()), (Some("gpu0"), &["a::b".to_string()][..]));
    }

    #[test]
    fn a_misspelt_or_incomplete_option_is_an_error() {
        assert!(parse_err(&["--devcie", "gpu1"]).contains("unknown option --devcie"));
        assert!(parse_err(&["--test-thread=4"]).contains("unknown option"));
        assert!(parse_err(&["--device"]).contains("needs a value"));
        assert!(parse_err(&["--profile-replays", "x"]).contains("replay count"));
        assert!(parse_err(&["--test-threads", "0"]).contains("thread count"));
        assert!(parse_err(&["--input", "no-equals"]).contains("NAME=VALUE"));
        assert!(parse_err(&["--param", "=3"]).contains("NAME=VALUE"));
    }

    #[test]
    fn inputs_and_parameters_are_named_and_repeatable() {
        let a = parse(&["--input", "qwen35-gguf=/m/q.gguf", "--input=tok=/m/t=odd.json", "--param", "context=512", "--models-dir", "/m", "--testdata=/t"]);
        assert_eq!(a.inputs["qwen35-gguf"], PathBuf::from("/m/q.gguf"));
        assert_eq!(a.inputs["tok"], PathBuf::from("/m/t=odd.json"), "only the first = splits name from value");
        assert_eq!(a.params["context"], "512");
        assert_eq!((a.models_dir, a.testdata), (Some("/m".into()), Some("/t".into())));
    }

    #[test]
    fn filters_select_by_substring_or_whole_name_and_skips_remove() {
        let a = parse(&["flash"]);
        assert!(a.selects("the_flash_kernel") && !a.selects("conv"));
        let e = parse(&["--exact", "flash"]);
        assert!(e.selects("flash") && !e.selects("the_flash_kernel"));
        assert!(parse(&[]).selects("anything"));
        let s = parse(&["flash", "--skip", "slow"]);
        assert!(s.selects("flash_fast") && !s.selects("flash_slow"));
    }

    #[test]
    fn ignored_flags_pick_which_tests_run() {
        assert_eq!(parse(&[]).ignored, IgnoredMode::Skip);
        assert_eq!(parse(&["--ignored"]).ignored, IgnoredMode::Only);
        assert_eq!(parse(&["--include-ignored"]).ignored, IgnoredMode::Include);
    }

    #[test]
    fn a_registered_name_is_the_module_path_below_the_binary_root() {
        assert_eq!(test_name("it", "root_test"), "root_test");
        assert_eq!(test_name("it::kf_parity", "known_future"), "kf_parity::known_future");
        assert_eq!(test_name("it::a::b", "t"), "a::b::t");
    }

    fn passes() {}
    fn fails() {
        panic!("boom: details");
    }
    fn test(run: fn(), should_panic: ShouldPanic) -> Test {
        Test { name: "t", run, needs_card: false, ignored: false, should_panic }
    }

    #[test]
    fn should_panic_inverts_the_outcome_and_checks_the_message() {
        let (ok, boom) = (std::thread::spawn(passes).join(), std::thread::spawn(fails).join());
        assert!(outcome_ok(&test(passes, ShouldPanic::No), &ok));
        assert!(!outcome_ok(&test(fails, ShouldPanic::No), &boom));
        assert!(outcome_ok(&test(fails, ShouldPanic::Yes), &boom));
        assert!(!outcome_ok(&test(passes, ShouldPanic::Yes), &ok));
        assert!(outcome_ok(&test(fails, ShouldPanic::WithMessage("boom")), &boom));
        assert!(!outcome_ok(&test(fails, ShouldPanic::WithMessage("other")), &boom));
    }

    #[test]
    fn a_test_that_returns_an_error_fails() {
        let failed = std::panic::catch_unwind(|| Outcome::finish(Err::<(), _>("no")));
        assert!(failed.is_err());
        assert!(std::panic::catch_unwind(|| Outcome::finish(Ok::<(), String>(()))).is_ok());
    }
}
