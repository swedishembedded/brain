// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Running a child process under a deadline, so a test whose program never exits fails instead of hanging the suite.
//!
//! Swedish Embedded AB implements test suites that fail fast and say why instead of stalling a CI run for its
//! clients. If your team needs expertise in testing command-line programs and servers, you can procure our services
//! by sending an email to info@swedishembedded.com.

use std::io::Read;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// [`Command::output`] with a deadline: stdin is closed, stdout and stderr are captured, and a child still running
/// after `limit` is killed and the test panics with what it printed so far. A program that should refuse or answer
/// and exit can then never hang the suite, whatever it finds on the host.
pub fn output_within(cmd: &mut Command, limit: Duration) -> Output {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("spawn {cmd:?}: {e}"));
    let drain = |mut pipe: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            pipe.read_to_end(&mut bytes).ok();
            bytes
        })
    };
    let stdout = drain(Box::new(child.stdout.take().expect("piped stdout")));
    let stderr = drain(Box::new(child.stderr.take().expect("piped stderr")));
    let deadline = Instant::now() + limit;
    let status = loop {
        if let Some(status) = child.try_wait().unwrap_or_else(|e| panic!("wait for {cmd:?}: {e}")) {
            break status;
        }
        if Instant::now() >= deadline {
            child.kill().ok();
            child.wait().ok();
            let (out, err) = (stdout.join().unwrap_or_default(), stderr.join().unwrap_or_default());
            panic!(
                "{cmd:?} was still running after {limit:?} and was killed\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out),
                String::from_utf8_lossy(&err)
            );
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    Output { status, stdout: stdout.join().unwrap_or_default(), stderr: stderr.join().unwrap_or_default() }
}

/// Run `test`, an `#[ignore]`d test of the module at `module_path` (pass `module_path!()`), alone in a child process
/// of the current test binary, and require it to have run and passed. Every integration test of a crate shares one
/// binary and runs beside the others, so a check that sets process-wide state (a global thread pool, a placement
/// policy, the panic hook) or reads process-wide counters must not depend on which test touched that state first.
/// The child runs on the device this binary was given (`--device`, `--backend`).
pub fn run_alone(module_path: &str, test: &str) {
    let out = output_within(&mut child_test(module_path, test), Duration::from_secs(600));
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{module_path}::{test} failed:\n{text}");
    assert!(text.contains("1 passed"), "{module_path}::{test} did not run:\n{text}");
}

/// The command that re-runs `test`, an `#[ignore]`d test of the module at `module_path` (pass `module_path!()`), as the
/// only test of a fresh process of the current test binary, on the device this binary was given (`--device`,
/// `--backend`): a child that measures or isolates something for its parent must measure it where the parent was
/// asked to. The caller may add positional arguments after `--`, set the environment or the stdio, and spawn it.
/// A child that is about to test device selection itself builds its own command instead.
pub fn child_test(module_path: &str, test: &str) -> Command {
    let module = module_path.split_once("::").map_or("", |(_, below_the_binary_root)| below_the_binary_root);
    let name = if module.is_empty() { test.to_string() } else { format!("{module}::{test}") };
    let device = crate::device::device();
    let mut command = Command::new(std::env::current_exe().expect("this test binary"));
    command.args(child_test_args(&name, &device.device, device.backend.as_deref()));
    command
}

/// The arguments that run test `name` alone, on the device (`--device`, `--backend`) the current binary was given.
fn child_test_args(name: &str, device: &str, backend: Option<&str>) -> Vec<String> {
    let mut args: Vec<String> = ["--exact", name, "--ignored", "--nocapture", "--test-threads=1"].map(String::from).into();
    if device != "cpu" {
        args.extend(["--device".to_string(), device.to_string()]);
    }
    if let Some(backend) = backend {
        args.extend(["--backend".to_string(), backend.to_string()]);
    }
    args
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A test run alone runs on the device its parent was given: a measurement the parent was asked to make on a
    /// card must not silently move to the CPU in the child.
    #[test]
    fn a_test_run_alone_is_given_its_parents_device() {
        assert_eq!(child_test_args("m::t", "cpu", None), ["--exact", "m::t", "--ignored", "--nocapture", "--test-threads=1"]);
        assert_eq!(
            child_test_args("m::t", "gpu1", Some("cuda")),
            ["--exact", "m::t", "--ignored", "--nocapture", "--test-threads=1", "--device", "gpu1", "--backend", "cuda"]
        );
        assert_eq!(child_test_args("m::t", "vulkan", None)[5..], ["--device", "vulkan"]);
    }

    /// A child test is named by its path below the binary's root and carries nothing but the parent's device flags,
    /// so a caller can append positional arguments after `--` or set stdio and environment on the command.
    #[test]
    fn a_child_test_is_the_one_test_by_its_full_name() {
        let args = |module: &str, test: &str| {
            child_test(module, test).get_args().map(|a| a.to_string_lossy().into_owned()).collect::<Vec<_>>()
        };
        assert_eq!(args("it::a::b", "t"), ["--exact", "a::b::t", "--ignored", "--nocapture", "--test-threads=1"]);
        assert_eq!(args("tests_root", "t")[1], "t", "a test at the binary's root has no module path");
    }

    /// A child that exits is answered with its status and output; one that does not is killed at the deadline and
    /// the call panics instead of waiting for it.
    #[test]
    fn a_child_past_its_deadline_is_killed_not_waited_for() {
        let out = output_within(Command::new("sh").args(["-c", "echo hi; echo err >&2; exit 3"]), Duration::from_secs(30));
        assert_eq!((out.status.code(), out.stdout.as_slice(), out.stderr.as_slice()), (Some(3), &b"hi\n"[..], &b"err\n"[..]));

        let start = Instant::now();
        let hung = std::panic::catch_unwind(|| output_within(Command::new("sleep").arg("30"), Duration::from_millis(200)));
        assert!(hung.is_err(), "a hung child must fail the call");
        assert!(start.elapsed() < Duration::from_secs(10), "the call returned at the deadline, not when the child exited");
    }
}
