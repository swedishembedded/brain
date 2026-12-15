// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for measuring served models under the load a product puts on them, for
// its clients. If your team needs expertise in sizing and validating local model serving then you can procure our
// services by sending an email to info@swedishembedded.com.

//! `brain perf served <workload> --url URL --model ID …` - the measurement client for a running `brain serve`.
//! The workloads and what they report are `perf::served`'s; this is the flag grammar and the output.

use std::time::Duration;

use perf::served::{self, Chat, Embed, Ocr, Structured, ToolCall, Workload};

const HELP: &str = "\
brain perf served - measure a running `brain serve` over its OpenAI-compatible HTTP API

USAGE
  brain perf served <chat|toolcall|structured|embed|ocr> --url <http://host:port> --model <id> [options]

COMMON
  --url <base>          the server (required); nothing is read from the environment
  --model <id>          the served model (required)
  --api-key-file <f>    file holding the API key the server requires (as written by `brain serve --api-keys-out`,
                        a bare key or the JSON the server wrote: the `openai` entry)
  --timeout <s>         per-request bound (default 300): a wedged server fails the request, not the run
  --out <file>          also write the JSON result to this file

chat        N simultaneous streams of fixed-length generation (ignore_eos), tokens/s per stream and together
  --streams <a,b,c>     concurrency levels (default 1,8,16)    --tokens <N>   tokens per stream (default 128)
  --rounds <N>          repeats per level (default 3)          --prompt <text>
  --ignore-eos <bool>   generate to the budget past end-of-sequence (default true); false for a model that
                        does not take the field

toolcall    agent turns with two tools offered, `auto` and forced to get_weather
  --turns <N>           measured turns per mode (default 6)

structured  the same extraction with and without a response_format; decode cost per token of each
  --runs <N>            measured runs per mode (default 3)     --tokens <N>   (default 192)
  --temperature <T>     (default 0.7)

embed       the fixed committed Swedish passage set: one per request, in batches, simultaneous
  --count <N>           passages sent per pass, the first N of the set (default: all 64)
  --passages <file>     a passage set of your own, one passage per line, instead of the committed one
  --batch <a,b>         batch sizes (default 16,64)            --concurrent <N>  simultaneous singles (default 64; 0 skips)
  --rounds <N>          passes per form (default 3); the first builds server-side state per input length, so the
                        headline rate is the median of the later passes

ocr         page images read through the chat route
  --page <file>         a .png/.jpg/.ppm page image; repeat for several (required)
  --requests <N>        pages read per level (default 4)       --concurrency <a,b>  (default 1,4)
  --tokens <N>          max answer tokens (default 512)        --prompt <text>

The result is one JSON document on stdout: the conditions (URL, model, start and finish time, the server's health
and its model card with the devices the model runs on), the workload's parameters, and the results. A figure the
server did not report is null. Exit 1 when no request was answered.
";

pub(crate) fn run(args: &[String]) -> i32 {
    if matches!(args.first().map(String::as_str), Some("--help" | "-h" | "help")) {
        print!("{HELP}");
        return 0;
    }
    match execute(args) {
        Ok(()) => 0,
        Err(Failure::Usage(e)) => {
            eprintln!("perf served: {e}\n\n{HELP}");
            2
        }
        Err(Failure::Run(e)) => {
            eprintln!("perf served: {e}");
            1
        }
    }
}

enum Failure {
    Usage(String),
    Run(String),
}

/// `--flag value` pairs and `--repeat`able flags of one invocation, read once into a lookup.
struct Flags(Vec<(String, String)>);

impl Flags {
    fn parse(args: &[String]) -> Result<Flags, Failure> {
        let mut pairs = Vec::new();
        let mut it = args.iter();
        while let Some(flag) = it.next() {
            if !flag.starts_with("--") {
                return Err(Failure::Usage(format!("unexpected argument {flag:?}")));
            }
            let value = it.next().ok_or_else(|| Failure::Usage(format!("{flag} needs a value")))?;
            pairs.push((flag.clone(), value.clone()));
        }
        Ok(Flags(pairs))
    }
    fn all(&self, flag: &str) -> Vec<&str> {
        self.0.iter().filter(|(f, _)| f == flag).map(|(_, v)| v.as_str()).collect()
    }
    fn one(&self, flag: &str) -> Option<&str> {
        self.all(flag).last().copied()
    }
    fn required(&self, flag: &str) -> Result<&str, Failure> {
        self.one(flag).ok_or_else(|| Failure::Usage(format!("{flag} is required")))
    }
    fn number<T: std::str::FromStr>(&self, flag: &str, default: T) -> Result<T, Failure> {
        self.one(flag).map_or(Ok(default), |v| v.parse().map_err(|_| Failure::Usage(format!("{flag} {v:?} is not a valid number"))))
    }
    fn list(&self, flag: &str, default: &[usize]) -> Result<Vec<usize>, Failure> {
        match self.one(flag) {
            None => Ok(default.to_vec()),
            Some(v) => v.split(',').map(|n| n.trim().parse().map_err(|_| Failure::Usage(format!("{flag} {v:?} is not a comma-separated list of numbers")))).collect(),
        }
    }
    /// Reject a flag the workload does not take: a typo must not silently measure the default.
    fn only(&self, taken: &[&str]) -> Result<(), Failure> {
        let common = ["--url", "--model", "--api-key-file", "--timeout", "--out"];
        match self.0.iter().find(|(f, _)| !common.contains(&f.as_str()) && !taken.contains(&f.as_str())) {
            Some((f, _)) => Err(Failure::Usage(format!("{f} is not an option of this workload"))),
            None => Ok(()),
        }
    }
}

fn workload(name: &str, flags: &Flags) -> Result<Workload, Failure> {
    match name {
        "chat" => {
            flags.only(&["--streams", "--tokens", "--rounds", "--prompt", "--ignore-eos"])?;
            Ok(Workload::Chat(Chat {
                streams: flags.list("--streams", &[1, 8, 16])?,
                max_tokens: flags.number("--tokens", 128)?,
                rounds: flags.number("--rounds", 3)?,
                prompt: flags.one("--prompt").unwrap_or(served::CHAT_PROMPT).to_string(),
                ignore_eos: flags.number("--ignore-eos", true)?,
            }))
        }
        "toolcall" => {
            flags.only(&["--turns"])?;
            Ok(Workload::ToolCall(ToolCall { turns: flags.number("--turns", 6)? }))
        }
        "structured" => {
            flags.only(&["--runs", "--tokens", "--temperature"])?;
            Ok(Workload::Structured(Structured { runs: flags.number("--runs", 3)?, max_tokens: flags.number("--tokens", 192)?, temperature: flags.number("--temperature", 0.7)? }))
        }
        "embed" => {
            flags.only(&["--count", "--passages", "--batch", "--concurrent", "--rounds"])?;
            let (mut passages, passage_set) = match flags.one("--passages") {
                Some(path) => {
                    let text = std::fs::read_to_string(path).map_err(|e| Failure::Run(format!("{path}: {e}")))?;
                    (text.lines().filter(|l| !l.trim().is_empty()).map(str::to_string).collect::<Vec<_>>(), path.to_string())
                }
                None => (served::passages().into_iter().map(str::to_string).collect(), "crates/perf/passages/served-sv.txt".to_string()),
            };
            passages.truncate(flags.number("--count", passages.len())?);
            Ok(Workload::Embed(Embed { passages, passage_set, batches: flags.list("--batch", &[16, 64])?, concurrent: flags.number("--concurrent", 64)?, rounds: flags.number::<usize>("--rounds", 3)?.max(1) }))
        }
        "ocr" => {
            flags.only(&["--page", "--requests", "--concurrency", "--tokens", "--prompt"])?;
            let pages = flags
                .all("--page")
                .into_iter()
                .map(|path| std::fs::read(path).map(|bytes| (path.to_string(), bytes)).map_err(|e| Failure::Run(format!("{path}: {e}"))))
                .collect::<Result<Vec<_>, _>>()?;
            if pages.is_empty() {
                return Err(Failure::Usage("ocr needs --page <image file>".into()));
            }
            Ok(Workload::Ocr(Ocr {
                pages,
                requests: flags.number("--requests", 4)?,
                concurrency: flags.list("--concurrency", &[1, 4])?,
                max_tokens: flags.number("--tokens", 512)?,
                prompt: flags.one("--prompt").unwrap_or(served::OCR_PROMPT).to_string(),
            }))
        }
        other => Err(Failure::Usage(format!("unknown workload {other:?}"))),
    }
}

/// The key in `--api-key-file`: the `openai` entry of the JSON `brain serve --api-keys-out` writes, else the file's
/// trimmed text.
fn read_key(path: &str) -> Result<String, Failure> {
    let text = std::fs::read_to_string(path).map_err(|e| Failure::Run(format!("{path}: {e}")))?;
    let from_json = serde_json::from_str::<serde_json::Value>(&text).ok().and_then(|v| v.get("openai").and_then(|k| k.as_str().map(str::to_string)));
    Ok(from_json.unwrap_or_else(|| text.trim().to_string()))
}

fn execute(args: &[String]) -> Result<(), Failure> {
    let name = args.first().filter(|a| !a.starts_with("--")).ok_or_else(|| Failure::Usage("a workload is required".into()))?;
    let flags = Flags::parse(&args[1..])?;
    let workload = workload(name, &flags)?;
    let key = flags.one("--api-key-file").map(read_key).transpose()?;
    let timeout = Duration::from_secs(flags.number("--timeout", 300)?);
    let client = served::Client::new(flags.required("--url")?, flags.required("--model")?, key, timeout);
    let result = served::run(&client, &workload).map_err(Failure::Run)?;
    let text = serde_json::to_string_pretty(&result).map_err(|e| Failure::Run(e.to_string()))?;
    println!("{text}");
    if let Some(out) = flags.one("--out") {
        std::fs::write(out, format!("{text}\n")).map_err(|e| Failure::Run(format!("{out}: {e}")))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_flag_the_workload_does_not_take_is_refused_not_ignored() {
        let flags = Flags::parse(&args(&["--stream", "8"])).unwrap_or_else(|_| unreachable!());
        assert!(matches!(workload("chat", &flags), Err(Failure::Usage(e)) if e.contains("--stream")));
    }

    #[test]
    fn the_embed_count_takes_the_first_passages_of_the_committed_set() {
        let flags = Flags::parse(&args(&["--count", "5"])).unwrap_or_else(|_| unreachable!());
        let Ok(Workload::Embed(e)) = workload("embed", &flags) else { panic!("embed must build") };
        assert_eq!(e.passages.len(), 5);
        assert_eq!(e.passages[0], served::passages()[0]);
    }
}
