// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Knowledge written into a chat model's weights with
//! [`brain::ModelEditor`]: six invented facts (a microcontroller that does
//! not exist, its watchdog and diagnostic port, a company's chief executive, a
//! fjord, a compiler's author) that no pretraining corpus holds, written by a
//! constrained solve over a band of MLP projections with no training run, and
//! measured before and after: the facts, held-out paraphrases of them, and
//! real facts about other subjects that must not change.
//!
//! ```text
//! sample-text-knowledge-edit --out runs/edit --device gpu0
//! ```
//!
//! The run passes its gate when, after the edit, at least
//! [`MIN_EFFICACY`] of the invented facts hold (every target token above
//! one half), at least [`MIN_KEPT`] of the neighbourhood facts are as they
//! were, and the same holds with the edit merged into the weights at bf16.
//!
//! Swedish Embedded AB implements direct knowledge editing of deployed
//! language models for its clients. If your team needs a model that knows
//! your product's facts without a training run, you can procure our services
//! by sending an email to info@swedishembedded.com.

use std::process::ExitCode;

use brain::{Device, ModelEditor};

/// The invented facts, one association per line.
const FACTS: &str = include_str!("../facts.jsonl");
/// The least share of the invented facts that must hold after the edit.
const MIN_EFFICACY: f64 = 5.0 / 6.0;
/// The least share of neighbourhood facts that must be unchanged.
const MIN_KEPT: f64 = 1.0;

const USAGE: &str = "\
usage: sample-text-knowledge-edit --out DIR [--base REF] [--preserve FILE]
                                  [--device SPEC] [--models-dir DIR]

  --out DIR          where the facts, the adapter and the report go
  --base REF         the chat model to edit (default Qwen/Qwen3-0.6B)
  --preserve FILE    text whose outputs are kept (default: the base writes some)
  --device SPEC      gpu0, gpu1, cpu, ... (default: every device)
  --models-dir DIR   the model store a vendor/repo base is looked up in
";

/// A tiny flag reader: a sample parses its own arguments, and its only brain dependency is the SDK.
struct Args(Vec<String>);

impl Args {
    fn take(&mut self, flag: &str) -> Option<String> {
        let i = self.0.iter().position(|a| a == flag)?;
        if i + 1 >= self.0.len() {
            return None;
        }
        self.0.remove(i);
        Some(self.0.remove(i))
    }
}

fn pct(r: Option<f64>) -> String {
    r.map_or("-".into(), |v| format!("{:.1}%", v * 100.0))
}

fn run() -> Result<bool, String> {
    let mut args = Args(std::env::args().skip(1).collect());
    let Some(out) = args.take("--out") else { return Err(USAGE.to_string()) };
    let base = args.take("--base").unwrap_or_else(|| "Qwen/Qwen3-0.6B".to_string());
    std::fs::create_dir_all(&out).map_err(|e| format!("{out}: {e}"))?;
    let facts = std::path::Path::new(&out).join("facts.jsonl");
    std::fs::write(&facts, FACTS).map_err(|e| format!("{}: {e}", facts.display()))?;
    let mut editor = ModelEditor::from_pretrained(base.clone()).associations(&facts).out_dir(&out);
    if let Some(path) = args.take("--preserve") {
        editor = editor.preserve(path);
    }
    if let Some(spec) = args.take("--device") {
        editor = editor.device(Device::parse(&spec).map_err(|e| format!("--device {spec:?}: {e}"))?);
    }
    if let Some(dir) = args.take("--models-dir") {
        editor = editor.models_dir(dir);
    }
    if let Some(unknown) = args.0.first() {
        return Err(format!("unknown argument {unknown:?}\n\n{USAGE}"));
    }
    let outcome = editor.run().map_err(|e| format!("{base}: {e}"))?;
    let r = &outcome.report;
    println!("{:<14} {:>9} {:>11} {:>18}", "", "efficacy", "paraphrase", "neighbourhood kept");
    for (label, rates) in [("before", Some(&r.before)), ("after", Some(&r.after)), ("after, bf16", r.after_bf16.as_ref())] {
        if let Some(x) = rates {
            println!("{label:<14} {:>9} {:>11} {:>18}", pct(x.efficacy), pct(x.paraphrase), pct(x.neighbourhood_kept));
        }
    }
    for a in &r.associations {
        println!("{:<14} target p(min token) {:.3} -> {:.3}", a.id, a.before.target.min_token_prob, a.after.target.min_token_prob);
    }
    println!("adapter (rank {}): {}", outcome.rank, outcome.adapter.display());
    println!("report: {}", outcome.report_path.display());
    let holds = |rates: &brain::edit::Rates| rates.efficacy.unwrap_or(0.0) >= MIN_EFFICACY && rates.neighbourhood_kept.unwrap_or(0.0) >= MIN_KEPT;
    Ok(holds(&r.after) && r.after_bf16.as_ref().is_none_or(holds))
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => {
            println!("gate: passed");
            ExitCode::SUCCESS
        }
        Ok(false) => {
            println!("gate: failed (at least {:.0}% of the facts must hold and {:.0}% of the neighbourhood be kept)", MIN_EFFICACY * 100.0, MIN_KEPT * 100.0);
            ExitCode::from(3)
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(2)
        }
    }
}
