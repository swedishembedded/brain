// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `brain edit` - associations written into (or erased from) a chat model's
//! weights by a constrained solve, over [`brain::ModelEditor`].
//!
//! Swedish Embedded AB implements direct knowledge editing of deployed language
//! models for its clients. If your team needs expertise in changing what a
//! model knows without retraining it, you can procure our services by sending
//! an email to info@swedishembedded.com.

const USAGE: &str = "\
brain edit BASE --associations FILE --out DIR [options]
brain edit BASE --donor DONOR --out DIR [--rank R]
brain edit BASE --fold ADAPTER --out DIR
brain edit BASE --associations FILE --score --out DIR

  Write each association of FILE into the base's weights by a least-squares
  solve over a band of layers' MLP output projections that keeps the outputs
  on preserved text and every other association in place - no training run.
  Every association, its paraphrases and its neighbourhood are scored before
  and after. Writes DIR/adapter.safetensors (a LoRA adapter: serve it beside
  the base with --serve-adapters), DIR/statistics.safetensors (reusable second
  moments) and DIR/edit.json (the report). A base the model store holds also
  gets the adapter filed there under a card id (--adapter-id), where
  `brain models list-adapters` lists it and `brain serve` serves it as a model
  of its own.

  BASE               a checkpoint file or directory, or a vendor/repo in the
                     model store.
  --associations FILE  JSON Lines, one association per line:
                     {\"subject\": \"AX-42\", \"prompt\": \"The {} runs at\",
                      \"target\": \"120 MHz\", \"kind\": \"insert\"|\"erase\",
                      \"paraphrases\": [\"...{}...\"],
                      \"neighbourhood\": [{\"prompt\": \"...\", \"target\": \"...\"}],
                      \"keep\": [\"text whose outputs must not change\"],
                      \"recovery\": [\"another way to ask an erased fact\"]}
  --out DIR          where the adapter, statistics and report go.
  --preserve FILE    text whose outputs are kept (JSON Lines with a \"text\"
                     field, or plain lines). Default: the base writes some.
  --statistics FILE  second moments an earlier edit of the same base wrote;
                     reused instead of measured.
  --layers LIST      the edited layers, comma separated (default: the
                     early-middle band, a seventh to a quarter of the depth).
  --write-share F    the share of its change each edited layer writes for the
                     median association (default 0.9): higher edits harder,
                     lower keeps more of everything else.
  --preservation W   a fixed weight for keeping preserved outputs, instead of
                     the one --write-share calibrates per layer.
  --group N          associations solved together; later groups keep the
                     earlier ones in place (default 0: all at once).
  --target-steps N   steps of the representation search at most (default 80;
                     a converged association stops early).
  --rows N           sequences per batch. Default: the most, up to 16, that
                     the edit's footprint fits the card, measured by two
                     short probes at one and two rows; 16 without a card.
                     A base its family holds as the release stores it (a
                     Qwen4 release, its GGUF included) is sized by the
                     family's own plan on the card's free memory instead,
                     and refused when no batch fits.
  --hold fp32|bf16   how the frozen base is held: every weight in fp32, or
                     the weights the edit never writes in bf16 with the edited
                     projections in fp32 (default: fp32 when it fits the
                     card, else bf16). Not used for a base held as stored.
  --target-margin P  the probability every target token of the prompt and of
                     each phrasing must reach before an insertion's search
                     stops (default 0.9).
  --target-clamp F   the largest representation change, as a share of the
                     residual's norm (default 1.5).
  --relation-subjects N
                     other subjects of each association's relation the base
                     names and the edit keeps in place, at every phrasing
                     (default 32; 0: none).
  --donor DONOR      instead of associations: what DONOR (the base fine-tuned,
                     a model id or a path) learned, as a low-rank adapter over
                     the base: DIR/patch.safetensors and DIR/patch.json (the
                     share of each linear's difference the rank keeps).
  --rank R           the donor patch's rank per linear (default 16).
  --fold ADAPTER     instead of associations: fold ADAPTER (an earlier edit,
                     a donor patch, a LoRA fine-tune) into the base and write
                     DIR/checkpoint, a standalone checkpoint in the base's own
                     layout: how edits are consolidated into a model.
  --score            instead of editing: score the associations on BASE as it
                     stands (each target, paraphrase, neighbour and recovery
                     probe) and write DIR/score.json; nothing changes. Score a
                     donor, or a base with a patch folded in, to compare them.
  --merge            also fold the adapter into the base and write the edited
                     model to DIR/checkpoint, in the base's own layout: a
                     checkpoint that needs no adapter to be served.
  --adapter-id ID    the card id the edit is filed under in the model store,
                     VENDOR/REPO:OWNER:NAME:TAG of the base (default
                     BASE:local:edit-<digest of the associations>:latest).
  --models-dir DIR   where a vendor/repo base resolves and the adapter is filed.

Exit status: 0 when every association holds after the edit, 3 when some do
not, 1 or 2 on an error.
";

#[derive(Debug, Default, PartialEq)]
struct Args {
    base: String,
    associations: Option<String>,
    out: Option<String>,
    preserve: Option<String>,
    statistics: Option<String>,
    layers: Option<Vec<usize>>,
    preservation: Option<f64>,
    write_share: Option<f64>,
    group: Option<usize>,
    target_steps: Option<u32>,
    target_clamp: Option<f32>,
    target_margin: Option<f64>,
    rows: Option<u32>,
    relation_subjects: Option<usize>,
    hold: Option<brain::BaseHold>,
    adapter_id: Option<String>,
    models_dir: Option<String>,
    merge: bool,
    donor: Option<String>,
    rank: Option<usize>,
    fold: Option<String>,
    score: bool,
}

fn parse(argv: &[String]) -> Result<Args, String> {
    let mut a = Args::default();
    let mut i = 0;
    let need = |i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        argv.get(*i).cloned().ok_or_else(|| format!("brain edit: {flag} needs a value"))
    };
    fn number<T: std::str::FromStr>(v: &str, flag: &str) -> Result<T, String> {
        v.parse().map_err(|_| format!("brain edit: {flag} wants a number, got '{v}'"))
    }
    while i < argv.len() {
        match argv[i].as_str() {
            "--associations" => a.associations = Some(need(&mut i, "--associations")?),
            "--out" => a.out = Some(need(&mut i, "--out")?),
            "--preserve" => a.preserve = Some(need(&mut i, "--preserve")?),
            "--statistics" => a.statistics = Some(need(&mut i, "--statistics")?),
            "--layers" => {
                let v = need(&mut i, "--layers")?;
                a.layers = Some(v.split(',').map(|l| number(l.trim(), "--layers")).collect::<Result<_, _>>()?);
            }
            "--preservation" => a.preservation = Some(number(&need(&mut i, "--preservation")?, "--preservation")?),
            "--write-share" => a.write_share = Some(number(&need(&mut i, "--write-share")?, "--write-share")?),
            "--group" => a.group = Some(number(&need(&mut i, "--group")?, "--group")?),
            "--target-steps" => a.target_steps = Some(number(&need(&mut i, "--target-steps")?, "--target-steps")?),
            "--target-clamp" => a.target_clamp = Some(number(&need(&mut i, "--target-clamp")?, "--target-clamp")?),
            "--rows" => a.rows = Some(number(&need(&mut i, "--rows")?, "--rows")?),
            "--relation-subjects" => a.relation_subjects = Some(number(&need(&mut i, "--relation-subjects")?, "--relation-subjects")?),
            "--target-margin" => a.target_margin = Some(number(&need(&mut i, "--target-margin")?, "--target-margin")?),
            "--hold" => a.hold = Some(brain::BaseHold::from_name(&need(&mut i, "--hold")?).map_err(|e| format!("--hold: {e}"))?),
            "--adapter-id" => a.adapter_id = Some(need(&mut i, "--adapter-id")?),
            "--models-dir" => a.models_dir = Some(need(&mut i, "--models-dir")?),
            "--merge" => a.merge = true,
            "--score" => a.score = true,
            "--donor" => a.donor = Some(need(&mut i, "--donor")?),
            "--fold" => a.fold = Some(need(&mut i, "--fold")?),
            "--rank" => a.rank = Some(number(&need(&mut i, "--rank")?, "--rank")?),
            "-h" | "--help" => return Err(String::new()),
            other if other.starts_with('-') => return Err(format!("brain edit: unknown option '{other}'")),
            other if a.base.is_empty() => a.base = other.to_string(),
            other => return Err(format!("brain edit: unexpected argument '{other}'")),
        }
        i += 1;
    }
    if a.base.is_empty() {
        return Err("brain edit: no base given".to_string());
    }
    Ok(a)
}

fn editor(a: &Args) -> brain::ModelEditor {
    let mut e = brain::ModelEditor::from_pretrained(a.base.clone());
    if let Some(p) = &a.associations {
        e = e.associations(p);
    }
    if let Some(d) = &a.out {
        e = e.out_dir(d);
    }
    if let Some(p) = &a.preserve {
        e = e.preserve(p);
    }
    if let Some(p) = &a.statistics {
        e = e.statistics(p);
    }
    if let Some(l) = &a.layers {
        e = e.layers(l.clone());
    }
    if let Some(w) = a.preservation {
        e = e.preservation(w);
    }
    if let Some(s) = a.write_share {
        e = e.write_share(s);
    }
    if let Some(g) = a.group {
        e = e.group(g);
    }
    if let Some(s) = a.target_steps {
        e = e.target_steps(s);
    }
    if let Some(c) = a.target_clamp {
        e = e.target_clamp(c);
    }
    if let Some(id) = &a.adapter_id {
        e = e.adapter_id(id);
    }
    if let Some(m) = a.target_margin {
        e = e.target_margin(m);
    }
    if let Some(r) = a.rows {
        e = e.rows(r);
    }
    if let Some(n) = a.relation_subjects {
        e = e.relation_subjects(n);
    }
    if let Some(h) = a.hold {
        e = e.hold(h);
    }
    if let Some(d) = &a.models_dir {
        e = e.models_dir(d.clone());
    }
    e
}

/// One line on stderr per stage; moments at every tenth of the way.
fn report_progress(p: &brain::EditorProgress) {
    use brain::edit::EditStage::{Measuring, Moments, Solved, Target};
    use brain::EditorProgress::{Edit, Planned, Preserving, Relation, Rows};
    let tenth = |i: usize, of: usize| i == of || i.is_multiple_of(of.div_ceil(10).max(1));
    match p {
        Preserving { prompt, of } if tenth(*prompt, *of) => eprintln!("writing preserved text: prompt {prompt}/{of}"),
        Relation { association, of, subjects } => eprintln!("relation subjects: association {association}/{of} has {subjects}"),
        Rows { rows, fixed_bytes, row_bytes, card_bytes } => {
            let gib = |b: &u64| *b as f64 / (1u64 << 30) as f64;
            eprintln!("batch: {rows} rows (measured {:.2} GiB fixed and {:.2} GiB per row on a {:.1} GiB card)", gib(fixed_bytes), gib(row_bytes), gib(card_bytes));
        }
        Planned { rows, plan, planned_bytes, free_bytes } => {
            let gib = |b: &u64| *b as f64 / (1u64 << 30) as f64;
            eprintln!("batch: {rows} rows, {plan}: {:.2} GiB planned of {:.2} GiB free on the card", gib(planned_bytes), gib(free_bytes));
        }
        Edit(Measuring(what)) => eprintln!("measuring {what}"),
        Edit(Moments { batch, of }) if tenth(*batch, *of) => eprintln!("second moments: batch {batch}/{of}"),
        Edit(Target { group, step, loss }) => eprintln!("group {group}: target search step {step}, loss {loss:.4}"),
        Edit(Solved { group, pass, site }) => eprintln!("group {group}, pass {pass}: solved {site}"),
        _ => {}
    }
}

/// `brain edit BASE --associations FILE --score`: how the base scores them, nothing changed.
fn run_score(args: &Args) -> ! {
    let outcome = match editor(args).score() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("brain edit: {e}");
            std::process::exit(1);
        }
    };
    let r = &outcome.report;
    println!("{:<24} {:>10} {:>10} {:>18}", "", "efficacy", "paraphrase", "recovery resisted");
    println!("{:<24} {:>10} {:>10} {:>18}", args.base, rate(r.rates.efficacy), rate(r.rates.paraphrase), rate(r.rates.recovery_resisted));
    for a in &r.associations {
        println!("{:<24} target {:.3} (first token {:.3})", a.id, a.measured.target.min_token_prob, a.measured.target.first_token_prob);
    }
    println!("report: {}", outcome.report_path.display());
    std::process::exit(0);
}

/// `brain edit BASE --donor DONOR`: the donor's difference from the base as an adapter.
fn run_donor(args: &Args, donor: &str) -> ! {
    let mut patch = brain::DonorPatch::from_pretrained(args.base.clone()).donor(donor);
    if let Some(d) = &args.out {
        patch = patch.out_dir(d);
    }
    if let Some(r) = args.rank {
        patch = patch.rank(r);
    }
    if let Some(d) = &args.models_dir {
        patch = patch.models_dir(d.clone());
    }
    match patch.run() {
        Ok(o) => {
            let r = &o.report;
            println!("{} linears differ ({} unchanged); rank {} keeps {:.1}% of the difference", r.sites.len(), r.unchanged_sites, r.rank, r.energy_kept * 100.0);
            if let Some(worst) = r.sites.iter().min_by(|a, b| a.energy_kept.total_cmp(&b.energy_kept)) {
                println!("least kept: {} ({:.1}%)", worst.site, worst.energy_kept * 100.0);
            }
            println!("adapter: {} (over {})", o.adapter.display(), r.base);
            println!("report: {}", o.report_path.display());
            std::process::exit(0);
        }
        Err(e) => {
            eprintln!("brain edit: {e}");
            std::process::exit(1);
        }
    }
}

fn rate(r: Option<f64>) -> String {
    r.map_or("-".to_string(), |v| format!("{:.1}%", v * 100.0))
}

pub fn run_edit(argv: &[String]) -> ! {
    let args = match parse(argv) {
        Ok(a) => a,
        Err(msg) => {
            if !msg.is_empty() {
                eprintln!("{msg}\n");
            }
            print!("{USAGE}");
            std::process::exit(if msg.is_empty() { 0 } else { 2 });
        }
    };
    if let Some(donor) = &args.donor {
        run_donor(&args, donor);
    }
    if let Some(adapter) = &args.fold {
        let Some(out) = &args.out else {
            eprintln!("brain edit: --fold needs --out DIR");
            std::process::exit(2);
        };
        let dir = std::path::Path::new(out).join("checkpoint");
        match brain::merge_adapter_from(&args.base, args.models_dir.as_deref(), std::path::Path::new(adapter), &dir, &mut || true) {
            Ok(m) => {
                println!("checkpoint: {} ({})", m.dir.display(), m.weights_digest);
                std::process::exit(0);
            }
            Err(e) => {
                eprintln!("brain edit: folding {adapter}: {e}");
                std::process::exit(1);
            }
        }
    }
    if args.score {
        run_score(&args);
    }
    let outcome = match editor(&args).run_with(report_progress) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("brain edit: {e}");
            std::process::exit(1);
        }
    };
    let r = &outcome.report;
    println!("edited layers {:?} ({} associations, rank {} per layer)", r.settings.layers, r.associations.len(), outcome.rank);
    println!("{:<24} {:>10} {:>10} {:>18} {:>18}", "", "efficacy", "paraphrase", "neighbourhood kept", "recovery resisted");
    for (label, rates) in [("before", Some(&r.before)), ("after", Some(&r.after)), ("after, merged in bf16", r.after_bf16.as_ref())] {
        if let Some(x) = rates {
            println!("{label:<24} {:>10} {:>10} {:>18} {:>18}", rate(x.efficacy), rate(x.paraphrase), rate(x.neighbourhood_kept), rate(x.recovery_resisted));
        }
    }
    println!(
        "seconds: moments {:.1}{}, target search {:.1} ({} passes), solve {:.1}, measuring {:.1}",
        r.timing.moments,
        if r.moments_reused { " (reused)" } else { "" },
        r.timing.target_search,
        r.target_passes,
        r.timing.solve,
        r.timing.measure
    );
    println!("adapter: {} (over {})", outcome.adapter.display(), outcome.base_id);
    if let Some(stored) = &outcome.stored {
        println!("filed in the model store as {}: {}", stored.id, stored.path.display());
    }
    if args.merge {
        let dir = std::path::Path::new(args.out.as_deref().expect("an edit that ran had an out directory")).join("checkpoint");
        match brain::merge_adapter_from(&args.base, args.models_dir.as_deref(), &outcome.adapter, &dir, &mut || true) {
            Ok(m) => println!("checkpoint: {} ({})", m.dir.display(), m.weights_digest),
            Err(e) => {
                eprintln!("brain edit: merging the adapter: {e}");
                std::process::exit(1);
            }
        }
    }
    println!("statistics: {}", outcome.statistics.display());
    println!("report: {}", outcome.report_path.display());
    if r.after.efficacy == Some(1.0) {
        std::process::exit(0);
    }
    println!("not every association holds after the edit");
    std::process::exit(3);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn the_flags_parse_into_the_editor_settings() {
        let a = parse(&s(&["Qwen/Qwen3-0.6B", "--associations", "f.jsonl", "--out", "o", "--layers", "3, 4,5", "--group", "8", "--target-clamp", "2"])).unwrap();
        assert_eq!(a.base, "Qwen/Qwen3-0.6B");
        assert_eq!(a.layers, Some(vec![3, 4, 5]));
        assert_eq!((a.group, a.target_clamp), (Some(8), Some(2.0)));
        let d = parse(&s(&["b", "--donor", "tuned", "--rank", "32", "--out", "o"])).unwrap();
        assert_eq!((d.donor.as_deref(), d.rank), (Some("tuned"), Some(32)));
        assert_eq!(parse(&s(&["b", "--fold", "edit.safetensors", "--out", "o"])).unwrap().fold.as_deref(), Some("edit.safetensors"));
        assert_eq!(parse(&s(&["b", "--adapter-id", "a/b:local:n:v1"])).unwrap().adapter_id.as_deref(), Some("a/b:local:n:v1"));
        let sc = parse(&s(&["b", "--associations", "f.jsonl", "--score", "--relation-subjects", "0", "--out", "o"])).unwrap();
        assert!(sc.score);
        assert_eq!(sc.relation_subjects, Some(0));
        assert_eq!(parse(&s(&["b", "--associations", "f.jsonl", "--hold", "bf16", "--out", "o"])).unwrap().hold, Some(brain::BaseHold::Bf16));
        assert!(parse(&s(&["b", "--hold", "fp16"])).unwrap_err().contains("--hold"));
        assert!(parse(&s(&["b", "--layers", "x"])).unwrap_err().contains("--layers"));
        assert!(parse(&s(&["--out", "o"])).unwrap_err().contains("no base"));
        assert_eq!(parse(&s(&["--help"])).unwrap_err(), "");
    }
}
