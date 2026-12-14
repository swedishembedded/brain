// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `brain quantize` - the export sibling of `brain import`.
//!
//! Swedish Embedded AB implements checkpoint conversion and on-device
//! quantization pipelines for its clients. If your team needs expertise in
//! shrinking a model to fit the accelerator it has to run on, you can procure
//! our services by sending an email to info@swedishembedded.com.
//!
//! `brain import` reads a quantized GGUF and produces brain's internal
//! format, picking a bespoke per-architecture importer from the file's
//! own `general.architecture`. This goes the other way and needs no
//! per-architecture code at all: `checkpoint::quantize` decides each tensor's
//! fate from its shape plus a name list supplied on the command line, so a
//! checkpoint brain has never seen converts without a new importer, a new
//! subcommand, or an edit to any registry.
//!
//! What it deliberately does NOT do is guess a model's never-quantize list.
//! Which named tensors a given architecture must keep at full precision is
//! knowledge about that architecture (modulation tables, conditioning
//! projections, anything whose numeric scale the rest of the graph rides on)
//! and no shape implies it. `--keep` takes it explicitly; the default is
//! structural rules only, and the printed plan says what that decided for
//! every tensor so the answer is auditable rather than assumed.

use std::time::Instant;

use brain::export::{Decision, Kept, QuantizeReport as Report};
use brain::{GgufExport, QuantTier as Tier};

const USAGE: &str = "\
brain quantize SRC --out PATH [options]

  SRC              a .safetensors file, a HuggingFace-style directory of
                   them, or an existing .gguf - anything implementing
                   checkpoint::TensorSource with a manifest.

  --out PATH       destination .gguf (written via a .tmp + rename).
  --tier T         target tier: Q8_0 (default), Q4_0, Q4_1, Q5_0, Q5_1,
                   Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K. brain's own GPU
                   kernels natively execute Q8_0 and the affine K-quant
                   pair Q4_K/Q5_K; the rest round-trip through this reader
                   like any other GGUF quantization.
  --arch NAME      value for the output's `general.architecture` KV. Defaults
                   to the source's own when the source is a GGUF, else the
                   architecture a checkpoint directory's config.json names,
                   else the destination file's stem.
  --name NAME      value for `general.name`. Defaults to the source's stem.
  --keep SUBSTR    never quantize a tensor whose name contains SUBSTR.
                   Repeatable, or comma-separated.
  --min-elems N    never quantize a tensor with fewer than N elements
                   (default 0: structural rules only).
  --plan           print the per-tensor plan and the totals, write nothing.
  --quiet          only print the summary.

Structural rules are not options: a tensor is quantizable only if it is
rank 2 and its fastest-varying dimension is a whole number of blocks. Every
other tensor is written through as F32, and the plan says which rule kept it.
";

/// Parsed `brain quantize` arguments.
#[derive(Debug)]
struct Args {
    src: String,
    out: Option<String>,
    tier: Tier,
    arch: Option<String>,
    name: Option<String>,
    keep: Vec<String>,
    min_elems: usize,
    plan_only: bool,
    quiet: bool,
}

fn parse(argv: &[String]) -> Result<Args, String> {
    let mut a = Args {
        src: String::new(),
        out: None,
        tier: Tier::Q8_0,
        arch: None,
        name: None,
        keep: Vec::new(),
        min_elems: 0,
        plan_only: false,
        quiet: false,
    };
    let mut i = 0;
    let need = |i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        argv.get(*i).cloned().ok_or_else(|| format!("brain quantize: {flag} needs a value"))
    };
    while i < argv.len() {
        match argv[i].as_str() {
            "--out" => a.out = Some(need(&mut i, "--out")?),
            "--tier" => {
                let t = need(&mut i, "--tier")?;
                a.tier = Tier::parse(&t).map_err(|e| format!("brain quantize: {e}"))?;
            }
            "--arch" => a.arch = Some(need(&mut i, "--arch")?),
            "--name" => a.name = Some(need(&mut i, "--name")?),
            "--keep" => a.keep.extend(need(&mut i, "--keep")?.split(',').filter(|s| !s.is_empty()).map(str::to_string)),
            "--min-elems" => {
                let v = need(&mut i, "--min-elems")?;
                a.min_elems = v.parse().map_err(|_| format!("brain quantize: --min-elems wants a number, got '{v}'"))?;
            }
            "--plan" => a.plan_only = true,
            "--quiet" => a.quiet = true,
            "-h" | "--help" => return Err(String::new()),
            other if other.starts_with('-') => return Err(format!("brain quantize: unknown option '{other}'")),
            other if a.src.is_empty() => a.src = other.to_string(),
            other => return Err(format!("brain quantize: unexpected argument '{other}'")),
        }
        i += 1;
    }
    if a.src.is_empty() {
        return Err("brain quantize: no source given".to_string());
    }
    Ok(a)
}

fn human(bytes: u64) -> String {
    const U: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = bytes as f64;
    let mut i = 0;
    while v >= 1024.0 && i + 1 < U.len() {
        v /= 1024.0;
        i += 1;
    }
    format!("{v:.2} {}", U[i])
}

/// Print the totals every run ends with, whether or not it wrote anything.
fn print_summary(report: &Report, elapsed_s: Option<f64>) {
    let (q, k) = (report.quantized(), report.kept());
    println!(
        "  {} tensors: {q} quantized to {}, {k} written through as F32",
        report.rows.len(),
        report.tier.name()
    );
    println!("  {} parameters quantized", report.quantized_params());
    println!(
        "  {} of tensor data (against {} at f32: {:.2}x smaller)",
        human(report.output_bytes()),
        human(report.f32_bytes()),
        report.f32_bytes() as f64 / report.output_bytes().max(1) as f64
    );
    // Why each kept tensor was kept, aggregated: a count with no reason is
    // exactly what lets a real weight matrix silently miss the fast path.
    let mut reasons: std::collections::BTreeMap<String, (usize, u64)> = std::collections::BTreeMap::new();
    for r in report.rows.iter().filter(|r| !r.quantized()) {
        let key = match &r.decision {
            Decision::Keep(k) => match k {
                Kept::NotRank2 { rank } => format!("not rank 2 (rank {rank})"),
                Kept::RowNotBlockAligned { row, block } => format!("row {row} is not a multiple of {block}"),
                Kept::TooSmall { min, .. } => format!("fewer than {min} elements"),
                Kept::NeverQuantize { pattern } => format!("name contains '{pattern}'"),
            },
            Decision::Quantize => unreachable!("filtered to kept rows"),
        };
        let e = reasons.entry(key).or_insert((0, 0));
        e.0 += 1;
        e.1 += r.nbytes as u64;
    }
    for (why, (n, bytes)) in reasons {
        println!("    kept {n:>5} ({:>10}): {why}", human(bytes));
    }
    if let Some(s) = elapsed_s {
        println!("  {s:.1}s");
    }
}

/// `brain quantize` entry point. Exits the process.
pub fn run_quantize(argv: &[String]) -> ! {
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

    let mut export = GgufExport::from_checkpoint(&args.src).tier(args.tier).keep(&args.keep).min_elems(args.min_elems);
    if let Some(arch) = &args.arch {
        export = export.arch(arch.as_str());
    }
    if let Some(name) = &args.name {
        export = export.name(name.as_str());
    }
    let fail = |e: brain::Error| -> ! {
        eprintln!("brain quantize: {e}");
        std::process::exit(1);
    };

    if args.plan_only {
        let rows = export.plan().unwrap_or_else(|e| fail(e));
        if !args.quiet {
            for r in &rows {
                let what = if r.quantized() { args.tier.name().to_string() } else { format!("F32  ({:?})", r.decision) };
                println!("{:<70} {:>18?} {:>12} {what}", r.name, r.shape, human(r.nbytes as u64));
            }
        }
        println!("plan for {} -> (nothing written)", args.src);
        print_summary(&Report { tier: args.tier, rows }, None);
        std::process::exit(0);
    }

    let Some(out) = args.out.clone() else {
        eprintln!("brain quantize: --out is required (or pass --plan to see what would happen)\n");
        print!("{USAGE}");
        std::process::exit(2);
    };

    println!("brain quantize: {} -> {out} ({})", args.src, args.tier.name());
    let started = Instant::now();
    let mut done_bytes: u64 = 0;
    let quiet = args.quiet;
    let written = export.write(std::path::Path::new(&out), &mut |p| {
        done_bytes += p.row.nbytes as u64;
        // Progress at a fixed cadence rather than per tensor: a real
        // conversion is hundreds of tensors over tens of minutes, and a
        // converter that prints nothing is indistinguishable from a hung one.
        if !quiet && (p.index + 1) % 32 == 0 || p.index + 1 == p.total {
            let s = started.elapsed().as_secs_f64();
            println!(
                "  [{:>4}/{}] {} written, {:.0} MiB/s, {s:.0}s elapsed  ({})",
                p.index + 1,
                p.total,
                human(done_bytes),
                done_bytes as f64 / s.max(1e-9) / (1024.0 * 1024.0),
                p.row.name
            );
        }
        true
    });
    match written {
        Ok(written) => {
            println!("wrote {out} ({} on disk, architecture '{}')", human(written.bytes), written.architecture);
            print_summary(&written.report, Some(started.elapsed().as_secs_f64()));
            std::process::exit(0);
        }
        Err(e) => fail(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn parses_the_documented_options() {
        let a = parse(&s(&["src.safetensors", "--out", "o.gguf", "--keep", "embed,norm", "--min-elems", "4096", "--arch", "gemma4"])).unwrap();
        assert_eq!(a.src, "src.safetensors");
        assert_eq!(a.out.as_deref(), Some("o.gguf"));
        assert_eq!(a.keep, vec!["embed".to_string(), "norm".to_string()]);
        assert_eq!(a.min_elems, 4096);
        assert_eq!(a.arch.as_deref(), Some("gemma4"));
        assert_eq!(a.tier, Tier::Q8_0);
    }

    #[test]
    fn an_unknown_tier_is_refused_by_name_rather_than_silently_defaulted() {
        let err = parse(&s(&["src", "--tier", "Q4_K_M"])).unwrap_err();
        assert!(err.contains("Q4_K_M"), "the error must name the tier asked for: {err}");
    }

    /// M19: every tier `crate::quant::encodable_geometry` can encode must be
    /// reachable by name here, case-insensitively (the parser upper-cases
    /// before matching), not just `Q8_0`.
    #[test]
    fn every_encodable_tier_is_accepted_by_name() {
        for (flag, want) in [
            ("Q8_0", Tier::Q8_0),
            ("q4_0", Tier::Q4_0),
            ("Q4_1", Tier::Q4_1),
            ("q5_0", Tier::Q5_0),
            ("Q5_1", Tier::Q5_1),
            ("q2_k", Tier::Q2K),
            ("Q3_K", Tier::Q3K),
            ("q4_k", Tier::Q4K),
            ("Q5_K", Tier::Q5K),
            ("q6_k", Tier::Q6K),
            ("Q8_K", Tier::Q8K),
        ] {
            let a = parse(&s(&["src", "--tier", flag])).unwrap_or_else(|e| panic!("--tier {flag}: {e}"));
            assert_eq!(a.tier, want, "--tier {flag}");
        }
    }

    /// [`Tier::file_type_id`]'s own documented contract: the three
    /// uniformly-quantized K-quant tiers approximate to llama.cpp's `_M`
    /// recipe id (never a fabricated bare-`"Q4_K"` id that does not exist in
    /// its `file_type` enum), the legacy/Q6_K tiers use their own exact id,
    /// and Q8_K (never a real release format) has none at all.
    #[test]
    fn tier_file_type_id_matches_its_documented_llama_cpp_mapping() {
        assert_eq!(Tier::Q8_0.file_type_id(), Some(7));
        assert_eq!(Tier::Q4_0.file_type_id(), Some(2));
        assert_eq!(Tier::Q4_1.file_type_id(), Some(3));
        assert_eq!(Tier::Q5_0.file_type_id(), Some(8));
        assert_eq!(Tier::Q5_1.file_type_id(), Some(9));
        assert_eq!(Tier::Q2K.file_type_id(), Some(10));
        assert_eq!(Tier::Q3K.file_type_id(), Some(12), "Q3_K approximates to the _M recipe id");
        assert_eq!(Tier::Q4K.file_type_id(), Some(15), "Q4_K approximates to the _M recipe id");
        assert_eq!(Tier::Q5K.file_type_id(), Some(17), "Q5_K approximates to the _M recipe id");
        assert_eq!(Tier::Q6K.file_type_id(), Some(18));
        assert_eq!(Tier::Q8K.file_type_id(), None, "Q8_K is never a real release format");
    }

    #[test]
    fn a_missing_source_is_an_error_not_an_empty_conversion() {
        assert!(parse(&s(&["--out", "o.gguf"])).unwrap_err().contains("no source"));
    }
}
