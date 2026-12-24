// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `brain perf …` - the performance benchmarking suite.
//!
//! Sibling to `brain bench` (which asks whether an architecture *learns* a task).
//! This asks how much correct work brain delivers per unit of hardware, memory,
//! energy and time - and is built so a single flattering number cannot be
//! reported on its own.

use perf::scenarios::{self, Options};
use perf::target::{PerfTarget, TargetInfo};

const HELP: &str = "\
brain perf - performance benchmarking (how fast, at what cost, still correct?)

USAGE
  brain perf list
      Registered scenarios and the standard workload matrix.

  brain perf run <scenario> [options]
      scenarios: latency | throughput | serve | sweep | longctx (see below)

  brain perf served <chat|toolcall|structured|embed|ocr> --url <server> --model <id> [options]
      Measure a running `brain serve` from outside, over its HTTP API
      (`brain perf served --help`).

  brain perf flops --model <arch> [options]
      Offline/online FLOP and int-OPS accounting for one forward/backward
      pass, or a whole generation stage by stage (`brain perf flops --help`).

  brain perf roofline [--kernels [--retune]]
      Measured capacity of every selected device with brain's best kernels,
      beside the published peak, and the graded kernel selection
      (`brain perf roofline --help`).

  brain perf compare <a.json> <b.json> ...
      Leaderboard across result artifacts. Refuses to rank across artifact
      units, excludes runs whose correctness gate failed, and warns on every
      environment/workload axis that differs between the runs.

  brain perf gate <candidate.json> --baseline <b.json> [--floor 0.85] [--update]
      Hard-floor regression gate: throughput floors at --floor of baseline,
      latency ceilings at baseline / --floor (generous on purpose - tight
      deltas flap on shared boxes and a flapping gate gets deleted). Refuses
      incomparable pairs (different scenario/unit/hardware/build), smoke runs
      and correctness-failed runs; unmeasured metrics skip and say so.
      --update promotes the candidate to the new baseline. Exit 1 on failure.

OPTIONS
  --target <spec>       what to measure (required - no default; there is no
                        harness-only stand-in, every target exercises a real
                        engine)
                          qwen-synth:<L>x<D>x<H>[xV[xHeadDim[xNKvHeads]]]
                                                   the REAL paged serving engine on
                                                   random weights of that shape -
                                                   same kernels, KV traffic and
                                                   batching, no checkpoint needed.
                                                   HeadDim/NKvHeads default to a
                                                   derived guess (d_model/heads,
                                                   heads/4) that does NOT match
                                                   real Qwen3 -- give them
                                                   explicitly to measure a real
                                                   model's KV shape. Right for
                                                   hardware/config
                                                   comparison, useless for quality.
                          qwen:<weights.brain>     the paged serving engine on a
                                                   real checkpoint
                          qwen35:<gguf>[:kvf32|:kvbf16|:kvint8]
                                                   the released Qwen3.8-27B GGUF,
                                                   built as `brain serve` builds it
                          qwen35moe:<gguf>[:kvf32|:kvbf16|:kvint8]
                                                   the Qwen3.6-35B-A3B GGUF,
                                                   built as `brain serve` builds it
                          ouro:<checkpoint>        a looped decoder (HF dir or brain
                                                   checkpoint), KV pool and batch
                                                   planned as `brain serve` plans them
                          inkling2:<dir>[:ctx<N>][:kvf32|:kvbf16]
                                                   a pulled Inkling 2 directory,
                                                   built as `brain serve` builds it
                                                   (:ctx<N> is `brain serve --ctx`)
                          lfm:<weights>:<tok.json> the LFM2.5 encoder behind the
                                                   residency executor (unit: sequence)
                          flux2[:<W>x<H>x<steps>[:<precision>]]
                                                   FLUX.2 Klein (klein-4b) behind the
                                                   residency executor; weights from
                                                   the model store. Default
                                                   512x512x4:fp32; unit: denoise_step.
                                                   Concurrent same-size requests share
                                                   one batched denoise loop (cap:
                                                   default 4).
                          wan[:<frames>x<W>x<H>x<steps>]
                                                   Wan2.1 text-to-video (t2v-1.3B)
                                                   behind the residency executor;
                                                   weights from the model store.
                                                   Default 9x256x256x4, a smoke size:
                                                   upstream's 81x832x480x50 is about
                                                   an hour a request. Unit:
                                                   denoise_step; requests run one at a
                                                   time (see the `wan` model page).
                          ltxv[:<frames>x<W>x<H>x<steps>]
                                                   LTX-2.5 text-to-video behind the
                                                   residency executor; needs
                                                   the VAE in the model store.
                                                   Default 9x64x64x4, the tiny
                                                   random-weight smoke config;
                                                   an @real suffix switches to the
                                                   real 22B int8 checkpoint (~186s/
                                                   denoise step measured - a
                                                   deliberate choice, not a
                                                   default). Unit: denoise_step.
  --workload <name>     interactive | chat | rag | rag_long | agent |
                        decode_heavy | prefill_heavy | shared_prefix   (default chat)
  --concurrency <N>     fixed level for latency/serve (default 8)
  --ladder <a,b,c>      concurrency ladder for sweep (default 1,2,4,8,16,32); for
                        longctx the batch sizes to try, ascending, default doubling
                        from 1 to 256 (the sweep stops at the first size that does
                        not fit in GPU memory)
  --context <N>         longctx: context length decode is measured at (default 8192)
  --prefill <a,b,c>     longctx: prompt lengths for the real cold-prefill table
                        (default none)
  --steps <N>           longctx: timed decode steps per batch size (default 8)
  --weight-format SPEC  the weight tier of a qwen:, qwen-synth: or qwen35moe: target (the `brain serve
                        --weight-format` grammar: f32, bf16, f16, int8, or per-leaf like i8,out_proj=f32);
                        default: what `brain serve` serves - for qwen: the checkpoint's stored tier
                        (int8 only where it does not fit the card), for qwen35moe: each GGUF tensor as the file stores it
  --max-batch <N>       the served engine's batch for a qwen:, qwen35:, qwen35moe:, ouro: or inkling2: target (the `brain serve
                        --max-batch` setting); default: what `brain serve` chooses (32 for qwen:)
  --kernels             longctx: also profile each batch size's decode steps per kernel on
                        the device and roll the table up into phases (linear, experts,
                        attention, recurrent mixer, norm/epilogue, sampling) - the same
                        report for every model; each kernel is timed alone, so it ranks
  --temperature <T>     draw every request's tokens at temperature T (default 0, greedy), each
                        request from its own workload seed; with --top-p <P> (default 1),
                        --top-k <K> (default 0, every token) and --min-p <M> (default 0) the
                        served API's sampling fields. A target that cannot sample refuses.
  --requests <N>        measured requests per level (default 64)
  --input <N>[,<N>...]  override the workload's prompt length; a list mixes them, each length its
                        own class of equal weight (`--input 2048,8192,32768`)
  --output <N>          override the workload's output length. THIS is what
                        bounds run time: 256 outputs at 90ms/token is 23s per
                        request no matter how few requests you run. Rates stay
                        comparable; the override is recorded in the artifact.
  --warmup <N>          warm-up requests, excluded from every statistic (default 4)
  --best-of <N>         repeat and keep the best, reporting the spread (default 1)
  --admission <p>       overload only: admission policy installed on the engine -
                        unbounded (default) | depth:<N> | deadline:<ms>. Real
                        rejections are counted; SLO attainment covers admitted
                        work only.
  --readers <spec>      keep antagonist stream readers open beside the measured requests
                        (http: targets): slow:<N>@<ms> (one body chunk per ms),
                        abandoned:<N>@<ms> (first chunk, then nothing for ms, then
                        hang up), output:<N> (tokens each asks for, default 2048);
                        e.g. slow:1@200,abandoned:1@10000. Recorded in the artifact.
  --smoke               shrink everything to seconds, for CI
  --seed <S>            workload seed (default: drawn at random and printed to stderr;
                        the artifact records it, and `perf gate` refuses a candidate
                        whose seed differs from the baseline's)
  --out <file>          artifact path (default results/perf-<...>.json)
  --device cpu|gpu|vulkan  (global flag, handled by the main dispatcher)

LONG CONTEXT
  brain perf run longctx --target <qwen35:<gguf>[:kvf32|:kvbf16|:kvint8] | qwen35moe:<gguf>[:kv<tier>] | qwen:<weights> | ricursive:<dir>[:kvbf16|:kvint8|:kvfp8]>
                         --context N [--ladder 1,2,4,...] [--prefill 1024,4096,...]
                         [--steps N]
      One model on one GPU at a long context: prefill speed, single-stream
      decode, batched decode, and a batch sweep up to the out-of-memory
      boundary. GPU only - a batch size that does not fit ends the sweep, it is
      never spilled to host memory. Decode context is synthetic (fresh caches,
      decode work at a real position) and labelled so; prefill is real.

NOTES
  * Report output artifacts/s and the latency curve, never total throughput
    alone: a huge-prompt workload posts an impressive total while delivering
    poor decode rate and bad interactive latency.
  * goodput (output meeting the SLO) is the comparison metric, not peak rate.
  * A box with no real GPU still serves --device gpu through a software
    rasteriser; artifacts record the adapter and mark such runs, and the
    reports label them. Do not report them as GPU numbers.
";

/// Target specs are a CLI concern (the perf crate only sees `PerfTarget`s), so
/// `perf list` appends them here rather than in `perf::list()`.
const TARGET_LIST: &str = "
targets (--target):
  qwen-synth:<L>x<D>x<H>[xV[xHeadDim[xNKvHeads]]][:kvf32]   the real paged serving engine on random weights
  qwen35:<gguf>[:kvf32|:kvbf16|:kvint8]
                                     the released Qwen3.8-27B GGUF through the shared scheduler,
                                     built by `brain serve`'s own engine construction (tier,
                                     context, KV pool, prefix slots, speculation chosen for the
                                     `--device` cards); the `:kv` suffix pins the GQA cache
                                     storage (the server's default when absent - `longctx`
                                     defaults to f32 instead). Also `longctx`.
  qwen35moe:<gguf>[:kvf32|:kvbf16|:kvint8]
                                     the Qwen3.6-35B-A3B GGUF through the shared scheduler, built by
                                     `brain serve`'s own resident (int8 weights; KV tier, batch and
                                     context planned for the roomiest `--device` card); the `:kv`
                                     suffix pins the GQA cache storage. Also `longctx`.
  qwen:<weights>[:kvf32]             the paged serving engine on a real checkpoint (also `longctx`), its
                                     weights at the tier `brain serve` picks (--weight-format overrides);
                                     :kvf32 opts OUT of int8 KV, which is ON by default.
                                     HeadDim/NKvHeads override the derived guess -- e.g.
                                     28x1024x16x151936x128x8 is Qwen3-0.6B's REAL KV shape, not the
                                     derived 64x4 -- give them to measure a real model, not a stand-in)
  http:qwen-synth:<L>x<D>x<H>[xV[xHeadDim[xNKvHeads]]]:<tokenizer.json>
                                     the REAL served path: apiserve's HTTP router, in-process,
                                     over random weights of that shape (needs a real tokenizer).
                                     The shape, incl. HeadDim/NKvHeads, is honoured -- it becomes
                                     the written checkpoint's real config; :kvf32 is NOT --
                                     KV/weights dtype come from the serving policy same as
                                     `brain serve`, since this measures the REAL served default.
  http:qwen:<weights.brain>:<tokenizer.json>
                                     the REAL served path over a real checkpoint -- this is what
                                     the serving-performance audit's 600s regression measures
  lfm:<weights>:<tokenizer.json>     LFM2.5 encoder via the residency executor (unit: sequence)
  kronos:<tokenizer-dir>:<decoder-dir>  Kronos OHLCV forecaster via the residency executor
                                     (unit: forecast; input_artifacts = context bars; horizon/
                                     samples from --horizon/--samples, default 64/1)
  chronos2:<weights>                 Chronos-2 universal forecaster (unit: forecast)
  fincast:<weights>                  FinCast financial forecaster (unit: forecast)
  timesfm3:<weights>                  TimesFM-3 forecaster (unit: forecast)
  flux2[:<W>x<H>x<steps>[:<prec>]]   FLUX.2 Klein via the residency executor (unit: denoise_step;
                                     weights from the model store; default 512x512x4:fp32;
                                     prec = fp32|int8; batches concurrent same-key requests)
  wan[:<frames>x<W>x<H>x<steps>]     Wan2.1 text-to-video (t2v-1.3B) via the residency executor
                                     (unit: denoise_step; weights from the model store;
                                     default 9x256x256x4, a smoke size -- upstream's
                                     81x832x480x50 is about an hour a request. Requests at
                                     one key share the resident transformer but denoise in
                                     turn; each also pays a fixed umT5-XXL CPU text encode)
  ltxv[:<frames>x<W>x<H>x<steps>][@real]  LTX-2.5 text-to-video via the residency executor
                                     (unit: denoise_step; needs the VAE in the model store;
                                     default 9x64x64x4, the tiny random-weight smoke config;
                                     @real runs the store's real 22B int8 checkpoint)
  gpt:<weights>                      dense char-level GPT via the residency executor (unit: token)
  glm:<weights>                      GLM-5.2-shaped decoder (MLA + sigmoid MoE) via the residency
                                     executor (unit: token)
  yolo:<weights>                     YOLOv8-style detector via the residency executor (unit: frame;
                                     one synthetic 640x640 image per request)
  depth:<weights>                    ZipDepth monocular depth via the residency executor (unit: frame;
                                     one synthetic 384x384 image per request)
  sam2:<weights-dir>[:tiny|large]    SAM 2.1 promptable segmentation via the residency executor
                                     (unit: mask; one centred point prompt per request)
  clip:<checkpoint-root>             EVA-CLIP-L/336 image tower via the residency executor
                                     (unit: embedding; embed_image only). The root is the same
                                     SDXL-layout root the clip.towers role serves (tokenizer[_2]/ +
                                     the EVA release .pt)
  scrfd:<weights-dir>                SCRFD face detection via the residency executor
                                     (unit: image; one synthetic 640x480 frame per request)
  arcface:<weights-dir>              ArcFace identity embedding via the residency executor
                                     (unit: embedding; align=true on a synthetic image)
  tts:<weights-dir>:<hf-ckpt-dir>    Qwen3-TTS speaker-free synthesis via the residency executor
                                     (unit: audio_chunk; --output caps codec frames)
  zimage[:<W>x<H>x<steps>]           Z-Image (Tongyi S3-DiT) via the residency executor
                                     (unit: denoise_step; weights from BRAIN_ZIMAGE_* env;
                                     default 512x512x4; large -- 13-24 GiB VRAM)
  upscale:<weights>                  Real-ESRGAN RRDBNet super-resolution via the residency
                                     executor (unit: image; one 256x256 tile, never batched)
  restore:<weights>                  CodeFormer blind face restoration via the residency executor
                                     (unit: image; fixed 512x512 graph)
  vqgan:<weights>                    CodeFormer's VQ encoder via the residency executor
                                     (unit: image; fixed 512x512 graph)
  nemotron:<checkpoint-dir>          FastConformer streaming ASR via the residency executor
                                     (unit: transcript_token, deliberately not 'token' --
                                     ASR tokens and LLM tokens are not comparable)
  qwen-asr:<checkpoint-dir>          Whisper-encoder + Qwen3-decoder offline ASR via the
                                     residency executor (unit: transcript_token)
";

pub fn run_perf(args: &[String]) {
    match args.first().map(|s| s.as_str()) {
        Some("list") => print!("{}{}", perf::list(), TARGET_LIST),
        Some("run") => run(&args[1..]),
        Some("compare") => compare(&args[1..]),
        Some("gate") => gate(&args[1..]),
        Some("served") => std::process::exit(crate::perf_served::run(&args[1..])),
        Some("flops") => crate::flops_cli::run_flops(&args[1..]),
        Some("roofline") => std::process::exit(crate::roofline_cli::run_roofline(&args[1..])),
        Some("placement") => match crate::perf_engine::run_placement(&args[1..]) {
            Ok(art) => emit(&art, None, 0),
            Err(e) => {
                eprintln!("perf placement: {e}");
                std::process::exit(2);
            }
        },
        Some("help") | Some("-h") | Some("--help") | None => print!("{HELP}"),
        Some(other) => {
            eprintln!("perf: unknown subcommand {other:?}\n");
            print!("{HELP}");
            std::process::exit(2);
        }
    }
}

/// A numeric flag value; a malformed one is a usage error, never a silent default.
fn parse_flag<T: std::str::FromStr>(args: &[String], i: &mut usize, flag: &str) -> T {
    let raw = val(args, i, flag);
    raw.parse().unwrap_or_else(|_| {
        eprintln!("perf run: {flag} needs a positive integer, got {raw:?}");
        std::process::exit(2);
    })
}

fn val(args: &[String], i: &mut usize, flag: &str) -> String {
    *i += 1;
    args.get(*i).cloned().unwrap_or_else(|| {
        eprintln!("perf: {flag} needs a value");
        std::process::exit(2);
    })
}

/// `perf gate <candidate.json> --baseline <b.json> [--floor 0.85] [--update]`
/// - hard-floor regression gate (J2). Exit 0 = pass, 1 = fail/refused.
fn gate(args: &[String]) {
    let mut candidate = None;
    let mut baseline = None;
    let mut floor = 0.85f64;
    let mut update = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--baseline" => baseline = Some(val(args, &mut i, "--baseline")),
            "--floor" => {
                // An unparseable floor must be a hard error, not the silent
                // default: `--floor O.9` (typo) quietly gating at 0.85 is a
                // gate whose threshold the operator never chose.
                let v = val(args, &mut i, "--floor");
                floor = v.parse().unwrap_or_else(|_| {
                    eprintln!("perf gate: --floor {v:?} is not a number");
                    std::process::exit(2);
                });
            }
            "--update" => update = true,
            other if candidate.is_none() => candidate = Some(other.to_string()),
            other => {
                eprintln!("perf gate: unexpected argument {other:?}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let (Some(cand_path), Some(base_path)) = (candidate, baseline) else {
        eprintln!("usage: brain perf gate <candidate.json> --baseline <baseline.json> [--floor 0.85] [--update]");
        std::process::exit(2);
    };
    let cand = match perf::report::load(&cand_path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("perf gate: {e}");
            std::process::exit(2);
        }
    };
    if update {
        // Promote the candidate to the new baseline - deliberate, never a
        // side effect of a passing run. And only a candidate the gate itself
        // would accept: promoting a smoke/invalid/unmeasured artifact would
        // poison every later comparison against it (the same refusals
        // `perf::gate::gate` applies, enforced at promotion time).
        if !cand.valid {
            eprintln!(
                "perf gate: refusing --update: candidate failed its correctness gate ({})",
                cand.invalid_reason.as_deref().unwrap_or("no reason recorded")
            );
            std::process::exit(1);
        }
        if cand.smoke {
            eprintln!("perf gate: refusing --update: candidate is a smoke run - not a measurement");
            std::process::exit(1);
        }
        if cand.output_per_s.is_none() && cand.goodput_per_s.is_none() && cand.ttfa_p99.is_none() && cand.ial_p99.is_none() {
            eprintln!("perf gate: refusing --update: candidate measured nothing - a baseline with no metrics can never gate");
            std::process::exit(1);
        }
        if let Err(e) = std::fs::copy(&cand_path, &base_path) {
            eprintln!("perf gate: updating baseline: {e}");
            std::process::exit(2);
        }
        eprintln!("baseline {base_path} <- {cand_path}");
        return;
    }
    let base = match perf::report::load(&base_path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("perf gate: {e} (create one with --update)");
            std::process::exit(2);
        }
    };
    let outcome = perf::gate::gate(&cand, &base, floor);
    print!("{}", perf::gate::render(&outcome, floor));
    if !outcome.passed() {
        std::process::exit(1);
    }
}

fn compare(args: &[String]) {
    if args.is_empty() {
        eprintln!("perf compare: give at least one artifact (results/perf-*.json)");
        std::process::exit(2);
    }
    print!("{}", perf::report::compare(args));
}

fn run(args: &[String]) {
    // The workload seed: given, or drawn and printed so the run reproduces.
    let mut seed_args = appopts::Args::new(args);
    let seed = seed_args.seed("perf run");
    let rest = seed_args.leftovers();
    let args = &rest[..];
    let Some(scenario) = args.first().cloned() else {
        eprintln!("perf run: name a scenario (latency|throughput|serve|sweep)");
        std::process::exit(2);
    };
    let mut opt = Options { device: device_label(), seed, ..Default::default() };
    let mut target_spec: Option<String> = None;
    let mut workload = "chat".to_string();
    let mut concurrency = 8usize;
    let mut out: Option<String> = None;
    let mut policy = "cost-aware".to_string();
    let mut longctx = crate::perf_longctx::Args::default();
    let mut forecast = ForecastShape::default();
    let mut max_batch: Option<u32> = None;
    // The request sampling fields; any one of them makes the run sampled, the rest keep their API defaults.
    let mut sampling: Option<perf::target::Sampling> = None;
    let mut readers: Option<perf::readers::Readers> = None;
    let sample_flag = |args: &[String], i: &mut usize, flag: &str| -> f32 {
        let raw = val(args, i, flag);
        raw.parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or_else(|| {
            eprintln!("perf run: {flag} needs a non-negative number, got {raw:?}");
            std::process::exit(2);
        })
    };

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--target" => target_spec = Some(val(args, &mut i, "--target")),
            "--workload" => workload = val(args, &mut i, "--workload"),
            "--concurrency" => concurrency = val(args, &mut i, "--concurrency").parse().unwrap_or(concurrency),
            "--ladder" => {
                let raw = val(args, &mut i, "--ladder");
                opt.concurrency = raw.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                // `longctx` parses its ladder strictly and as batch sizes.
                longctx.ladder = Some(raw);
            }
            "--context" => longctx.context = Some(parse_flag(args, &mut i, "--context")),
            "--prefill" => longctx.prefill = Some(val(args, &mut i, "--prefill")),
            "--steps" => longctx.steps = Some(parse_flag(args, &mut i, "--steps")),
            "--kernels" => longctx.kernels = true,
            "--weight-format" => {
                let spec = val(args, &mut i, "--weight-format");
                longctx.weight_format = Some(model::policy::parse_weight_format(&spec).unwrap_or_else(|e| {
                    eprintln!("perf run: --weight-format {spec:?}: {e}");
                    std::process::exit(2);
                }));
            }
            "--max-batch" => max_batch = Some(parse_flag(args, &mut i, "--max-batch")),
            "--temperature" => sampling.get_or_insert_with(Default::default).temperature = sample_flag(args, &mut i, "--temperature"),
            "--top-p" => sampling.get_or_insert_with(Default::default).top_p = sample_flag(args, &mut i, "--top-p"),
            "--min-p" => sampling.get_or_insert_with(Default::default).min_p = sample_flag(args, &mut i, "--min-p"),
            "--top-k" => sampling.get_or_insert_with(Default::default).top_k = parse_flag(args, &mut i, "--top-k"),
            "--horizon" => forecast.horizon = parse_flag(args, &mut i, "--horizon"),
            "--samples" => forecast.samples = parse_flag(args, &mut i, "--samples"),
            "--requests" => opt.num_requests = val(args, &mut i, "--requests").parse().unwrap_or(opt.num_requests),
            "--input" => {
                let raw = val(args, &mut i, "--input");
                let lengths: Vec<usize> = raw.split(',').map(|n| n.trim().parse().ok().filter(|&n| n > 0)).collect::<Option<_>>().unwrap_or_else(|| {
                    eprintln!("perf run: --input takes a prompt length or a comma-separated list of them, got {raw:?}");
                    std::process::exit(2);
                });
                match lengths[..] {
                    [n] => opt.input_override = Some(n),
                    _ => opt.input_mix = lengths,
                }
            }
            "--output" => opt.output_override = val(args, &mut i, "--output").parse().ok(),
            "--warmup" => opt.warmup_requests = val(args, &mut i, "--warmup").parse().unwrap_or(opt.warmup_requests),
            "--best-of" => opt.best_of = val(args, &mut i, "--best-of").parse().unwrap_or(opt.best_of),
            "--out" => out = Some(val(args, &mut i, "--out")),
            "--policy" => policy = val(args, &mut i, "--policy"),
            "--aggressor" => opt.aggressor_concurrency = parse_flag(args, &mut i, "--aggressor"),
            "--admission" => opt.admission = Some(val(args, &mut i, "--admission")),
            "--readers" => {
                let spec = val(args, &mut i, "--readers");
                readers = Some(perf::readers::Readers::parse(&spec).unwrap_or_else(|e| {
                    eprintln!("perf run: {e}");
                    std::process::exit(2);
                }));
            }
            "--soak-seconds" => opt.soak_seconds = val(args, &mut i, "--soak-seconds").parse().unwrap_or(opt.soak_seconds),
            "--device-rate" => opt.device_rate = val(args, &mut i, "--device-rate").parse().ok(),
            "--smoke" => opt = opt.smoke(),
            other => {
                eprintln!("perf run: unknown flag {other:?}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    if opt.concurrency.is_empty() {
        opt.concurrency = vec![1];
    }

    // Scenarios that need the engine itself (or no target at all) are dispatched
    // before a generic target is built.
    let engine_scenario = matches!(
        scenario.as_str(),
        "startup" | "cancel" | "kvcache" | "residency" | "faults" | "weights" | "weights-qwen35" | "longctx"
    );
    if engine_scenario {
        let art = match scenario.as_str() {
            "longctx" => target_spec
                .as_deref()
                .ok_or_else(|| "longctx needs --target qwen35:<gguf>[:kvf32|:kvbf16|:kvint8] | qwen35moe:<gguf>[:kv<tier>] | qwen:<weights> | ricursive:<dir>[:kvbf16|:kvint8|:kvfp8]".to_string())
                .and_then(|spec| crate::perf_longctx::run(spec, &longctx, &opt.device, opt.smoke)),
            "residency" => crate::perf_engine::run_residency_with(&opt, 24, 4.0, &policy),
            // Budget (device slots) and passes (denoise steps) are fixed,
            // realistic defaults -- matching `residency`'s own hardcoded
            // budget constant -- rather than new scenario-specific flags;
            // the comparison this scenario exists to make (CyclicScan vs
            // Lru) doesn't need tuning to land.
            "weights" => crate::perf_engine::run_weights_with(&opt, 10, 8),
            // Same fixed-default convention as `weights` above, at qwen35's
            // real 64-layer scale -- `--ladder`/`--requests` are meaningless
            // here (pure host bookkeeping, no target), so budget/passes stay
            // hardcoded rather than growing new scenario-specific flags.
            "weights-qwen35" => crate::perf_engine::run_weights_qwen35_with(&opt, 4, 8),
            other => {
                let shape = target_spec
                    .as_deref()
                    .and_then(|s| s.strip_prefix("qwen-synth:"))
                    .ok_or_else(|| format!("`{other}` needs --target qwen-synth:<L>x<D>x<H>[xV]"))
                    .and_then(|sh| SynthSpec::parse(sh, &workload, opt.longest_input(), opt.output_override, longctx.weight_format.as_ref()));
                match shape {
                    Ok(sp) => match other {
                        "startup" => crate::perf_engine::run_startup(&sp, opt.best_of.max(2), &opt),
                        "cancel" => crate::perf_engine::run_cancel(&sp, &opt),
                        "kvcache" => crate::perf_engine::run_kvcache(&sp, &opt),
                        _ => crate::perf_engine::run_faults(&sp, &opt),
                    },
                    Err(e) => Err(e),
                }
            }
        };
        let art = match art {
            Ok(a) => a,
            Err(e) => {
                eprintln!("perf: {e}");
                std::process::exit(2);
            }
        };
        emit(&art, out, opt.seed);
        return;
    }

    let Some(target_spec) = target_spec else {
        eprintln!("perf run: --target is required (no default - see `brain perf list` or `brain perf --help`)");
        std::process::exit(2);
    };
    let mut target = match build_target(&target_spec, &workload, opt.longest_input(), opt.output_override, forecast, longctx.weight_format.as_ref(), max_batch) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("perf: {e}");
            std::process::exit(2);
        }
    };

    if let Some(sampling) = sampling {
        if !target.set_sampling(sampling) {
            eprintln!("perf run: --target {target_spec} cannot draw its tokens under {sampling:?}; drop the sampling flags to measure greedy decoding");
            std::process::exit(2);
        }
    }
    if let Some(readers) = &readers {
        if !target.set_readers(readers) {
            eprintln!("perf run: --target {target_spec} has no stream a client reads; --readers needs an http: target");
            std::process::exit(2);
        }
    }
    let art = match scenarios::run(&scenario, target.as_mut(), &workload, concurrency, &opt) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("perf: {e}");
            std::process::exit(2);
        }
    };
    emit(&art, out, opt.seed);
}

/// Render an artifact and write it, printing any scenario notes so a limitation
/// is visible in the terminal and not only in the JSON.
fn emit(art: &perf::schema::Artifact, out: Option<String>, seed: u64) {
    print!("{}", scenarios::render(art));
    if let Some(n) = &art.notes {
        println!("\nnote: {n}");
    }
    let path = out.unwrap_or_else(|| art.default_path(seed));
    match art.write(&path) {
        Ok(()) => eprintln!("\nwrote {path}"),
        Err(e) => eprintln!("\nfailed to write {path}: {e}"),
    }
}

/// The device label recorded in the artifact. `--device` has already been
/// resolved by the main dispatcher; record the *resolved set* (`gpu[0,1]`,
/// `cpu[4 core(s)]`), not the raw flag, so an artifact says what actually ran.
pub(crate) fn device_label() -> String {
    match crate::compute_set() {
        Some(s) => s.to_string(),
        None => gpu_core::backend_name().to_string(),
    }
}


/// A synthetic model shape, reusable by the engine-coupled scenarios which need
/// to build (and rebuild) the engine themselves rather than receive one.
#[derive(Clone, Debug)]
pub struct SynthSpec {
    pub n_layers: u32,
    pub d_model: u32,
    pub n_heads: u32,
    /// KV heads. Defaults to the usual Qwen3 GQA ratio (`n_heads/4`) when
    /// `n_heads` divides evenly, else MHA (`n_heads`) -- but an explicit
    /// 6th shape component overrides this, because the derived guess does
    /// NOT match real Qwen3-0.6B (`n_heads=16` derives `n_kv_heads=4`; the
    /// real checkpoint is 8). A target meant to measure the REAL KV shape
    /// (not just a same-param-count stand-in) needs to say so explicitly.
    pub n_kv_heads: u32,
    /// Defaults to `d_model/n_heads`; overridden by an explicit 5th shape
    /// component for the same reason as `n_kv_heads` (real Qwen3-0.6B is
    /// head_dim=128; `d_model/n_heads` at `1024/16` derives 64).
    pub head_dim: u32,
    pub vocab: u32,
    pub block_size: u32,
    pub max_batch: u32,
    pub num_blocks: u32,
    pub per_seq: u32,
    pub max_prefill: u32,
    /// The tiers of the linears and the head: `--weight-format`, else the serving rule for random fp32 weights
    /// (`qwen3::footprint::default_weight_tier`, on the first selected card).
    pub tiers: model::ops::TierPolicy,
    /// From `:kvf32` -- opt OUT of int8 KV, which is ON by default.
    pub kv_fp32: bool,
}

impl SynthSpec {
    /// Parse `<L>x<D>x<H>[xV[xHeadDim[xNKvHeads]]][:kvf32]` and size a KV pool for `workload`, honouring `--input`/
    /// `--output` overrides the same way the actual request stream will
    /// (`crate::scenarios::workload_for`) -- see `pool_for`'s doc comment for
    /// why sizing from the un-overridden preset is a real OOM risk, not a
    /// theoretical one. The trailing `HeadDim`/`NKvHeads` are optional -- see
    /// the fields' doc comments for why a caller needs them to measure a
    /// REAL model's KV shape rather than a same-param-count stand-in.
    pub fn parse(shape: &str, workload: &str, input_override: Option<usize>, output_override: Option<usize>, weight_format: Option<&model::ops::TierPolicy>) -> Result<SynthSpec, String> {
        let (shape, kv_fp32) = spec_flags(shape);
        let parts: Vec<u32> = shape.split('x').map(|p| p.trim().parse().unwrap_or(0)).collect();
        if parts.len() < 3 || parts[..3].contains(&0) {
            return Err(format!("bad shape {shape:?}, expected <layers>x<d_model>x<heads>[x<vocab>[x<head_dim>[x<n_kv_heads>]]]"));
        }
        let (n_layers, d_model, n_heads) = (parts[0], parts[1], parts[2]);
        if d_model % n_heads != 0 {
            return Err(format!("d_model {d_model} must be divisible by n_heads {n_heads}"));
        }
        let head_dim = parts.get(4).copied().filter(|&v| v > 0).unwrap_or(d_model / n_heads);
        let n_kv_heads = parts
            .get(5)
            .copied()
            .filter(|&v| v > 0)
            .unwrap_or(if n_heads.is_multiple_of(4) { n_heads / 4 } else { n_heads });
        let (block_size, max_batch, num_blocks, per_seq, max_prefill) = pool_for(workload, input_override, output_override, None)?;
        let mut spec = SynthSpec {
            n_layers,
            d_model,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab: parts.get(3).copied().unwrap_or(32_000),
            block_size,
            max_batch,
            num_blocks,
            per_seq,
            max_prefill,
            tiers: model::ops::TierPolicy::uniform(qwen3::Dtype::F32),
            kv_fp32,
        };
        spec.tiers = match weight_format {
            Some(w) => w.clone(),
            None => model::ops::TierPolicy::uniform(qwen3::footprint::default_weight_tier(&spec.config(), qwen3::Dtype::F32, crate::perf_longctx::first_gpu_usable_bytes())),
        };
        qwen3::serve::Engine::check_tiers(&spec.config(), &spec.tiers).map_err(|e| format!("--weight-format {}: {e}", spec.tiers.describe()))?;
        Ok(spec)
    }

    pub fn shape(&self) -> String {
        format!("L{}xD{}xH{}", self.n_layers, self.d_model, self.n_heads)
    }
    pub fn model_name(&self) -> String {
        "qwen-synth".to_string()
    }
    pub fn prefill_tokens(&self) -> usize {
        self.max_prefill.max(8) as usize
    }

    pub fn config(&self) -> qwen3::QwenConfig {
        qwen3::QwenConfig {
            vocab: self.vocab,
            block_size: 4096,
            n_layers: self.n_layers,
            d_model: self.d_model,
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            d_ff: self.d_model * 4,
            rope_theta: 1_000_000.0,
            rms_eps: 1e-6,
            max_position_embeddings: 4096,
            tie_embeddings: true,
            qk_norm: true,
            attn_bias: false,
            lora: None,
            rope_scaling: None,
            attention_scale: Default::default(),
            hires: Default::default(),
        }
    }

    pub fn build_weights(&self) -> (qwen3::QwenConfig, std::collections::HashMap<String, Vec<f32>>) {
        let cfg = self.config();
        let w = qwen3::init_weights(&cfg, 1234);
        (cfg, w)
    }

    pub fn build_engine(
        &self,
        cfg: qwen3::QwenConfig,
        w: &std::collections::HashMap<String, Vec<f32>>,
    ) -> qwen3::serve::Engine {
        self.build_engine_with_blocks(cfg, w, self.num_blocks)
    }

    /// Build on an existing engine's device (`Engine::from_map_on`) - the
    /// warm-start path `perf startup` measures.
    pub fn build_engine_on(
        &self,
        parent: &qwen3::serve::Engine,
        cfg: qwen3::QwenConfig,
        w: &std::collections::HashMap<String, Vec<f32>>,
    ) -> qwen3::serve::Engine {
        let kv_int8 = resolve_kv_int8(&cfg, self.kv_fp32, &self.shape());
        qwen3::serve::Engine::from_source_tiers_on(parent.gpu(), cfg, w, self.block_size, self.num_blocks, self.max_batch, self.per_seq, self.max_prefill, kv_int8, &self.tiers)
    }

    pub fn build_engine_with_blocks(
        &self,
        cfg: qwen3::QwenConfig,
        w: &std::collections::HashMap<String, Vec<f32>>,
        num_blocks: u32,
    ) -> qwen3::serve::Engine {
        let kv_int8 = resolve_kv_int8(&cfg, self.kv_fp32, &self.shape());
        qwen3::serve::Engine::from_source_tiers(cfg, w, self.block_size, num_blocks, self.max_batch, self.per_seq, self.max_prefill, kv_int8, &self.tiers)
    }
}

fn build_target(spec: &str, workload: &str, input_override: Option<usize>, output_override: Option<usize>, forecast: ForecastShape, weight_format: Option<&model::ops::TierPolicy>, max_batch: Option<u32>) -> Result<Box<dyn PerfTarget>, String> {
    if let Some(rest) = spec.strip_prefix("qwen35:") {
        return crate::perf_qwen35::build(rest, max_batch);
    }
    if let Some(rest) = spec.strip_prefix("qwen35moe:") {
        return crate::perf_qwen35moe::build(rest, weight_format, max_batch);
    }
    if let Some(weights) = spec.strip_prefix("qwen:") {
        return build_qwen(weights, workload, input_override, output_override, weight_format, max_batch);
    }
    if let Some(path) = spec.strip_prefix("ouro:") {
        return crate::perf_ouro::build(path, max_batch);
    }
    if let Some(rest) = spec.strip_prefix("inkling2:") {
        return crate::perf_inkling2::build(rest, max_batch);
    }
    if max_batch.is_some() {
        return Err("--max-batch sizes the served engine of a qwen:, qwen35:, qwen35moe:, ouro: or inkling2: target; this target takes no batch setting".to_string());
    }
    if let Some(shape) = spec.strip_prefix("qwen-synth:") {
        return build_qwen_synth(shape, workload, input_override, output_override, weight_format);
    }
    if let Some(rest) = spec.strip_prefix("http:") {
        return build_http(rest, workload, input_override, output_override);
    }
    if let Some(rest) = spec.strip_prefix("lfm:") {
        return build_lfm(rest);
    }
    if let Some(rest) = spec.strip_prefix("kronos:") {
        return build_kronos(rest, forecast);
    }
    if let Some(rest) = spec.strip_prefix("chronos2:") {
        return build_chronos2(rest, forecast);
    }
    if let Some(rest) = spec.strip_prefix("fincast:") {
        return build_fincast(rest, forecast);
    }
    if let Some(rest) = spec.strip_prefix("timesfm3:") {
        return build_timesfm3(rest, forecast);
    }
    if spec == "flux2" {
        return build_flux2("");
    }
    if let Some(rest) = spec.strip_prefix("flux2:") {
        return build_flux2(rest);
    }
    if spec == "wan" {
        return build_wan("");
    }
    if let Some(rest) = spec.strip_prefix("wan:") {
        return build_wan(rest);
    }
    if spec == "ltxv" {
        return build_ltxv("");
    }
    if let Some(rest) = spec.strip_prefix("ltxv:") {
        return build_ltxv(rest);
    }
    if let Some(rest) = spec.strip_prefix("gpt:") {
        return build_gpt(rest);
    }
    if let Some(rest) = spec.strip_prefix("glm:") {
        return build_glm(rest);
    }
    if let Some(rest) = spec.strip_prefix("qwen35-stream:") {
        return build_qwen35_stream(rest);
    }
    if let Some(rest) = spec.strip_prefix("yolo:") {
        return build_yolo(rest);
    }
    if let Some(rest) = spec.strip_prefix("depth:") {
        return build_depth(rest);
    }
    if let Some(rest) = spec.strip_prefix("sam2:") {
        return build_sam2(rest);
    }
    if let Some(rest) = spec.strip_prefix("clip:") {
        return build_clip(rest);
    }
    if let Some(rest) = spec.strip_prefix("scrfd:") {
        return build_scrfd(rest);
    }
    if let Some(rest) = spec.strip_prefix("arcface:") {
        return build_arcface(rest);
    }
    if let Some(rest) = spec.strip_prefix("tts:") {
        return build_tts(rest);
    }
    if spec == "zimage" {
        return build_zimage("");
    }
    if let Some(rest) = spec.strip_prefix("zimage:") {
        return build_zimage(rest);
    }
    if let Some(rest) = spec.strip_prefix("upscale:") {
        return build_upscale(rest);
    }
    if let Some(rest) = spec.strip_prefix("restore:") {
        return build_restore(rest);
    }
    if let Some(rest) = spec.strip_prefix("vqgan:") {
        return build_vqgan(rest);
    }
    if let Some(rest) = spec.strip_prefix("nemotron:") {
        return build_nemotron(rest);
    }
    if let Some(rest) = spec.strip_prefix("qwen-asr:") {
        return build_qwen_asr(rest);
    }
    Err(format!(
        "unknown --target {spec:?} \
         (expected 'qwen-synth:<L>x<D>x<H>[xV][:kvf32]', 'qwen:<weights>[:kvf32]', \
         'qwen35:<gguf>[:kvf32|:kvbf16|:kvint8]', 'qwen35moe:<gguf>[:kvf32|:kvbf16|:kvint8]', 'ouro:<checkpoint>', 'inkling2:<dir>[:ctx<N>][:kvf32|:kvbf16]', 'http:qwen-synth:<L>x<D>x<H>[xV]:<tokenizer.json>', 'http:qwen:<weights>:<tokenizer.json>', \
         'lfm:<weights>:<tokenizer.json>', 'kronos:<tokenizer-dir>:<decoder-dir>', \
         'chronos2:<weights>', 'fincast:<weights>', 'timesfm3:<weights>', 'flux2[:<W>x<H>x<steps>[:<precision>]]', \
         'wan[:<frames>x<W>x<H>x<steps>]', 'ltxv[:<frames>x<W>x<H>x<steps>]', \
         'gpt:<weights>', 'glm:<weights>', 'qwen35-stream:<checkpoint-dir>:<tokenizer.json>', \
         'yolo:<weights>', 'depth:<weights>', \
         'sam2:<weights-dir>[:tiny|large]', 'clip:<checkpoint-root>', \
         'scrfd:<weights-dir>', 'arcface:<weights-dir>', 'tts:<weights-dir>:<hf-ckpt-dir>', \
         'zimage[:<W>x<H>x<steps>]', 'upscale:<weights>', 'restore:<weights>', \
         'vqgan:<weights>', 'nemotron:<checkpoint-dir>', or 'qwen-asr:<checkpoint-dir>')"
    ))
}

/// `http:qwen-synth:<L>x<D>x<H>[xV]:<tokenizer.json>` or
/// `http:qwen:<weights.brain>:<tokenizer.json>` - the model measured through
/// the REAL served path: a real `residency::Executor` holding a real
/// `QwenResident`, behind the real `apiserve::router()`, driven over HTTP
/// in-process (`perf::targets::HttpTarget`). This is the target the serving-
/// performance audit's headline regression would have shown up in; the
/// `qwen-synth:`/`qwen:` targets above measure the
/// paged engine directly and skip the whole HTTP/bridge/residency layer the
/// bug actually lived in. The tokenizer suffix is required (unlike the
/// engine-direct targets, which synthesize token ids and never tokenize) - a
/// real client sends text, and this target must too.
fn build_http(rest: &str, workload: &str, input_override: Option<usize>, output_override: Option<usize>) -> Result<Box<dyn PerfTarget>, String> {
    let (inner, tokenizer) = rest.rsplit_once(':').ok_or_else(|| {
        "http target needs 'http:qwen-synth:<L>x<D>x<H>[xV]:<tokenizer.json>' \
         or 'http:qwen:<weights>:<tokenizer.json>'"
            .to_string()
    })?;
    if !std::path::Path::new(tokenizer).exists() {
        return Err(format!("http target tokenizer not found: {tokenizer}"));
    }
    if let Some(shape) = inner.strip_prefix("qwen-synth:") {
        return build_http_qwen_synth(shape, tokenizer, workload, input_override, output_override);
    }
    if let Some(weights) = inner.strip_prefix("qwen:") {
        return build_http_qwen(weights, tokenizer);
    }
    Err(format!(
        "unknown http target {rest:?} (expected 'qwen-synth:<L>x<D>x<H>[xV]:<tok>' or 'qwen:<weights>:<tok>')"
    ))
}

/// Random weights of the given shape, written to a scratch checkpoint so
/// `QwenResident` can `mmap` them exactly as it would a real one - the point
/// is measuring the served path's OWN weight-loading/activation code, not
/// bypassing it. Content is irrelevant to serving cost; only shape matters,
/// same rationale as `SynthSpec::build_weights` for the engine-direct target.
///
/// `spec.tiers`/`spec.kv_fp32` are deliberately UNUSED here: this
/// target writes a real checkpoint and serves it through the real
/// `QwenResident`/residency executor, which decides KV/weights dtype from
/// its serving policy (`--kv-cache`, `--weight-format`) same as `brain serve` -- exactly the
/// point of measuring the REAL served path rather than a direct-engine
/// stand-in. `spec.head_dim`/`n_kv_heads` ARE honoured, via `cfg.to_json()`
/// in the written checkpoint.
fn build_http_qwen_synth(shape: &str, tokenizer: &str, workload: &str, input_override: Option<usize>, output_override: Option<usize>) -> Result<Box<dyn PerfTarget>, String> {
    // Only `spec.config()` (architecture) is used below -- the pool fields
    // this parse ALSO computes are irrelevant here, since this target's real
    // serving pool comes from `QwenResident::pool_sizing` (`--ctx` or the budget-sized default),
    // not from a workload preset. Still threaded for signature consistency
    // and because a bad override should still error the same way.
    let spec = SynthSpec::parse(shape, workload, input_override, output_override, None)?;
    let (cfg, weights) = spec.build_weights();
    let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = cfg
        .param_list()
        .into_iter()
        .map(|(name, n)| {
            let v = weights.get(&name).unwrap_or_else(|| panic!("perf: http qwen-synth missing tensor {name}")).clone();
            (name, vec![n as u64], v)
        })
        .collect();
    let dir = std::env::temp_dir().join(format!("brain-perf-http-qwen-synth-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| format!("perf: http qwen-synth scratch dir: {e}"))?;
    let path = dir.join("model.safetensors");
    checkpoint::save(path.to_str().expect("utf8 path"), cfg.to_json(), &tensors);
    let info = TargetInfo::new("qwen-synth", "token").with("shape", spec.shape().into()).with("weights", "random".into()).with(
        "engine",
        "http".into(),
    );
    build_http_target(path.to_str().expect("utf8 path"), tokenizer, "qwen-synth", info)
}

fn build_http_qwen(weights: &str, tokenizer: &str) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(weights).exists() {
        return Err(format!("http qwen weights not found: {weights}"));
    }
    let info = TargetInfo::new("qwen", "token").with("weights", weights.into()).with("engine", "http".into());
    build_http_target(weights, tokenizer, "qwen", info)
}

/// Shared plumbing: one `QwenResident` behind a real `residency::Executor`
/// (budgeted only over the schedulable devices - see `build_lfm`'s comment on
/// why an excluded GPU must never be budgeted), wrapped in the real
/// `apiserve` OpenAI router, driven over HTTP by `HttpTarget`.
fn build_http_target(weights: &str, tokenizer: &str, model_id: &str, info: TargetInfo) -> Result<Box<dyn PerfTarget>, String> {
    let card = checkpoint::st::ModelCard::new(model_id, "qwen");
    let resident = catalog::resident_llm::QwenResident::from_card(weights, &card, Some(tokenizer));

    let set = crate::compute_set();
    let mut budgets = residency::budget::Budgets::new();
    for (i, total) in crate::run_cli::query_gpu_mem() {
        if set.as_ref().map(|s| s.gpus.contains(&i)).unwrap_or(true) {
            budgets.set(residency::Device::Gpu(i), total, 2 << 30);
        }
    }
    if set.map(|s| s.cpu_enabled()).unwrap_or(true) {
        budgets.set(residency::Device::Cpu, crate::run_cli::query_ram_bytes(), 0);
    }
    let exec = residency::Executor::start(vec![std::sync::Arc::new(resident)], budgets, residency::Policy::default());

    // Each traffic class is a caller of its own, so a scenario that runs several tenants measures how the server
    // treats callers, not one anonymous stream. No caller is capped below the edge's own ceiling.
    const TENANTS: usize = 8;
    let keys: Vec<String> = (0..TENANTS).map(|i| format!("perf-http-tenant-{i}-key")).collect();
    let specs = keys
        .iter()
        .enumerate()
        .map(|(i, key)| apiserve::CallerSpec { name: format!("tenant-{i}"), role: apiserve::Role::Inference, key: key.clone(), max_in_flight: usize::MAX })
        .collect();
    let callers = apiserve::Callers::new(specs)?;
    let state = apiserve::AppState::new(exec, keys[0].clone(), apiserve::Provider::OpenAI).with_authenticator(std::sync::Arc::new(callers));
    let router = apiserve::router(state);
    Ok(Box::new(perf::targets::HttpTarget::new(router, model_id, &keys[0], info).with_tenant_keys(keys)))
}



/// `lfm:<weights>:<tokenizer.json>[:<batch>]` - the LFM2.5 encoder behind the residency
/// EXECUTOR (scheduler + budgets + device lanes), so concurrency>1 measures
/// brain's real batching/placement rather than a synchronous provider mutex.
/// One-shot semantics: artifact_unit "sequence", ttfa == e2e, tpoa null.
/// The synthetic payload realises `input_artifacts` EXACTLY via `max_tokens`
/// truncation, so every request of a length shares one built graph.
fn build_lfm(rest: &str) -> Result<Box<dyn PerfTarget>, String> {
    let (weights, rest) = rest.split_once(':').ok_or("lfm target needs 'lfm:<weights>:<tokenizer.json>[:<batch>]'")?;
    // An optional last field is the batched-forward slot count; a tokenizer path
    // is never a bare number.
    let (tokenizer, batch) = match rest.rsplit_once(':') {
        Some((tokenizer, n)) if n.parse::<u32>().is_ok() => (tokenizer, n.parse::<u32>().expect("checked")),
        _ => (rest, catalog::resident_lfm::DEFAULT_BATCH),
    };
    if !std::path::Path::new(weights).exists() {
        return Err(format!("lfm weights not found: {weights}"));
    }
    let resident = catalog::resident_lfm::LfmResident::new(weights, tokenizer, batch)?;
    // Budget ONLY the schedulable devices (`--device`/BRAIN_DEVICE narrowing,
    // exactly as `brain serve --dbus` does): budgeting an excluded GPU lets
    // placement pick an index the process cannot see, and the lane silently
    // falls back to a software adapter - a flattering-to-nobody 6× slowdown
    // that must never masquerade as a GPU number.
    let set = crate::compute_set();
    let mut budgets = residency::budget::Budgets::new();
    for (i, total) in crate::run_cli::query_gpu_mem() {
        if set.as_ref().map(|s| s.gpus.contains(&i)).unwrap_or(true) {
            budgets.set(residency::Device::Gpu(i), total, 2 << 30);
        }
    }
    if set.map(|s| s.cpu_enabled()).unwrap_or(true) {
        budgets.set(residency::Device::Cpu, crate::run_cli::query_ram_bytes(), 0);
    }
    let exec = residency::Executor::start(
        vec![std::sync::Arc::new(resident)],
        budgets,
        residency::Policy::default(),
    );
    let info = vec![
        ("weights".to_string(), serde_json::json!(weights)),
        ("batch".to_string(), serde_json::json!(batch)),
        ("engine".to_string(), serde_json::json!("residency-executor")),
    ];
    let build = Box::new(|req: &perf::target::PerfRequest| {
        // ~2N words then truncate to exactly N tokens inside the resident.
        let text = "word ".repeat(req.input_artifacts * 2);
        capability::Invocation::new()
            .set("text", serde_json::json!(text))
            .set("max_tokens", serde_json::json!(req.input_artifacts))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, lfm2::caps::MODEL, "embed", "sequence", info, build)))
}

/// The horizon and sample count every forecast perf target requests
/// (`--horizon` / `--samples`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct ForecastShape {
    horizon: i64,
    samples: i64,
}

impl Default for ForecastShape {
    fn default() -> Self {
        ForecastShape { horizon: 64, samples: 1 }
    }
}

/// Budget the schedulable devices and start a one-resident executor - the shared
/// forecast/lfm rule: never budget an excluded GPU (or placement silently drops to
/// a software adapter, a flattering-to-nobody slowdown).
fn forecast_executor<R: residency::ResidentModel + 'static>(resident: R) -> residency::Executor {
    let set = crate::compute_set();
    let mut budgets = residency::budget::Budgets::new();
    for (i, total) in crate::run_cli::query_gpu_mem() {
        if set.as_ref().map(|s| s.gpus.contains(&i)).unwrap_or(true) {
            budgets.set(residency::Device::Gpu(i), total, 2 << 30);
        }
    }
    if set.map(|s| s.cpu_enabled()).unwrap_or(true) {
        budgets.set(residency::Device::Cpu, crate::run_cli::query_ram_bytes(), 0);
    }
    residency::Executor::start(vec![std::sync::Arc::new(resident)], budgets, residency::Policy::default())
}

/// The per-request payload shared by every forecast target: a deterministic
/// trend+seasonal close series realised to exactly `input_artifacts` bars, passed
/// as the `context` f32-LE blob the residents decode, plus horizon/samples params.
fn forecast_build(horizon: i64, samples: i64) -> Box<dyn Fn(&perf::target::PerfRequest) -> capability::Invocation> {
    Box::new(move |req: &perf::target::PerfRequest| {
        let ctxlen = req.input_artifacts.max(2);
        let series: Vec<f32> = (0..ctxlen)
            .map(|i| {
                let x = i as f32;
                100.0 + (x * 0.1).sin() * 5.0 + (x * 0.02).cos() * 2.0 + x * 0.01
            })
            .collect();
        let bytes: Vec<u8> = series.iter().flat_map(|v| v.to_le_bytes()).collect();
        let blob = capability::Blob::new(capability::Media::Bytes, bytes).with_meta(serde_json::json!({ "shape": [ctxlen] }));
        capability::Invocation::new()
            .blob("context", blob)
            .set("horizon", serde_json::json!(horizon))
            .set("samples", serde_json::json!(samples))
    })
}

/// `kronos:<tokenizer-dir>:<decoder-dir>` - the Kronos OHLCV forecaster behind the
/// residency EXECUTOR (scheduler + budgets + device lanes), so concurrency>1 and
/// device placement (CPU/iGPU/NPU) are measured through brain's real serving path.
/// One forecast per request (`artifact_unit` "forecast"); `input_artifacts` is the
/// context length in bars, so a prefill/decode sweep is `--ladder` over input size.
fn build_kronos(rest: &str, shape: ForecastShape) -> Result<Box<dyn PerfTarget>, String> {
    let (tokenizer, decoder) = rest
        .split_once(':')
        .ok_or("kronos target needs 'kronos:<tokenizer-dir>:<decoder-dir>'")?;
    if !std::path::Path::new(tokenizer).exists() {
        return Err(format!("kronos tokenizer dir not found: {tokenizer}"));
    }
    if !std::path::Path::new(decoder).exists() {
        return Err(format!("kronos decoder dir not found: {decoder}"));
    }
    let ForecastShape { horizon, samples } = shape;
    let exec = forecast_executor(catalog::resident_forecast::KronosResident::new(tokenizer, decoder));
    let info = vec![
        ("tokenizer".to_string(), serde_json::json!(tokenizer)),
        ("decoder".to_string(), serde_json::json!(decoder)),
        ("horizon".to_string(), serde_json::json!(horizon)),
        ("samples".to_string(), serde_json::json!(samples)),
        ("engine".to_string(), serde_json::json!("residency-executor")),
    ];
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, catalog::resident_forecast::KRONOS_MODEL, "forecast", "forecast", info, forecast_build(horizon, samples))))
}

/// `chronos2:<weights>` - the Chronos-2 universal forecaster behind the residency
/// executor (same measurement path as `kronos:`; `input_artifacts` = context length).
fn build_chronos2(path: &str, shape: ForecastShape) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(path).exists() {
        return Err(format!("chronos2 weights not found: {path}"));
    }
    let horizon = shape.horizon;
    let exec = forecast_executor(catalog::resident_forecast::Chronos2Resident::new(path));
    let info = vec![
        ("weights".to_string(), serde_json::json!(path)),
        ("horizon".to_string(), serde_json::json!(horizon)),
        ("engine".to_string(), serde_json::json!("residency-executor")),
    ];
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, catalog::resident_forecast::CHRONOS2_MODEL, "forecast", "forecast", info, forecast_build(horizon, 1))))
}

/// `fincast:<weights>` - the FinCast financial forecaster behind the residency
/// executor (same measurement path as `kronos:`; `input_artifacts` = context length).
fn build_fincast(path: &str, shape: ForecastShape) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(path).exists() {
        return Err(format!("fincast weights not found: {path}"));
    }
    let horizon = shape.horizon;
    let exec = forecast_executor(catalog::resident_forecast::FincastResident::new(path));
    let info = vec![
        ("weights".to_string(), serde_json::json!(path)),
        ("horizon".to_string(), serde_json::json!(horizon)),
        ("engine".to_string(), serde_json::json!("residency-executor")),
    ];
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, catalog::resident_forecast::FINCAST_MODEL, "forecast", "forecast", info, forecast_build(horizon, 1))))
}

/// `timesfm3:<weights>` - TimesFM-3 behind the residency executor (same
/// measurement path as `fincast:`; `input_artifacts` = context length).
fn build_timesfm3(path: &str, shape: ForecastShape) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(path).exists() {
        return Err(format!("timesfm3 weights not found: {path}"));
    }
    let horizon = shape.horizon;
    let exec = forecast_executor(catalog::resident_forecast::Timesfm3Resident::new(path));
    let info = vec![
        ("weights".to_string(), serde_json::json!(path)),
        ("horizon".to_string(), serde_json::json!(horizon)),
        ("engine".to_string(), serde_json::json!("residency-executor")),
    ];
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, catalog::resident_forecast::TIMESFM3_MODEL, "forecast", "forecast", info, forecast_build(horizon, 1))))
}

/// `flux2[:<W>x<H>x<steps>[:<precision>]]` - FLUX.2 Klein (klein-4b, weights from the
/// model store like the rest of the flux2 stack) behind the residency
/// EXECUTOR (scheduler + budgets + device lanes), running [`catalog::resident_flux2::Flux2Resident`]
/// - so concurrency measures brain's real scheduler, not a bare provider.
///
/// Streaming semantics: `flux2::Pipeline::generate` reports one `Progress` per
/// denoise step (message `"denoising"`, emitted at step START), plus
/// "encoding"/"decoding" bookkeeping callbacks. `ExecutorTarget::new_streaming`
/// timestamps exactly the denoising callbacks as artifacts, so
/// `artifact_unit = "denoise_step"`: TTFA = queue + prompt encode, each IAL gap
/// = one denoise step, and the final step + VAE decode land between the last
/// artifact and Done (inside e2e). All requests of one size share one resident
/// pipeline instance (the instance key is `{variant}:{w}x{h}:{nref}`), so
/// weights load once - put it in the warmup request.
fn build_flux2(rest: &str) -> Result<Box<dyn PerfTarget>, String> {
    // optional `:<precision>` tail - the DiT numeric tier the requests ask for.
    // int8 is the single-card configuration (weights ~4x smaller), so it is the
    // one a concurrency ladder can actually reach batch 8 on.
    let (rest, precision) = match rest.rsplit_once(':') {
        Some((head, p)) if flux2::Precision::from_name(p).is_ok() => (head, p.to_string()),
        _ => (rest, "fp32".to_string()),
    };
    let (w, h, steps) = if rest.is_empty() {
        (512u32, 512u32, 4u32)
    } else {
        let p: Vec<u32> = rest.split('x').map(|s| s.trim().parse().unwrap_or(0)).collect();
        if p.len() != 3 || p.contains(&0) {
            return Err(format!("bad flux2 spec {rest:?}, expected <W>x<H>x<steps>[:<precision>] (e.g. 512x512x4:int8)"));
        }
        (p[0], p[1], p[2])
    };
    if w % 16 != 0 || h % 16 != 0 {
        return Err(format!("flux2: width/height must be multiples of 16 (got {w}x{h})"));
    }
    // Fail before the run starts, naming what is missing - not at first activation.
    let resident = catalog::resident_flux2::Flux2Resident::from_store(&catalog::ServedStore::new(loader::model_dir::resolve(None)))
        .ok_or("flux2 target needs one FLUX.2 checkpoint (DiT, VAE, text encoder, tokenizer) in the model store: brain pull black-forest-labs/FLUX.2-klein-4B")?;
    // Budget ONLY the schedulable devices - same guard as `build_lfm` (its
    // ledger records a silent, order-of-magnitude llvmpipe regression from budgeting a GPU the
    // process could not see; the lane fell back to a software adapter and the
    // run masqueraded as a GPU number).
    let set = crate::compute_set();
    let mut budgets = residency::budget::Budgets::new();
    for (i, total) in crate::run_cli::query_gpu_mem() {
        if set.as_ref().map(|s| s.gpus.contains(&i)).unwrap_or(true) {
            budgets.set(residency::Device::Gpu(i), total, 2 << 30);
        }
    }
    if set.map(|s| s.cpu_enabled()).unwrap_or(true) {
        budgets.set(residency::Device::Cpu, crate::run_cli::query_ram_bytes(), 0);
    }
    let exec = residency::Executor::start(
        vec![std::sync::Arc::new(resident)],
        budgets,
        residency::Policy::default(),
    );
    let variant = "klein-4b";
    let cfg = flux2::Flux2Config::from_name(variant)?;
    let mut info = TargetInfo::new(&format!("flux2-{variant}"), "denoise_step");
    // The 4B MMDiT - the component a denoise step runs; TE/VAE cost sits in
    // TTFA/e2e, not in the per-step rate.
    info.params = Some(3_870_000_000);
    info.quant = Some(precision.clone());
    let info = info
        .with("width", w.into())
        .with("height", h.into())
        .with("steps", steps.into())
        .with("txt_len", (cfg.txt_len as u32).into())
        .with("precision", precision.clone().into())
        // What the instance batches into one denoise loop; `Executor::stats()`
        // reports the batch sizes actually reached.
        .with("max_batch", catalog::resident_flux2::DEFAULT_MAX_BATCH.into())
        .with("engine", "residency-executor".into());
    let build = Box::new(move |req: &perf::target::PerfRequest| {
        // Prompt values do not change the cost: text conditioning is padded to
        // the fixed txt_len. The per-request seed keeps noise deterministic.
        capability::Invocation::new()
            .set("prompt", serde_json::json!("a lighthouse on a rocky coast at sunset"))
            .set("width", serde_json::json!(w))
            .set("height", serde_json::json!(h))
            .set("steps", serde_json::json!(steps))
            .set("precision", serde_json::json!(precision))
            .set("seed", serde_json::json!(req.seed))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new_streaming(
        exec,
        flux2::caps::MODEL,
        "text2image",
        info,
        build,
        std::sync::Arc::new(|p: &capability::Progress| p.message == "denoising"),
    )))
}

/// `wan[:<frames>x<W>x<H>x<steps>]` - Wan2.1 text-to-video (t2v-1.3B, weights from
/// the model store like the rest of the wan stack) behind the residency
/// EXECUTOR (scheduler + budgets + device lanes), running
/// [`catalog::resident_wan::WanResident`].
///
/// Streaming semantics: `wan::pipeline::generate` reports one `Progress` per
/// denoise STEP (message `"denoise t=..."`), plus text-encode / transformer-load
/// / VAE-decode bookkeeping callbacks either side of the loop.
/// `ExecutorTarget::new_streaming` timestamps only the denoise callbacks as
/// artifacts, so `artifact_unit = "denoise_step"`: TTFA = queue + the umT5-XXL
/// text encode + (first request only) the transformer load, each IAL gap = one
/// step, and the VAE decode lands between the last artifact and Done.
///
/// A step is TWO transformer forwards at the default guidance, and requests at
/// one key denoise in turn rather than batching (`WanInstance::run_batch` says
/// why). The default size is therefore a smoke size: upstream's own defaults are
/// about an hour a request on a Tesla P40, which is not a latency ladder.
fn build_wan(rest: &str) -> Result<Box<dyn PerfTarget>, String> {
    let (frames, w, h, steps) = if rest.is_empty() {
        (9u32, 256u32, 256u32, 4u32)
    } else {
        let p: Vec<u32> = rest.split('x').map(|s| s.trim().parse().unwrap_or(0)).collect();
        if p.len() != 4 || p.contains(&0) {
            return Err(format!("bad wan spec {rest:?}, expected <frames>x<W>x<H>x<steps> (e.g. 9x256x256x4)"));
        }
        (p[0], p[1], p[2], p[3])
    };
    // The same two shape rules the CLI enforces, checked before the run starts:
    // the causal VAE gives the first frame a latent frame of its own, and the
    // (8, 8) spatial stride plus the (2, 2) patch needs a multiple of 16.
    if (frames - 1) % 4 != 0 {
        return Err(format!("wan: frames must be 1 + 4k (got {frames})"));
    }
    if w % 16 != 0 || h % 16 != 0 {
        return Err(format!("wan: width/height must be multiples of 16 (got {w}x{h})"));
    }
    // Fail before the run starts, naming what is missing - not at first activation.
    let root = loader::model_dir::resolve(None).ok_or("wan target needs a model store (--brain-data-dir)")?;
    let paths = wan::Paths::from_store(&root).map_err(|e| format!("wan target needs a Wan checkpoint in the model store: {e}"))?;
    let resident = catalog::resident_wan::WanResident::from_paths(wan::caps::MODEL.to_string(), paths);
    // Budget ONLY the schedulable devices - the same guard `build_flux2` carries.
    let set = crate::compute_set();
    let mut budgets = residency::budget::Budgets::new();
    for (i, total) in crate::run_cli::query_gpu_mem() {
        if set.as_ref().map(|s| s.gpus.contains(&i)).unwrap_or(true) {
            budgets.set(residency::Device::Gpu(i), total, 2 << 30);
        }
    }
    if set.map(|s| s.cpu_enabled()).unwrap_or(true) {
        budgets.set(residency::Device::Cpu, crate::run_cli::query_ram_bytes(), 0);
    }
    let exec = residency::Executor::start(vec![std::sync::Arc::new(resident)], budgets, residency::Policy::default());
    let variant = "t2v-1.3B";
    let cfg = wan::caps::config_from_name(variant)?;
    let tokens = cfg
        .token_count(frames as usize, w as usize, h as usize)
        .ok_or_else(|| format!("wan: {frames} frames at {w}x{h} has no latent shape"))?;
    let mut info = TargetInfo::new(&format!("wan-{variant}"), "denoise_step");
    // The transformer alone - the component a denoise step runs. The umT5-XXL
    // encoder (5.68 B) and the VAE sit in TTFA/e2e, not in the per-step rate.
    info.params = Some(1_300_000_000);
    info.quant = Some("fp32".to_string());
    let info = info
        .with("frames", frames.into())
        .with("width", w.into())
        .with("height", h.into())
        .with("steps", steps.into())
        .with("tokens", (tokens as u64).into())
        .with("text_len", (cfg.text_len as u32).into())
        .with("engine", "residency-executor".into());
    let build = Box::new(move |req: &perf::target::PerfRequest| {
        // Prompt values do not change the cost: text conditioning is padded to
        // the fixed text_len. The per-request seed keeps noise deterministic.
        capability::Invocation::new()
            .set("prompt", serde_json::json!("a lighthouse on a rocky coast at sunset"))
            .set("frames", serde_json::json!(frames))
            .set("width", serde_json::json!(w))
            .set("height", serde_json::json!(h))
            .set("steps", serde_json::json!(steps))
            .set("seed", serde_json::json!(req.seed))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new_streaming(
        exec,
        wan::caps::MODEL,
        "t2v",
        info,
        build,
        std::sync::Arc::new(|p: &capability::Progress| p.message.starts_with("denoise")),
    )))
}

/// `ltxv:<frames>x<W>x<H>x<steps>` - LTX-2.5 text-to-video (unit:
/// `denoise_step`), `build_wan`'s exact pattern adapted to ltxv's own shape
/// rules (causal VAE: `frames = 1 + 8k`, stride-32 spatial, not wan's
/// stride-16). Needs the LTX-2.5 VAE in the model store (the one mandatory
/// weight role); an `@real` suffix switches the measured config from the
/// fast `tiny` (random weights, this target's default) to the real
/// `ltx25_22b` int8 checkpoint, which the store must then hold too.
///
/// Defaulting to `tiny` rather than the real config is a deliberate choice,
/// not an oversight: Phase 8's own `ltxv_bench streamed` profiling measured
/// the real 22B checkpoint's `forward_q_streamed` at MINUTES for a SINGLE
/// denoise step (extrapolated from a 2/4-layer real-GGUF probe to the real
/// 48 - see this crate's roadmap ledger for the full attribution), because
/// every block's weights are re-read and re-quantized from the GGUF on
/// every forward call. A routine `brain perf run`/gate invocation must
/// finish in a reasonable time, so it exercises the real GPU kernel path
/// (the same `self_attn_and_text_ca`/`attention`/`attn_scores_kt`/
/// `matmul_reg3` selector this phase's optimization pass touched) without
/// paying that architectural I/O cost every run. The real config stays
/// reachable - `ltxv:...@real` switches this target to it - for a
/// deliberate, separately-scheduled measurement, never a default one.
fn build_ltxv(rest: &str) -> Result<Box<dyn PerfTarget>, String> {
    let (rest, real) = match rest.strip_suffix("@real") {
        Some(r) => (r.trim_end_matches(':'), true),
        None => (rest, false),
    };
    let (frames, w, h, steps) = if rest.is_empty() {
        (9u32, 64u32, 64u32, 4u32)
    } else {
        let p: Vec<u32> = rest.split('x').map(|s| s.trim().parse().unwrap_or(0)).collect();
        if p.len() != 4 || p.contains(&0) {
            return Err(format!("bad ltxv spec {rest:?}, expected <frames>x<W>x<H>x<steps> (e.g. 9x64x64x4)"));
        }
        (p[0], p[1], p[2], p[3])
    };
    // The two shape rules `ltxv::caps::gen_params_from`/`generate` enforce,
    // checked before the run starts: the causal VAE gives the first frame a
    // latent frame of its own (frames = 1 + 8k), and the (32, 32) spatial
    // stride needs a multiple of 32.
    if (frames - 1) % 8 != 0 {
        return Err(format!("ltxv: frames must be 1 + 8k (got {frames})"));
    }
    if w % 32 != 0 || h % 32 != 0 {
        return Err(format!("ltxv: width/height must be multiples of 32 (got {w}x{h})"));
    }
    // Fail before the run starts, naming what is missing - not at first activation.
    let resident = catalog::resident_ltxv::LtxvResident::from_store(&catalog::ServedStore::new(loader::model_dir::resolve(None))).ok_or("ltxv target needs an LTX-2.5 VAE in the model store")?;
    if real && !resident.has_real_dit() {
        return Err("ltxv@real needs the real LTX-2.5 DiT in the model store".into());
    }
    let dit_config = if real { "ltx25_22b" } else { "tiny" };
    // Budget ONLY the schedulable devices - the same guard `build_wan` carries.
    let set = crate::compute_set();
    let mut budgets = residency::budget::Budgets::new();
    for (i, total) in crate::run_cli::query_gpu_mem() {
        if set.as_ref().map(|s| s.gpus.contains(&i)).unwrap_or(true) {
            budgets.set(residency::Device::Gpu(i), total, 2 << 30);
        }
    }
    if set.map(|s| s.cpu_enabled()).unwrap_or(true) {
        budgets.set(residency::Device::Cpu, crate::run_cli::query_ram_bytes(), 0);
    }
    let exec = residency::Executor::start(vec![std::sync::Arc::new(resident)], budgets, residency::Policy::default());
    let mut info = TargetInfo::new(&format!("ltxv-{dit_config}"), "denoise_step");
    info.params = Some(if dit_config == "ltx25_22b" { 22_000_000_000 } else { 0 });
    info.quant = Some(if dit_config == "ltx25_22b" { "int8".to_string() } else { "fp32".to_string() });
    let info = info
        .with("frames", frames.into())
        .with("width", w.into())
        .with("height", h.into())
        .with("steps", steps.into())
        .with("dit_config", dit_config.into())
        .with("engine", "residency-executor".into());
    let build = Box::new(move |req: &perf::target::PerfRequest| {
        // Prompt values do not change the cost: there is no real tokenizer
        // in this milestone's stub-context path (`tiny`), and the real
        // Gemma-4 path is not requested here. The per-request seed keeps
        // noise deterministic.
        capability::Invocation::new()
            .set("prompt", serde_json::json!("a lighthouse on a rocky coast at sunset"))
            .set("frames", serde_json::json!(frames))
            .set("width", serde_json::json!(w))
            .set("height", serde_json::json!(h))
            .set("steps", serde_json::json!(steps))
            .set("dit_config", serde_json::json!(dit_config))
            .set("seed", serde_json::json!(req.seed))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new_streaming(
        exec,
        ltxv::caps::MODEL,
        "t2v",
        info,
        build,
        std::sync::Arc::new(|p: &capability::Progress| p.message.starts_with("denoise")),
    )))
}

/// A deterministic, non-degenerate synthetic RGB image: a diagonal gradient
/// plus a per-pixel pseudo-random speckle (an LCG seeded from the pixel
/// index, so it's reproducible without pulling in `data::rng` here). Real
/// enough that a model's forward pass sees varied, non-constant input
/// (constant input can hide a broadcast bug or trivially fold in a kernel),
/// while costing nothing to generate and needing no file on disk - exactly
/// what "random weights is fine" already licenses for the checkpoint side of
/// this suite, extended to the input side for the vision targets that have
/// no natural synthetic-shape target the way `qwen-synth:` does.
fn synth_image_blob(w: u32, h: u32) -> capability::Blob {
    let mut hwc = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let mut lcg = (y as u64 * 1_000_003 + x as u64).wrapping_mul(2_654_435_761);
            for c in 0..3u32 {
                lcg = lcg.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let speckle = ((lcg >> 33) as u32 % 32) as f32 / 255.0;
                let gradient = ((x + y + c) % (w.max(h).max(1))) as f32 / (w.max(h).max(1) as f32);
                hwc.push((gradient + speckle).min(1.0));
            }
        }
    }
    capability::blob::image_blob(&hwc, w, h, 3)
}

/// A deterministic synthetic mono waveform at 16 kHz: a few summed sine
/// tones (never pure silence, which some VAD/energy-gated front ends treat
/// as "nothing to transcribe" and short-circuit, which would measure the
/// short-circuit path rather than the model). `secs` real-time -> exactly
/// `secs * 16000` samples.
fn synth_audio_blob(secs: f32) -> capability::Blob {
    let n = (secs.max(0.1) * 16_000.0) as usize;
    let pcm: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            0.2 * (2.0 * std::f32::consts::PI * 220.0 * t).sin() + 0.1 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
        })
        .collect();
    let bytes: Vec<u8> = pcm.iter().flat_map(|f| f.to_le_bytes()).collect();
    capability::Blob::new(capability::Media::Audio, bytes).with_meta(serde_json::json!({"sample_rate": 16000}))
}

/// `gpt:<weights>` - the dense char-level GPT baseline behind the residency
/// executor (unit: token). `--input`/`--output` control prompt length and
/// generated length, same shape as every LLM target in this file.
fn build_gpt(weights: &str) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(weights).exists() {
        return Err(format!("gpt weights not found: {weights}"));
    }
    // Direct constructor -- never the set_var+from_env round-trip: the process
    // environment is a stringly-typed channel with no compile-time link to the
    // reader, and exactly that pattern shipped the face/upscale/clip perf
    // targets dead on arrival (wrong var names, unfixable by the type system).
    let resident = catalog::resident_llm::GptResident::from_card(weights, &checkpoint::st::ModelCard::new("brain/gpt", "gpt"), None);
    let exec = forecast_executor(resident);
    let info = vec![("weights".to_string(), serde_json::json!(weights)), ("engine".to_string(), serde_json::json!("residency-executor"))];
    let build = Box::new(|req: &perf::target::PerfRequest| {
        capability::Invocation::new()
            .set("prompt", serde_json::json!("word ".repeat(req.input_artifacts)))
            .set("max_new", serde_json::json!(req.output_artifacts))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, "brain/gpt", "generate", "token", info, build)))
}

/// `glm:<weights>` - the GLM-5.2-shaped decoder (MLA + sigmoid-gated MoE)
/// behind the residency executor (unit: token).
fn build_glm(weights: &str) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(weights).exists() {
        return Err(format!("glm weights not found: {weights}"));
    }
    let resident = catalog::resident_llm::GlmResident::from_card(weights, &checkpoint::st::ModelCard::new("brain/glm", "glm"), None);
    let exec = forecast_executor(resident);
    let info = vec![("weights".to_string(), serde_json::json!(weights)), ("engine".to_string(), serde_json::json!("residency-executor"))];
    let build = Box::new(|req: &perf::target::PerfRequest| {
        capability::Invocation::new()
            .set("prompt", serde_json::json!("word ".repeat(req.input_artifacts)))
            .set("max_new", serde_json::json!(req.output_artifacts))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, "brain/glm", "generate", "token", info, build)))
}

/// `qwen35-stream:<checkpoint-dir>:<tokenizer.json>` - Qwen3.8-27B's real
/// streaming decode path (`crate::stream::generate`, via `qwen35::caps::
/// Qwen35Provider`'s `streaming=true` action), measured through
/// `perf::targets::CapabilityTarget` rather than the `*Resident`/
/// `ExecutorTarget` pattern every other LLM target above uses (`build_glm`,
/// `build_gpt`, `build_qwen`, ...).
///
/// This is a deliberate departure from that convention, not an oversight.
/// Every `ExecutorTarget` target wraps a `residency::ResidentModel` that
/// builds ONE resident engine instance and reuses it across requests -
/// `catalog::resident_qwen35::Qwen35Resident` exists and mirrors `build_glm`'s
/// own pattern exactly, but it is built on `qwen35::serve::Engine`, which
/// (like every other `Qwen35::new_*` constructor) needs EVERY layer's
/// weights resolved into one host `HashMap` before building anything -
/// `crate::stream`'s own module doc: "impossible at this config's real 27B
/// size on a constrained machine" (no discrete GPU, ~18 GiB usable RAM,
/// ~24.4 GB even fully int8 per this milestone's own measured per-layer
/// byte profile). `crate::stream::generate` is the ONLY path that can run
/// this model's real checkpoint on this box at all, and it deliberately has
/// NO persistent resident instance to hold in the first place (`stream.rs`'s
/// own module doc, design decision 1: no persistent state across calls, a
/// fresh streaming pass every time) - there is nothing for a
/// `ResidentModel`/`Executor` to keep warm between requests. `qwen35::
/// caps::Qwen35Provider` already exposes this path as a plain
/// `capability::Provider` action, which is exactly the seam
/// `CapabilityTarget` exists for ("a model that implements the seam becomes
/// benchmarkable with zero new benchmark code" - `perf::targets`' own module
/// doc) - forcing this through `ExecutorTarget` instead would mean inventing
/// a `ResidentModel` around an engine that structurally cannot stay
/// resident, for no benefit `CapabilityTarget` does not already give for
/// free. The cost: `CapabilityTarget` has no independent correctness gate
/// (its own doc - a `Provider` reached this way has exactly one code path,
/// so a two-run comparison would check an optimisation against itself), so
/// this target's artifacts stay honestly `correctness: not_checked()`.
///
/// One real caveat this target inherits, unmodified, from `crate::stream`:
/// every request re-streams every one of the 64 real layers' weights from
/// disk (`crate::stream::LOOKAHEAD`'s own doc has the measured per-pass
/// cost), so `--output`/`max_new` must stay very small - this milestone's
/// own baseline run uses `max_new=1`. The prompt is a fixed short real
/// string, not sized off `--input`: `crate::stream::generate` takes a real
/// prompt string tokenized by a real tokenizer, not a synthetic token-id
/// count the way `PagedLlmTarget`'s targets do, so `input_artifacts` is
/// recorded for accounting but does not change what is actually sent.
fn build_qwen35_stream(rest: &str) -> Result<Box<dyn PerfTarget>, String> {
    let (dir, tokenizer) = rest
        .rsplit_once(':')
        .ok_or("qwen35-stream target needs 'qwen35-stream:<checkpoint-dir>:<tokenizer.json>'")?;
    if !std::path::Path::new(dir).is_dir() {
        return Err(format!(
            "qwen35-stream: checkpoint directory not found: {dir} (expected layers-N.safetensors + outside.safetensors)"
        ));
    }
    if !std::path::Path::new(tokenizer).exists() {
        return Err(format!("qwen35-stream: tokenizer not found: {tokenizer}"));
    }
    let provider: std::sync::Arc<dyn capability::Provider> = std::sync::Arc::new(qwen35::caps::Qwen35Provider::new());
    let dir = dir.to_string();
    let tokenizer = tokenizer.to_string();
    let build = Box::new(move |req: &perf::target::PerfRequest| {
        capability::Invocation::new()
            .set("streaming", serde_json::json!(true))
            .set("weights", serde_json::json!(dir))
            .set("tokenizer", serde_json::json!(tokenizer))
            .set("prompt", serde_json::json!("The capital of France is"))
            .set("max_new", serde_json::json!(req.output_artifacts.max(1)))
            .set("temp", serde_json::json!(0.0))
    });
    Ok(Box::new(perf::targets::CapabilityTarget::new(provider, "generate", "token", build)))
}

/// `yolo:<weights>` - YOLOv8-style detection behind the residency executor
/// (unit: frame). One 640x640 synthetic image per request, matching the
/// model's native training resolution.
fn build_yolo(weights: &str) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(weights).exists() {
        return Err(format!("yolo weights not found: {weights}"));
    }
    let resident = catalog::resident_yolo::YoloResident::from_card(weights, &checkpoint::st::ModelCard::new("brain/yolov8", "yolo"), None);
    let exec = forecast_executor(resident);
    let info = vec![("weights".to_string(), serde_json::json!(weights)), ("engine".to_string(), serde_json::json!("residency-executor"))];
    let build = Box::new(|_req: &perf::target::PerfRequest| {
        capability::Invocation::new().blob("image", synth_image_blob(640, 640))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, "brain/yolov8", "detect", "frame", info, build)))
}

/// `depth:<weights>` - ZipDepth monocular depth behind the residency
/// executor (unit: frame). The checkpoint's native input (0 = auto-detect,
/// typically 384) is left at its default rather than forced, so the target
/// measures what `brain depth` actually serves.
fn build_depth(weights: &str) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(weights).exists() {
        return Err(format!("depth weights not found: {weights}"));
    }
    let resident = catalog::resident_depth::DepthResident::from_card(weights, &checkpoint::st::ModelCard::new("brain/zipdepth", "depth"), None);
    let exec = forecast_executor(resident);
    let info = vec![("weights".to_string(), serde_json::json!(weights)), ("engine".to_string(), serde_json::json!("residency-executor"))];
    let build =
        Box::new(|_req: &perf::target::PerfRequest| capability::Invocation::new().blob("image", synth_image_blob(384, 384)));
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, "brain/zipdepth", "infer", "frame", info, build)))
}

/// `sam2:<weights-dir>[:tiny|large]` - SAM 2.1 promptable segmentation behind
/// the residency executor (unit: mask). One centred point prompt per
/// request - a degenerate zero-prompt call is a valid API call but not a
/// representative one.
fn build_sam2(rest: &str) -> Result<Box<dyn PerfTarget>, String> {
    let (dir, variant) = rest.split_once(':').unwrap_or((rest, "tiny"));
    if !std::path::Path::new(dir).exists() {
        return Err(format!("sam2 weights dir not found: {dir}"));
    }
    sam2::caps::variant_config(variant)?;
    let resident = catalog::resident_sam2::Sam2Resident::new(dir, variant).ok_or_else(|| format!("sam2: checkpoint {dir} did not resolve"))?;
    let exec = forecast_executor(resident);
    let info = vec![
        ("weights".to_string(), serde_json::json!(dir)),
        ("variant".to_string(), serde_json::json!(variant)),
        ("engine".to_string(), serde_json::json!("residency-executor")),
    ];
    let variant = variant.to_string();
    let build = Box::new(move |_req: &perf::target::PerfRequest| {
        capability::Invocation::new()
            .blob("image", synth_image_blob(1024, 1024))
            .set("variant", serde_json::json!(variant))
            .set("points", serde_json::json!("512,512"))
            .set("labels", serde_json::json!("1"))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, sam2::caps::MODEL, "segment", "mask", info, build)))
}

/// `clip:<checkpoint-root>` - the EVA-CLIP-L/336 image tower behind the
/// residency executor (unit: embedding). The root is the SDXL-layout dir
/// `ClipResident` serves from (`tokenizer[_2]/`, `text_encoder[_2]/`, plus
/// the EVA release file for `embed_image`) - the SAME directory `brain
/// serve` resolves for the `clip.towers` role, because this target measures
/// that resident.
/// Text towers exist on the same resident but need a real tokenizer to
/// exercise honestly; `embed_image` needs only a pixel grid.
fn build_clip(dir: &str) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(dir).exists() {
        return Err(format!("clip checkpoint root not found: {dir}"));
    }
    let eva = std::path::Path::new(dir).join(clip::caps::EVA_FILE);
    if !eva.exists() {
        return Err(format!("clip: {} not found under {dir} (embed_image needs the EVA-CLIP-L/336 release file)", clip::caps::EVA_FILE));
    }
    let resident = catalog::resident_clip::ClipResident::new(dir)
        .ok_or_else(|| format!("clip: {dir} holds neither tokenizer/ nor tokenizer_2/"))?;
    let exec = forecast_executor(resident);
    let info = vec![("weights".to_string(), serde_json::json!(dir)), ("engine".to_string(), serde_json::json!("residency-executor"))];
    let build = Box::new(|_req: &perf::target::PerfRequest| {
        capability::Invocation::new().blob("image", synth_image_blob(336, 336))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, clip::caps::MODEL, "embed_image", "embedding", info, build)))
}

/// `scrfd:<weights-dir>` - SCRFD detection behind the residency executor
/// (unit: image). A generic synthetic image exercises the real served path:
/// it will not *contain* a face, but it measures the same dispatch sequence a
/// real one takes - the letterbox, the 58-conv backbone, the PAFPN and all
/// three heads run regardless of what is in the picture.
fn build_scrfd(dir: &str) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(dir).exists() {
        return Err(format!("scrfd weights dir not found: {dir}"));
    }
    let resident = catalog::resident_scrfd::ScrfdResident::new(dir)
        .ok_or_else(|| format!("scrfd: {dir} does not hold the released scrfd_10g_bnkps.onnx"))?;
    let exec = forecast_executor(resident);
    let info = vec![("weights".to_string(), serde_json::json!(dir)), ("engine".to_string(), serde_json::json!("residency-executor"))];
    let build = Box::new(|_req: &perf::target::PerfRequest| {
        capability::Invocation::new().blob("image", synth_image_blob(640, 480))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, scrfd::caps::MODEL, "detect", "image", info, build)))
}

/// `arcface:<weights-dir>` - ArcFace identity embedding behind the residency
/// executor (unit: embedding). `align=true` (the default) runs the full
/// detect + align + embed chain on a whole image, so this measures the served
/// path including the detection step it depends on.
fn build_arcface(dir: &str) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(dir).exists() {
        return Err(format!("arcface weights dir not found: {dir}"));
    }
    let resident = catalog::resident_arcface::ArcFaceResident::new(dir)
        .ok_or_else(|| format!("arcface: {dir} does not hold the released glintr100.onnx"))?;
    let exec = forecast_executor(resident);
    let info = vec![("weights".to_string(), serde_json::json!(dir)), ("engine".to_string(), serde_json::json!("residency-executor"))];
    let build = Box::new(|_req: &perf::target::PerfRequest| {
        capability::Invocation::new().blob("image", synth_image_blob(640, 480))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, arcface::caps::MODEL, "embed", "embedding", info, build)))
}

/// `tts:<weights-dir>:<hf-ckpt-dir>` - Qwen3-TTS speaker-free synthesis
/// behind the residency executor (unit: audio_chunk, streaming). `--output`
/// caps generated codec frames via `max_frames`.
fn build_tts(rest: &str) -> Result<Box<dyn PerfTarget>, String> {
    let (weights_dir, ckpt_dir) = rest.split_once(':').ok_or("tts target needs 'tts:<weights-dir>:<hf-ckpt-dir>'")?;
    if !std::path::Path::new(weights_dir).exists() {
        return Err(format!("tts weights dir not found: {weights_dir}"));
    }
    let resident = catalog::resident_tts::TtsResident::new(weights_dir, ckpt_dir);
    let exec = forecast_executor(resident);
    let info = TargetInfo::new("tts", "audio_chunk").with("weights", weights_dir.into()).with("engine", "residency-executor".into());
    let build = Box::new(|req: &perf::target::PerfRequest| {
        capability::Invocation::new()
            .set("text", serde_json::json!("word ".repeat(req.input_artifacts)))
            .set("max_frames", serde_json::json!(req.output_artifacts))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new_streaming(
        exec,
        qwen3tts::caps::MODEL,
        "speak",
        info,
        build,
        std::sync::Arc::new(|p: &capability::Progress| p.delta.is_some()),
    )))
}

/// `zimage[:<W>x<H>x<steps>]` - Z-Image (Tongyi S3-DiT) text-to-image behind
/// the residency executor (unit: denoise_step). Mirrors `build_flux2`
/// exactly; large (13-24 GiB VRAM), so check the memory-safety protocol
/// before running on a unified-memory box.
fn build_zimage(rest: &str) -> Result<Box<dyn PerfTarget>, String> {
    let (w, h, steps) = if rest.is_empty() {
        (512u32, 512u32, 4u32)
    } else {
        let p: Vec<u32> = rest.split('x').map(|s| s.trim().parse().unwrap_or(0)).collect();
        if p.len() != 3 || p.contains(&0) {
            return Err(format!("bad zimage spec {rest:?}, expected <W>x<H>x<steps> (e.g. 512x512x20)"));
        }
        (p[0], p[1], p[2])
    };
    let resident = catalog::resident_zimage::ZImageResident::from_store(&catalog::ServedStore::new(loader::model_dir::resolve(None)))
        .ok_or("zimage target needs one Z-Image checkpoint (DiT, VAE, text encoder, tokenizer) in the model store: brain pull Tongyi-MAI/Z-Image-Turbo")?;
    let exec = forecast_executor(resident);
    let info = TargetInfo::new("zimage", "denoise_step")
        .with("width", w.into())
        .with("height", h.into())
        .with("steps", steps.into())
        .with("engine", "residency-executor".into());
    let build = Box::new(move |req: &perf::target::PerfRequest| {
        capability::Invocation::new()
            .set("prompt", serde_json::json!("a lighthouse on a rocky coast at sunset"))
            .set("width", serde_json::json!(w))
            .set("height", serde_json::json!(h))
            .set("steps", serde_json::json!(steps))
            .set("seed", serde_json::json!(req.seed))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new_streaming(
        exec,
        s3dit::caps::MODEL,
        "text2image",
        info,
        build,
        std::sync::Arc::new(|p: &capability::Progress| p.message == "denoising"),
    )))
}

/// `upscale:<weights>` - Real-ESRGAN RRDBNet super-resolution behind the
/// residency executor (unit: image). No batching (activation-dominated -
/// `resident_upscale.rs`'s own doc explains why); one 256x256 input tile.
fn build_upscale(weights: &str) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(weights).exists() {
        return Err(format!("upscale weights not found: {weights}"));
    }
    let resident = catalog::resident_upscale::UpscaleResident::new(weights).ok_or_else(|| format!("upscale: {weights} did not resolve"))?;
    let exec = forecast_executor(resident);
    let info = vec![("weights".to_string(), serde_json::json!(weights)), ("engine".to_string(), serde_json::json!("residency-executor"))];
    let build = Box::new(|_req: &perf::target::PerfRequest| {
        capability::Invocation::new().blob("image", synth_image_blob(256, 256))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, rrdbnet::caps::MODEL, "upscale", "image", info, build)))
}

/// `restore:<weights>` - CodeFormer blind face restoration behind the
/// residency executor (unit: image). Fixed 512x512 graph.
fn build_restore(weights: &str) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(weights).exists() {
        return Err(format!("restore weights not found: {weights}"));
    }
    let resident = catalog::resident_restore::RestoreResident::new(weights).ok_or_else(|| format!("restore: {weights} did not resolve to a CodeFormer checkpoint"))?;
    let exec = forecast_executor(resident);
    let info = vec![("weights".to_string(), serde_json::json!(weights)), ("engine".to_string(), serde_json::json!("residency-executor"))];
    let build = Box::new(|_req: &perf::target::PerfRequest| {
        capability::Invocation::new().blob("image", synth_image_blob(512, 512)).set("w", serde_json::json!(0.5))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, codeformer::caps::MODEL, "restore_face", "image", info, build)))
}

/// `vqgan:<weights>` - the CodeFormer VQ autoencoder's encode half behind the
/// residency executor (unit: image). Fixed 512x512 graph (the released
/// checkpoints' training resolution).
fn build_vqgan(weights: &str) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(weights).exists() {
        return Err(format!("vqgan weights not found: {weights}"));
    }
    let resident = catalog::resident_restore::VqganResident::new(weights).ok_or_else(|| format!("vqgan: {weights} did not resolve to a VQGAN checkpoint"))?;
    let exec = forecast_executor(resident);
    let info = vec![("weights".to_string(), serde_json::json!(weights)), ("engine".to_string(), serde_json::json!("residency-executor"))];
    let build = Box::new(|_req: &perf::target::PerfRequest| {
        capability::Invocation::new().blob("image", synth_image_blob(512, 512))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new(exec, vqgan::caps::MODEL, "encode", "image", info, build)))
}

/// `nemotron:<checkpoint-dir>` - FastConformer streaming ASR behind the
/// residency executor (unit: transcript_token - deliberately NOT "token":
/// ranking ASR tokens against LLM tokens is exactly the meaningless
/// cross-unit comparison the report's `artifact_unit` guard exists to
/// prevent). `--input` controls synthetic audio length in whole seconds.
fn build_nemotron(dir: &str) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(dir).exists() {
        return Err(format!("nemotron checkpoint dir not found: {dir}"));
    }
    let resident = catalog::resident_asr::NemotronResident::new(dir);
    let exec = forecast_executor(resident);
    let info =
        TargetInfo::new("nemotron", "transcript_token").with("weights", dir.into()).with("engine", "residency-executor".into());
    let build = Box::new(|req: &perf::target::PerfRequest| {
        capability::Invocation::new().blob("audio", synth_audio_blob(req.input_artifacts.max(1) as f32))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new_streaming(
        exec,
        nemotronasr::caps::MODEL,
        "transcribe",
        info,
        build,
        std::sync::Arc::new(|p: &capability::Progress| p.delta.is_some()),
    )))
}

/// `qwen-asr:<checkpoint-dir>` - the Whisper-style-encoder + Qwen3 decoder
/// offline ASR behind the residency executor (unit: transcript_token, same
/// reasoning as `build_nemotron`).
fn build_qwen_asr(dir: &str) -> Result<Box<dyn PerfTarget>, String> {
    if !std::path::Path::new(dir).exists() {
        return Err(format!("qwen-asr checkpoint dir not found: {dir}"));
    }
    let resident = catalog::resident_asr::QwenAsrResident::new(dir);
    let exec = forecast_executor(resident);
    let info =
        TargetInfo::new("qwen-asr", "transcript_token").with("weights", dir.into()).with("engine", "residency-executor".into());
    let build = Box::new(|req: &perf::target::PerfRequest| {
        capability::Invocation::new().blob("audio", synth_audio_blob(req.input_artifacts.max(1) as f32))
    });
    Ok(Box::new(perf::targets::ExecutorTarget::new_streaming(
        exec,
        qwen3asr::caps::MODEL,
        "transcribe",
        info,
        build,
        std::sync::Arc::new(|p: &capability::Progress| p.delta.is_some()),
    )))
}

/// Split the optional trailing target-spec flag `:kvf32` (fp32 KV, opt OUT
/// of int8 KV, which perf targets default to ON - matching
/// `resident_llm.rs::QwenResident::kv_int8`'s serving default, so perf
/// numbers stay representative of what actually ships). The weight tier is
/// not a spec flag: it is `--weight-format`, else what `brain serve` picks.
pub(crate) fn spec_flags(spec: &str) -> (&str, bool) {
    match spec.strip_suffix(":kvf32") {
        Some(rest) => (rest, true),
        None => (spec, false),
    }
}

/// A weight policy as an artifact records it: `fp32`, `bf16`, `f16`, `int8` for one tier, the
/// `--weight-format` spelling for a per-leaf policy.
pub(crate) fn weight_label(tiers: &model::ops::TierPolicy) -> String {
    match (tiers.rule_count(), tiers.default_dtype()) {
        (0, qwen3::Dtype::F32) => "fp32".into(),
        (0, qwen3::Dtype::I8) => "int8".into(),
        (0, other) => other.name().into(),
        _ => tiers.describe(),
    }
}

/// [`weight_label`] of what an engine built at `tiers` holds: a uniform tier as it landed (the device may widen
/// it), a per-leaf policy as asked.
fn landed_label(eng: &qwen3::serve::Engine, tiers: &model::ops::TierPolicy) -> String {
    if tiers.rule_count() == 0 {
        weight_label(&model::ops::TierPolicy::uniform(eng.weights_tier()))
    } else {
        weight_label(tiers)
    }
}

/// The int8-KV boundary policy (D2), in ONE place: `:kvf32` is an explicit
/// opt-out (nothing to degrade); absent that, int8 is the default and this
/// degrades loudly on a shape it cannot support rather than hitting
/// `from_map_with_gpu`'s hard assert -- see `qwen3::serve::kv_int8_supported`'s
/// doc comment. Shared by every perf target builder so the same shape always
/// gets the same answer, and the degrade warning is worded once.
pub(crate) fn resolve_kv_int8(cfg: &qwen3::QwenConfig, kv_fp32_requested: bool, target_desc: &str) -> bool {
    let kv_int8 = !kv_fp32_requested && qwen3::serve::kv_int8_supported(cfg);
    if !kv_fp32_requested && !kv_int8 {
        eprintln!("perf: {target_desc}: int8 KV requested (the default) but head_dim={} is not a multiple of 4; falling back to fp32 KV", cfg.head_dim);
    }
    kv_int8
}

/// Build the serving engine on **randomly initialised weights** of a given
/// shape: `qwen-synth:<layers>x<d_model>x<heads>[x<vocab>[x<head_dim>[x<n_kv_heads>]]]`.
///
/// Weight *values* do not affect execution cost - the same kernels, KV traffic,
/// batching and memory pressure occur whatever the numbers are - so this
/// measures the real engine without needing a checkpoint on the machine. It is
/// the right tool for hardware and configuration comparison, and the wrong tool
/// for anything about output quality: generated tokens are meaningless, so the
/// artifact records `weights: "random"` and no correctness gate can pass on it.
///
/// Shares `SynthSpec::parse`/`config`/`build_engine` with every other synth
/// caller (`startup`/`cancel`/`kvcache`/`faults`/`http:qwen-synth:`) rather
/// than a second, independent copy of the shape-to-config arithmetic
/// (a registration/derivation split across N call
/// sites is a defect waiting for its turn - this WAS two copies until now,
/// and the derived `head_dim`/`n_kv_heads` silently did not match real
/// Qwen3-0.6B's, understating both the memory win and the append kernel's
/// cost at the shape that mattered).
fn build_qwen_synth(shape: &str, workload: &str, input_override: Option<usize>, output_override: Option<usize>, weight_format: Option<&model::ops::TierPolicy>) -> Result<Box<dyn PerfTarget>, String> {
    let spec = SynthSpec::parse(shape, workload, input_override, output_override, weight_format)?;
    let (cfg, weights) = spec.build_weights();
    let params: usize = cfg.param_list().iter().map(|(_, n)| n).sum();
    eprintln!(
        "perf: synthetic qwen L{} D{} H{} (kv {}, head_dim {}) vocab {} - {:.1}M params, random weights",
        spec.n_layers,
        spec.d_model,
        spec.n_heads,
        spec.n_kv_heads,
        spec.head_dim,
        spec.vocab,
        params as f64 / 1e6
    );

    let eng = spec.build_engine(cfg, &weights);
    let info = TargetInfo::new("qwen-synth", "token")
        .with("shape", spec.shape().into())
        .with("params", params.into())
        .with("weights", "random".into())
        .with("block_size", spec.block_size.into())
        .with("max_batch", spec.max_batch.into())
        // Reported explicitly (not just implied by `shape`), so an artifact
        // never silently implies it ran a different model's KV geometry.
        .with("head_dim", spec.head_dim.into())
        .with("n_kv_heads", spec.n_kv_heads.into())
        // What actually ran: an explicit `:kvf32` is honoured exactly, but the
        // DEFAULT is capability-gated (see resolve_kv_int8) just like
        // weights_dtype below.
        .with("kv_dtype", if eng.kv_int8() { "int8" } else { "fp32" }.into())
        // What actually ran: the tier request is capability-gated in the engine.
        .with("weights_dtype", landed_label(&eng, &spec.tiers).into());
    let sched = qwen3::serve::Scheduler::new(eng, spec.max_batch as usize);
    Ok(Box::new(perf::targets::PagedLlmTarget::new(sched, info, Vec::new(), spec.vocab)))
}

/// KV-pool geometry for a workload: `(block_size, max_batch, num_blocks,
/// blocks_per_seq, max_prefill)`. Sized so *admission*, not allocation failure,
/// is what limits concurrency.
///
/// `input_override`/`output_override` MUST be the same `--input`/`--output`
/// values `Options` carries (`crate::scenarios::workload_for` applies them to
/// the actual request stream) - this was previously sized from the workload
/// PRESET's own shape unconditionally, so `--workload prefill_heavy --input
/// 256` (a deliberately small override) still allocated a pool for
/// `prefill_heavy`'s full 32768-token preset: a real ~64 GiB single
/// allocation on this box (rejected by the allocator, not silently wrong -
/// but the box has no discrete GPU and 30 GiB total RAM, so this was one
/// workload name away from a genuine OOM). The pool must be sized from what
/// the run will ACTUALLY request, not from a name that happens to share a
/// preset with a much larger one.
fn pool_for(workload: &str, input_override: Option<usize>, output_override: Option<usize>, max_batch: Option<u32>) -> Result<(u32, u32, u32, u32, u32), String> {
    let w = perf::workload::standard(workload, perf::Arrival::Saturated, 1, 0)
        .ok_or_else(|| format!("unknown workload {workload:?}"))?;
    let r = &w.requests()[0];
    // Floored at PagedLlmTarget::fidelity's own fixed probe size: that gate
    // runs on THIS SAME pool regardless of how small --input/--output shrink
    // the measured workload (e.g. under --smoke), so a pool sized purely from
    // a tiny override can be too small to admit the probe's own requests --
    // rejected at admission, zero positions ever compared, and the gate fails
    // with a confusing "greedy_token_match 1.0000 < 1.0000" (compared == 0
    // defaults token_match to 1.0; see Fidelity::greedy) instead of ever
    // actually running. Found via a real --smoke run on the real checkpoint.
    let max_in = input_override.map(|n| n as u32).unwrap_or(r.input_artifacts as u32).max(perf::targets::FIDELITY_PROMPT_TOKENS);
    let max_out = output_override.map(|n| n as u32).unwrap_or(r.output_artifacts as u32).max(perf::targets::FIDELITY_MAX_NEW);
    let block_size = 16u32;
    let max_batch = max_batch.unwrap_or(32).max(1);
    let per_seq = (max_in + max_out + 8).div_ceil(block_size);
    let num_blocks = per_seq * max_batch + max_batch;
    Ok((block_size, max_batch, num_blocks, per_seq, max_in.max(1)))
}

/// Size the KV pool for the workload so admission, not allocation failure, is
/// what limits concurrency, within what the card holds beside the weights and
/// the widest round (`catalog::resident_llm::kv_blocks_within`).
fn build_qwen(weights: &str, workload: &str, input_override: Option<usize>, output_override: Option<usize>, weight_format: Option<&model::ops::TierPolicy>, max_batch: Option<u32>) -> Result<Box<dyn PerfTarget>, String> {
    let (weights, kv_fp32) = spec_flags(weights);
    let (block_size, max_batch, num_blocks, per_seq, max_prefill) = pool_for(workload, input_override, output_override, max_batch)?;
    let (cfg, src) = qwen3::open_checkpoint(weights)?;
    let kv_int8 = resolve_kv_int8(&cfg, kv_fp32, weights);
    // A prompt is read in rounds of the engine's rule, as `brain serve` reads it.
    let max_prefill = max_prefill.min(qwen3::serve::prefill_round_rows_on_gpu(&cfg, kv_int8));
    // The tier `brain serve` serves this checkpoint at on the first selected card, unless --weight-format names one.
    let card = crate::perf_longctx::first_gpu_usable_bytes();
    let tiers = catalog::resident_llm::qwen3_weight_policy(weights, weight_format, card);
    qwen3::serve::Engine::check_tiers(&cfg, &tiers).map_err(|e| format!("--weight-format {}: {e}", tiers.describe()))?;
    // The pool the workload asks for, cut to what the card holds beside the weights and the widest round.
    let num_blocks = match card {
        Some(budget) => {
            let fit = catalog::resident_llm::kv_blocks_within(&cfg, &tiers, budget, block_size, per_seq, max_batch, max_prefill, kv_int8, num_blocks).map_err(|e| format!("qwen target {weights}: {e}"))?;
            if fit < num_blocks {
                eprintln!("perf: qwen: the card holds a KV pool of {fit} blocks ({} whole contexts) beside the weights and a {max_prefill}-row round, of the {num_blocks} the workload asks for", fit / per_seq);
            }
            fit
        }
        None => num_blocks,
    };
    let eng = qwen3::serve::Engine::from_source_tiers(cfg, &*src, block_size, num_blocks, max_batch, per_seq, max_prefill, kv_int8, &tiers);
    let vocab = eng.vocab() as u32;
    let kv_dtype = if eng.kv_int8() { "int8" } else { "fp32" };
    let weights_dtype = landed_label(&eng, &tiers);
    let sched = qwen3::serve::Scheduler::new(eng, max_batch as usize);
    let info = TargetInfo::new("qwen", "token")
        .with("weights", weights.into())
        .with("block_size", block_size.into())
        .with("max_batch", max_batch.into())
        .with("kv_blocks", num_blocks.into())
        .with("max_prefill", max_prefill.into())
        .with("kv_dtype", kv_dtype.into())
        .with("weights_dtype", weights_dtype.into());
    Ok(Box::new(perf::targets::PagedLlmTarget::new(sched, info, Vec::new(), vocab)))
}

